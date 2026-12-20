# Copyright (c) 2024-2026 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

"""BlinkMimic 2 learner extending RSL-RL SHAC with phases, exams, imagined fall penalty, and world-model stream."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
from rsl_rl.algorithms.shac import SHAC, _freeze_parameters
from rsl_rl.env.differentiable_task import RolloutState
from tensordict import TensorDict

from robot_lab.tasks.manager_based.mimic.supermimic.kinematics import RobotLabMotionTrackingTask

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

DEFAULT_BLINKMIMIC2_PHASES = (
    "0:exam_frac=0,front_share=0,fail_penalty=0,lr_decay_iters=250000,lr_end=0.03,wstream_frac=0;"
    "2000:exam_frac=0.5,front_share=1,fail_penalty=3,lr_decay_iters=5757,lr_end=0.3;"
    "3000:exam_frac=0.5,lr_decay_iters=6200,wstream_frac=0.25,critic_epochs=1;"
    "4500:exam_frac=0.9"
)


def parse_phase_schedule(spec: str) -> list[tuple[int, dict[str, float]]]:
    """Parse a BlinkMimic 2 phase schedule string into sorted ``(iteration, updates)`` pairs."""
    if not spec or not spec.strip():
        return []
    phases: list[tuple[int, dict[str, float]]] = []
    for entry in spec.split(";"):
        entry = entry.strip()
        if not entry:
            continue
        iter_text, updates_text = entry.split(":", 1)
        iteration = int(iter_text.strip())
        updates: dict[str, float] = {}
        for item in updates_text.split(","):
            item = item.strip()
            if not item:
                continue
            key, value = item.split("=", 1)
            updates[key.strip()] = float(value.strip())
        phases.append((iteration, updates))
    phases.sort(key=lambda pair: pair[0])
    return phases


class BlinkMimic2MotionTrackingTask(RobotLabMotionTrackingTask):
    """Differentiable motion-tracking task exposing clip starts and the live motion command to BlinkMimic 2."""

    def __init__(self, env: ManagerBasedRLEnv, device: str = "cpu") -> None:
        super().__init__(env=env, device=device)
        owner = env.unwrapped
        names = {cfg.params.get("command_name") for cfg in (*self.rewards.values(), *self.terminations.values())} - {
            None
        }
        self.command = owner.command_manager.get_term(names.pop())
        self.clip_starts = self.command.motion.motion_starts.to(device)
        self.num_clips = len(self.command.motion.names)

    def clip_start_state(self, frames: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Build clean physical states ``(pos, quat, lin_vel, ang_vel, q, dq)`` from reference motion frames."""
        return (
            self.ref_body_pos[frames, 0].clone(),
            self.ref_body_quat[frames, 0].clone(),
            self.ref_body_lin[frames, 0].clone(),
            self.ref_body_ang[frames, 0].clone(),
            self.ref_joint_pos[frames].clone(),
            self.ref_joint_vel[frames].clone(),
        )


class BlinkMimic2SHAC(SHAC):
    """SHAC learner extended with BlinkMimic 2's training recipe.

    Additions over standard SuperMimic SHAC:
    - Phase-scheduled transition from uniform practice to full-clip exams and failure-frontier practice.
    - Imagined fall penalty (``fail_penalty * terminal``) inside the BPTT horizon while optionally
      keeping the critic on pure tracking rewards (``pen_horizon_only``).
    - Deployment stream (``wstream_frac``): free full-clip rollouts of the EMA/deployed policy inside
      the learned world model supplying additional imagination start states.
    """

    def __init__(
        self,
        *args: Any,
        phase_schedule: str = DEFAULT_BLINKMIMIC2_PHASES,
        fail_penalty: float = 3.0,
        pen_horizon_only: bool = True,
        wstream_frac: float = 0.25,
        wstream_worlds: int = 2048,
        wstream_steps: int = 2,
        wstream_burn: int = 64,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.phases = parse_phase_schedule(phase_schedule)
        self.pen_horizon_only = bool(pen_horizon_only)
        self.wstream_frac = float(wstream_frac)
        self.wstream_worlds = int(wstream_worlds)
        self.wstream_steps = int(wstream_steps)
        self.wstream_burn = int(wstream_burn)

        self._fail_penalty = torch.tensor(float(fail_penalty), dtype=torch.float32, device=self.device)
        self._wstream_on = torch.tensor(False, dtype=torch.bool, device=self.device)
        self._wstream: RolloutState | None = None
        self._wstream_cursor = 0
        self._applied_phase_count = 0

        self._apply_phases()

    def _apply_phases(self) -> None:
        """Apply all schedule phases up to the current learner iteration."""
        command = getattr(self.task, "command", None)
        graph_invalidated = False
        while self._applied_phase_count < len(self.phases):
            target_iter, updates = self.phases[self._applied_phase_count]
            if self.num_learner_updates < target_iter:
                break
            self._applied_phase_count += 1

            exam_frac = updates.get("exam_frac")
            front_share = updates.get("front_share")
            if (
                command is not None
                and hasattr(command, "set_phase")
                and (exam_frac is not None or front_share is not None)
            ):
                command.set_phase(exam_frac=exam_frac, frontier_share=front_share)

            if "fail_penalty" in updates:
                self._fail_penalty.fill_(float(updates["fail_penalty"]))
            if "lr_decay_iters" in updates:
                self.num_schedule_updates = max(int(updates["lr_decay_iters"]), 1)
            if "lr_end" in updates:
                self.final_learning_rate_ratio = float(updates["lr_end"])
            if "critic_epochs" in updates:
                new_epochs = max(int(updates["critic_epochs"]), 1)
                if new_epochs != self.num_critic_epochs:
                    self.num_critic_epochs = new_epochs
                    graph_invalidated = True
            if "wstream_frac" in updates:
                active = float(updates["wstream_frac"]) > 0.0
                if active and self.wstream_frac > 0.0:
                    self.wstream_frac = float(updates["wstream_frac"])
                self._wstream_on.fill_(active and self.wstream_frac > 0.0)
                if active and self._wstream is None and self.learned_dynamics is not None:
                    self._init_wstream()
                    graph_invalidated = True

        if graph_invalidated:
            self._update_graphs.clear()
        self._set_learning_rates()

    @torch.no_grad()
    def _reset_wstream_rows(self, indices: torch.Tensor) -> None:
        """Reset selected world-model stream worlds to clean frame-0 clip starts."""
        if self._wstream is None or indices.numel() == 0 or not hasattr(self.task, "clip_start_state"):
            return
        count = indices.numel()
        clip_ids = (torch.arange(count, device=self.device) + self._wstream_cursor) % self.task.num_clips
        self._wstream_cursor = (self._wstream_cursor + count) % self.task.num_clips
        frames = self.task.clip_starts[clip_ids]
        state = self.task.clip_start_state(frames)
        goal = frames[:, None].to(self._wstream.goal.dtype)
        context = self._wstream.context[indices]
        action_history = torch.zeros_like(self._wstream.action_history[indices])
        if self.use_reference_action:
            ref_act = self.task.reference_action(state, goal)
            action_history.copy_(ref_act[:, None, :].expand_as(action_history))
        observations = self.task.actor_obs(state, goal, context, action_history)
        obs_history = observations["policy"][:, None, :].expand(-1, self._wstream.obs_history.shape[1], -1).clone()

        for dst, src in zip(self._wstream.state, state):
            dst[indices] = src
        self._wstream.goal[indices] = goal
        self._wstream.action_history[indices] = action_history
        self._wstream.obs_history[indices] = obs_history
        for key in self._wstream.observations.keys():
            self._wstream.observations[key][indices] = observations[key]

    @torch.no_grad()
    def _init_wstream(self) -> None:
        """Initialize and burn in the deployment world-model stream."""
        if self.learned_dynamics is None or not self.learned_dynamics.ready or self.wstream_worlds <= 0:
            return
        self._wstream = self.learned_dynamics.start_rollout(self.wstream_worlds)
        self._reset_wstream_rows(torch.arange(self.wstream_worlds, device=self.device))
        if self.wstream_burn > 0:
            self._advance_wstream(self.wstream_burn)

    @torch.no_grad()
    def _advance_wstream(self, steps: int) -> None:
        """Step the deployment world-model stream with the EMA/deployed policy."""
        if self._wstream is None or self.learned_dynamics is None or steps <= 0:
            return
        policy = self.get_policy()
        was_training = policy.training
        policy.eval()
        survival = torch.ones(self.wstream_worlds, device=self.device)
        try:
            for _ in range(steps):
                with self._autocast():
                    action = policy(self._wstream.actor_obs).float()
                if self.use_reference_action:
                    action = action + self.task.reference_action(self._wstream.state, self._wstream.goal)
                self._wstream, _, terminal = self.learned_dynamics.step(self._wstream, action, survival)
                frames = self._wstream.goal[..., 0].long()
                clip_ends = self.task.clip_ends[
                    torch.searchsorted(self.task.clip_ends, frames.contiguous(), right=True).clamp(
                        max=self.task.clip_ends.numel() - 1
                    )
                ]
                done = (terminal > 0.5) | (frames >= clip_ends - 1)
                if done.any():
                    self._reset_wstream_rows(torch.where(done)[0])
        finally:
            if was_training:
                policy.train()

    def _start_imagined_rollout(self) -> RolloutState:
        """Draw imagination starts from replay, mixing in deployment world-model stream starts when active."""
        dynamics = self.learned_dynamics if self.learned_dynamics is not None else self.task
        rollout = dynamics.start_rollout(self.policy_batch_size)
        if self._wstream is None or self.wstream_frac <= 0.0:
            return rollout
        mix_count = min(int(self.policy_batch_size * self.wstream_frac), self.policy_batch_size)
        if mix_count <= 0:
            return rollout

        idx = torch.randint(self.wstream_worlds, (mix_count,), device=self.device)
        stream_goal = self._wstream.goal[idx]
        frames = stream_goal[..., 0].long()
        clip_ends = self.task.clip_ends[
            torch.searchsorted(self.task.clip_ends, frames.contiguous(), right=True).clamp(
                max=self.task.clip_ends.numel() - 1
            )
        ]
        ok = self._wstream_on & (frames + self.num_imagined_steps <= clip_ends)

        def mix_tensor(dst: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
            mask = ok.view(-1, *([1] * (dst.ndim - 1)))
            return torch.cat((dst[:-mix_count], torch.where(mask, src[idx], dst[-mix_count:])), dim=0)

        mixed_state = tuple(mix_tensor(d, s) for d, s in zip(rollout.state, self._wstream.state))
        mixed_goal = mix_tensor(rollout.goal, self._wstream.goal)
        mixed_context = mix_tensor(rollout.context, self._wstream.context)
        mixed_actions = mix_tensor(rollout.action_history, self._wstream.action_history)
        mixed_obs_hist = mix_tensor(rollout.obs_history, self._wstream.obs_history)
        mixed_obs = TensorDict(
            {
                key: mix_tensor(rollout.observations[key], self._wstream.observations[key])
                for key in rollout.observations.keys()
            },
            batch_size=rollout.observations.batch_size,
        )
        return RolloutState(mixed_state, mixed_goal, mixed_context, mixed_actions, mixed_obs_hist, mixed_obs)

    def update(self) -> tuple[dict[str, float], dict[str, float]]:
        """Advance BlinkMimic 2 phase schedule and world-model stream before running SHAC updates."""
        self._apply_phases()
        if bool(self._wstream_on.item()) and self.learned_dynamics is not None and self.learned_dynamics.ready:
            if self._wstream is None:
                self._init_wstream()
                self._update_graphs.clear()
            else:
                self._advance_wstream(self.wstream_steps)
        losses, stats = super().update()
        stats["BlinkMimic2/fail_penalty"] = float(self._fail_penalty.item())
        stats["BlinkMimic2/wstream_active"] = float(self._wstream_on.item())
        return losses, stats

    def _update_actor_and_critic(self) -> dict[str, torch.Tensor]:
        """Backpropagate imagined returns with BlinkMimic 2's fall penalty and fit the TD(lambda) critic."""
        dynamics = self.learned_dynamics if self.learned_dynamics is not None else self.task
        with torch.no_grad():
            rollout = self._start_imagined_rollout()

        imagined_rewards, termination_probs, critic_features, reach_probs = [], [], [], []
        survival = torch.ones(self.policy_batch_size, device=self.device)
        reachable = survival > 0

        with _freeze_parameters(*(model for name, model in self._models.items() if name != "actor")):
            for _ in range(self.num_imagined_steps):
                reach_probs.append(survival)
                critic_features.append(
                    self.task.critic_obs(
                        rollout.state, rollout.goal, rollout.context, rollout.action_history, rollout.obs_history
                    )
                )
                with self._autocast():
                    action = self._actor_forward(rollout.actor_obs).float()
                if self.use_reference_action:
                    action = action + self.task.reference_action(rollout.state, rollout.goal)

                rollout, reward, terminal = dynamics.step(rollout, action, survival)
                imagined_rewards.append(torch.where(reachable, reward, 0.0))
                terminal = torch.where(reachable, terminal, 1.0)
                termination_probs.append(terminal)
                survival = survival * (1 - terminal)
                reachable = survival > 0

            critic_features.append(
                self.task.critic_obs(
                    rollout.state, rollout.goal, rollout.context, rollout.action_history, rollout.obs_history
                )
            )
            rewards = torch.stack(imagined_rewards)
            terminals = torch.stack(termination_probs)
            reach = torch.stack(reach_probs)
            actor_rewards = rewards - self._fail_penalty * terminals
            weights = reach * self.gamma ** torch.arange(self.num_imagined_steps, device=self.device)[:, None]
            value = self._predict_values(critic_features[-1])
            bootstrap = torch.where(reachable, self._cap_values(value), 0.0)
            objective = (weights * actor_rewards).sum(
                dim=0
            ) + self.gamma**self.num_imagined_steps * survival * bootstrap
            policy_loss = -objective.mean()

            gradient = self._step_model_optimizers(policy_loss, "actor", self.actor, clip_value=0.1)

        features = torch.stack(critic_features).detach()
        metrics = {
            "policy_loss": policy_loss.detach(),
            "policy_grad_norm": gradient,
            "imagined_survival": survival.mean().detach(),
            "imagined_reward": rewards.detach().sum() / (reach > 0).sum(),
        }
        if self.value_cap is not None:
            metrics["terminal_saturation"] = ((value.detach() > self.value_cap) & reachable).sum() / (
                reachable.sum().clamp_min(1)
            )
        critic_rewards = rewards if self.pen_horizon_only else actor_rewards
        metrics.update(self._update_critic(features, critic_rewards.detach(), terminals.detach(), reach.detach()))
        return metrics

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        """Restore checkpoint state and re-synchronize BlinkMimic 2's phase schedule."""
        resumed = super().load(loaded_dict, load_cfg, strict)
        self._applied_phase_count = 0
        self._wstream = None
        self._apply_phases()
        return resumed
