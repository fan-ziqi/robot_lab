# Copyright (c) 2024-2026 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

"""BlinkMimic 2 exam and failure-frontier motion command."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.utils import configclass
from isaaclab.utils.math import quat_from_euler_xyz, quat_mul, sample_uniform

from robot_lab.tasks.manager_based.mimic.supermimic.mdp.commands import (
    SuperMimicMotionCommand,
    SuperMimicMotionCommandCfg,
)

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class BlinkMimic2MotionCommand(SuperMimicMotionCommand):
    """Motion command with full-clip exam environments and failure-frontier practice resets.

    Exam environments play clips from frame 0 without reset perturbations, matching deployment
    evaluation. When an exam environment terminates early, its failure frame is recorded on that
    clip's frontier so practice environments restart within ``frontier_window`` frames before the
    failure.
    """

    cfg: BlinkMimic2MotionCommandCfg

    def __init__(self, cfg: BlinkMimic2MotionCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.exam_frac = float(cfg.exam_frac)
        self.frontier_share = float(cfg.frontier_share)
        self.frontier_window = int(cfg.frontier_window)

        self.num_clips = len(self.motion.names)
        self.clip_starts = self.motion.motion_starts.to(self.device)
        self.clip_ends = self.motion.motion_ends.to(self.device)
        self.clip_failed = torch.zeros(self.num_clips, dtype=torch.bool, device=self.device)
        self.clip_fail_frame = self.clip_starts.clone()
        self._exam_cursor = 0

        self.metrics["exam_frac"] = torch.full((self.num_envs,), self.exam_frac, device=self.device)
        self.metrics["exam_fail_rate"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["frontier_clips"] = torch.zeros(self.num_envs, device=self.device)

    @property
    def num_exam_envs(self) -> int:
        """Number of parallel environments currently running full-clip exams."""
        return min(max(int(round(self.exam_frac * self.num_envs)), 0), self.num_envs)

    def set_phase(self, *, exam_frac: float | None = None, frontier_share: float | None = None) -> None:
        """Update exam/practice split and frontier reset share for the current training phase."""
        if exam_frac is not None:
            self.exam_frac = float(min(max(exam_frac, 0.0), 1.0))
        if frontier_share is not None:
            self.frontier_share = float(min(max(frontier_share, 0.0), 1.0))

    def _clip_ids_for_frames(self, frames: torch.Tensor) -> torch.Tensor:
        return torch.searchsorted(self.clip_ends, frames.contiguous(), right=True).clamp(max=self.num_clips - 1)

    def _record_exam_outcomes(self, exam_env_ids: torch.Tensor) -> None:
        if exam_env_ids.numel() == 0:
            return
        terminated = self._env.termination_manager.terminated[exam_env_ids]
        frames = self.time_steps[exam_env_ids]
        clips = self._clip_ids_for_frames(frames)

        passed = ~terminated
        if passed.any():
            passed_clips = clips[passed]
            finished_clip = frames[passed] >= (self.clip_ends[passed_clips] - 2)
            if finished_clip.any():
                self.clip_failed[passed_clips[finished_clip]] = False

        if terminated.any():
            failed_clips = clips[terminated]
            failed_frames = frames[terminated]
            self.clip_failed[failed_clips] = True
            self.clip_fail_frame[failed_clips] = failed_frames

    def _sample_frontier_frames(self, count: int) -> torch.Tensor:
        failed_clips = torch.where(self.clip_failed)[0]
        choice = failed_clips[torch.randint(failed_clips.numel(), (count,), device=self.device)]
        starts = torch.maximum(self.clip_starts[choice], self.clip_fail_frame[choice] - self.frontier_window)
        ends = (self.clip_ends[choice] - 1).clamp_min(starts)
        span = (ends - starts + 1).to(torch.float32)
        offsets = (torch.rand(count, device=self.device) * span).long()
        return torch.minimum(starts + offsets, ends)

    def _resample_command(self, env_ids: Sequence[int] | slice) -> None:
        if isinstance(env_ids, slice):
            ids = torch.arange(self.num_envs, device=self.device)[env_ids]
        else:
            ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        num_envs = ids.numel()
        if num_envs == 0:
            return

        num_exam = self.num_exam_envs
        if self.cfg.sampling_mode == "start":
            exam_mask = torch.ones(num_envs, dtype=torch.bool, device=self.device)
        else:
            exam_mask = ids < num_exam

        exam_ids = ids[exam_mask]
        practice_ids = ids[~exam_mask]

        if exam_ids.numel() > 0:
            if self.cfg.sampling_mode != "start":
                self._record_exam_outcomes(exam_ids)
            clip_indices = (torch.arange(exam_ids.numel(), device=self.device) + self._exam_cursor) % self.num_clips
            self._exam_cursor = (self._exam_cursor + exam_ids.numel()) % self.num_clips
            self.time_steps[exam_ids] = self.clip_starts[clip_indices]

        if practice_ids.numel() > 0:
            use_frontier = self.frontier_share > 0.0 and bool(self.clip_failed.any())
            if use_frontier:
                frontier_mask = torch.rand(practice_ids.numel(), device=self.device) < self.frontier_share
                frontier_ids = practice_ids[frontier_mask]
                adaptive_ids = practice_ids[~frontier_mask]
                if frontier_ids.numel() > 0:
                    self.time_steps[frontier_ids] = self._sample_frontier_frames(frontier_ids.numel())
                if adaptive_ids.numel() > 0:
                    self._adaptive_sampling(adaptive_ids)
            else:
                self._adaptive_sampling(practice_ids)

        frames = self.time_steps[ids]
        root_pos = self.motion.body_pos_w[frames, 0] + self._env.scene.env_origins[ids]
        root_ori = self.motion.body_quat_w[frames, 0]
        root_lin_vel = self.motion.body_lin_vel_w[frames, 0]
        root_ang_vel = self.motion.body_ang_vel_w[frames, 0]
        joint_pos = self.motion.joint_pos[frames]
        joint_vel = self.motion.joint_vel[frames]

        # Apply reset perturbations only to practice environments; exams start clean on frame 0.
        if practice_ids.numel() > 0:
            practice_local = ~exam_mask
            n_prac = int(practice_local.sum())
            pose_ranges = torch.tensor(
                [self.cfg.pose_range.get(key, (0.0, 0.0)) for key in ("x", "y", "z", "roll", "pitch", "yaw")],
                device=self.device,
            )
            pose_offsets = sample_uniform(pose_ranges[:, 0], pose_ranges[:, 1], (n_prac, 6), device=self.device)
            root_pos[practice_local] = root_pos[practice_local] + pose_offsets[:, :3]
            root_ori[practice_local] = quat_mul(
                quat_from_euler_xyz(pose_offsets[:, 3], pose_offsets[:, 4], pose_offsets[:, 5]),
                root_ori[practice_local],
            )
            vel_ranges = torch.tensor(
                [self.cfg.velocity_range.get(key, (0.0, 0.0)) for key in ("x", "y", "z", "roll", "pitch", "yaw")],
                device=self.device,
            )
            vel_offsets = sample_uniform(vel_ranges[:, 0], vel_ranges[:, 1], (n_prac, 6), device=self.device)
            root_lin_vel[practice_local] = root_lin_vel[practice_local] + vel_offsets[:, :3]
            root_ang_vel[practice_local] = root_ang_vel[practice_local] + vel_offsets[:, 3:]
            joint_offsets = sample_uniform(*self.cfg.joint_position_range, (n_prac, joint_pos.shape[-1]), self.device)
            joint_pos[practice_local] = joint_pos[practice_local] + joint_offsets

        limits = self.robot.data.soft_joint_pos_limits.torch[ids]
        joint_pos = joint_pos.clamp(limits[..., 0], limits[..., 1])
        self.robot.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=ids)
        self.robot.write_root_state_to_sim(
            torch.cat([root_pos, root_ori, root_lin_vel, root_ang_vel], dim=-1), env_ids=ids
        )

    def _update_metrics(self) -> None:
        super()._update_metrics()
        self.metrics["exam_frac"].fill_(self.exam_frac)
        fail_count = float(self.clip_failed.sum().item())
        self.metrics["exam_fail_rate"].fill_(fail_count / max(self.num_clips, 1))
        self.metrics["frontier_clips"].fill_(fail_count)


@configclass
class BlinkMimic2MotionCommandCfg(SuperMimicMotionCommandCfg):
    """Configuration for :class:`BlinkMimic2MotionCommand`."""

    class_type: type[BlinkMimic2MotionCommand] | str = "{DIR}.commands:BlinkMimic2MotionCommand"

    exam_frac: float = 0.0
    """Fraction of environments running full-clip exams from frame 0 (updated by phase schedule)."""

    frontier_share: float = 0.0
    """Fraction of practice resets directed to exam failure frontiers (updated by phase schedule)."""

    frontier_window: int = 50
    """Number of frames before a clip's exam failure frame included in frontier practice resets."""
