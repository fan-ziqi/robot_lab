# Copyright (c) 2024-2026 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

"""RSL-RL BlinkMimic 2 configuration for Unitree G1 motion tracking.

Defaults follow the BlinkMimic 2 recipe (jyl681/blinkmimic2):
- Differentiable semi-implicit world model with Muon on actor and world-model hidden matrices.
- Reference-pose skip connection (``use_reference_action=True``) and actor EMA (``actor_ema_halflife=138``).
- Phased transition from uniform practice to full-clip exams, failure-frontier practice, imagined
  fall penalty, deployment world-model stream, and planned cosine LR decay.
"""

from copy import deepcopy

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlResidualMLPModelCfg
from isaaclab_rl.rsl_rl.supermimic_cfg import (
    RslRlLearnedDynamicsCfg,
    RslRlSuperMimicActorCfg,
    RslRlSuperMimicAlgorithmCfg,
    RslRlSuperMimicRunnerCfg,
    RslRlSuperMimicTaskCfg,
    RslRlWorldModelCfg,
)

from robot_lab.tasks.manager_based.mimic.blinkmimic2.algorithm import DEFAULT_BLINKMIMIC2_PHASES


@configclass
class BlinkMimic2MotionTrackingTaskCfg(RslRlSuperMimicTaskCfg):
    """Differentiable motion-tracking task for BlinkMimic 2."""

    class_name = "robot_lab.tasks.manager_based.mimic.blinkmimic2.algorithm:BlinkMimic2MotionTrackingTask"

    def configure_env(self, env_cfg, runner_cfg, *, inference: bool = False):
        if env_cfg.observations.state is None:
            raise ValueError("BlinkMimic 2 requires state observations on the environment configuration.")
        env_cfg.observations.labels.self_collisions.params = deepcopy(env_cfg.rewards.self_collisions.params)
        wm = runner_cfg.algorithm.world_model_cfg
        wm.replay_buffer_capacity = 1000 * env_cfg.scene.num_envs


@configclass
class BlinkMimic2AlgorithmCfg(RslRlSuperMimicAlgorithmCfg):
    """BlinkMimic 2 SHAC configuration with phase schedule, fall penalty, and world-model stream."""

    class_name: str = "robot_lab.tasks.manager_based.mimic.blinkmimic2.algorithm:BlinkMimic2SHAC"
    phase_schedule: str = DEFAULT_BLINKMIMIC2_PHASES
    fail_penalty: float = 3.0
    pen_horizon_only: bool = True
    wstream_frac: float = 0.25
    wstream_worlds: int = 2048
    wstream_steps: int = 2
    wstream_burn: int = 64


@configclass
class UnitreeG1BlinkMimic2FlatRunnerCfg(RslRlSuperMimicRunnerCfg):
    """BlinkMimic 2 runner configuration for Unitree G1."""

    class_name = "OffPolicyRunner"
    experiment_name = "unitree_g1_blinkmimic2_flat"
    num_steps_per_env = 1
    init_at_random_ep_len = False
    max_iterations = 6500
    save_interval = 500
    separate_goal_terms = ("command",)
    obs_groups = {
        "actor": ["policy", "actor_goal"],
        "state": ["state"],
        "goal": ["goal"],
        "context": ["context"],
        "labels": ["labels"],
    }
    actor = RslRlSuperMimicActorCfg(
        activation="gelu",
        norm="layer",
        output_gain=1.0,
    )
    critic = RslRlResidualMLPModelCfg(hidden_dims=[256, 128], activation="gelu", obs_normalization=False)
    algorithm = BlinkMimic2AlgorithmCfg(
        task_cfg=BlinkMimic2MotionTrackingTaskCfg(),
        history_length=5,
        use_reference_action=True,
        update_schedule="after_warmup",
        updates_per_step=0.4,
        horizon=32,
        policy_batch_size=2048,
        learning_rate=4.0e-4,
        actor_learning_rate=6.4e-4,
        num_schedule_updates=250_000,
        final_learning_rate_ratio=0.03,
        gamma=0.99,
        lam=0.95,
        action_noise=0.1,
        actor_ema_halflife=138,
        num_critic_epochs=5,
        num_critic_mini_batches=4,
        max_step_reward=0.1,
        use_mixed_precision=True,
        use_cuda_graph=True,
        muon_models=("actor", "world_model"),
        world_model_cfg=RslRlLearnedDynamicsCfg(
            model=RslRlWorldModelCfg(
                hidden_dims=(1024, 1024, 1024),
                activation="gelu",
                normalize_output=False,
                normalize_context=False,
                zero_initialize_output=False,
            ),
            num_warmup_steps=64,
            num_warmup_iterations=0,
            num_updates=5,
            window_length=8,
            batch_size=2048,
            loss_reduction="mean",
            full_windows=True,
        ),
    )

    def __post_init__(self):
        self.critic.network_cfg = {
            "class_name": "MLP",
            "hidden_dims": [256, 128],
            "activation": "gelu",
            "norm": "layer",
        }
