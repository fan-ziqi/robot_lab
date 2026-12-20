# Copyright (c) 2024-2026 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

"""Base environment configuration for BlinkMimic 2 motion-tracking tasks."""

from __future__ import annotations

from isaaclab.utils import configclass

from robot_lab.tasks.manager_based.mimic.supermimic.supermimic_env_cfg import SuperMimicEnvCfg

from . import mdp


@configclass
class BlinkMimic2CommandsCfg:
    """Reference motion command with BlinkMimic 2 exam environments and frontier practice resets."""

    motion = mdp.BlinkMimic2MotionCommandCfg(
        asset_name="robot",
        resampling_time_range=(1.0e9, 1.0e9),
        pose_range={
            "x": (-0.05, 0.05),
            "y": (-0.05, 0.05),
            "z": (-0.01, 0.01),
            "roll": (-0.1, 0.1),
            "pitch": (-0.1, 0.1),
            "yaw": (-0.2, 0.2),
        },
        velocity_range={
            "x": (-0.5, 0.5),
            "y": (-0.5, 0.5),
            "z": (-0.2, 0.2),
            "roll": (-0.52, 0.52),
            "pitch": (-0.52, 0.52),
            "yaw": (-0.78, 0.78),
        },
        joint_position_range=(-0.1, 0.1),
        exam_frac=0.0,
        frontier_share=0.0,
        frontier_window=50,
    )


@configclass
class BlinkMimic2EnvCfg(SuperMimicEnvCfg):
    """Shared BlinkMimic 2 motion-tracking environment (Newton MJWarp at 50 Hz, exams + frontier resets)."""

    commands: BlinkMimic2CommandsCfg = BlinkMimic2CommandsCfg()

    def __post_init__(self):
        super().__post_init__()
        # Allow full-clip exam rollouts to play well beyond 10 s segments.
        self.episode_length_s = 30.0
