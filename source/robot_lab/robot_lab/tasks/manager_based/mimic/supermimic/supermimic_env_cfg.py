# Copyright (c) 2024-2026 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Base environment configuration for SuperMimic motion-tracking tasks."""

from __future__ import annotations

from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass
from isaaclab.visualizers import VisualizerCfg

from isaaclab_tasks.core.motion_tracking.motion_tracking_env_cfg import (
    MotionTrackingEnvCfg,
    ObservationsCfg,
)

from robot_lab.tasks.physics import MotionTrackingPhysicsCfg

from . import mdp


@configclass
class SuperMimicCommandsCfg:
    """Reference motion command and reset perturbations."""

    motion = mdp.SuperMimicMotionCommandCfg(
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
    )


@configclass
class SuperMimicObservationsCfg(ObservationsCfg):
    """Observation groups with model-based state, goal, context, and labels enabled by default."""

    actor_goal = ObservationsCfg.ActorGoalCfg()
    reference_action = ObservationsCfg.ReferenceActionCfg()
    state = ObservationsCfg.StateCfg()
    goal = ObservationsCfg.GoalCfg()
    context = ObservationsCfg.ContextCfg()
    labels = ObservationsCfg.LabelsCfg()


@configclass
class SuperMimicEnvCfg(MotionTrackingEnvCfg):
    """Shared SuperMimic motion-tracking environment (50 Hz, state observations enabled)."""

    sim: SimulationCfg = SimulationCfg(physics=MotionTrackingPhysicsCfg())
    observations: SuperMimicObservationsCfg = SuperMimicObservationsCfg()
    commands: SuperMimicCommandsCfg = SuperMimicCommandsCfg()

    def __post_init__(self):
        self.decimation = 4
        self.episode_length_s = 10.0
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.visualizer_cfgs = VisualizerCfg(eye=(3.0, 3.0, 3.0))
        # Match nested link hierarchies produced by URDF conversion as well as flat USD layouts.
        self.scene.self_collision.prim_path = "{ENV_REGEX_NS}/Robot/.*"
        self.scene.self_collision.filter_prim_paths_expr = ["{ENV_REGEX_NS}/Robot/.*"]
