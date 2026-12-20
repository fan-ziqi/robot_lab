# Copyright (c) 2024-2026 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

"""Reference motion command using fixed-joint-aware forward kinematics for URDF assets."""

from __future__ import annotations

from typing import TYPE_CHECKING

from isaaclab.utils import configclass

from isaaclab_tasks.core.motion_tracking.mdp import MotionCommand, MotionCommandCfg

from ..kinematics import RobotLabArticulationKinematics

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class SuperMimicMotionCommand(MotionCommand):
    """Motion command whose pose-only CSV loader supports fixed URDF joints."""

    def __init__(self, cfg: SuperMimicMotionCommandCfg, env: ManagerBasedRLEnv):
        import isaaclab_tasks.core.motion_tracking.supermimic as upstream_supermimic

        original = upstream_supermimic.ArticulationKinematics
        upstream_supermimic.ArticulationKinematics = RobotLabArticulationKinematics
        try:
            super().__init__(cfg, env)
        finally:
            upstream_supermimic.ArticulationKinematics = original


@configclass
class SuperMimicMotionCommandCfg(MotionCommandCfg):
    """Configuration for :class:`SuperMimicMotionCommand`."""

    class_type: type[SuperMimicMotionCommand] | str = "{DIR}.commands:SuperMimicMotionCommand"
