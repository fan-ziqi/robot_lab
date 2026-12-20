# Copyright (c) 2024-2026 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

"""Unitree G1 29-DOF flat-ground BlinkMimic 2 motion-tracking environment."""

from isaaclab.utils import configclass, replace
from isaaclab.utils.datasets import CsvMotionCfg

from robot_lab.assets.unitree import UNITREE_G1_29DOF_ACTION_SCALE, UNITREE_G1_29DOF_CFG
from robot_lab.tasks.manager_based.mimic.blinkmimic2.blinkmimic2_env_cfg import BlinkMimic2EnvCfg
from robot_lab.tasks.manager_based.mimic.supermimic.config.g1.flat_env_cfg import (
    DEFAULT_G1_MOTION_CSV,
    G1_29DOF_CSV_JOINT_COLUMNS,
    G1_29DOF_TRACKED_BODIES,
)


@configclass
class UnitreeG1BlinkMimic2FlatEnvCfg(BlinkMimic2EnvCfg):
    """BlinkMimic 2 flat-ground tracking using the packaged Unitree G1 29-DOF URDF."""

    def __post_init__(self):
        super().__post_init__()

        self.scene.robot = replace(
            UNITREE_G1_29DOF_CFG,
            prim_path="{ENV_REGEX_NS}/Robot",
            spawn=replace(UNITREE_G1_29DOF_CFG.spawn, merge_fixed_joints=True),
        )
        self.actions.joint_pos.scale = UNITREE_G1_29DOF_ACTION_SCALE
        self.commands.motion.motion_file = DEFAULT_G1_MOTION_CSV
        self.commands.motion.source_fps = 60.0
        self.commands.motion.csv = CsvMotionCfg(joint_columns=G1_29DOF_CSV_JOINT_COLUMNS)
        self.commands.motion.anchor_body_name = "torso_link"
        self.commands.motion.body_names = list(G1_29DOF_TRACKED_BODIES)
