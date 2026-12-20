# Copyright (c) 2024-2026 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

"""Unitree G1 29-DOF flat-ground SuperMimic motion-tracking environment."""

from pathlib import Path

from isaaclab.utils import configclass, replace
from isaaclab.utils.datasets import CsvMotionCfg

from robot_lab.assets.unitree import UNITREE_G1_29DOF_ACTION_SCALE, UNITREE_G1_29DOF_CFG
from robot_lab.tasks.manager_based.mimic.supermimic.supermimic_env_cfg import SuperMimicEnvCfg

G1_29DOF_SDK_JOINT_NAMES = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)

G1_29DOF_CSV_JOINT_COLUMNS = {name: 7 + index for index, name in enumerate(G1_29DOF_SDK_JOINT_NAMES)}

G1_29DOF_TRACKED_BODIES = [
    "pelvis",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
    "torso_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_yaw_link",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_yaw_link",
]

DEFAULT_G1_MOTION_CSV = str(
    Path(__file__).resolve().parents[3] / "beyondmimic" / "config" / "g1" / "motion" / "G1_Take_102.bvh_60hz.csv"
)


@configclass
class UnitreeG1SuperMimicFlatEnvCfg(SuperMimicEnvCfg):
    """SuperMimic flat-ground tracking using the packaged Unitree G1 29-DOF URDF."""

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
