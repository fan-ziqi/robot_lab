# Copyright (c) 2024-2026 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Differentiable forward kinematics and SuperMimic task for URDF-backed articulations."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from rsl_rl.env.differentiable_task import State

from isaaclab.utils.math import quat_apply, quat_conjugate, quat_from_angle_axis

from isaaclab_tasks.core.motion_tracking.supermimic import (
    ArticulationKinematics,
    MotionTrackingTask,
    _apply,
    _mul,
)

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class RobotLabArticulationKinematics(ArticulationKinematics):
    """Differentiable forward kinematics supporting both revolute and fixed joints.

    Extends Isaac Lab's :class:`ArticulationKinematics` on Newton so URDF articulations containing
    non-collapsed fixed frames (such as hand palms or sensor mounts) work without modifying the
    upstream asset. Non-Newton physics backends delegate to the active backend's
    :class:`ArticulationKinematics` implementation.
    """

    def __new__(cls, env: ManagerBasedRLEnv, asset_name: str, device: str):
        backend = getattr(env.sim.backend_manager, "backend", None)
        if backend is None or not hasattr(backend, "model"):
            return ArticulationKinematics(env, asset_name, device)
        return super().__new__(cls)

    def __init__(self, env: ManagerBasedRLEnv, asset_name: str, device: str) -> None:
        from newton import JointType

        robot = env.scene[asset_name]
        model = env.sim.backend_manager.backend.model
        articulation = int(robot._root_view.articulation_ids.numpy().flat[0])
        start, end = (
            int(values.numpy()[articulation]) for values in (model.articulation_start, model.articulation_end)
        )
        joint_type, parent, child = (
            values.numpy() for values in (model.joint_type, model.joint_parent, model.joint_child)
        )
        offsets, child_frames = model.joint_X_p.numpy(), model.joint_X_c.numpy()
        axes, dof_start = model.joint_axis.numpy(), model.joint_qd_start.numpy()
        body_of = {
            int(index): robot.body_names.index(label.rsplit("/", 1)[-1])
            for index, label in enumerate(model.body_label)
            if label.rsplit("/", 1)[-1] in robot.body_names
        }
        self.num_bodies = len(robot.body_names)
        self.root = None
        links = []
        for joint in range(start, end):
            name = model.joint_label[joint].rsplit("/", 1)[-1]
            if parent[joint] < 0:
                self.root = body_of[int(child[joint])]
                continue
            jtype = joint_type[joint]
            if jtype == JointType.REVOLUTE:
                joint_idx = robot.joint_names.index(name)
                axis = axes[dof_start[joint]].tolist()
                is_fixed = False
            elif jtype == JointType.FIXED:
                joint_idx = 0
                axis = [1.0, 0.0, 0.0]
                is_fixed = True
            else:
                raise ValueError(f"Joint '{name}' has unsupported type {jtype}; expected REVOLUTE or FIXED.")
            links.append(
                (
                    body_of[int(child[joint])],
                    body_of[int(parent[joint])],
                    joint_idx,
                    is_fixed,
                    offsets[joint].tolist(),
                    child_frames[joint].tolist(),
                    axis,
                )
            )

        slot, self.levels = {self.root: 0}, []
        while links:
            ready = [link for link in links if link[1] in slot]
            if not ready:
                raise ValueError("The articulation is not a tree rooted at its floating base.")
            self.levels.append(
                {
                    "parent": torch.tensor([slot[link[1]] for link in ready], dtype=torch.long, device=device),
                    "joint": torch.tensor([link[2] for link in ready], dtype=torch.long, device=device),
                    "is_fixed": torch.tensor([link[3] for link in ready], dtype=torch.bool, device=device),
                    "offset_pos": torch.tensor([link[4][:3] for link in ready], dtype=torch.float32, device=device),
                    "offset_quat": torch.tensor([link[4][3:] for link in ready], dtype=torch.float32, device=device),
                    "child_pos": torch.tensor([link[5][:3] for link in ready], dtype=torch.float32, device=device),
                    "child_quat": torch.tensor([link[5][3:] for link in ready], dtype=torch.float32, device=device),
                    "axis": torch.tensor([link[6] for link in ready], dtype=torch.float32, device=device),
                }
            )
            slot.update({link[0]: len(slot) + i for i, link in enumerate(ready)})
            links = [link for link in links if link[0] not in slot]
        if len(slot) != self.num_bodies:
            raise ValueError("Every body of the articulation must be connected to its floating base.")
        self.slot_of_body = torch.tensor([slot[body] for body in range(self.num_bodies)], device=device)
        self.com = robot.data.body_com_pos_b.torch[0].to(device).clone()

    def forward(self, state: State) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return world positions, orientations, center-of-mass linear velocities and angular velocities."""
        root_pos, root_quat, root_lin, root_ang, q, dq = state
        pos, quat, lin, ang = (value.unsqueeze(-2) for value in (root_pos, root_quat, root_lin, root_ang))
        for level in self.levels:
            parent = level["parent"]
            par_pos, par_quat, par_lin, par_ang = (value.index_select(-2, parent) for value in (pos, quat, lin, ang))
            is_fixed = level["is_fixed"]
            angle = torch.where(is_fixed, 0.0, q.index_select(-1, level["joint"]))
            rate = torch.where(is_fixed, 0.0, dq.index_select(-1, level["joint"]))
            frame = _mul(par_quat, level["offset_quat"])
            joint_pos = par_pos + _apply(par_quat, level["offset_pos"])
            joint_quat = _mul(frame, quat_from_angle_axis(angle, level["axis"].expand(*angle.shape, 3)))
            child_quat = _mul(joint_quat, quat_conjugate(level["child_quat"]))
            child_pos = joint_pos - _apply(child_quat, level["child_pos"])
            child_ang = par_ang + _apply(frame, level["axis"]) * rate.unsqueeze(-1)
            child_lin = (
                par_lin
                + torch.cross(par_ang, joint_pos - par_pos, dim=-1)
                + torch.cross(child_ang, child_pos - joint_pos, dim=-1)
            )
            pos, quat, lin, ang = (
                torch.cat((value, child), -2)
                for value, child in ((pos, child_pos), (quat, child_quat), (lin, child_lin), (ang, child_ang))
            )
        pos, quat, lin, ang = (value.index_select(-2, self.slot_of_body) for value in (pos, quat, lin, ang))
        return pos, quat, lin + torch.cross(ang, quat_apply(quat, self.com.expand_as(pos)), dim=-1), ang


class RobotLabMotionTrackingTask(MotionTrackingTask):
    """Differentiable SuperMimic task backed by :class:`RobotLabArticulationKinematics`."""

    def __init__(self, env: ManagerBasedRLEnv, device: str = "cpu") -> None:
        import isaaclab_tasks.core.motion_tracking.supermimic as upstream_supermimic

        original = upstream_supermimic.ArticulationKinematics
        upstream_supermimic.ArticulationKinematics = RobotLabArticulationKinematics
        try:
            super().__init__(env=env, device=device)
        finally:
            upstream_supermimic.ArticulationKinematics = original
