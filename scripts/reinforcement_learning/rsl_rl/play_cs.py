# Copyright (c) 2024-2026 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to play a checkpoint if an RL agent from RSL-RL."""

import argparse
import contextlib
import sys

import warp as wp

wp.config.enable_backward = False

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.cli import load_external_tasks

from isaaclab_rl.entrypoints.backends import cli_args_rsl_rl as cli_args
from isaaclab_rl.entrypoints.common import (
    add_video_args,
    apply_video_recording,
    pre_launch_video_config,
    resolve_published_checkpoint,
    run_playback,
)

from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

import robot_lab.tasks  # noqa: F401  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Play an RL agent with RSL-RL in a custom scene.")
add_video_args(parser, action="play")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument(
    "--agent", type=str, default="rsl_rl_cfg_entry_point", help="Name of the RL agent configuration entry point."
)
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument(
    "--use_pretrained_checkpoint",
    action="store_true",
    help="Use the pre-trained checkpoint from Nucleus.",
)
parser.add_argument("--real-time", action="store_true", default=False, help="Run in real-time, if possible.")
parser.add_argument("--keyboard", action="store_true", default=False, help="Whether to use keyboard.")
parser.add_argument("--map", type=str, required=True, help="USD path of the map.")
# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append simulation launcher cli args
parser.add_argument("--headless", action="store_true", help="Run without a viewer (alias for --viz none).")
add_launcher_args(parser)
# parse the arguments
args_cli, hydra_args = setup_preset_cli(parser)
if args_cli.headless and args_cli.visualizer is None:
    args_cli.visualizer = []

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

"""Rest everything follows."""

import os

import gymnasium as gym
import torch

from isaaclab.envs import (
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils.assets import retrieve_file_path

from isaaclab_rl.entrypoints.backends.runner_rsl_rl import (
    configure_rsl_rl_env_cfg,
    create_rsl_rl_runner,
    wrap_rsl_rl_env,
)
from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg

from isaaclab_tasks.utils import get_checkpoint_path

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from rl_utils import camera_follow

# PLACEHOLDER: Extension template (do not remove this comment)


def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlBaseRunnerCfg):
    """Play with RSL-RL agent."""
    from isaaclab.envs import DirectMARLEnv

    # grab task name for checkpoint path
    task_name = args_cli.task.split(":")[-1]

    # override configurations with non-hydra CLI arguments
    agent_cfg: RslRlBaseRunnerCfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else 64
    configure_rsl_rl_env_cfg(env_cfg, agent_cfg, inference=True)

    # set the environment seed
    # note: certain randomizations occur in the environment initialization so we set the seed here
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    # cs map config
    env_cfg.scene.terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="usd",
        usd_path=args_cli.map,
        debug_vis=False,
    )
    env_cfg.scene.sky_light = None
    env_cfg.events.randomize_reset_base.params = {
        "pose_range": {
            "x": (15.0, 15.0),
            "y": (10.0, 10.0),
            "z": (0.0, 0.0),
            "roll": (0.0, 0.0),
            "pitch": (0.0, 0.0),
            "yaw": (0.0, 0.0),
        },
        "velocity_range": {
            "x": (-0.5, 0.5),
            "y": (-0.5, 0.5),
            "z": (-0.5, 0.5),
            "roll": (-0.5, 0.5),
            "pitch": (-0.5, 0.5),
            "yaw": (-0.5, 0.5),
        },
    }
    env_cfg.events.randomize_rigid_body_material.params["static_friction_range"] = (1.0, 1.0)
    env_cfg.events.randomize_rigid_body_material.params["dynamic_friction_range"] = (1.0, 1.0)
    env_cfg.events.randomize_rigid_body_material.params["restitution_range"] = (0.5, 0.5)
    env_cfg.commands.base_velocity.ranges.lin_vel_x = (-2.0, 2.0)
    env_cfg.commands.base_velocity.ranges.lin_vel_y = (-2.0, 2.0)
    env_cfg.commands.base_velocity.ranges.ang_vel_z = (-1.5, 1.5)
    env_cfg.curriculum.terrain_levels = None
    env_cfg.curriculum.command_levels_lin_vel = None
    env_cfg.curriculum.command_levels_ang_vel = None
    env_cfg.terminations.illegal_contact = None
    env_cfg.terminations.terrain_out_of_bounds = None

    # spawn the robot randomly in the grid (instead of their terrain levels)
    env_cfg.scene.terrain.max_init_terrain_level = None
    # reduce the number of terrains to save memory
    if env_cfg.scene.terrain.terrain_generator is not None:
        env_cfg.scene.terrain.terrain_generator.num_rows = 5
        env_cfg.scene.terrain.terrain_generator.num_cols = 5
        env_cfg.scene.terrain.terrain_generator.curriculum = False

    # disable randomization for play
    env_cfg.observations.policy.enable_corruption = False
    # remove random pushing
    env_cfg.events.randomize_apply_external_force_torque = None
    env_cfg.events.randomize_push_robot = None
    env_cfg.curriculum.command_levels_lin_vel = None
    env_cfg.curriculum.command_levels_ang_vel = None

    controller = None
    if args_cli.keyboard:
        env_cfg.scene.num_envs = 1
        env_cfg.terminations.time_out = None
        env_cfg.commands.base_velocity.debug_vis = False

        def keyboard_velocity_command(env):
            if controller is None:
                return torch.zeros((env.num_envs, 3), dtype=torch.float32, device=env.device)
            cmd = controller.advance().to(dtype=torch.float32, device=env.device)
            return cmd.reshape(1, -1).expand(env.num_envs, -1)

        env_cfg.observations.policy.velocity_commands = ObsTerm(func=keyboard_velocity_command)

    # specify directory for logging experiments
    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Loading experiment from directory: {log_root_path}")
    if args_cli.use_pretrained_checkpoint:
        resume_path = resolve_published_checkpoint("rsl_rl", task_name, env_cfg, args_cli.agent)
        if not resume_path:
            print("[INFO] Unfortunately a pre-trained checkpoint is currently unavailable for this task.")
            return
    elif args_cli.checkpoint:
        resume_path = retrieve_file_path(args_cli.checkpoint)
    else:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

    log_dir = os.path.dirname(resume_path)

    # set the log directory for the environment (works for all environment types)
    env_cfg.log_dir = log_dir

    # Configure recording before the environment creates its recorder manager.
    if args_cli.video:
        apply_video_recording(env_cfg, log_dir, args_cli, subdir="play", checkpoint_path=resume_path)

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg)

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # wrap around environment for rsl-rl
    env = wrap_rsl_rl_env(env, agent_cfg)

    print(f"[INFO]: Loading model checkpoint from: {resume_path}")
    # load previously trained model
    runner = create_rsl_rl_runner(env, agent_cfg, inference=True)
    runner.load(resume_path)

    # obtain the trained policy for inference
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    # export the trained policy to JIT and ONNX formats
    export_model_dir = os.path.join(os.path.dirname(resume_path), "exported")

    runner.export_policy_to_jit(path=export_model_dir, filename="policy.pt")
    runner.export_policy_to_onnx(path=export_model_dir, filename="policy.onnx")

    with contextlib.ExitStack() as stack:
        if args_cli.keyboard:
            from isaaclab_teleop import create_isaac_teleop_device, se2_keyboard_teleop_cfg

            teleop_cfg = se2_keyboard_teleop_cfg(
                v_x_sensitivity=env_cfg.commands.base_velocity.ranges.lin_vel_x[1],
                v_y_sensitivity=env_cfg.commands.base_velocity.ranges.lin_vel_y[1],
                omega_z_sensitivity=env_cfg.commands.base_velocity.ranges.ang_vel_z[1],
                sim_device=str(env.unwrapped.device),
            )
            controller = stack.enter_context(
                create_isaac_teleop_device(teleop_cfg, visualizers=env.unwrapped.sim.visualizers)
            )

        # reset environment
        obs = env.get_observations()

        def step():
            nonlocal obs
            obs, _, dones, _ = env.step(policy(obs))
            policy.reset(dones)

            if args_cli.keyboard:
                camera_follow(env)

        run_playback(step, dt=env.unwrapped.step_dt, args_cli=args_cli, env_cfg=env_cfg)

    # close the simulator
    env.close()


if __name__ == "__main__":
    load_external_tasks()
    env_cfg, agent_cfg = resolve_task_config(args_cli.task, args_cli.agent, overrides=hydra_args, play_mode=True)
    pre_launch_video_config(env_cfg, args_cli)
    with launch_simulation(env_cfg, args_cli):
        main(env_cfg, agent_cfg)
