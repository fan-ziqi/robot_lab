# Copyright (c) 2024-2026 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

"""Script to play a checkpoint if an RL agent from CusRL."""

import argparse
import contextlib
import os
import sys
from dataclasses import replace

import warp as wp

wp.config.enable_backward = False

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.cli import load_external_tasks

from isaaclab_rl.entrypoints.common import add_video_args, apply_video_recording, pre_launch_video_config

from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

import robot_lab.tasks  # noqa: F401  # isort: skip


# add argparse arguments
def positive_int(value: str) -> int:
    value = int(value)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


parser = argparse.ArgumentParser(description="Evaluate an RL agent with CusRL.")
parser.add_argument(
    "--max_steps", type=positive_int, default=None, help="Stop playback after this many environment steps."
)
parser.add_argument("--disable-export", action="store_true", help="Skip ONNX and JIT policy exports.")
add_video_args(parser, action="play")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument(
    "--agent", type=str, default="cusrl_cfg_entry_point", help="Name of the RL agent configuration entry point."
)
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument("--checkpoint", type=str, default=None, help="Checkpoint to load for playing.")
parser.add_argument(
    "--stochastic",
    action="store_true",
    default=False,
    help="Whether to run the agent in stochastic mode.",
)
parser.add_argument("--keyboard", action="store_true", default=False, help="Whether to use keyboard.")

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

import cusrl
import gymnasium as gym
import torch
from cusrl.environment.isaaclab import TrainerCfg

from isaaclab.envs import (
    DirectMARLEnvCfg,  # noqa: F401
    DirectRLEnvCfg,  # noqa: F401
    ManagerBasedRLEnvCfg,  # noqa: F401
    multi_agent_to_single_agent,
)
from isaaclab.managers import ObservationTermCfg as ObsTerm

# local imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from rl_utils import camera_follow


class CameraFollowPlayerHook(cusrl.Player.Hook):
    def step(self, step: int, transition: dict):
        camera_follow(self.player.environment)


class PlaybackStepCounter(cusrl.Player.Hook):
    """Count callbacks after the environment and agent complete each step."""

    def __init__(self):
        self.completed_steps = 0

    def step(self, step: int, transition: dict):
        self.completed_steps += 1


def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: TrainerCfg):
    """Play with CusRL-RL agent."""
    from isaaclab.envs import DirectMARLEnv

    # set the environment seed
    # note: certain randomizations occur in the environment initialization so we set the seed here
    cusrl.set_global_seed(args_cli.seed)
    if args_cli.seed is not None:
        env_cfg.seed = args_cli.seed

    # modify environment configurations based on CLI args
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else 50
    env_cfg.sim.use_fabric = not args_cli.disable_fabric
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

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

    if args_cli.checkpoint is None:
        args_cli.checkpoint = os.path.join("logs", "cusrl", agent_cfg.experiment_name)
    trial = cusrl.Trial(args_cli.checkpoint)
    if trial is not None:
        log_dir = trial.home
    else:
        # specify directory for logging videos
        log_dir = os.path.join("logs", "cusrl", agent_cfg.experiment_name)
        log_dir = os.path.abspath(log_dir)

    # Configure recording before the environment creates its recorder manager.
    if args_cli.video:
        apply_video_recording(env_cfg, log_dir, args_cli, subdir="play")

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg)

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # create player from cusrl
    player = cusrl.Player(
        environment=cusrl.environment.IsaacLabEnvAdapter(env),
        agent=replace(agent_cfg.agent_factory, device=env.unwrapped.device),
        checkpoint_path=trial,
        deterministic=not args_cli.stochastic,
        num_steps=args_cli.max_steps,
    )

    if not args_cli.disable_export:
        export_model_dir = os.path.join(log_dir, "exported")
        player.agent.export(output_dir=export_model_dir, target_format="onnx", verbose=args_cli.verbose)
        player.agent.export(output_dir=export_model_dir, target_format="jit", verbose=args_cli.verbose)

    if args_cli.keyboard:
        player.register_hook(CameraFollowPlayerHook())

    step_counter = PlaybackStepCounter()
    player.register_hook(step_counter)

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

        # run playing loop
        player.run_playing_loop()
    print(f"[robot_lab] playback_steps={step_counter.completed_steps} requested_max_steps={args_cli.max_steps}")
    if args_cli.max_steps is not None and step_counter.completed_steps != args_cli.max_steps:
        raise RuntimeError(f"Playback completed {step_counter.completed_steps} steps; expected {args_cli.max_steps}")

    # close the simulator
    env.close()


if __name__ == "__main__":
    load_external_tasks()
    env_cfg, agent_cfg = resolve_task_config(args_cli.task, args_cli.agent, overrides=hydra_args, play_mode=True)
    pre_launch_video_config(env_cfg, args_cli)
    with launch_simulation(env_cfg, args_cli):
        main(env_cfg, agent_cfg)
