# Copyright (c) 2024-2026 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

"""The installed package is discoverable through the upstream CLI."""

import subprocess
import sys

import pytest


def test_cli_discovers_project_tasks_without_manual_import():
    task = "RobotLab-Isaac-Velocity-Flat-Unitree-Go2-v0"
    result = subprocess.run(
        [sys.executable, "-m", "isaaclab", "list_envs", "--keyword", task],
        capture_output=True,
        text=True,
        check=True,
    )
    assert task in result.stdout


def test_amp_exposes_the_canonical_skrl_configuration():
    from isaaclab_tasks.utils import resolve_task_config

    import robot_lab.tasks  # noqa: F401

    _, agent_cfg = resolve_task_config("RobotLab-Isaac-G1-AMP-Dance-Direct-v0", "skrl_cfg_entry_point", overrides=[])
    assert agent_cfg["agent"]["class"] == "AMP"


@pytest.mark.parametrize(
    "task,expected_experiment",
    [
        ("RobotLab-Isaac-BeyondMimic-Flat-Unitree-G1-v0", "unitree_g1_beyondmimic_flat"),
        ("RobotLab-Isaac-SuperMimic-Flat-Unitree-G1-v0", "unitree_g1_supermimic_flat"),
        ("RobotLab-Isaac-BlinkMimic2-Flat-Unitree-G1-v0", "unitree_g1_blinkmimic2_flat"),
    ],
)
def test_mimic_tasks_register_with_rsl_rl_configs(task, expected_experiment):
    from isaaclab_tasks.utils import resolve_task_config

    import robot_lab.tasks  # noqa: F401

    env_cfg, agent_cfg = resolve_task_config(task, "rsl_rl_cfg_entry_point", overrides=[])
    assert env_cfg is not None
    assert agent_cfg.experiment_name == expected_experiment


@pytest.mark.parametrize(
    "task,agent_ep",
    [
        ("RobotLab-Isaac-Velocity-Flat-Unitree-Go2-v0", "rsl_rl_cfg_entry_point"),
        ("RobotLab-Isaac-BeyondMimic-Flat-Unitree-G1-v0", "rsl_rl_cfg_entry_point"),
        ("RobotLab-Isaac-SuperMimic-Flat-Unitree-G1-v0", "rsl_rl_cfg_entry_point"),
        ("RobotLab-Isaac-BlinkMimic2-Flat-Unitree-G1-v0", "rsl_rl_cfg_entry_point"),
        ("RobotLab-Isaac-G1-AMP-Dance-Direct-v0", "skrl_cfg_entry_point"),
    ],
)
@pytest.mark.parametrize("physics", ["newton_mjwarp", "isaacsim_physx", "ovphysx"])
def test_all_task_families_resolve_multi_backend_physics_presets(task, agent_ep, physics):
    from isaaclab_tasks.utils import resolve_task_config

    import robot_lab.tasks  # noqa: F401

    env_cfg, _ = resolve_task_config(task, agent_ep, overrides=[f"physics={physics}"])
    assert env_cfg.sim.physics is not None


@pytest.mark.parametrize(
    "model,terrain", [("GR1T1", "Rough"), ("GR1T1", "Flat"), ("GR1T2", "Rough"), ("GR1T2", "Flat")]
)
def test_fftai_cusrl_registration_selects_its_experiment(model, terrain):
    pytest.importorskip("cusrl")
    from isaaclab_tasks.utils import resolve_task_config

    import robot_lab.tasks  # noqa: F401

    task = f"RobotLab-Isaac-Velocity-{terrain}-FFTAI-{model}-v0"
    _, cfg = resolve_task_config(task, "cusrl_cfg_entry_point", overrides=[])
    assert cfg.experiment_name == f"fftai_{model.lower()}_{terrain.lower()}"
    assert cfg.agent_factory is not None
