"""Configuration loading tests."""

from __future__ import annotations

from tests.conftest import hydra_config, load_config


def test_hydra_compose_loads() -> None:
    with hydra_config() as cfg:
        assert "robot" in cfg
        assert "task" in cfg


def test_pydantic_validation_passes() -> None:
    config = load_config()
    assert config.robot.body.name == "warmcore"
    assert config.robot.body.height_m == 1.70
    assert config.robot.body.mass_kg_max == 65


def test_torque_limits_flagged_pending_warmcore() -> None:
    config = load_config()
    for joint in config.robot.joints:
        assert joint.torque_limit_nm == "[PENDING_WARMCORE]"


def test_mujoco_placeholder_documented() -> None:
    config = load_config()
    note = config.robot.sim.mujoco.placeholder_note
    assert "kinematic" in note.lower() or "placeholder" in note.lower()
    assert len(config.robot.sim.mujoco.joint_map) == 19
