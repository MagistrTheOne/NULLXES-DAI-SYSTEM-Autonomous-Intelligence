"""Warmcore HAL adapter tests."""

from __future__ import annotations

import math

import pytest

from nullxes.common.types import CommandMode, JointCommand, JointId
from nullxes.hal.adapters.warmcore import WarmcoreSimHAL
from tests.conftest import load_config, menagerie_available

pytestmark = [
    pytest.mark.sim,
    pytest.mark.skipif(
        not menagerie_available(),
        reason="MuJoCo Menagerie submodule not initialized",
    ),
]


@pytest.fixture
def hal() -> WarmcoreSimHAL:
    config = load_config()
    adapter = WarmcoreSimHAL(config, pd_gains=config.task.pd_gains)
    adapter.reset()
    return adapter


def test_instantiates(hal: WarmcoreSimHAL) -> None:
    assert hal is not None


def test_joint_ids_non_empty(hal: WarmcoreSimHAL) -> None:
    joint_ids = hal.joint_ids()
    assert len(joint_ids) == 19


def test_read_state_finite(hal: WarmcoreSimHAL) -> None:
    state = hal.read_state()
    assert len(state.joints) == 19
    for joint_state in state.joints.values():
        assert math.isfinite(joint_state.position)
        assert math.isfinite(joint_state.velocity)
        assert math.isfinite(joint_state.effort)
    assert state.base_pose is not None
    assert math.isfinite(state.base_pose.position_xyz[2])


def test_zero_torque_step(hal: WarmcoreSimHAL) -> None:
    joint_id = hal.joint_ids()[0]
    hal.write_commands(
        {
            JointId(joint_id): JointCommand(mode=CommandMode.TORQUE, torque=0.0),
        }
    )
    before = hal.read_state()
    hal.step(hal.env.timestep)
    after = hal.read_state()
    assert after.timestamp_s > before.timestamp_s
