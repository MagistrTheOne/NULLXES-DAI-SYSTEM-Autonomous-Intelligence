"""MuJoCo PD-hold integration tests."""

from __future__ import annotations

import pytest

from nullxes.sim.mujoco.pd_hold import run_pd_hold
from tests.conftest import load_config, menagerie_available

pytestmark = [
    pytest.mark.sim,
    pytest.mark.skipif(
        not menagerie_available(),
        reason="MuJoCo Menagerie submodule not initialized",
    ),
]


def test_pd_hold_stable() -> None:
    config = load_config()
    result = run_pd_hold(config)

    assert result.steps > 0
    assert not result.fell, f"robot fell: min_height={result.min_base_height_m}"
    assert result.stable, (
        f"unstable hold: max_dev={result.max_joint_deviation_rad}, "
        f"min_height={result.min_base_height_m}"
    )
    assert result.max_joint_deviation_rad <= config.task.stability.max_joint_deviation_rad
    assert result.min_base_height_m >= config.task.stability.min_base_height_m
