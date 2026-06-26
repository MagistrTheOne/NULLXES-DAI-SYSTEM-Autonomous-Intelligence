"""PD-hold stand-still test for MuJoCo validation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from nullxes.common.config import NullxesConfig
from nullxes.sim.mujoco.env import MujocoEnv


@dataclass(frozen=True)
class PdHoldResult:
    """Metrics from a PD-hold simulation run."""

    duration_s: float
    steps: int
    max_joint_deviation_rad: float
    final_base_height_m: float
    min_base_height_m: float
    fell: bool
    stable: bool


def run_pd_hold(config: NullxesConfig) -> PdHoldResult:
    """Run a PD position-hold test and return stability metrics."""
    env = MujocoEnv(config.robot.sim.mujoco)
    task = config.task
    joint_names = list(config.robot.sim.mujoco.joint_map.keys())

    env.reset(task.initial_keyframe)

    target_positions: dict[str, float] = {}
    for menagerie_name in joint_names:
        q, _ = env.read_joint_state(menagerie_name)
        target_positions[menagerie_name] = q

    kp = task.pd_gains.kp
    kd = task.pd_gains.kd
    duration_s = task.duration_s
    steps = int(np.ceil(duration_s / env.timestep))

    max_deviation = 0.0
    min_height = float("inf")

    for _ in range(steps):
        env.clear_applied_forces()
        step_max_dev = 0.0

        for menagerie_name in joint_names:
            q, qdot = env.read_joint_state(menagerie_name)
            q_target = target_positions[menagerie_name]
            torque = kp * (q_target - q) - kd * qdot
            env.apply_joint_torque(menagerie_name, torque)
            step_max_dev = max(step_max_dev, abs(q - q_target))

        env.step()
        max_deviation = max(max_deviation, step_max_dev)
        min_height = min(min_height, env.base_height())

    final_height = env.base_height()
    fell = min_height < task.stability.min_base_height_m
    stable = (
        not fell
        and max_deviation <= task.stability.max_joint_deviation_rad
    )

    return PdHoldResult(
        duration_s=duration_s,
        steps=steps,
        max_joint_deviation_rad=max_deviation,
        final_base_height_m=final_height,
        min_base_height_m=min_height,
        fell=fell,
        stable=stable,
    )
