"""Warmcore body HAL adapter backed by MuJoCo simulation."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence

import numpy as np

from nullxes.common.config import NullxesConfig, PdGainsConfig
from nullxes.common.types import (
    BasePose,
    BodyState,
    CommandMode,
    JointCommand,
    JointId,
    JointState,
)
from nullxes.hal.base import BodyHAL
from nullxes.sim.mujoco.env import MujocoEnv


class WarmcoreSimHAL(BodyHAL):
    """Sim-backed HAL for Warmcore body using MuJoCo Menagerie placeholder."""

    def __init__(
        self,
        config: NullxesConfig,
        *,
        pd_gains: PdGainsConfig | None = None,
    ) -> None:
        self._config = config
        self._pd_gains = pd_gains
        self._env = MujocoEnv(config.robot.sim.mujoco)
        self._joint_map = config.robot.sim.mujoco.joint_map
        self._logical_to_menagerie = {v: k for k, v in self._joint_map.items()}
        self._target_positions: dict[JointId, float] = {}
        self._pending_commands: dict[JointId, JointCommand] = {}
        self._timestamp_s = 0.0

    @property
    def env(self) -> MujocoEnv:
        """Underlying MuJoCo environment (sim layer access)."""
        return self._env

    def joint_ids(self) -> Sequence[JointId]:
        return [JointId(joint_id) for joint_id in self._logical_to_menagerie]

    def reset(self, keyframe: str | None = None) -> None:
        key = keyframe if keyframe is not None else self._config.task.initial_keyframe
        self._env.reset(key)
        self._timestamp_s = 0.0
        self._pending_commands.clear()
        self._target_positions.clear()

        for menagerie_name, logical_id in self._joint_map.items():
            q, _ = self._env.read_joint_state(menagerie_name)
            self._target_positions[JointId(logical_id)] = q

    def read_state(self) -> BodyState:
        joints: dict[JointId, JointState] = {}
        for menagerie_name, logical_id in self._joint_map.items():
            q, qdot = self._env.read_joint_state(menagerie_name)
            dof_idx = self._env.joint_dof_index(menagerie_name)
            effort = float(self._env.data.qfrc_actuator[dof_idx])
            joints[JointId(logical_id)] = JointState(
                position=q,
                velocity=qdot,
                effort=effort,
            )

        base_id = self._env.base_body_id
        pos = tuple(float(v) for v in self._env.data.xpos[base_id])
        quat = tuple(float(v) for v in self._env.data.xquat[base_id])
        base_pose = BasePose(position_xyz=(pos[0], pos[1], pos[2]), orientation_wxyz=quat)

        return BodyState(joints=joints, timestamp_s=self._timestamp_s, base_pose=base_pose)

    def write_commands(self, commands: Mapping[JointId, JointCommand]) -> None:
        self._pending_commands.update(commands)

    def step(self, dt: float) -> None:
        self._env.clear_applied_forces()

        for joint_id in self.joint_ids():
            menagerie_name = self._logical_to_menagerie[joint_id]
            command = self._pending_commands.get(joint_id)
            torque = self._resolve_torque(joint_id, menagerie_name, command)
            self._env.apply_joint_torque(menagerie_name, torque)

        substeps = max(1, int(np.round(dt / self._env.timestep)))
        for _ in range(substeps):
            self._env.step()

        self._timestamp_s += substeps * self._env.timestep
        self._pending_commands.clear()

    def _resolve_torque(
        self,
        joint_id: JointId,
        menagerie_name: str,
        command: JointCommand | None,
    ) -> float:
        if command is None:
            return self._pd_hold_torque(joint_id, menagerie_name)

        if command.mode is CommandMode.TORQUE:
            if command.torque is None:
                raise ValueError(f"TORQUE command missing torque for {joint_id}")
            return command.torque

        if command.mode is CommandMode.POSITION:
            if command.position is None:
                raise ValueError(f"POSITION command missing position for {joint_id}")
            self._target_positions[joint_id] = command.position
            return self._pd_hold_torque(joint_id, menagerie_name)

        raise ValueError(f"Unsupported command mode: {command.mode}")

    def _pd_hold_torque(self, joint_id: JointId, menagerie_name: str) -> float:
        if self._pd_gains is None:
            return 0.0

        q, qdot = self._env.read_joint_state(menagerie_name)
        q_target = self._target_positions.get(joint_id, q)
        return self._pd_gains.kp * (q_target - q) - self._pd_gains.kd * qdot


def monotonic_timestamp() -> float:
    """Return monotonic timestamp for HAL state (test helper)."""
    return time.monotonic()
