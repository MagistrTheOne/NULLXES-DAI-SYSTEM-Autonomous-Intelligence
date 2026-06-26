"""MuJoCo simulation environment loader."""

from __future__ import annotations

from pathlib import Path

import mujoco

from nullxes.common.config import MujocoSimConfig, resolve_path


class MujocoEnv:
    """Loads and steps a MuJoCo model from robot configuration."""

    def __init__(self, sim_config: MujocoSimConfig) -> None:
        self._config = sim_config
        self._model_path = resolve_path(sim_config.model_path)
        if not self._model_path.is_file():
            raise FileNotFoundError(
                f"MuJoCo model not found: {self._model_path}. "
                "Initialize submodules: git submodule update --init --recursive"
            )
        self.model = mujoco.MjModel.from_xml_path(str(self._model_path))
        self.data = mujoco.MjData(self.model)
        self._base_body_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, sim_config.base_body_name
        )
        if self._base_body_id < 0:
            raise ValueError(f"Base body not found in model: {sim_config.base_body_name}")

    @property
    def model_path(self) -> Path:
        return self._model_path

    @property
    def timestep(self) -> float:
        return float(self.model.opt.timestep)

    @property
    def base_body_id(self) -> int:
        return self._base_body_id

    def base_height(self) -> float:
        """Return pelvis/root body height in world frame."""
        return float(self.data.xpos[self._base_body_id, 2])

    def reset(self, keyframe: str | None = None) -> None:
        """Reset simulation state, optionally to a named keyframe."""
        if keyframe is not None:
            key_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, keyframe)
            if key_id < 0:
                raise ValueError(f"Keyframe not found in model: {keyframe}")
            mujoco.mj_resetDataKeyframe(self.model, self.data, key_id)
        else:
            mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)

    def step(self) -> None:
        """Advance simulation by one internal timestep."""
        mujoco.mj_step(self.model, self.data)

    def joint_qpos_index(self, joint_name: str) -> int:
        """Return qpos index for a named hinge/slide joint."""
        joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        if joint_id < 0:
            raise ValueError(f"Joint not found in model: {joint_name}")
        return int(self.model.jnt_qposadr[joint_id])

    def joint_qvel_index(self, joint_name: str) -> int:
        """Return qvel index for a named joint."""
        joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        if joint_id < 0:
            raise ValueError(f"Joint not found in model: {joint_name}")
        return int(self.model.jnt_dofadr[joint_id])

    def joint_dof_index(self, joint_name: str) -> int:
        """Return dof index for applying generalized forces."""
        return self.joint_qvel_index(joint_name)

    def read_joint_state(self, joint_name: str) -> tuple[float, float]:
        """Read position and velocity for a named joint."""
        q_idx = self.joint_qpos_index(joint_name)
        v_idx = self.joint_qvel_index(joint_name)
        return float(self.data.qpos[q_idx]), float(self.data.qvel[v_idx])

    def apply_joint_torque(self, joint_name: str, torque: float) -> None:
        """Apply generalized force to a single-DOF joint."""
        dof_idx = self.joint_dof_index(joint_name)
        self.data.qfrc_applied[dof_idx] = torque

    def clear_applied_forces(self) -> None:
        """Zero all applied generalized forces."""
        self.data.qfrc_applied[:] = 0.0
