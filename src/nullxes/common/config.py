"""Structured configuration models for NULLXES."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf
from pydantic import BaseModel, Field, field_validator


class BodyConfig(BaseModel):
    """Physical body parameters."""

    name: str
    height_m: float
    mass_kg_max: float
    form: str
    locomotion: str


class ActuatorConfig(BaseModel):
    """Actuator bus and drive assumptions."""

    type: str
    bus: str
    bandwidth_hz: int
    encoder: str


class ComputeConfig(BaseModel):
    """Onboard compute target."""

    onboard: str


class IntegrationConfig(BaseModel):
    """Middleware and transport integration."""

    ros2_distro: str
    transports: list[str]


class SafetyConfigRef(BaseModel):
    """Software safety references (firmware limits are separate)."""

    e_stop: bool
    firmware_limits_ref: str


class MujocoSimConfig(BaseModel):
    """MuJoCo simulation model configuration."""

    model_path: str
    base_body_name: str
    joint_map: dict[str, str]
    placeholder_note: str


class SimConfig(BaseModel):
    """Simulation backends."""

    mujoco: MujocoSimConfig


class JointSpec(BaseModel):
    """Logical joint specification."""

    id: str
    dof_type: str
    torque_limit_nm: str | float

    @field_validator("torque_limit_nm")
    @classmethod
    def validate_torque_limit(cls, value: str | float) -> str | float:
        if isinstance(value, str) and "PENDING_WARMCORE" not in value:
            raise ValueError("string torque limits must be flagged PENDING_WARMCORE")
        return value


class RobotConfig(BaseModel):
    """Full robot body configuration."""

    body: BodyConfig
    actuators: ActuatorConfig
    compute: ComputeConfig
    integration: IntegrationConfig
    safety: SafetyConfigRef
    sim: SimConfig
    joints: list[JointSpec]


class PdGainsConfig(BaseModel):
    """PD controller gains for stand-hold."""

    kp: float
    kd: float


class StabilityThresholdsConfig(BaseModel):
    """Pass/fail thresholds for PD-hold test."""

    max_joint_deviation_rad: float
    min_base_height_m: float


class PdHoldTaskConfig(BaseModel):
    """PD-hold simulation task parameters."""

    duration_s: float
    pd_gains: PdGainsConfig
    initial_keyframe: str
    stability: StabilityThresholdsConfig


class NullxesConfig(BaseModel):
    """Root composed configuration."""

    robot: RobotConfig
    task: PdHoldTaskConfig


def repo_root() -> Path:
    """Return repository root (directory containing pyproject.toml)."""
    current = Path(__file__).resolve()
    for parent in current.parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    raise FileNotFoundError("Could not locate repository root (pyproject.toml)")


def resolve_path(path: str | Path, *, base: Path | None = None) -> Path:
    """Resolve a path relative to repo root unless absolute."""
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    root = base if base is not None else repo_root()
    return (root / candidate).resolve()


def load_nullxes_config(cfg: DictConfig | dict[str, Any]) -> NullxesConfig:
    """Convert Hydra/OmegaConf config to validated Pydantic model."""
    container = OmegaConf.to_container(cfg, resolve=True)
    if not isinstance(container, dict):
        raise TypeError("Expected dict-like Hydra config")
    return NullxesConfig.model_validate(container)
