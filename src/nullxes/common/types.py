"""Shared type definitions for NULLXES embodied stack."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import NewType

JointId = NewType("JointId", str)


class CommandMode(Enum):
    """Actuator command mode."""

    POSITION = "position"
    TORQUE = "torque"


@dataclass(frozen=True)
class JointState:
    """Single joint state snapshot."""

    position: float
    velocity: float
    effort: float
    temperature_c: float | None = None


@dataclass(frozen=True)
class JointCommand:
    """Command for a single joint."""

    mode: CommandMode
    position: float | None = None
    torque: float | None = None


@dataclass(frozen=True)
class BasePose:
    """Root body pose in world frame (placeholder for Phase 0)."""

    position_xyz: tuple[float, float, float]
    orientation_wxyz: tuple[float, float, float, float]


@dataclass
class BodyState:
    """Full body state at a simulation or control timestep."""

    joints: dict[JointId, JointState]
    timestamp_s: float
    base_pose: BasePose | None = None


@dataclass(frozen=True)
class ImuReading:
    """Inertial measurement unit reading (Phase 2+)."""

    angular_velocity_xyz: tuple[float, float, float]
    linear_acceleration_xyz: tuple[float, float, float]


@dataclass(frozen=True)
class CameraReading:
    """Camera frame metadata (Phase 2+)."""

    frame_id: str
    width: int
    height: int


@dataclass
class SensorReading:
    """Aggregated sensor readings attached to body state."""

    imu: ImuReading | None = None
    cameras: list[CameraReading] = field(default_factory=list)
