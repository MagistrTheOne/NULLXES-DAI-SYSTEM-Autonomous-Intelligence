"""Hardware abstraction layer base interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence

from nullxes.common.types import BodyState, JointCommand, JointId


class BodyHAL(ABC):
    """Unified interface over robot body hardware or simulation."""

    @abstractmethod
    def read_state(self) -> BodyState:
        """Read current joint and body state."""

    @abstractmethod
    def write_commands(self, commands: Mapping[JointId, JointCommand]) -> None:
        """Write actuator commands for the next control step."""

    @abstractmethod
    def joint_ids(self) -> Sequence[JointId]:
        """Return ordered logical joint identifiers."""

    @abstractmethod
    def reset(self, keyframe: str | None = None) -> None:
        """Reset body to initial or named keyframe pose."""

    @abstractmethod
    def step(self, dt: float) -> None:
        """Advance body/simulation by dt seconds."""
