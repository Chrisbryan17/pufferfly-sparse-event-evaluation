from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence

from pufferfly.motor import MotorActivity
from pufferfly.sensory import SensoryDrive


class BrainBackend(ABC):
    @abstractmethod
    def reset(self, batch_indices=None) -> None:
        raise NotImplementedError

    @abstractmethod
    def step(self, sensory: SensoryDrive, *, world_dt_ms: float) -> MotorActivity:
        raise NotImplementedError

    def step_batch(self, sensory: Sequence[SensoryDrive], *, world_dt_ms: float):
        """Optional batched API; concrete batched backends should override it."""
        if len(sensory) != 1:
            raise NotImplementedError("this brain backend does not implement batched stepping")
        return [self.step(sensory[0], world_dt_ms=world_dt_ms)]
