from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
import inspect
from typing import Any

import numpy as np

from .base import BrainBackend
from pufferfly.motor import MotorActivity
from pufferfly.roles import Role, classify_roles
from pufferfly.sensory import SensoryDrive


class ReferenceFlyBrainBackend(BrainBackend):
    """Compatibility backend for the current flybrain SDK and legacy inject-style demos.

    This path is deliberately an oracle/prototyping backend. The public flybrain
    currently exposes broad smell/vision channels rather than the exact v0.1 role
    injection used by the GPU backends, so its sensory mapping is necessarily coarser.
    """

    def __init__(self, brain: Any | None = None, *, brain_dt_ms: float = 2.0, device: str = "cpu"):
        if brain_dt_ms <= 0:
            raise ValueError("brain_dt_ms must be positive")
        if brain is None:
            from flybrain import FlyBrain
            brain = FlyBrain(device=device)
        self.brain = brain
        self.brain_dt_ms = float(brain_dt_ms)
        self.mode = "sdk" if hasattr(brain, "sense") and hasattr(brain, "activity") else "legacy"
        self._role_ids: dict[Role, list[str]] = defaultdict(list)
        self._legacy_indices: dict[str, np.ndarray] = {}
        self._prepare_mappings()

    def _prepare_mappings(self) -> None:
        if self.mode == "sdk":
            connectome = getattr(self.brain, "connectome", None)
            neurons = getattr(connectome, "neurons", None)
            if neurons:
                for neuron in neurons:
                    flags = classify_roles(neuron)
                    neuron_id = str(neuron.get("id"))
                    for role in Role:
                        if role is Role.NONE:
                            continue
                        if flags & role:
                            self._role_ids[role].append(neuron_id)
            return

        if hasattr(self.brain, "cells"):
            selectors = {
                "dna02": ["DNa02"],
                "dnp01": ["DNp01"],
                "motor": ["motor_neuron", "MN"],
                "loom": ["LC4", "LPLC2"],
            }
            for key, names in selectors.items():
                try:
                    self._legacy_indices[key] = np.asarray(self.brain.cells(names), dtype=np.int64)
                except Exception:
                    self._legacy_indices[key] = np.empty(0, dtype=np.int64)

    def reset(self, batch_indices=None) -> None:
        if batch_indices not in (None, 0, [0], (0,)):
            raise ValueError("reference backend contains exactly one brain")
        if hasattr(self.brain, "reset"):
            self.brain.reset()

    def _apply_sdk_sensory(self, sensory: SensoryDrive) -> None:
        # Public SDK currently has non-lateral smell; preserve mean odor intensity.
        self.brain.sense.smell(
            channel="attractive",
            intensity=float(0.5 * (sensory.attract_left + sensory.attract_right)),
        )
        # Broad bilateral vision is used as a loom proxy on this reference path.
        self.brain.sense.vision(left=float(sensory.loom_left), right=float(sensory.loom_right))

    def _apply_legacy_sensory(self, sensory: SensoryDrive) -> tuple[Any, list[tuple[int, float]]]:
        eye_drive = None
        # flybrain's legacy-compatible step API consumes an iterable of
        # ``(neuron_index, amount)`` pairs, not a mapping.
        inject: list[tuple[int, float]] = []
        loom = self._legacy_indices.get("loom", np.empty(0, dtype=np.int64))
        if loom.size:
            mean_loom = float(0.5 * (sensory.loom_left + sensory.loom_right))
            inject.extend((int(i), mean_loom) for i in loom.tolist())
        return eye_drive, inject

    def _sdk_rates(self, ids: Iterable[str]) -> list[float]:
        ids = list(ids)
        if not ids:
            return []
        try:
            snapshot = self.brain.activity(neurons=ids)
        except Exception:
            return []
        return [float(v) for v in snapshot.get("rates_hz", [])]

    def _mean_role(self, role: Role) -> float | None:
        values = self._sdk_rates(self._role_ids.get(role, []))
        return float(np.mean(values)) if values else None

    def _sdk_motor_activity(self) -> MotorActivity:
        left = self._mean_role(Role.DNA02_LEFT)
        right = self._mean_role(Role.DNA02_RIGHT)
        motor_left = self._mean_role(Role.MOTOR_LEFT)
        motor_right = self._mean_role(Role.MOTOR_RIGHT)
        dnp01 = self._mean_role(Role.DNP01)

        if None not in (left, right, motor_left, motor_right):
            return MotorActivity(float(left), float(right), float(motor_left), float(motor_right), float(dnp01 or 0.0))

        # Graceful fallback for SDK builds whose public annotations do not expose
        # the specific populations. This remains an explicitly coarse reference.
        output = self.brain.output("descending")
        left_rate = float(output.get("left_rate_hz") or output.get("mean_rate_hz") or 0.0)
        right_rate = float(output.get("right_rate_hz") or output.get("mean_rate_hz") or 0.0)
        mean_rate = float(output.get("mean_rate_hz") or 0.5 * (left_rate + right_rate))
        return MotorActivity(left_rate, right_rate, mean_rate, mean_rate, float(dnp01 or 0.0))

    def _legacy_motor_activity(self) -> MotorActivity:
        # Legacy demo packages vary. Prefer exposed pathway counts/rates when present.
        if hasattr(self.brain, "activity"):
            activity = self.brain.activity()
            if isinstance(activity, dict):
                return MotorActivity(
                    float(activity.get("dna02_left_hz", 0.0)),
                    float(activity.get("dna02_right_hz", 0.0)),
                    float(activity.get("motor_left_hz", 0.0)),
                    float(activity.get("motor_right_hz", 0.0)),
                    float(activity.get("dnp01_hz", 0.0)),
                )
        return MotorActivity(0.0, 0.0, 0.0, 0.0, 0.0)

    def step(self, sensory: SensoryDrive, *, world_dt_ms: float) -> MotorActivity:
        if world_dt_ms <= 0:
            raise ValueError("world_dt_ms must be positive")
        substeps = int(round(world_dt_ms / self.brain_dt_ms))
        if abs(substeps * self.brain_dt_ms - world_dt_ms) > 1e-9:
            raise ValueError("world_dt_ms must be divisible by brain_dt_ms")

        if self.mode == "sdk":
            self._apply_sdk_sensory(sensory)
            for _ in range(substeps):
                self.brain.step(ms=self.brain_dt_ms)
            return self._sdk_motor_activity()

        eye_drive, inject = self._apply_legacy_sensory(sensory)
        step_signature = inspect.signature(self.brain.step)
        for _ in range(substeps):
            kwargs = {}
            if "eye_drive" in step_signature.parameters:
                kwargs["eye_drive"] = eye_drive
            if "inject" in step_signature.parameters:
                kwargs["inject"] = inject
            self.brain.step(**kwargs)
        return self._legacy_motor_activity()
