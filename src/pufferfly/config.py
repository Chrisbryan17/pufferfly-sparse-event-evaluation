from __future__ import annotations

from dataclasses import dataclass, field
import math

from .motor import MotorDecoderConfig


@dataclass(frozen=True)
class BrainConfig:
    dt_ms: float = 0.5
    world_dt_ms: float = 20.0
    v_rest_mv: float = -52.0
    v_reset_mv: float = -52.0
    threshold_mv: float = -45.0
    tau_mem_ms: float = 20.0
    tau_syn_ms: float = 5.0
    refractory_ms: float = 2.2
    synapse_gain_mv: float = 0.005
    sensory_gain_mv: float = 6.0
    max_rate_hz: float = 250.0
    # Optional backend safety limits.  ``None`` preserves the historical
    # unconstrained execution contract; research packages must freeze explicit
    # values and validate them on the target backend before enabling controls
    # that can create pathological sparse-event workloads.
    max_event_edges_per_substep: int | None = None
    max_abs_synaptic_current_mv: float | None = None
    # A soft diagnostic threshold records excursions without terminating the
    # run.  It is intentionally separate from the hard current guard: the
    # first CUDA smoke showed that the old 250 mV sentinel is below the
    # canonical graph's finite operating range.
    soft_abs_synaptic_current_mv: float | None = None
    # Soft current telemetry is diagnostic only. Sampling it less frequently
    # avoids a device-wide reduction/host synchronization on every neural
    # substep while leaving the biological update equations unchanged. A hard
    # current limit, when supplied, is still checked every substep.
    soft_current_check_interval_substeps: int = 1

    def __post_init__(self):
        if self.dt_ms <= 0 or self.world_dt_ms <= 0:
            raise ValueError("dt_ms and world_dt_ms must be positive")
        ratio = self.world_dt_ms / self.dt_ms
        if abs(ratio - round(ratio)) > 1e-9:
            raise ValueError("world_dt_ms must be an integer multiple of dt_ms")
        if self.tau_mem_ms <= 0 or self.tau_syn_ms <= 0:
            raise ValueError("time constants must be positive")
        if self.refractory_ms < 0:
            raise ValueError("refractory_ms must be nonnegative")
        if self.max_rate_hz <= 0:
            raise ValueError("max_rate_hz must be positive")
        if self.max_event_edges_per_substep is not None and self.max_event_edges_per_substep <= 0:
            raise ValueError("max_event_edges_per_substep must be positive when supplied")
        if self.max_abs_synaptic_current_mv is not None and self.max_abs_synaptic_current_mv <= 0:
            raise ValueError("max_abs_synaptic_current_mv must be positive when supplied")
        if self.soft_abs_synaptic_current_mv is not None and self.soft_abs_synaptic_current_mv <= 0:
            raise ValueError("soft_abs_synaptic_current_mv must be positive when supplied")
        if self.soft_current_check_interval_substeps <= 0:
            raise ValueError("soft_current_check_interval_substeps must be positive")

    @property
    def substeps(self) -> int:
        return int(round(self.world_dt_ms / self.dt_ms))


@dataclass(frozen=True)
class ArenaConfig:
    width: float = 20.0
    height: float = 20.0
    fly_radius: float = 0.15
    food_radius: float = 0.35
    predator_radius: float = 0.5
    max_speed: float = 4.0
    max_turn_rate: float = 6.0
    predator_speed: float = 1.4
    episode_seconds: float = 30.0
    antenna_separation: float = 0.12
    odor_scale: float = 1.0
    odor_half_saturation: float = 0.1
    odor_hill_n: float = 1.4
    loom_gain: float = 0.8

    def __post_init__(self):
        if self.width <= 0 or self.height <= 0:
            raise ValueError("arena dimensions must be positive")
        if self.max_speed <= 0 or self.max_turn_rate <= 0:
            raise ValueError("speed limits must be positive")


@dataclass(frozen=True)
class SensoryInterfaceConfig:
    """Sensory gains applied before input reaches the brain.

    Contrast gains amplify the signed difference within a left/right modality
    pair while preserving its mean, before clipping to the backend's [0, 1]
    input range. A value of 1.0 is the identity transform.
    """

    attract_left_gain: float = 1.0
    attract_right_gain: float = 1.0
    loom_left_gain: float = 1.0
    loom_right_gain: float = 1.0
    attract_contrast_gain: float = 1.0
    loom_contrast_gain: float = 1.0

    def __post_init__(self):
        gains = (
            self.attract_left_gain,
            self.attract_right_gain,
            self.loom_left_gain,
            self.loom_right_gain,
            self.attract_contrast_gain,
            self.loom_contrast_gain,
        )
        if any(not math.isfinite(gain) or gain <= 0 for gain in gains):
            raise ValueError("sensory interface gains must be finite and positive")


@dataclass(frozen=True)
class ExperimentConfig:
    brain: BrainConfig = field(default_factory=BrainConfig)
    arena: ArenaConfig = field(default_factory=ArenaConfig)
    motor: MotorDecoderConfig = field(default_factory=MotorDecoderConfig)
    sensory: SensoryInterfaceConfig = field(default_factory=SensoryInterfaceConfig)
    seed: int = 1
    reward_food: float = 1.0
    penalty_predator: float = 1.0
    penalty_wall: float = 0.02
    time_penalty_per_second: float = 0.001
