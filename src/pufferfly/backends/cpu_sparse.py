"""Exploratory CPU replay of the frozen sparse-event LIF equations.

This backend exists to screen cue/gain candidates without opening a Kaggle GPU
session. It is not the authoritative research backend: promotion still requires
the frozen native-CUDA build, replay, rate-cap, and arena-level gates.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from pufferfly.artifact import GraphArtifact, GraphArrays
from pufferfly.branch_release import OrnBranchReleaseOverlay
from pufferfly.backends.base import BrainBackend
from pufferfly.config import BrainConfig
from pufferfly.motor import MotorActivity
from pufferfly.roles import Role
from pufferfly.sensory import SensoryDrive


_MAX_PROPAGATION_CHUNK_EDGES = 65_536


class CpuSparseBackend(BrainBackend):
    """Single-environment NumPy replay for short CPU-only diagnostics."""

    def __init__(
        self,
        graph: GraphArrays | GraphArtifact,
        *,
        config: BrainConfig | None = None,
        event_overlay: OrnBranchReleaseOverlay | None = None,
        capture_pre_reset_voltage: bool = False,
    ) -> None:
        self.config = config or BrainConfig()
        self.capture_pre_reset_voltage = bool(capture_pre_reset_voltage)
        arrays = graph.arrays(copy=False) if isinstance(graph, GraphArtifact) else graph.canonical()
        arrays.validate()
        self.n = arrays.n
        self.e = arrays.e
        self.row_ptr = np.asarray(arrays.row_ptr)
        self.post = np.asarray(arrays.post)
        self.weight = np.asarray(arrays.weight)
        self.nt_sign = np.asarray(arrays.nt_sign)
        self.event_overlay = event_overlay
        self._overlay_by_pre: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._overlay_pre_indices = np.empty(0, dtype=np.int64)
        if event_overlay is not None:
            event_overlay.validate(arrays)
            for pre_index in np.unique(event_overlay.pre_indices):
                selected = (event_overlay.pre_indices == pre_index) & (
                    event_overlay.added_weights != 0
                )
                if not np.any(selected):
                    continue
                self._overlay_by_pre[int(pre_index)] = (
                    event_overlay.edge_indices[selected],
                    event_overlay.added_weights[selected],
                )
            self._overlay_pre_indices = np.fromiter(
                self._overlay_by_pre, dtype=np.int64, count=len(self._overlay_by_pre)
            )
        self.role_flags = self._prepare_steering_roles(arrays.role_flags)
        self.role_counts = {
            role: int(np.count_nonzero(self.role_flags & int(role)))
            for role in (
                Role.STEERING_LEFT,
                Role.STEERING_RIGHT,
                Role.MOTOR_LEFT,
                Role.MOTOR_RIGHT,
                Role.DNP01,
                Role.DNA02_LEFT,
                Role.DNA02_RIGHT,
            )
        }
        self.mem_decay = np.float32(math.exp(-self.config.dt_ms / self.config.tau_mem_ms))
        self.syn_decay = np.float32(math.exp(-self.config.dt_ms / self.config.tau_syn_ms))
        self._build_role_masks()
        # Match the bounded-run safety telemetry exposed by the CUDA backend.
        # These counters describe the backend run and intentionally survive
        # reset(), which only resets neural state between paired episodes.
        self._substep_counter = 0
        self._max_event_edges_observed = 0
        self._event_edge_total = 0
        self._event_edge_observations = 0
        self._max_abs_synaptic_current_observed = 0.0
        self._nonfinite_current_observed = False
        self._soft_current_exceedance_count = 0
        self._first_soft_current_exceedance = None
        self._current_checks_performed = 0
        self._last_soft_current_check_substep = None
        self._guard_triggered = None
        self.reset()

    @staticmethod
    def _prepare_steering_roles(role_flags: np.ndarray) -> np.ndarray:
        """Match the frozen CUDA backend's in-memory derived-role mapping."""
        flags = np.array(role_flags, dtype=np.uint32, copy=True)
        for descending_role, escape_role, dna02_role, steering_role in (
            (Role.DESCENDING_LEFT, Role.DNP01, Role.DNA02_LEFT, Role.STEERING_LEFT),
            (Role.DESCENDING_RIGHT, Role.DNP01, Role.DNA02_RIGHT, Role.STEERING_RIGHT),
        ):
            steering_bit = np.uint32(int(steering_role))
            descending = (flags & int(descending_role)) != 0
            non_escape = (flags & int(escape_role)) == 0
            dna02 = (flags & int(dna02_role)) != 0
            explicit = (flags & steering_bit) != 0
            # Mirror the native per-neuron if/else-if: exclude DNp01 from
            # broad descending fallback, but retain the DNa02 fallback even
            # when another role bit (including DNp01) is also present.
            selected = ~explicit & ((descending & non_escape) | dna02)
            flags[selected] |= steering_bit
        return flags

    def _build_role_masks(self) -> None:
        self.role_masks = {
            role: (self.role_flags & int(role)) != 0
            for role in (
                Role.ATTRACT_LEFT,
                Role.ATTRACT_RIGHT,
                Role.LOOM_LEFT,
                Role.LOOM_RIGHT,
                Role.STEERING_LEFT,
                Role.STEERING_RIGHT,
                Role.MOTOR_LEFT,
                Role.MOTOR_RIGHT,
                Role.DNP01,
                Role.DNA02_LEFT,
                Role.DNA02_RIGHT,
            )
        }

    def reset(self, batch_indices=None) -> None:
        if batch_indices not in (None, 0, [0], (0,)):
            raise ValueError("CpuSparseBackend contains exactly one brain")
        self.voltage = np.full(self.n, self.config.v_rest_mv, dtype=np.float32)
        self.syn_current = np.zeros(self.n, dtype=np.float32)
        self.event_delta = np.zeros(self.n, dtype=np.int32)
        self.event_delta_overlay = (
            np.zeros(self.n, dtype=np.float32)
            if self.event_overlay is not None
            else None
        )
        self.refractory = np.zeros(self.n, dtype=np.float32)
        self.spikes = np.zeros(self.n, dtype=np.bool_)
        self.pre_reset_voltage = (
            np.full(self.n, self.config.v_rest_mv, dtype=np.float32)
            if self.capture_pre_reset_voltage
            else None
        )
        self.motor_accum = np.zeros(5, dtype=np.int64)
        self.exact_dna02_accum = np.zeros(2, dtype=np.int64)
        self.last_exact_dna02_raw_rates_hz = (0.0, 0.0)
        self.last_exact_dna02_rates_hz = (0.0, 0.0)
        self.last_raw_motor_rates_hz = (0.0, 0.0, 0.0, 0.0, 0.0)
        self.last_peak_raw_rate_hz = 0.0
        self.last_peak_rate_hz = 0.0
        self.last_rate_cap_applied = True
        self.rate_cap_contract_passed = True

    def telemetry(self) -> dict[str, object]:
        """Return bounded-run safety telemetry without changing neural state."""
        return {
            "max_event_edges_per_substep": int(self._max_event_edges_observed),
            "mean_event_edges_per_substep": (
                float(self._event_edge_total / self._event_edge_observations)
                if self._event_edge_observations
                else 0.0
            ),
            "event_edge_total": int(self._event_edge_total),
            "event_edge_observations": int(self._event_edge_observations),
            "max_abs_synaptic_current_mv": (
                None
                if self._nonfinite_current_observed
                else float(self._max_abs_synaptic_current_observed)
            ),
            "max_finite_abs_synaptic_current_mv": float(
                self._max_abs_synaptic_current_observed
            ),
            "nonfinite_current_observed": bool(self._nonfinite_current_observed),
            "soft_current_exceedance_count": int(self._soft_current_exceedance_count),
            "first_soft_current_exceedance": (
                dict(self._first_soft_current_exceedance)
                if self._first_soft_current_exceedance is not None
                else None
            ),
            "soft_abs_synaptic_current_mv": self.config.soft_abs_synaptic_current_mv,
            "soft_current_check_interval_substeps": int(
                self.config.soft_current_check_interval_substeps
            ),
            "current_checks_performed": int(self._current_checks_performed),
            "substeps_observed": int(self._substep_counter),
            "guard_triggered": (
                dict(self._guard_triggered) if self._guard_triggered is not None else None
            ),
        }

    def _drive(self, sensory: SensoryDrive) -> np.ndarray:
        values = (
            sensory.attract_left,
            sensory.attract_right,
            sensory.loom_left,
            sensory.loom_right,
        )
        drive = np.zeros(self.n, dtype=np.float32)
        for value, role in zip(
            values,
            (Role.ATTRACT_LEFT, Role.ATTRACT_RIGHT, Role.LOOM_LEFT, Role.LOOM_RIGHT),
        ):
            drive[self.role_masks[role]] += np.float32(value * self.config.sensory_gain_mv)
        return drive

    def _propagate(self) -> None:
        self._event_edge_observations += 1
        active = np.flatnonzero(self.spikes)
        if active.size == 0:
            return
        counts = self.row_ptr[active + 1] - self.row_ptr[active]
        keep = counts > 0
        active = active[keep]
        counts = counts[keep].astype(np.int64, copy=False)
        edge_count = int(counts.sum())
        self._event_edge_total += edge_count
        self._max_event_edges_observed = max(
            self._max_event_edges_observed, edge_count
        )
        if edge_count == 0:
            return
        budget = self.config.max_event_edges_per_substep
        if budget is not None and edge_count > budget:
            self._guard_triggered = {
                "type": "max_event_edges_per_substep",
                "phase": "pre_propagation",
                "substep": int(self._substep_counter),
                "observed": edge_count,
                "limit": int(budget),
            }
            raise RuntimeError(
                f"sparse-event edge budget exceeded: event_edges={edge_count} limit={budget}"
            )

        cumulative_edges = np.cumsum(counts, dtype=np.int64)
        active_start = 0
        chunk_limit = int(_MAX_PROPAGATION_CHUNK_EDGES)
        while active_start < active.size:
            previous_edge_total = (
                int(cumulative_edges[active_start - 1]) if active_start else 0
            )
            target_edge_total = previous_edge_total + chunk_limit
            active_stop = int(
                np.searchsorted(cumulative_edges, target_edge_total, side="right")
            )
            if active_stop <= active_start:
                # A single exceptionally high-degree neuron can exceed the
                # chunk budget. Split its contiguous CSR row into bounded
                # edge slices rather than allocating a full repeated index.
                pre = int(active[active_start])
                row_start = int(self.row_ptr[pre])
                row_stop = int(self.row_ptr[pre + 1])
                for edge_start in range(row_start, row_stop, chunk_limit):
                    edge_stop = min(edge_start + chunk_limit, row_stop)
                    edge_indices = np.arange(edge_start, edge_stop, dtype=np.int64)
                    deltas = (
                        self.weight[edge_indices].astype(np.int32, copy=False)
                        * np.int32(self.nt_sign[pre])
                    )
                    np.add.at(self.event_delta, self.post[edge_indices], deltas)
                active_start += 1
                continue

            batch_active = active[active_start:active_stop]
            batch_counts = counts[active_start:active_stop]
            batch_edge_count = int(batch_counts.sum())
            edge_prefix = np.cumsum(batch_counts, dtype=np.int64) - batch_counts
            repeated_active = np.repeat(batch_active, batch_counts)
            local_offsets = np.arange(batch_edge_count, dtype=np.int64) - np.repeat(
                edge_prefix, batch_counts
            )
            edge_indices = (
                self.row_ptr[repeated_active].astype(np.int64) + local_offsets
            )
            signs = self.nt_sign[repeated_active].astype(np.int32, copy=False)
            deltas = self.weight[edge_indices].astype(np.int32, copy=False) * signs
            np.add.at(self.event_delta, self.post[edge_indices], deltas)
            active_start = active_stop

        if self.event_overlay is not None:
            active_overlay_pre = self._overlay_pre_indices[
                self.spikes[self._overlay_pre_indices]
            ]
            for pre in active_overlay_pre:
                edge_indices, added_weights = self._overlay_by_pre[int(pre)]
                signed_extra = added_weights * np.float32(self.nt_sign[pre])
                np.add.at(
                    self.event_delta_overlay,
                    self.post[edge_indices],
                    signed_extra,
                )

    def _substep(
        self,
        drive: np.ndarray,
        *,
        forced_spike_indices: np.ndarray | None = None,
        clamped_neuron_indices: np.ndarray | None = None,
    ) -> None:
        if (forced_spike_indices is None) != (clamped_neuron_indices is None):
            raise ValueError(
                "forced spikes and clamped neurons must be supplied together"
            )
        if forced_spike_indices is not None:
            forced_spike_indices = np.asarray(forced_spike_indices, dtype=np.int64)
            clamped_neuron_indices = np.asarray(
                clamped_neuron_indices, dtype=np.int64
            )
            if (
                np.any(forced_spike_indices < 0)
                or np.any(forced_spike_indices >= self.n)
                or np.any(clamped_neuron_indices < 0)
                or np.any(clamped_neuron_indices >= self.n)
            ):
                raise ValueError("forced/clamped neuron index is out of range")
            if forced_spike_indices.size and not np.isin(
                forced_spike_indices, clamped_neuron_indices
            ).all():
                raise ValueError("every forced-spike neuron must be clamped")

        self._substep_counter += 1
        syn_new = self.syn_current * self.syn_decay
        syn_new += self.event_delta.astype(np.float32) * np.float32(self.config.synapse_gain_mv)
        self.event_delta.fill(0)
        if self.event_delta_overlay is not None:
            syn_new += self.event_delta_overlay * np.float32(self.config.synapse_gain_mv)
            self.event_delta_overlay.fill(0)

        refractory_new = np.maximum(self.refractory - np.float32(self.config.dt_ms), 0.0)
        available = self.refractory <= 0.0
        candidate = np.float32(self.config.v_rest_mv)
        candidate = candidate + (self.voltage - np.float32(self.config.v_rest_mv)) * self.mem_decay
        candidate = candidate + syn_new + drive
        candidate = np.where(available, candidate, np.float32(self.config.v_reset_mv))
        if self.pre_reset_voltage is not None:
            self.pre_reset_voltage[:] = candidate
        fired = available & (candidate >= np.float32(self.config.threshold_mv))

        self.voltage[:] = np.where(fired, np.float32(self.config.v_reset_mv), candidate)
        self.syn_current[:] = syn_new
        if clamped_neuron_indices is not None:
            # Assay-only presynaptic replay: these neurons emit only the exact
            # externally prescribed spikes. Network feedback cannot add or
            # suppress source spikes, and source membrane/refractory state is
            # held at rest between forced events.
            self.voltage[clamped_neuron_indices] = np.float32(self.config.v_rest_mv)
            self.syn_current[clamped_neuron_indices] = 0.0
            fired[clamped_neuron_indices] = False
            fired[forced_spike_indices] = True
        self._check_synaptic_current_guard(phase="post_integrate")
        self.refractory[:] = np.where(
            fired,
            np.float32(self.config.refractory_ms),
            refractory_new,
        )
        if clamped_neuron_indices is not None:
            self.refractory[clamped_neuron_indices] = 0.0
        self.spikes[:] = fired

        for index, role in enumerate(
            (
                Role.STEERING_LEFT,
                Role.STEERING_RIGHT,
                Role.MOTOR_LEFT,
                Role.MOTOR_RIGHT,
                Role.DNP01,
            )
        ):
            self.motor_accum[index] += np.count_nonzero(fired & self.role_masks[role])
        for index, role in enumerate((Role.DNA02_LEFT, Role.DNA02_RIGHT)):
            self.exact_dna02_accum[index] += np.count_nonzero(
                fired & self.role_masks[role]
            )
        self._propagate()

    def _check_synaptic_current_guard(self, *, phase: str) -> None:
        soft_limit = self.config.soft_abs_synaptic_current_mv
        hard_limit = self.config.max_abs_synaptic_current_mv
        if soft_limit is None and hard_limit is None:
            return
        hard_check = hard_limit is not None
        soft_check_due = (
            soft_limit is not None
            and self._substep_counter
            % self.config.soft_current_check_interval_substeps
            == 0
        )
        if not hard_check and not soft_check_due:
            return

        max_abs = float(np.max(np.abs(self.syn_current))) if self.syn_current.size else 0.0
        self._current_checks_performed += 1
        if not hard_check:
            self._last_soft_current_check_substep = self._substep_counter
        finite = math.isfinite(max_abs)
        if finite:
            self._max_abs_synaptic_current_observed = max(
                self._max_abs_synaptic_current_observed, max_abs
            )
        else:
            self._nonfinite_current_observed = True
        if soft_limit is not None and math.isfinite(max_abs) and max_abs > soft_limit:
            self._soft_current_exceedance_count += 1
            if self._first_soft_current_exceedance is None:
                self._first_soft_current_exceedance = {
                    "phase": phase,
                    "substep": int(self._substep_counter),
                    "observed": max_abs,
                    "limit": float(soft_limit),
                }
        if not math.isfinite(max_abs) or (
            hard_limit is not None and max_abs > hard_limit
        ):
            self._guard_triggered = {
                "type": "max_abs_synaptic_current_mv",
                "phase": phase,
                "substep": int(self._substep_counter),
                "observed": max_abs if finite else str(max_abs),
                "limit": float(hard_limit) if hard_limit is not None else None,
            }
            raise RuntimeError(
                "sparse-event synaptic-current guard exceeded: "
                f"max_abs_mv={max_abs!r} limit_mv={hard_limit!r} phase={phase} "
                f"substep={self._substep_counter}"
            )

    def step(self, sensory: SensoryDrive, *, world_dt_ms: float) -> MotorActivity:
        if world_dt_ms <= 0:
            raise ValueError("world_dt_ms must be positive")
        substeps = int(round(float(world_dt_ms) / self.config.dt_ms))
        if abs(substeps * self.config.dt_ms - world_dt_ms) > 1e-9:
            raise ValueError("world_dt_ms must be divisible by brain dt")
        self.motor_accum.fill(0)
        self.exact_dna02_accum.fill(0)
        drive = self._drive(sensory)
        for _ in range(substeps):
            self._substep(drive)

        counts = (
            self.role_counts[Role.STEERING_LEFT],
            self.role_counts[Role.STEERING_RIGHT],
            self.role_counts[Role.MOTOR_LEFT],
            self.role_counts[Role.MOTOR_RIGHT],
            self.role_counts[Role.DNP01],
        )
        raw_rates: list[float] = []
        rates: list[float] = []
        for spike_count, population in zip(self.motor_accum, counts):
            raw_rate = (
                float(spike_count) * 1000.0 / (float(world_dt_ms) * population)
                if population
                else 0.0
            )
            raw_rates.append(raw_rate)
            rates.append(min(max(0.0, raw_rate), float(self.config.max_rate_hz)))
        self.last_raw_motor_rates_hz = tuple(raw_rates)
        exact_populations = (
            self.role_counts[Role.DNA02_LEFT],
            self.role_counts[Role.DNA02_RIGHT],
        )
        exact_raw_rates = tuple(
            float(spike_count) * 1000.0 / (float(world_dt_ms) * population)
            if population
            else 0.0
            for spike_count, population in zip(self.exact_dna02_accum, exact_populations)
        )
        self.last_exact_dna02_raw_rates_hz = exact_raw_rates
        self.last_exact_dna02_rates_hz = tuple(
            min(max(0.0, rate), float(self.config.max_rate_hz))
            for rate in exact_raw_rates
        )
        self.last_peak_raw_rate_hz = max(self.last_peak_raw_rate_hz, *raw_rates)
        self.last_peak_rate_hz = max(self.last_peak_rate_hz, *rates)
        expected_rates = tuple(
            min(max(0.0, raw_rate), float(self.config.max_rate_hz))
            for raw_rate in raw_rates
        )
        self.last_rate_cap_applied = all(
            math.isfinite(raw_rate)
            and math.isclose(reported, expected, rel_tol=1e-7, abs_tol=1e-7)
            for raw_rate, reported, expected in zip(raw_rates, rates, expected_rates)
        )
        self.rate_cap_contract_passed = self.rate_cap_contract_passed and self.last_rate_cap_applied
        return MotorActivity(*rates)
