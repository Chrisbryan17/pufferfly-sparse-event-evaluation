from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import random
from typing import Any, Mapping

from .config import ArenaConfig


@dataclass(frozen=True)
class ArenaScenario:
    """Immutable initial state and independent event-stream seeds for one episode."""

    scenario_id: str
    split: str
    scenario_seed: int
    initial_fly_xy: tuple[float, float]
    initial_heading: float
    initial_food_xy: tuple[float, float]
    initial_predator_xy: tuple[float, float]
    food_spawn_seed: int
    predator_spawn_seed: int


_SCENARIO_FIELDS = (
    "scenario_id",
    "split",
    "scenario_seed",
    "initial_fly_xy",
    "initial_heading",
    "initial_food_xy",
    "initial_predator_xy",
    "food_spawn_seed",
    "predator_spawn_seed",
)


def scenario_from_mapping(value: Mapping[str, Any]) -> ArenaScenario:
    """Materialize one immutable scenario row from a JSON manifest.

    JSON has no tuple type, so the loader converts coordinate arrays back to
    tuples before constructing the frozen dataclass.  Keeping this conversion
    in one place prevents a package row and a generated row from acquiring
    subtly different Python representations.
    """
    missing = [field for field in _SCENARIO_FIELDS if field not in value]
    if missing:
        raise ValueError(f"scenario row is missing fields: {', '.join(missing)}")
    extra = sorted(set(value) - set(_SCENARIO_FIELDS))
    if extra:
        raise ValueError(f"scenario row has unexpected fields: {extra}")
    try:
        fly_xy = tuple(float(item) for item in value["initial_fly_xy"])
        food_xy = tuple(float(item) for item in value["initial_food_xy"])
        predator_xy = tuple(float(item) for item in value["initial_predator_xy"])
    except (TypeError, ValueError) as exc:
        raise ValueError("scenario coordinates must be two-element numeric arrays") from exc
    if not all(len(point) == 2 for point in (fly_xy, food_xy, predator_xy)):
        raise ValueError("scenario coordinates must contain exactly two values")
    scenario = ArenaScenario(
        scenario_id=str(value["scenario_id"]),
        split=str(value["split"]),
        scenario_seed=int(value["scenario_seed"]),
        initial_fly_xy=fly_xy,
        initial_heading=float(value["initial_heading"]),
        initial_food_xy=food_xy,
        initial_predator_xy=predator_xy,
        food_spawn_seed=int(value["food_spawn_seed"]),
        predator_spawn_seed=int(value["predator_spawn_seed"]),
    )
    if not scenario.scenario_id or not scenario.split:
        raise ValueError("scenario_id and split must be non-empty")
    numeric = (*scenario.initial_fly_xy, scenario.initial_heading, *scenario.initial_food_xy,
               *scenario.initial_predator_xy)
    if not all(math.isfinite(number) for number in numeric):
        raise ValueError(f"scenario {scenario.scenario_id!r} contains non-finite geometry")
    return scenario


def scenario_object_sha256(scenario: ArenaScenario) -> str:
    """Hash one canonical materialized scenario object."""
    payload = json.dumps(
        {field: getattr(scenario, field) for field in _SCENARIO_FIELDS},
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _derive_seed(master_seed: int, split: str, index: int, stream: str) -> int:
    payload = f"pufferfly-scenario-v2\0{master_seed}\0{split}\0{index}\0{stream}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")


def generate_scenarios(
    config: ArenaConfig,
    count: int,
    *,
    seed: int,
    split: str = "pilot",
) -> tuple[ArenaScenario, ...]:
    """Generate a reproducible, bearing/distance-stratified scenario set.

    Scenario geometry is materialized here and can be reused unchanged across
    cue cells, graph variants, and backend runs.
    """
    if count <= 0:
        raise ValueError("scenario count must be positive")
    if split not in {
        "pilot",
        "confirmatory",
        "heldout",
        "phase_a2_discovery",
        "phase_a2_validation",
        "phase_b_r1_discovery",
        "phase_b_r1_validation",
    }:
        raise ValueError(
            "split must be pilot, confirmatory, heldout, phase_a2_discovery, "
            "phase_a2_validation, phase_b_r1_discovery, or phase_b_r1_validation"
        )

    margin = max(config.fly_radius, config.food_radius, config.predator_radius) + 0.25
    max_radius = min(config.width / 2 - margin, config.height / 2 - margin)
    if max_radius <= 0:
        raise ValueError("arena is too small for the configured object margins")

    center = (config.width / 2, config.height / 2)
    radius_fractions = (0.25, 0.55, 0.85)
    sector_count = 8
    scenarios = []
    for index in range(count):
        scenario_seed = _derive_seed(seed, split, index, "initial")
        rng = random.Random(scenario_seed)

        food_sector = index % sector_count
        predator_sector = (3 * index + 1) % sector_count
        food_bearing = 2 * math.pi * food_sector / sector_count + rng.uniform(-0.08, 0.08)
        predator_bearing = 2 * math.pi * predator_sector / sector_count + rng.uniform(-0.08, 0.08)
        food_radius = max_radius * radius_fractions[index % len(radius_fractions)]
        predator_radius = max_radius * radius_fractions[(index // len(radius_fractions) + 1) % len(radius_fractions)]

        heading = -math.pi + 2 * math.pi * (index + 0.5) / count + rng.uniform(-0.02, 0.02)
        food_xy = (
            center[0] + food_radius * math.cos(food_bearing),
            center[1] + food_radius * math.sin(food_bearing),
        )
        predator_xy = (
            center[0] + predator_radius * math.cos(predator_bearing),
            center[1] + predator_radius * math.sin(predator_bearing),
        )
        scenarios.append(ArenaScenario(
            scenario_id=f"{split}-{seed}-{index:05d}",
            split=split,
            scenario_seed=scenario_seed,
            initial_fly_xy=center,
            initial_heading=heading,
            initial_food_xy=food_xy,
            initial_predator_xy=predator_xy,
            food_spawn_seed=_derive_seed(scenario_seed, split, 0, "food-respawns"),
            predator_spawn_seed=_derive_seed(scenario_seed, split, 0, "predator-respawns"),
        ))
    return tuple(scenarios)
