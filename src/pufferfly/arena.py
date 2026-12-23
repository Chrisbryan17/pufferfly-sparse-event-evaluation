from __future__ import annotations

from dataclasses import dataclass
import math
import random

from .config import ArenaConfig
from .motor import MotorCommand
from .scenarios import ArenaScenario


@dataclass(frozen=True)
class Vec2:
    x: float
    y: float

    def distance(self, other: "Vec2") -> float:
        return math.hypot(self.x - other.x, self.y - other.y)


@dataclass
class ArenaState:
    fly_pos: Vec2
    heading: float
    speed: float
    food_pos: Vec2
    predator_pos: Vec2
    predator_radius: float
    time_s: float = 0.0
    previous_predator_distance: float | None = None
    food_count: int = 0
    predator_hits: int = 0
    wall_hits: int = 0
    done: bool = False


def reset_arena(
    config: ArenaConfig,
    rng: random.Random,
    scenario: ArenaScenario | None = None,
) -> ArenaState:
    margin = 1.0
    if scenario is None:
        fly = Vec2(config.width / 2, config.height / 2)
        food = Vec2(rng.uniform(margin, config.width - margin), rng.uniform(margin, config.height - margin))
        predator = Vec2(rng.uniform(margin, config.width - margin), rng.uniform(margin, config.height - margin))
        heading = rng.uniform(-math.pi, math.pi)
    else:
        fly = Vec2(*scenario.initial_fly_xy)
        food = Vec2(*scenario.initial_food_xy)
        predator = Vec2(*scenario.initial_predator_xy)
        heading = scenario.initial_heading
    return ArenaState(
        fly_pos=fly,
        heading=heading,
        speed=0.0,
        food_pos=food,
        predator_pos=predator,
        predator_radius=config.predator_radius,
        previous_predator_distance=fly.distance(predator),
    )


def step_arena(
    state: ArenaState,
    command: MotorCommand,
    config: ArenaConfig,
    dt_s: float,
    rng: random.Random,
    *,
    reward_food: float = 1.0,
    penalty_predator: float = 1.0,
    penalty_wall: float = 0.02,
    time_penalty_per_second: float = 0.001,
    food_rng: random.Random | None = None,
    predator_rng: random.Random | None = None,
) -> float:
    if state.done:
        return 0.0

    food_rng = food_rng or rng
    predator_rng = predator_rng or rng

    # Loom compares consecutive sensory frames, so preserve the distance at
    # the start of this world step (before either body moves).
    previous_frame_distance = state.fly_pos.distance(state.predator_pos)
    reward = -time_penalty_per_second * dt_s
    turn = max(-config.max_turn_rate, min(config.max_turn_rate, command.angular_velocity))
    state.heading = ((state.heading + turn * dt_s + math.pi) % (2 * math.pi)) - math.pi
    target_speed = max(0.0, min(config.max_speed, command.forward_speed + command.escape_impulse))
    state.speed = target_speed
    nx = state.fly_pos.x + math.cos(state.heading) * state.speed * dt_s
    ny = state.fly_pos.y + math.sin(state.heading) * state.speed * dt_s
    clipped_x = min(max(nx, config.fly_radius), config.width - config.fly_radius)
    clipped_y = min(max(ny, config.fly_radius), config.height - config.fly_radius)
    if clipped_x != nx or clipped_y != ny:
        state.wall_hits += 1
        reward -= penalty_wall
    state.fly_pos = Vec2(clipped_x, clipped_y)

    dx = state.fly_pos.x - state.predator_pos.x
    dy = state.fly_pos.y - state.predator_pos.y
    distance = max(math.hypot(dx, dy), 1e-6)
    step = config.predator_speed * dt_s
    state.predator_pos = Vec2(
        state.predator_pos.x + dx / distance * step,
        state.predator_pos.y + dy / distance * step,
    )

    if state.fly_pos.distance(state.food_pos) <= config.fly_radius + config.food_radius:
        state.food_count += 1
        reward += reward_food
        state.food_pos = Vec2(
            food_rng.uniform(1, config.width - 1),
            food_rng.uniform(1, config.height - 1),
        )

    predator_hit = state.fly_pos.distance(state.predator_pos) <= config.fly_radius + config.predator_radius
    if predator_hit:
        state.predator_hits += 1
        reward -= penalty_predator
        state.predator_pos = Vec2(
            predator_rng.uniform(1, config.width - 1),
            predator_rng.uniform(1, config.height - 1),
        )

    state.previous_predator_distance = previous_frame_distance
    if predator_hit:
        # A respawn is not physical approach; suppress an artificial loom jump
        # on the next sensory frame.
        state.previous_predator_distance = state.fly_pos.distance(state.predator_pos)
    state.time_s += dt_s
    state.done = state.time_s >= config.episode_seconds
    return reward
