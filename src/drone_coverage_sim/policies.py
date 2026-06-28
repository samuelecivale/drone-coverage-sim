from __future__ import annotations

import math
import random
from collections import deque
from collections.abc import Callable

from drone_coverage_sim.agents import Drone, UnicycleConfig, normalize_angle
from drone_coverage_sim.world import Cell, Position, World

Policy = Callable[[Drone, World, list[Drone], random.Random, UnicycleConfig], tuple[float, float]]


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


# --- low-level controller -------------------------------------------------------


def go_to_target_unicycle(
    robot: Drone, target: Position, config: UnicycleConfig
) -> tuple[float, float]:
    """Proportional go-to-goal controller for a unicycle robot.

    Steers `omega` toward the target heading and slows `v` down as the
    heading error grows, so the robot turns on the spot before driving
    forward instead of arcing wildly.
    """
    dx = target[0] - robot.x
    dy = target[1] - robot.y
    distance = math.hypot(dx, dy)
    if distance <= config.target_tolerance:
        return 0.0, 0.0

    desired_heading = math.atan2(dy, dx)
    heading_error = normalize_angle(desired_heading - robot.theta)

    omega = clamp(config.heading_gain * heading_error, -config.max_angular_speed, config.max_angular_speed)
    # cos(heading_error) is 1 when facing the target and <= 0 when facing away;
    # clamp at 0 so the robot never drives backward to "slow down".
    speed_factor = max(0.0, math.cos(heading_error))
    v = clamp(config.max_speed * speed_factor, 0.0, config.max_speed)
    return v, omega


def apply_separation(
    robot: Drone, robots: list[Drone], v: float, omega: float, config: UnicycleConfig
) -> tuple[float, float]:
    """Simple repulsive correction: steer away from robots that are too close.

    This is a local control correction, not a coordination protocol — each
    robot only reacts to nearby neighbors it can "sense", no shared state.
    """
    push_x = 0.0
    push_y = 0.0
    too_close = False

    for other in robots:
        if other is robot:
            continue
        dx = robot.x - other.x
        dy = robot.y - other.y
        distance = math.hypot(dx, dy)
        if 0.0 < distance < config.min_inter_robot_distance:
            too_close = True
            weight = (config.min_inter_robot_distance - distance) / config.min_inter_robot_distance
            push_x += weight * dx / distance
            push_y += weight * dy / distance

    if not too_close:
        return v, omega

    push_heading = math.atan2(push_y, push_x)
    heading_error = normalize_angle(push_heading - robot.theta)
    omega = clamp(
        omega + config.separation_gain * heading_error,
        -config.max_angular_speed,
        config.max_angular_speed,
    )
    v = clamp(v * 0.5, 0.0, config.max_speed)
    return v, omega


# --- target selection (frontier / random) ---------------------------------------


def nearest_unvisited_cell(start: Cell, world: World) -> Cell | None:
    """BFS over the coverage grid for the closest unvisited free cell."""
    queue: deque[Cell] = deque([start])
    seen = {start}

    while queue:
        cell = queue.popleft()
        if not world.is_cell_visited(cell):
            return cell
        for neighbor in world.grid_neighbors(cell):
            if neighbor not in seen:
                seen.add(neighbor)
                queue.append(neighbor)

    return None


def next_cell_toward(start: Cell, target: Cell, world: World) -> Cell | None:
    """BFS over the coverage grid for the first hop on a shortest path to `target`.

    Used to pick a *waypoint* one grid cell away, since driving straight at a
    distant frontier cell could cut through an obstacle in between.
    """
    if start == target:
        return start

    queue: deque[Cell] = deque([start])
    came_from: dict[Cell, Cell | None] = {start: None}

    while queue:
        cell = queue.popleft()
        if cell == target:
            break
        for neighbor in world.grid_neighbors(cell):
            if neighbor not in came_from:
                came_from[neighbor] = cell
                queue.append(neighbor)

    if target not in came_from:
        return None

    step = target
    while came_from[step] != start:
        previous = came_from[step]
        if previous is None:
            return None
        step = previous
    return step


def random_neighbor_cell(current: Cell, world: World, rng: random.Random) -> Cell:
    """Pick a random adjacent free cell to hop to (falls back to staying put)."""
    neighbors = world.grid_neighbors(current)
    return rng.choice(neighbors) if neighbors else current


def _has_reached_target(robot: Drone, config: UnicycleConfig) -> bool:
    if robot.target is None:
        return True
    dx = robot.target[0] - robot.x
    dy = robot.target[1] - robot.y
    return math.hypot(dx, dy) <= config.target_tolerance


# --- full policies ----------------------------------------------------------------


def coverage_unicycle_policy(
    robot: Drone, world: World, robots: list[Drone], rng: random.Random, config: UnicycleConfig
) -> tuple[float, float]:
    """Drive toward the nearest unvisited cell, one grid hop at a time.

    Each waypoint is an adjacent free cell on the BFS path to the nearest
    unvisited cell, so the straight-line hop the unicycle drives can't cut
    through an obstacle that lies further along the route. Occasionally a
    random adjacent cell is picked instead, so the swarm doesn't get stuck
    repeating the same path. Randomness only picks *where to go next*; the
    robot always drives there continuously via `go_to_target_unicycle`.
    """
    if _has_reached_target(robot, config):
        current_cell = world.cell_index(robot.x, robot.y)
        next_cell = None
        if rng.random() < config.random_target_probability:
            next_cell = random_neighbor_cell(current_cell, world, rng)
        else:
            frontier_cell = nearest_unvisited_cell(current_cell, world)
            if frontier_cell is not None:
                next_cell = next_cell_toward(current_cell, frontier_cell, world)
        if next_cell is None:
            next_cell = random_neighbor_cell(current_cell, world, rng)
        robot.target = world.cell_center(next_cell)

    v, omega = go_to_target_unicycle(robot, robot.target, config)
    return apply_separation(robot, robots, v, omega, config)


def random_target_policy(
    robot: Drone, world: World, robots: list[Drone], rng: random.Random, config: UnicycleConfig
) -> tuple[float, float]:
    """Continuous replacement for the old cell-teleporting random walk: pick a
    random adjacent free cell and drive to it, instead of jumping there.
    """
    if _has_reached_target(robot, config):
        current_cell = world.cell_index(robot.x, robot.y)
        next_cell = random_neighbor_cell(current_cell, world, rng)
        robot.target = world.cell_center(next_cell)

    v, omega = go_to_target_unicycle(robot, robot.target, config)
    return apply_separation(robot, robots, v, omega, config)


def get_policy(name: str) -> Policy:
    policies = {
        "frontier_seeking": coverage_unicycle_policy,
        "random_walk": random_target_policy,
    }
    try:
        return policies[name]
    except KeyError as exc:
        valid = ", ".join(sorted(policies))
        raise ValueError(f"Unknown policy '{name}'. Choose one of: {valid}") from exc
