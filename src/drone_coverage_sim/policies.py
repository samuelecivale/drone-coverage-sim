from __future__ import annotations

import random
from collections import deque
from collections.abc import Callable

from drone_coverage_sim.agents import Drone
from drone_coverage_sim.world import Position, World


Policy = Callable[[Drone, World, random.Random], Position]


def random_walk(drone: Drone, world: World, rng: random.Random) -> Position:
    neighbors = world.neighbors(drone.position)
    if not neighbors:
        return drone.position
    return rng.choice(neighbors)


def frontier_seeking(drone: Drone, world: World, rng: random.Random) -> Position:
    unvisited = world.unvisited_neighbors(drone.position)
    if unvisited:
        return rng.choice(unvisited)

    target = nearest_unvisited_cell(drone.position, world)
    if target is None:
        return random_walk(drone, world, rng)

    return next_step_toward(drone.position, target, world) or random_walk(drone, world, rng)


def nearest_unvisited_cell(start: Position, world: World) -> Position | None:
    queue: deque[Position] = deque([start])
    seen = {start}

    while queue:
        position = queue.popleft()
        x, y = position
        if not world.visited[y, x]:
            return position

        for neighbor in world.neighbors(position):
            if neighbor not in seen:
                seen.add(neighbor)
                queue.append(neighbor)

    return None


def next_step_toward(start: Position, target: Position, world: World) -> Position | None:
    if start == target:
        return start

    queue: deque[Position] = deque([start])
    came_from: dict[Position, Position | None] = {start: None}

    while queue:
        position = queue.popleft()
        if position == target:
            break

        for neighbor in world.neighbors(position):
            if neighbor not in came_from:
                came_from[neighbor] = position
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


def get_policy(name: str) -> Policy:
    policies = {
        "random_walk": random_walk,
        "frontier_seeking": frontier_seeking,
    }
    try:
        return policies[name]
    except KeyError as exc:
        valid = ", ".join(sorted(policies))
        raise ValueError(f"Unknown policy '{name}'. Choose one of: {valid}") from exc
