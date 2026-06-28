from __future__ import annotations

import math

import numpy as np

from drone_coverage_sim.agents import Drone
from drone_coverage_sim.world import World


def coverage_percentage(world: World) -> float:
    if world.free_cell_count == 0:
        return 100.0

    visited_free_cells = np.logical_and(world.visited, ~world.obstacle_mask)
    return float(np.count_nonzero(visited_free_cells) / world.free_cell_count * 100.0)


def path_length(drone: Drone) -> float:
    total = 0.0
    for (x0, y0), (x1, y1) in zip(drone.trajectory, drone.trajectory[1:]):
        total += math.hypot(x1 - x0, y1 - y0)
    return total


def average_speed(drone: Drone, dt: float) -> float:
    steps = len(drone.trajectory) - 1
    if steps <= 0:
        return 0.0
    return path_length(drone) / (steps * dt)


def minimum_pairwise_distance(robots: list[Drone]) -> float:
    if len(robots) < 2:
        return float("inf")

    best = float("inf")
    for i in range(len(robots)):
        for j in range(i + 1, len(robots)):
            dx = robots[i].x - robots[j].x
            dy = robots[i].y - robots[j].y
            best = min(best, math.hypot(dx, dy))
    return best
