from __future__ import annotations

import random
from dataclasses import dataclass

from drone_coverage_sim.agents import Drone
from drone_coverage_sim.metrics import coverage_percentage
from drone_coverage_sim.policies import Policy, get_policy
from drone_coverage_sim.world import Position, World


@dataclass
class SimulationResult:
    world: World
    drones: list[Drone]
    coverage_history: list[float]


class Simulation:
    def __init__(
        self,
        world: World,
        drones: list[Drone],
        policy: str | Policy = "frontier_seeking",
        seed: int | None = None,
    ) -> None:
        self.world = world
        self.drones = drones
        self.policy = get_policy(policy) if isinstance(policy, str) else policy
        self.rng = random.Random(seed)
        self.coverage_history: list[float] = []

        for drone in self.drones:
            if not self.world.is_free(drone.position):
                raise ValueError(f"Drone {drone.drone_id} starts in an invalid cell")
            self.world.mark_visited(drone.position)

        self.coverage_history.append(coverage_percentage(self.world))

    def step(self) -> None:
        for drone in self.drones:
            next_position = self.policy(drone, self.world, self.rng)
            if self.world.is_free(next_position):
                drone.move_to(next_position)
                self.world.mark_visited(next_position)
            else:
                self.world.mark_visited(drone.position)

        self.coverage_history.append(coverage_percentage(self.world))

    def run(self, steps: int) -> SimulationResult:
        if steps < 0:
            raise ValueError("steps must be non-negative")

        for _ in range(steps):
            self.step()

        return SimulationResult(
            world=self.world,
            drones=self.drones,
            coverage_history=self.coverage_history,
        )


def make_drones(start_positions: list[Position] | None = None) -> list[Drone]:
    positions = start_positions or [(5, 5), (94, 5), (5, 94), (94, 94), (50, 50)]
    return [Drone(drone_id=index, position=position) for index, position in enumerate(positions)]
