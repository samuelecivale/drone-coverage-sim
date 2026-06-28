from __future__ import annotations

import random
from dataclasses import dataclass

from drone_coverage_sim.agents import Drone, UnicycleConfig
from drone_coverage_sim.metrics import coverage_percentage, minimum_pairwise_distance
from drone_coverage_sim.policies import Policy, get_policy
from drone_coverage_sim.world import World


@dataclass
class SimulationResult:
    world: World
    drones: list[Drone]
    config: UnicycleConfig
    coverage_history: list[float]
    min_distance_history: list[float]
    rejected_moves: int


class Simulation:
    def __init__(
        self,
        world: World,
        drones: list[Drone],
        policy: str | Policy = "frontier_seeking",
        config: UnicycleConfig | None = None,
        seed: int | None = None,
    ) -> None:
        self.world = world
        self.drones = drones
        self.policy = get_policy(policy) if isinstance(policy, str) else policy
        self.config = config or UnicycleConfig()
        self.rng = random.Random(seed)
        self.rejected_moves = 0
        self.coverage_history: list[float] = []
        self.min_distance_history: list[float] = []

        for drone in self.drones:
            if not self.world.is_point_free(drone.x, drone.y):
                raise ValueError(f"Drone {drone.drone_id} starts in an invalid position")
            self.world.mark_visited(drone.x, drone.y, radius=self.config.sensor_radius)

        self._record_step_metrics()

    def step(self) -> None:
        # Compute every drone's control against the same pre-step state (no
        # drone reacts to another drone's move within this step), then apply
        # all moves together.
        dt = self.config.dt
        proposals: list[tuple[Drone, float, float, float, float, float]] = []

        for drone in self.drones:
            v, omega = self.policy(drone, self.world, self.drones, self.rng, self.config)
            next_x, next_y, next_theta = drone.integrate(v, omega, dt)

            if not self.world.is_point_free(next_x, next_y):
                # Reject the translation: turn in place instead of driving
                # into an obstacle or off the edge of the world.
                self.rejected_moves += 1
                v = 0.0
                omega = omega if omega != 0.0 else self.config.max_angular_speed
                next_x, next_y, next_theta = drone.integrate(v, omega, dt)

            proposals.append((drone, next_x, next_y, next_theta, v, omega))

        for drone, next_x, next_y, next_theta, v, omega in proposals:
            drone.apply(next_x, next_y, next_theta, v, omega)
            self.world.mark_visited(drone.x, drone.y, radius=self.config.sensor_radius)

        self._record_step_metrics()

    def run(self, steps: int) -> SimulationResult:
        if steps < 0:
            raise ValueError("steps must be non-negative")

        for _ in range(steps):
            self.step()

        return self._result()

    def _record_step_metrics(self) -> None:
        self.coverage_history.append(coverage_percentage(self.world))
        self.min_distance_history.append(minimum_pairwise_distance(self.drones))

    def _result(self) -> SimulationResult:
        return SimulationResult(
            world=self.world,
            drones=self.drones,
            config=self.config,
            coverage_history=self.coverage_history,
            min_distance_history=self.min_distance_history,
            rejected_moves=self.rejected_moves,
        )


def make_drones(start_positions: list[tuple[float, float]] | None = None) -> list[Drone]:
    positions = start_positions or [(5.0, 5.0), (94.0, 5.0), (5.0, 94.0), (94.0, 94.0), (50.0, 50.0)]
    return [
        Drone(drone_id=index, x=x, y=y, theta=0.0) for index, (x, y) in enumerate(positions)
    ]
