from __future__ import annotations

import math
from dataclasses import dataclass, field

from drone_coverage_sim.world import Position


def normalize_angle(angle: float) -> float:
    """Wrap an angle to (-pi, pi]."""
    return math.atan2(math.sin(angle), math.cos(angle))


@dataclass
class UnicycleConfig:
    """Shared robot/controller parameters for the unicycle simulation."""

    dt: float = 0.5
    max_speed: float = 2.0
    max_angular_speed: float = 1.5
    heading_gain: float = 2.0
    target_tolerance: float = 1.0
    sensor_radius: float = 1.5
    min_inter_robot_distance: float = 3.0
    separation_gain: float = 1.5
    random_target_probability: float = 0.1


@dataclass
class Drone:
    """A robot following unicycle dynamics: x_dot, y_dot, theta_dot from (v, omega)."""

    drone_id: int
    x: float
    y: float
    theta: float = 0.0
    v: float = 0.0
    omega: float = 0.0
    trajectory: list[Position] = field(default_factory=list)
    speed_history: list[float] = field(default_factory=list)
    heading_history: list[float] = field(default_factory=list)
    target: Position | None = None

    def __post_init__(self) -> None:
        self.trajectory.append((self.x, self.y))
        self.speed_history.append(self.v)
        self.heading_history.append(self.theta)

    @property
    def position(self) -> Position:
        return (self.x, self.y)

    def integrate(self, v: float, omega: float, dt: float) -> tuple[float, float, float]:
        """Euler-integrate unicycle dynamics without mutating state."""
        next_x = self.x + dt * v * math.cos(self.theta)
        next_y = self.y + dt * v * math.sin(self.theta)
        next_theta = normalize_angle(self.theta + dt * omega)
        return next_x, next_y, next_theta

    def apply(self, x: float, y: float, theta: float, v: float, omega: float) -> None:
        """Commit a step: update state and record history."""
        self.x = x
        self.y = y
        self.theta = theta
        self.v = v
        self.omega = omega
        self.trajectory.append((x, y))
        self.speed_history.append(v)
        self.heading_history.append(theta)
