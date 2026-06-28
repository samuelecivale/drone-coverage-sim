from __future__ import annotations

from dataclasses import dataclass, field

from drone_coverage_sim.world import Position


@dataclass
class Drone:
    drone_id: int
    position: Position
    trajectory: list[Position] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.trajectory.append(self.position)

    def move_to(self, position: Position) -> None:
        self.position = position
        self.trajectory.append(position)
