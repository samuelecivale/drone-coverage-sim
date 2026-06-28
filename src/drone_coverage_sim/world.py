from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


Position = tuple[int, int]


@dataclass(frozen=True)
class RectangleObstacle:
    """Axis-aligned rectangular obstacle using inclusive-exclusive bounds."""

    x: int
    y: int
    width: int
    height: int


class World:
    def __init__(
        self,
        width: int = 100,
        height: int = 100,
        obstacles: list[RectangleObstacle] | None = None,
    ) -> None:
        if width <= 0 or height <= 0:
            raise ValueError("World width and height must be positive")

        self.width = width
        self.height = height
        self.obstacles = obstacles or []
        self.obstacle_mask: NDArray[np.bool_] = np.zeros((height, width), dtype=bool)
        self.visited: NDArray[np.bool_] = np.zeros((height, width), dtype=bool)

        for obstacle in self.obstacles:
            self.add_obstacle(obstacle)

    @property
    def free_cell_count(self) -> int:
        return int(np.size(self.obstacle_mask) - np.count_nonzero(self.obstacle_mask))

    def add_obstacle(self, obstacle: RectangleObstacle) -> None:
        x0 = max(0, obstacle.x)
        y0 = max(0, obstacle.y)
        x1 = min(self.width, obstacle.x + obstacle.width)
        y1 = min(self.height, obstacle.y + obstacle.height)

        if x0 < x1 and y0 < y1:
            self.obstacle_mask[y0:y1, x0:x1] = True

    def in_bounds(self, position: Position) -> bool:
        x, y = position
        return 0 <= x < self.width and 0 <= y < self.height

    def is_obstacle(self, position: Position) -> bool:
        if not self.in_bounds(position):
            return True
        x, y = position
        return bool(self.obstacle_mask[y, x])

    def is_free(self, position: Position) -> bool:
        return self.in_bounds(position) and not self.is_obstacle(position)

    def mark_visited(self, position: Position) -> None:
        if self.is_free(position):
            x, y = position
            self.visited[y, x] = True

    def neighbors(self, position: Position) -> list[Position]:
        x, y = position
        candidates = [(x, y - 1), (x + 1, y), (x, y + 1), (x - 1, y)]
        return [candidate for candidate in candidates if self.is_free(candidate)]

    def unvisited_neighbors(self, position: Position) -> list[Position]:
        neighbors = self.neighbors(position)
        return [pos for pos in neighbors if not self.visited[pos[1], pos[0]]]


def default_obstacles() -> list[RectangleObstacle]:
    return [
        RectangleObstacle(x=20, y=15, width=12, height=30),
        RectangleObstacle(x=55, y=5, width=10, height=25),
        RectangleObstacle(x=35, y=60, width=35, height=8),
        RectangleObstacle(x=75, y=45, width=12, height=35),
    ]
