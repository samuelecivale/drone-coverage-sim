from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

# Continuous robot position, in world units (meters).
Position = tuple[float, float]
# Discrete coverage-grid index, (col, row).
Cell = tuple[int, int]


@dataclass(frozen=True)
class RectangleObstacle:
    """Axis-aligned rectangular obstacle in continuous world coordinates."""

    x: float
    y: float
    width: float
    height: float

    def contains(self, x: float, y: float) -> bool:
        return self.x <= x < self.x + self.width and self.y <= y < self.y + self.height


class World:
    """A continuous 2D world with rectangular obstacles and a coverage grid.

    Robots move in continuous (x, y) space; coverage is still tracked on a
    grid, so `cell_size` controls how coarse the visited map is.
    """

    def __init__(
        self,
        width: float = 100.0,
        height: float = 100.0,
        cell_size: float = 2.0,
        obstacles: list[RectangleObstacle] | None = None,
    ) -> None:
        if width <= 0 or height <= 0:
            raise ValueError("World width and height must be positive")
        if cell_size <= 0:
            raise ValueError("cell_size must be positive")

        self.width = float(width)
        self.height = float(height)
        self.cell_size = float(cell_size)
        self.grid_width = max(1, int(math.ceil(self.width / self.cell_size)))
        self.grid_height = max(1, int(math.ceil(self.height / self.cell_size)))

        self.obstacles = list(obstacles or [])
        self.obstacle_mask: NDArray[np.bool_] = np.zeros(
            (self.grid_height, self.grid_width), dtype=bool
        )
        self.visited: NDArray[np.bool_] = np.zeros(
            (self.grid_height, self.grid_width), dtype=bool
        )

        for obstacle in self.obstacles:
            self._rasterize_obstacle(obstacle)

    @property
    def free_cell_count(self) -> int:
        return int(np.size(self.obstacle_mask) - np.count_nonzero(self.obstacle_mask))

    def _rasterize_obstacle(self, obstacle: RectangleObstacle) -> None:
        """Mark every grid cell that overlaps the obstacle as blocked.

        This only affects the coverage grid/plots; the actual collision
        check (`is_point_free`) uses the exact continuous rectangle.
        """
        col0 = max(0, int(obstacle.x / self.cell_size))
        row0 = max(0, int(obstacle.y / self.cell_size))
        col1 = min(self.grid_width, int(math.ceil((obstacle.x + obstacle.width) / self.cell_size)))
        row1 = min(self.grid_height, int(math.ceil((obstacle.y + obstacle.height) / self.cell_size)))
        if col0 < col1 and row0 < row1:
            self.obstacle_mask[row0:row1, col0:col1] = True

    # --- continuous-space checks -------------------------------------------------

    def in_bounds(self, x: float, y: float) -> bool:
        return 0.0 <= x < self.width and 0.0 <= y < self.height

    def is_obstacle_point(self, x: float, y: float) -> bool:
        return any(obstacle.contains(x, y) for obstacle in self.obstacles)

    def is_point_free(self, x: float, y: float) -> bool:
        return self.in_bounds(x, y) and not self.is_obstacle_point(x, y)

    # --- coverage grid -------------------------------------------------------------

    def cell_index(self, x: float, y: float) -> Cell:
        col = min(self.grid_width - 1, max(0, int(x / self.cell_size)))
        row = min(self.grid_height - 1, max(0, int(y / self.cell_size)))
        return col, row

    def cell_center(self, cell: Cell) -> Position:
        col, row = cell
        return (col + 0.5) * self.cell_size, (row + 0.5) * self.cell_size

    def is_cell_in_bounds(self, cell: Cell) -> bool:
        col, row = cell
        return 0 <= col < self.grid_width and 0 <= row < self.grid_height

    def is_cell_free(self, cell: Cell) -> bool:
        col, row = cell
        return self.is_cell_in_bounds(cell) and not self.obstacle_mask[row, col]

    def is_cell_visited(self, cell: Cell) -> bool:
        col, row = cell
        return bool(self.visited[row, col])

    def grid_neighbors(self, cell: Cell) -> list[Cell]:
        col, row = cell
        candidates = [(col, row - 1), (col + 1, row), (col, row + 1), (col - 1, row)]
        return [candidate for candidate in candidates if self.is_cell_free(candidate)]

    def mark_visited(self, x: float, y: float, radius: float = 0.0) -> None:
        """Mark the cell at (x, y), and optionally every free cell within
        `radius` of it, as visited (a simple stand-in for a sensor footprint).
        """
        if not self.is_point_free(x, y):
            return

        if radius <= 0.0:
            col, row = self.cell_index(x, y)
            self.visited[row, col] = True
            return

        col_min, row_min = self.cell_index(x - radius, y - radius)
        col_max, row_max = self.cell_index(x + radius, y + radius)
        for row in range(row_min, row_max + 1):
            for col in range(col_min, col_max + 1):
                if self.obstacle_mask[row, col]:
                    continue
                cx, cy = self.cell_center((col, row))
                if (cx - x) ** 2 + (cy - y) ** 2 <= radius**2:
                    self.visited[row, col] = True


def default_obstacles() -> list[RectangleObstacle]:
    return [
        RectangleObstacle(x=20, y=15, width=12, height=30),
        RectangleObstacle(x=55, y=5, width=10, height=25),
        RectangleObstacle(x=35, y=60, width=35, height=8),
        RectangleObstacle(x=75, y=45, width=12, height=35),
    ]
