from __future__ import annotations

import numpy as np

from drone_coverage_sim.world import World


def coverage_percentage(world: World) -> float:
    if world.free_cell_count == 0:
        return 100.0

    visited_free_cells = np.logical_and(world.visited, ~world.obstacle_mask)
    return float(np.count_nonzero(visited_free_cells) / world.free_cell_count * 100.0)
