from drone_coverage_sim.metrics import coverage_percentage
from drone_coverage_sim.world import RectangleObstacle, World


def test_coverage_percentage_uses_free_cells_only() -> None:
    world = World(width=2, height=2, obstacles=[RectangleObstacle(1, 1, 1, 1)])

    world.mark_visited((0, 0))
    world.mark_visited((1, 0))

    assert coverage_percentage(world) == 2 / 3 * 100


def test_coverage_percentage_handles_no_free_cells() -> None:
    world = World(width=2, height=2, obstacles=[RectangleObstacle(0, 0, 2, 2)])

    assert coverage_percentage(world) == 100.0
