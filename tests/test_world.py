from drone_coverage_sim.world import RectangleObstacle, World


def test_world_marks_rectangular_obstacles() -> None:
    world = World(width=10, height=8, obstacles=[RectangleObstacle(2, 1, 3, 4)])

    assert world.is_obstacle((2, 1))
    assert world.is_obstacle((4, 4))
    assert not world.is_obstacle((5, 4))
    assert not world.is_obstacle((1, 1))


def test_neighbors_exclude_obstacles_and_bounds() -> None:
    world = World(width=4, height=4, obstacles=[RectangleObstacle(1, 0, 1, 1)])

    assert set(world.neighbors((0, 0))) == {(0, 1)}


def test_mark_visited_only_marks_free_cells() -> None:
    world = World(width=5, height=5, obstacles=[RectangleObstacle(2, 2, 1, 1)])

    world.mark_visited((1, 1))
    world.mark_visited((2, 2))

    assert world.visited[1, 1]
    assert not world.visited[2, 2]
