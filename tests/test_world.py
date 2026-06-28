from drone_coverage_sim.world import RectangleObstacle, World


def test_obstacle_blocks_continuous_points_inside_its_rectangle() -> None:
    world = World(width=10, height=8, cell_size=1.0, obstacles=[RectangleObstacle(2, 1, 3, 4)])

    assert world.is_obstacle_point(3.0, 2.0)
    assert not world.is_obstacle_point(5.5, 4.0)
    assert not world.is_obstacle_point(0.5, 0.5)


def test_is_point_free_checks_bounds_and_obstacles() -> None:
    world = World(width=10, height=10, cell_size=1.0)

    assert world.is_point_free(5.0, 5.0)
    assert not world.is_point_free(-1.0, 5.0)
    assert not world.is_point_free(5.0, 10.0)


def test_cell_index_and_cell_center_round_trip() -> None:
    world = World(width=10, height=10, cell_size=2.0)

    cell = world.cell_index(5.0, 5.0)
    assert cell == (2, 2)
    assert world.cell_center(cell) == (5.0, 5.0)


def test_mark_visited_only_marks_free_points() -> None:
    world = World(width=5, height=5, cell_size=1.0, obstacles=[RectangleObstacle(2, 2, 1, 1)])

    world.mark_visited(1.5, 1.5)
    world.mark_visited(2.5, 2.5)

    assert world.visited[1, 1]
    assert not world.visited[2, 2]


def test_mark_visited_with_radius_covers_nearby_cells() -> None:
    world = World(width=10, height=10, cell_size=1.0)

    world.mark_visited(5.0, 5.0, radius=1.5)

    assert world.visited[5, 5]
    assert world.visited[5, 4]
    assert world.visited[4, 5]
    assert not world.visited[0, 0]


def test_grid_neighbors_exclude_obstacles_and_bounds() -> None:
    world = World(width=4, height=4, cell_size=1.0, obstacles=[RectangleObstacle(1, 0, 1, 1)])

    assert set(world.grid_neighbors((0, 0))) == {(0, 1)}
