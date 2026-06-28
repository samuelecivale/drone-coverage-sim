import math

from drone_coverage_sim.agents import Drone
from drone_coverage_sim.metrics import (
    average_speed,
    coverage_percentage,
    minimum_pairwise_distance,
    path_length,
)
from drone_coverage_sim.world import RectangleObstacle, World


def test_coverage_percentage_uses_free_cells_only() -> None:
    world = World(width=2, height=2, cell_size=1.0, obstacles=[RectangleObstacle(1, 1, 1, 1)])

    world.mark_visited(0.5, 0.5)
    world.mark_visited(1.5, 0.5)

    assert coverage_percentage(world) == 2 / 3 * 100


def test_coverage_percentage_handles_no_free_cells() -> None:
    world = World(width=2, height=2, cell_size=1.0, obstacles=[RectangleObstacle(0, 0, 2, 2)])

    assert coverage_percentage(world) == 100.0


def test_path_length_sums_segment_distances() -> None:
    drone = Drone(drone_id=0, x=0.0, y=0.0, theta=0.0)
    drone.apply(x=3.0, y=0.0, theta=0.0, v=3.0, omega=0.0)
    drone.apply(x=3.0, y=4.0, theta=0.0, v=4.0, omega=0.0)

    assert math.isclose(path_length(drone), 7.0)


def test_average_speed_divides_path_length_by_elapsed_time() -> None:
    drone = Drone(drone_id=0, x=0.0, y=0.0, theta=0.0)
    drone.apply(x=2.0, y=0.0, theta=0.0, v=2.0, omega=0.0)

    assert math.isclose(average_speed(drone, dt=1.0), 2.0)


def test_average_speed_is_zero_without_movement() -> None:
    drone = Drone(drone_id=0, x=0.0, y=0.0, theta=0.0)

    assert average_speed(drone, dt=1.0) == 0.0


def test_minimum_pairwise_distance_finds_closest_pair() -> None:
    robots = [
        Drone(drone_id=0, x=0.0, y=0.0, theta=0.0),
        Drone(drone_id=1, x=3.0, y=4.0, theta=0.0),
        Drone(drone_id=2, x=0.0, y=1.0, theta=0.0),
    ]

    assert minimum_pairwise_distance(robots) == 1.0


def test_minimum_pairwise_distance_is_infinite_for_a_single_robot() -> None:
    robots = [Drone(drone_id=0, x=0.0, y=0.0, theta=0.0)]

    assert minimum_pairwise_distance(robots) == float("inf")
