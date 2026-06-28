import math
import random

from drone_coverage_sim.agents import Drone, UnicycleConfig
from drone_coverage_sim.policies import (
    apply_separation,
    coverage_unicycle_policy,
    go_to_target_unicycle,
    nearest_unvisited_cell,
)
from drone_coverage_sim.world import World


def test_go_to_target_drives_straight_when_already_facing_target() -> None:
    config = UnicycleConfig(max_speed=2.0, max_angular_speed=1.0, target_tolerance=0.1)
    drone = Drone(drone_id=0, x=0.0, y=0.0, theta=0.0)

    v, omega = go_to_target_unicycle(drone, target=(10.0, 0.0), config=config)

    assert math.isclose(v, config.max_speed)
    assert math.isclose(omega, 0.0, abs_tol=1e-9)


def test_go_to_target_slows_down_when_heading_error_is_large() -> None:
    config = UnicycleConfig(max_speed=2.0, max_angular_speed=1.0, target_tolerance=0.1)
    drone = Drone(drone_id=0, x=0.0, y=0.0, theta=0.0)

    # Target directly behind the robot: heading error is pi, so v should drop to 0.
    v, omega = go_to_target_unicycle(drone, target=(-10.0, 0.0), config=config)

    assert math.isclose(v, 0.0, abs_tol=1e-9)
    assert omega != 0.0


def test_go_to_target_clamps_omega_to_max_angular_speed() -> None:
    config = UnicycleConfig(max_speed=2.0, max_angular_speed=0.2, target_tolerance=0.1, heading_gain=5.0)
    drone = Drone(drone_id=0, x=0.0, y=0.0, theta=0.0)

    _, omega = go_to_target_unicycle(drone, target=(0.0, 10.0), config=config)

    assert abs(omega) <= config.max_angular_speed + 1e-9


def test_go_to_target_returns_zero_within_tolerance() -> None:
    config = UnicycleConfig(target_tolerance=1.0)
    drone = Drone(drone_id=0, x=0.0, y=0.0, theta=0.0)

    v, omega = go_to_target_unicycle(drone, target=(0.5, 0.0), config=config)

    assert v == 0.0
    assert omega == 0.0


def test_nearest_unvisited_cell_finds_closest_gap() -> None:
    world = World(width=5, height=1, cell_size=1.0)
    for col in range(4):
        world.visited[0, col] = True

    assert nearest_unvisited_cell((0, 0), world) == (4, 0)


def test_nearest_unvisited_cell_returns_none_when_fully_covered() -> None:
    world = World(width=2, height=1, cell_size=1.0)
    world.visited[:, :] = True

    assert nearest_unvisited_cell((0, 0), world) is None


def test_coverage_unicycle_policy_picks_and_drives_toward_a_target() -> None:
    world = World(width=20, height=20, cell_size=1.0)
    drone = Drone(drone_id=0, x=10.0, y=10.0, theta=0.0)
    config = UnicycleConfig(random_target_probability=0.0)

    v, omega = coverage_unicycle_policy(drone, world, [drone], random.Random(0), config)

    assert drone.target is not None
    assert 0.0 <= v <= config.max_speed
    assert abs(omega) <= config.max_angular_speed


def test_apply_separation_steers_away_from_a_close_neighbor() -> None:
    config = UnicycleConfig(min_inter_robot_distance=3.0, max_speed=2.0, max_angular_speed=1.0)
    robot = Drone(drone_id=0, x=0.0, y=0.0, theta=0.0)
    neighbor = Drone(drone_id=1, x=1.0, y=0.0, theta=0.0)

    v, omega = apply_separation(robot, [robot, neighbor], v=2.0, omega=0.0, config=config)

    # The neighbor is to the right (+x); pushing away means a non-zero
    # turn and a reduced speed compared to the un-corrected command.
    assert omega != 0.0
    assert v < 2.0


def test_apply_separation_is_a_no_op_when_robots_are_far_apart() -> None:
    config = UnicycleConfig(min_inter_robot_distance=3.0)
    robot = Drone(drone_id=0, x=0.0, y=0.0, theta=0.0)
    neighbor = Drone(drone_id=1, x=50.0, y=50.0, theta=0.0)

    v, omega = apply_separation(robot, [robot, neighbor], v=2.0, omega=0.3, config=config)

    assert v == 2.0
    assert omega == 0.3
