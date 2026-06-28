import math

from drone_coverage_sim.agents import Drone, normalize_angle


def test_integrate_moves_forward_along_current_heading() -> None:
    drone = Drone(drone_id=0, x=0.0, y=0.0, theta=0.0)

    next_x, next_y, next_theta = drone.integrate(v=2.0, omega=0.0, dt=1.0)

    assert next_x == 2.0
    assert math.isclose(next_y, 0.0, abs_tol=1e-9)
    assert next_theta == 0.0


def test_integrate_turns_without_moving_when_speed_is_zero() -> None:
    drone = Drone(drone_id=0, x=1.0, y=1.0, theta=0.0)

    next_x, next_y, next_theta = drone.integrate(v=0.0, omega=1.0, dt=1.0)

    assert next_x == 1.0
    assert next_y == 1.0
    assert math.isclose(next_theta, 1.0, abs_tol=1e-9)


def test_normalize_angle_wraps_into_minus_pi_to_pi() -> None:
    assert math.isclose(normalize_angle(3 * math.pi), math.pi, abs_tol=1e-9)
    assert math.isclose(abs(normalize_angle(-3 * math.pi)), math.pi, abs_tol=1e-9)
    assert math.isclose(normalize_angle(0.5), 0.5, abs_tol=1e-9)


def test_apply_updates_state_and_appends_history() -> None:
    drone = Drone(drone_id=0, x=0.0, y=0.0, theta=0.0)

    drone.apply(x=1.0, y=2.0, theta=0.3, v=1.5, omega=0.1)

    assert drone.position == (1.0, 2.0)
    assert drone.theta == 0.3
    assert drone.trajectory == [(0.0, 0.0), (1.0, 2.0)]
    assert drone.speed_history == [0.0, 1.5]
    assert drone.heading_history == [0.0, 0.3]
