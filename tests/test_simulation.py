from drone_coverage_sim.agents import Drone, UnicycleConfig
from drone_coverage_sim.simulation import Simulation, make_drones
from drone_coverage_sim.world import RectangleObstacle, World


def test_simulation_records_initial_and_step_coverage() -> None:
    world = World(width=20, height=20, cell_size=1.0)
    drones = [Drone(drone_id=0, x=2.0, y=2.0, theta=0.0)]
    simulation = Simulation(world=world, drones=drones, policy="frontier_seeking", seed=1)

    result = simulation.run(steps=5)

    assert len(result.coverage_history) == 6
    assert len(result.min_distance_history) == 6
    assert result.coverage_history[0] > 0


def test_coverage_increases_over_time_in_an_obstacle_free_world() -> None:
    world = World(width=30, height=30, cell_size=1.0)
    drones = [Drone(drone_id=0, x=2.0, y=2.0, theta=0.3)]
    simulation = Simulation(world=world, drones=drones, policy="frontier_seeking", seed=4)

    result = simulation.run(steps=120)

    assert result.coverage_history[-1] > result.coverage_history[0]
    assert all(
        later >= earlier
        for earlier, later in zip(result.coverage_history, result.coverage_history[1:])
    )


def test_make_drones_creates_five_default_drones() -> None:
    drones = make_drones()

    assert len(drones) == 5
    assert [drone.drone_id for drone in drones] == [0, 1, 2, 3, 4]


def test_same_seed_gives_identical_coverage_history() -> None:
    def make_simulation() -> Simulation:
        world = World(width=15, height=15, cell_size=1.0, obstacles=[RectangleObstacle(6, 6, 3, 3)])
        drones = [Drone(drone_id=i, x=float(i + 1), y=float(i + 1), theta=0.0) for i in range(3)]
        return Simulation(world=world, drones=drones, policy="frontier_seeking", seed=42)

    first = make_simulation().run(steps=30)
    second = make_simulation().run(steps=30)

    assert first.coverage_history == second.coverage_history
    assert first.rejected_moves == second.rejected_moves


def test_obstacle_collision_is_rejected_and_counted() -> None:
    world = World(width=10, height=10, cell_size=1.0, obstacles=[RectangleObstacle(5, 0, 1, 10)])
    drone = Drone(drone_id=0, x=4.0, y=5.0, theta=0.0)
    config = UnicycleConfig(dt=1.0)

    def drive_into_wall(robot, world, robots, rng, config):
        return 1.5, 0.0

    simulation = Simulation(world=world, drones=[drone], policy=drive_into_wall, config=config, seed=0)
    simulation.step()

    assert simulation.rejected_moves == 1
    assert drone.x == 4.0
    assert drone.theta != 0.0


def test_get_policy_rejects_unknown_name() -> None:
    import pytest

    with pytest.raises(ValueError):
        Simulation(
            world=World(width=4, height=4, cell_size=1.0),
            drones=[Drone(drone_id=0, x=1.0, y=1.0, theta=0.0)],
            policy="not_a_real_policy",
        )
