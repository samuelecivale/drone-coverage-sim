from drone_coverage_sim.agents import Drone
from drone_coverage_sim.simulation import Simulation, make_drones
from drone_coverage_sim.world import RectangleObstacle, World


def test_simulation_records_initial_and_step_coverage() -> None:
    world = World(width=10, height=10)
    drones = [Drone(drone_id=0, position=(1, 1))]
    simulation = Simulation(world=world, drones=drones, policy="random_walk", seed=1)

    result = simulation.run(steps=5)

    assert len(result.coverage_history) == 6
    assert result.coverage_history[0] > 0
    assert result.coverage_history[-1] >= result.coverage_history[0]
    assert len(result.drones[0].trajectory) == 6


def test_frontier_policy_avoids_obstacles() -> None:
    world = World(width=6, height=6, obstacles=[RectangleObstacle(2, 1, 1, 4)])
    drone = Drone(drone_id=0, position=(1, 3))
    simulation = Simulation(world=world, drones=[drone], policy="frontier_seeking", seed=3)

    result = simulation.run(steps=8)

    assert all(world.is_free(position) for position in result.drones[0].trajectory)


def test_make_drones_creates_five_default_drones() -> None:
    drones = make_drones()

    assert len(drones) == 5
    assert [drone.drone_id for drone in drones] == [0, 1, 2, 3, 4]
