from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from drone_coverage_sim.agents import UnicycleConfig
from drone_coverage_sim.metrics import average_speed, path_length
from drone_coverage_sim.plotting import save_plots
from drone_coverage_sim.simulation import Simulation, make_drones
from drone_coverage_sim.world import World, default_obstacles


def main() -> None:
    world = World(width=100.0, height=100.0, cell_size=2.0, obstacles=default_obstacles())
    drones = make_drones()
    config = UnicycleConfig(dt=0.5, max_speed=3.0, max_angular_speed=2.0, sensor_radius=2.0)
    simulation = Simulation(world=world, drones=drones, policy="frontier_seeking", config=config, seed=7)
    result = simulation.run(steps=600)
    save_plots(result, output_dir="outputs")

    final_coverage = result.coverage_history[-1]
    min_distance = min(result.min_distance_history)
    avg_speed = sum(average_speed(drone, config.dt) for drone in drones) / len(drones)
    total_path = sum(path_length(drone) for drone in drones)

    print(f"Final coverage: {final_coverage:.2f}%")
    print(f"Total path length across drones: {total_path:.1f} m")
    print(f"Average drone speed: {avg_speed:.2f} m/s")
    print(f"Minimum inter-drone distance observed: {min_distance:.2f} m")
    print(f"Rejected moves (obstacle/boundary): {result.rejected_moves}")
    print("Saved plots to outputs/")


if __name__ == "__main__":
    main()
