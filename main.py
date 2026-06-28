from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from drone_coverage_sim.plotting import save_plots
from drone_coverage_sim.simulation import Simulation, make_drones
from drone_coverage_sim.world import World, default_obstacles


def main() -> None:
    world = World(width=100, height=100, obstacles=default_obstacles())
    drones = make_drones()
    simulation = Simulation(world=world, drones=drones, policy="frontier_seeking", seed=7)
    result = simulation.run(steps=250)
    save_plots(result, output_dir="outputs")

    final_coverage = result.coverage_history[-1]
    print(f"Final coverage: {final_coverage:.2f}%")
    print("Saved plots to outputs/")


if __name__ == "__main__":
    main()
