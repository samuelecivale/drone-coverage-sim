from __future__ import annotations

import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "drone_coverage_sim_mpl"))

import matplotlib
import numpy as np

from drone_coverage_sim.simulation import SimulationResult

matplotlib.use("Agg")

import matplotlib.pyplot as plt

HEADING_ARROW_STRIDE = 15
HEADING_ARROW_LENGTH = 1.5


def plot_world(result: SimulationResult, output_path: str | Path) -> None:
    world = result.world
    image = np.zeros((world.grid_height, world.grid_width, 3), dtype=float)
    image[:, :] = [1.0, 1.0, 1.0]
    image[world.visited] = [0.72, 0.88, 1.0]
    image[world.obstacle_mask] = [0.12, 0.12, 0.12]

    figure, axis = plt.subplots(figsize=(8, 8))
    axis.imshow(image, origin="upper", extent=[0, world.width, world.height, 0])

    for drone in result.drones:
        xs = [position[0] for position in drone.trajectory]
        ys = [position[1] for position in drone.trajectory]
        axis.plot(xs, ys, linewidth=1.2, label=f"Drone {drone.drone_id}")
        axis.scatter(xs[-1], ys[-1], s=30)

        sampled_x = xs[::HEADING_ARROW_STRIDE]
        sampled_y = ys[::HEADING_ARROW_STRIDE]
        sampled_theta = drone.heading_history[::HEADING_ARROW_STRIDE]
        arrow_dx = [HEADING_ARROW_LENGTH * np.cos(theta) for theta in sampled_theta]
        arrow_dy = [HEADING_ARROW_LENGTH * np.sin(theta) for theta in sampled_theta]
        axis.quiver(
            sampled_x, sampled_y, arrow_dx, arrow_dy,
            angles="xy", scale_units="xy", scale=1, width=0.003, color="black",
        )

    axis.set_title("Drone trajectories, headings and visited cells")
    axis.set_xlim(0, world.width)
    axis.set_ylim(world.height, 0)
    axis.set_xlabel("x")
    axis.set_ylabel("y")
    axis.legend(loc="upper right", fontsize="small")
    figure.tight_layout()
    _save_figure(figure, output_path)


def plot_coverage(coverage_history: list[float], output_path: str | Path) -> None:
    figure, axis = plt.subplots(figsize=(8, 4))
    axis.plot(range(len(coverage_history)), coverage_history, color="#20639b", linewidth=2)
    axis.set_title("Coverage over time")
    axis.set_xlabel("step")
    axis.set_ylabel("coverage (%)")
    axis.set_ylim(0, 100)
    axis.grid(True, alpha=0.3)
    figure.tight_layout()
    _save_figure(figure, output_path)


def save_plots(result: SimulationResult, output_dir: str | Path = "outputs") -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_world(result, output_dir / "trajectories_and_visited.png")
    plot_coverage(result.coverage_history, output_dir / "coverage_over_time.png")


def _save_figure(figure: plt.Figure, output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
