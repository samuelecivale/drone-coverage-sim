# drone-coverage-sim

A small 2D multi-drone coverage simulator built to experiment with Claude Code and Codex
inside VS Code. Robots follow continuous unicycle dynamics (not grid teleportation) and
explore a bounded world with rectangular obstacles, while a grid is used underneath to
track which area has been covered.

## Model

Each drone is a unicycle robot with continuous state `(x, y, theta)` and controls `(v, omega)`:

```
x_dot     = v * cos(theta)
y_dot     = v * sin(theta)
theta_dot = omega
```

State is advanced with simple Euler integration at a fixed `dt`. A proportional
go-to-goal controller picks `v`/`omega` toward a target point, slowing down when the
heading error is large and clamping both to configured limits.

Coverage is tracked on a grid (`cell_size` controls resolution): a drone marks the cells
within its sensor radius as visited as it moves. Movement that would land inside an
obstacle or outside the world bounds is rejected (the drone turns in place instead) and
counted. A simple repulsive correction nudges drones away from each other when they get
closer than a minimum distance — there's no centralized coordination or consensus, just a
local control correction per robot.

## Project layout

- `src/drone_coverage_sim/world.py` — continuous world, rectangular obstacles, coverage grid
- `src/drone_coverage_sim/agents.py` — unicycle robot state, integration, `UnicycleConfig`
- `src/drone_coverage_sim/policies.py` — go-to-target controller, frontier/random target
  selection, inter-robot separation
- `src/drone_coverage_sim/simulation.py` — simulation loop, metrics collection
- `src/drone_coverage_sim/metrics.py` — coverage %, path length, average speed, min distance
- `src/drone_coverage_sim/plotting.py` — trajectories, headings, obstacles, coverage curve
- `main.py` — runnable demo
- `app.py` — optional Streamlit dashboard
- `tests/` — pytest suite

## Setup

Requires Python 3.11+.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Running

```bash
python main.py
```

Runs a default scenario (5 drones, 4 obstacles, `frontier_seeking` policy) and saves plots
to `outputs/`:

- `outputs/trajectories_and_visited.png` — drone paths, headings, obstacles, visited cells
- `outputs/coverage_over_time.png` — coverage percentage over time

It also prints final coverage, total path length, average speed, minimum inter-drone
distance observed, and the number of rejected (obstacle/boundary) moves.

Optional dashboard:

```bash
streamlit run app.py
```

## Policies

- `frontier_seeking` — drives toward the nearest unvisited cell one grid hop at a time,
  occasionally picking a random adjacent cell instead to avoid getting stuck.
- `random_walk` — continuously drives to random adjacent free cells (replaces the old
  cell-teleporting random walk; randomness only picks *where to go*, never moves the
  drone directly).

## Tests

```bash
python -m pytest
python -m ruff check .
```

## Known limitations

- Target waypoints are single grid hops, not full path planning — usually enough to avoid
  obstacles but not guaranteed for very thin obstacles relative to `cell_size`.
- Inter-drone separation is a soft correction, not a hard distance constraint.
- Collision checks only test the endpoint of a step, not a continuous sweep — a very large
  `max_speed * dt` could in theory skip over a thin obstacle.
