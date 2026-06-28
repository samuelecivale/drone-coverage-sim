# Project instructions for Codex

This is a small Python project for testing AI coding agents.

Goal:
Build a simple 2D multi-drone coverage simulator.

Technical rules:
- Use Python 3.11+.
- Keep code simple and readable.
- Use numpy, matplotlib, pytest, and optionally streamlit.
- Prefer small functions with type hints.
- Do not overengineer.
- Do not rewrite the whole project unless explicitly asked.
- Before large edits, explain the plan.
- After code changes, run pytest.
- If tests fail, fix them before finishing.

Project idea:
- A 2D grid world.
- Multiple drones moving in the world.
- Obstacles.
- Coverage metric: percentage of visited cells.
- Two policies:
  - random_walk
  - frontier_seeking
- Plots:
  - drone trajectories
  - visited cells
  - coverage over time
