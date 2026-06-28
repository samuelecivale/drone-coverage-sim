# Claude project instructions

This is a small experimental robotics/simulation project.

The purpose is to test Claude Code and Codex inside VS Code.

Main goal:
Create a clean 2D multi-drone coverage simulator.

Expected architecture:
- world.py: grid world, obstacles, visited cells
- agents.py: drone state and motion
- policies.py: movement policies
- metrics.py: coverage and connectivity metrics
- simulation.py: simulation loop
- plotting.py: plots
- app.py: optional Streamlit dashboard
- tests/: pytest tests

Workflow:
- First inspect the codebase.
- Propose a concise implementation plan.
- Make incremental edits.
- Keep the code understandable for a robotics master's student.
- Avoid unnecessary abstractions.
- Run tests after important changes.
