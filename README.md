# NULLXES Embodied Intelligence

Autonomous intelligence and control software for the NULLXES humanoid robot.

See [AGENTS.md](AGENTS.md) for architecture, hard rules, and build order.

## Phase 0 scope

- HAL interface (`BodyHAL`) with Warmcore sim adapter
- Hydra configs for robot body and PD-hold task
- MuJoCo Menagerie (Unitree H1) kinematic placeholder + stand-still PD-hold test
- CI: ruff, mypy, pytest

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python ≥3.11.

```bash
# Clone with submodules (required for sim tests)
git clone --recurse-submodules https://github.com/MagistrTheOne/NULLXES-DAI-SYSTEM-Autonomous-Intelligence.git
cd NULLXES-DAI-SYSTEM-Autonomous-Intelligence

# Or init submodules after clone
git submodule update --init --recursive

# Install dependencies
uv sync --extra dev
```

## Run tests (CI is the primary validation gate)

```bash
uv run pytest -m "not sim"   # unit tests
uv run pytest -m sim         # MuJoCo PD-hold (headless: MUJOCO_GL=egl)
```

## Run PD-hold manually

```bash
uv run python scripts/run_pd_hold.py
```

## MuJoCo model

Phase 0 uses [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)
`unitree_h1` as a kinematic placeholder until Warmcore MJCF is available.
Joint mapping is defined in `configs/robot/warmcore.yaml`.
