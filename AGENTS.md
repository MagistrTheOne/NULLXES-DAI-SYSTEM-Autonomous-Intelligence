# AGENTS.md — NULLXES Embodied Intelligence Layer

> Cursor / coding-agent context file. Read this fully before generating, editing,
> or scaffolding any code. This file defines scope, architecture, hard rules,
> stack, and build order. Do not deviate from the stack or violate the hard rules
> without explicit instruction in the task.

---

## 1. What this project is

NULLXES builds the **autonomous intelligence and control software** for a custom
humanoid robot. Partner **Warmcore Tech** supplies the mechanical frame/body;
**NULLXES selects the actuators and owns the entire software stack** — perception,
planning, learning-based whole-body control, and safety.

This is **civilian commercial robotics**. Target vertical: **[FILL: e.g.
eldercare assistance / retail floor ops / facility operations]**. The robot
perceives its environment, plans multi-step tasks, and performs locomotion and
dexterous manipulation in dynamic human environments, under full autonomy with a
human-supervised fallback. Deployment region: Russia (Krasnodar). Primary
operating language: Russian.

When scope is ambiguous, assume the **work-capable autonomous** interpretation
(a robot that physically does tasks), NOT a scripted reception/animatronic robot.

## 2. What this project is NOT

- Not animatronics / scripted gesture playback.
- Not a reception kiosk or a talking-head avatar on a static base.
- Not a real-time control loop written in Python (see Hard Rules).
- Not a single monolithic "AI brain." It is a layered system with three time
  scales (see Architecture).

## 3. Hardware target (fixed assumptions)

| Property | Value |
|---|---|
| Height | 170 cm |
| Mass | ≤ 65 kg |
| Form | Female, android-style body (realistic skin = Phase 2, not v1) |
| Locomotion | Bipedal (core requirement) |
| Actuators (dynamic joints) | Torque/current-controllable FOC, low-ratio QDD, backdrivable, ≥1 kHz bandwidth |
| Encoders | Dual (motor + joint) where available |
| Thermal | Per-actuator thermal sensing; continuous torque is thermally limited |
| Bus | CAN-FD or EtherCAT (never USB for control) |
| Hands | Dexterous, force/tactile feedback |
| Onboard compute | Jetson Thor-class for real-time; heavy cognition offloadable to edge/cloud |
| Integration | ROS2 (primary) + WebSocket (off-board) + Custom SDK (low-level actuator access) |
| Safety | Hardware e-stop + firmware-level torque/current/thermal limits |

If a task assumes hardware parameters not listed here, surface the assumption
explicitly rather than inventing numbers.

## 4. Architecture (8 layers, three time scales)

The system is split by control frequency. Never mix time scales in one process.

```
                          time scale        runtime
L0  HAL                   —                 abstraction over Warmcore body
L1  Whole-body control    500–2000 Hz       RL policy, EXPORTED, NOT Python, no LLM
L2  Perception / state    ~30–100 Hz        SLAM, vision, world-state
L3  VLA / skills          ~10–50 Hz         vision-language-action policy
L4  World model           async             predictive model / data-gen (Phase 2+)
L5  Cognition             ~0.1–1 Hz         planner + memory + reflection (System 2)
L6  Safety shield         all scales        action shielding between L5→L1
L7  Sim & data            offline           Isaac Lab / MuJoCo / data pipeline
```

Control flow: Perception(L2) → world state → Planner(L5) emits goals DOWN into
VLA(L3) → L3 emits action targets → **everything passes through Safety(L6)** →
whole-body controller(L1) → HAL(L0) → body. The cognitive planner NEVER speaks
directly to actuators and NEVER bypasses L6.

System 2 (L5, slow, LLM-based) reuses NULLXES's existing memory infra
(pgvector/Neon). System 1 (L1–L3, fast, learned policies) is the embodied core.

## 5. Hard rules (non-negotiable)

1. **Python is for training, orchestration, and L2–L5 only.** The real-time
   control loop (L1, kHz) is NEVER Python and NEVER contains an LLM. Policies are
   trained in Python, then EXPORTED (TorchScript / ONNX / TensorRT) and run in a
   compiled real-time process.
2. **L6 safety is never bypassed.** No code path sends a command toward the body
   without passing through `src/nullxes/safety/shield.py`. Firmware-level limits
   (torque/current/thermal) are a separate, lower tier that the software stack
   cannot override.
3. **Partner hardware lives behind the HAL.** No body-specific assumptions outside
   `src/nullxes/hal/adapters/`. A new robot body = new HAL adapter + new
   `configs/robot/<name>.yaml`, nothing else changes upstream.
4. **The simulator must use the real actuator model.** Any sim environment must
   load `control/actuator/actuator_net.py`; an idealized motor model is forbidden
   for sim-to-real work — it is the #1 cause of deployment failure.
5. **MuJoCo is a hard gate.** No policy reaches real hardware without passing
   sim-to-sim validation in MuJoCo after Isaac Lab training.
6. **Latency contours are separated by transport.** ROS2 / Custom SDK = onboard
   real-time. WebSocket = off-board (cognition, monitoring, teleop). Never route
   actuator control over a network REST/WS path.

## 6. Stack (defaults — do not substitute without reason)

**Core:** `pytorch` (primary), `numpy`, `scipy`. `jax`+`flax` only for sim
throughput (`mjx`/`brax`).

**L1 sim & RL:** `isaac-lab` (+ Isaac Sim), `mujoco`/`mjx` (sim-to-sim gate),
`rsl_rl` (massively-parallel PPO) or `skrl`. Stable-Baselines3 = prototyping only.

**L1.5 dynamics / model-based:** `pinocchio` (rigid-body dynamics, Jacobians),
`pydrake` (trajectory opt / MPC, optional), `casadi` + `proxsuite` + `osqp` (QP/MPC).

**Actuator / sim-to-real:** `pytorch` (actuator network — small MLP),
`scipy.optimize` (system-ID fitting), `pinocchio` (frame inertial params).

**L2 perception:** `transformers` + `timm` (DINOv2/SigLIP backbones), `open_clip`,
`opencv-python`, `open3d`. Heavy SLAM/localization via ROS2 (Isaac ROS / cuVSLAM /
nvblox) — call it, do not reimplement.

**L3 VLA / skills:** `lerobot` (PRIMARY — datasets, training, inference),
`transformers`, `peft` (LoRA per-morphology adaptation), `diffusers` (diffusion/
flow-matching policy heads), `accelerate`, `datasets`. Foundation base: GR00T
N1.6 or OpenVLA.

**L4 world model:** Cosmos (optional, Phase 2+).

**L5 cognition:** pgvector/Neon (memory). LangGraph as a reference pattern only,
not a hard dependency.

**Deploy:** `onnx`, `onnxruntime`, `tensorrt` → Jetson-class onboard.

**Drivers/firmware (NOT Python):** FOC on the actuator driver (moteus/ODrive-class
or custom), C/C++. CAN-FD or EtherCAT bus.

**Data:** LeRobot dataset format (primary), `zarr`/`hdf5` storage, DVC.

## 7. Repository structure

```
nullxes-embodied/
├── pyproject.toml              # uv (NOT poetry)
├── AGENTS.md                   # this file
├── configs/                    # hydra
│   ├── robot/                  # one yaml per partner body (warmcore.yaml = first)
│   ├── task/
│   └── train/
├── src/nullxes/
│   ├── hal/
│   │   ├── base.py             # unified body interface (joints, sensors, cmd)
│   │   └── adapters/           # warmcore.py, ...
│   ├── control/                # L1 — THICK (we own actuation)
│   │   ├── drivers/            # CAN-FD/EtherCAT bridge to firmware (real-time-adjacent)
│   │   ├── actuator/
│   │   │   ├── model.py        # actuator params for sim
│   │   │   ├── actuator_net.py # learned actuator dynamics (sim-to-real core)
│   │   │   └── system_id/      # identification from real logs
│   │   ├── wbc/                # whole-body RL policy wrapper
│   │   └── rt_bridge/          # exported ONNX/TensorRT artifacts (no py in loop)
│   ├── perception/             # L2
│   ├── skills/                 # L3
│   │   ├── vla/                # foundation model load/inference
│   │   ├── adapters/           # LoRA/PEFT per morphology
│   │   └── finetune.py
│   ├── world_model/            # L4 (Phase 2+)
│   ├── cognition/              # L5
│   │   ├── planner.py
│   │   ├── memory/             # pgvector/Neon client
│   │   └── goals.py
│   ├── safety/                 # L6 — sits BETWEEN cognition and control
│   │   ├── shield.py           # software second tier
│   │   ├── envelope.py         # force/vel/zone limits
│   │   └── firmware_limits.yaml# per-actuator caps flashed to driver
│   ├── sim/                    # L7
│   │   ├── isaac/
│   │   └── mujoco/             # sim-to-sim validation
│   └── common/                 # types, io, logging
├── data/
│   ├── pipelines/              # collect/convert to lerobot format
│   └── datasets/               # gitignored, DVC/zarr
├── training/                   # train_rl.py, train_vla.py
├── deploy/                     # onnx/tensorrt export, onboard runtime
├── eval/                       # sim-eval + regression suite
├── scripts/
└── tests/
```

## 8. Conventions & tooling

- Dependency manager: **uv**. Configs: **hydra**. Lint/format: **ruff**.
  Types: **mypy --strict**. Tests: **pytest**.
- Type-hint everything. Use dataclasses/pydantic for configs.
- Every new robot body = new HAL adapter + `configs/robot/<name>.yaml` only.
- Real-time-adjacent code (`control/drivers/`, `control/rt_bridge/`) must not
  import LLM/heavy-ML modules. Keep it lean.
- Commit messages: imperative, scoped (`control: add actuator net training loop`).

## 9. Build order (do NOT try to build the whole robot at once)

The failure mode for this project is an agent trying to scaffold all 8 layers in
one pass. Build in this order; each phase must be runnable and tested before the
next.

**Phase 0 — Skeleton + HAL + sim handshake (START HERE).**
- Repo scaffold per §7, `pyproject.toml` (uv), hydra config tree, ruff+mypy+pytest CI.
- `hal/base.py` interface + `hal/adapters/warmcore.py` stub (mock body).
- `configs/robot/warmcore.yaml` with the §3 hardware assumptions.
- One MuJoCo scene in `sim/mujoco/` loading the robot model; a trivial
  stand-still / PD-hold test that runs and is asserted in `tests/`.
- Goal of phase: the loop *exists*, configs load, sim runs, CI is green.
  No autonomy yet.

**Phase 1 — Actuator model + whole-body RL stand/balance.**
- `control/actuator/` system-ID pipeline + actuator_net (train on logged or
  synthetic actuator data).
- Isaac Lab env in `sim/isaac/` for whole-body balance/locomotion, RL via rsl_rl,
  using the actuator net (Hard Rule 4).
- MuJoCo sim-to-sim validation gate (Hard Rule 5).
- `safety/shield.py` + `envelope.py` with tests proving out-of-bounds commands
  are blocked (this is the L6 definition-of-done).

**Phase 2 — Perception + VLA manipulation.**
- `perception/` state estimation + vision backbones.
- `skills/vla/` load foundation VLA (GR00T N1.6 / OpenVLA) + `skills/adapters/`
  LoRA fine-tune on collected, body-specific data (LeRobot format).
- Single manipulation task end-to-end in sim.

**Phase 3 — Cognition + autonomy loop.**
- `cognition/` planner + memory (pgvector/Neon) + goal management. Planner emits
  goals into L3, through L6, into L1.
- Reflection + confidence-based escalation to human supervisor.

**Phase 4 — Deploy + onboard.**
- `deploy/` ONNX/TensorRT export, Jetson-class runtime, ROS2 integration with the
  real Warmcore body via Custom SDK.

**Phase 5+ — World model, multi-task, realistic-skin retrofit, digital-twin sync.**

## 10. Definition of done (per task)

Code + tests + (for sim work) sim-eval pass. For anything touching `control/` or
`safety/`: an explicit envelope test demonstrating the shield blocks
out-of-bounds commands. The eval regression suite in `eval/` must pass before any
change to `control/` or `safety/` merges.

## 11. Open placeholders the agent must NOT invent

- `[FILL: vertical]` — the commercial use case (eldercare/retail/facility). Drives
  task definitions and the data pipeline. If unset, ask; do not assume.
- Final actuator part numbers / exact joint torque specs — pending Warmcore
  co-design. Use §3 ranges as placeholders and flag where a real number is needed.
- KAIRA voice persona is the designated voice layer for L5 voice I/O (existing
  NULLXES asset); integrate as a provided module, do not design a new voice.

## 12. References & where to look things up

Lookup priority (this matters — the robotics stack changes monthly):

Context7 MCP (connected) — use it for live, version-correct library docs
and code examples. Prefer it over any blog or remembered API signature.
Official docs / GitHub repos listed below.
arXiv papers for method-level questions.
Blogs/forums only as a last resort — and verify any API against the installed
version. Never trust a tutorial's function signature without checking.

When citing an arXiv paper, find it by title + authors, not by trusting an
ID verbatim — IDs below are best-effort. Library APIs drift: always confirm
the signature for the installed version via Context7 or the official docs.

### Simulation & RL (L1, L7)

Isaac Lab — github.com/isaac-sim/IsaacLab, docs isaac-sim.github.io/IsaacLab
Isaac Sim — developer.nvidia.com/isaac/sim
MuJoCo — github.com/google-deepmind/mujoco, docs mujoco.readthedocs.io
MuJoCo Menagerie — github.com/google-deepmind/mujoco_menagerie
MuJoCo Playground — github.com/google-deepmind/mujoco_playground
rsl_rl — github.com/leggedrobotics/rsl_rl
skrl — github.com/Toni-SM/skrl, docs skrl.readthedocs.io
Genesis — github.com/Genesis-Embodied-AI/Genesis
ManiSkill — github.com/haosulab/ManiSkill

### Dynamics & model-based control (L1.5)

Pinocchio — github.com/stack-of-tasks/pinocchio, docs stack-of-tasks.github.io/pinocchio
Drake — drake.mit.edu
CasADi — web.casadi.org
OSQP — osqp.org  |  ProxSuite — github.com/Simple-Robotics/proxsuite

### VLA / robot learning (L3)

LeRobot — github.com/huggingface/lerobot, docs huggingface.co/docs/lerobot
OpenVLA — github.com/openvla/openvla, openvla.github.io
NVIDIA Isaac GR00T — github.com/NVIDIA/Isaac-GR00T
Physical Intelligence openpi (π0/π0.6) — github.com/Physical-Intelligence/openpi
HF transformers / peft / diffusers / accelerate — huggingface.co/docs

### Perception & middleware (L2, L0)

ROS 2 — docs.ros.org (target a current distro: Jazzy/Humble)
Isaac ROS (cuVSLAM, nvblox, FoundationStereo) — nvidia-isaac-ros.github.io
DINOv2 — github.com/facebookresearch/dinov2
timm — huggingface.co/docs/timm  |  Open3D — open3d.org

### Deploy (onboard)

ONNX — onnx.ai  |  ONNX Runtime — onnxruntime.ai
TensorRT — developer.nvidia.com/tensorrt
Jetson / Jetson Thor — developer.nvidia.com/embedded

### Actuator drivers / firmware (NOT Python)

moteus (mjbots) — github.com/mjbots/moteus
ODrive — docs.odriverobotics.com

### Datasets

Open X-Embodiment — robotics-transformer-x.github.io
DROID — droid-dataset.github.io

### Tooling

uv — docs.astral.sh/uv  |  Hydra — hydra.cc
ruff — docs.astral.sh/ruff  |  pytest — docs.pytest.org

### Foundational textbooks (free, canonical)

Tedrake, Underactuated Robotics — underactuated.mit.edu (legged dynamics, the core L1 reference)
Tedrake, Robotic Manipulation — manipulation.mit.edu
Lynch & Park, Modern Robotics — modernrobotics.northwestern.edu
Thrun/Burgard/Fox, Probabilistic Robotics (SLAM, state estimation)
Sutton & Barto, Reinforcement Learning: An Introduction — incompleteideas.net/book/the-book.html
LaValle, Planning Algorithms — lavalle.pl/planning

### Key papers (find by title; IDs best-effort)

Hwangbo et al., "Learning agile and dynamic motor skills for legged robots,"
Science Robotics 2019 — the actuator-network paper; read before writing
control/actuator/.
Kumar et al., "RMA: Rapid Motor Adaptation for Legged Robots," 2021 (arXiv 2107.04034)
Chi et al., "Diffusion Policy," 2023 (arXiv 2303.04137)
Kim et al., "OpenVLA," 2024 (arXiv 2406.09246)
Black et al. (Physical Intelligence), "π0," 2024 (arXiv 2410.24164); "π0.6," 2025 (arXiv 2511.14759)
NVIDIA, "GR00T N1," 2025 (arXiv 2503.14734)
NVIDIA, "Cosmos World Foundation Model Platform," 2025 (arXiv 2501.03575)
He et al., "ASAP: Aligning Simulation and Real-World Physics," 2025 (arXiv 2502.01143)
He et al., "HOVER: Versatile Neural Whole-Body Controller," ICRA 2025
For current SOTA, search arXiv cs.RO + Hugging Face Papers; the field moves
fast — treat anything older than ~12 months as a baseline, not the frontier.
