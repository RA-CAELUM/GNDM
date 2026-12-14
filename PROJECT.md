# Project: GNDM General Soldier Policy & Combat Obstacle Course

## Architecture

The project transforms the GNDM Unitree G1 MuJoCo simulation from cheat-force object manipulation (`qfrc_applied` / `xfrc_applied` with 8–10 cm contactless hand waving) into a 100% physically grounded **General Soldier Policy** evaluated on a dedicated **Combat Obstacle Course**, with headless telemetry verification and visually verified process GIFs embedded in `README.md`.

### System Layers
1. **Physics & Simulation Layer (`sim/mjcf/`, `sim/runners/`)**
   - **MJCF Scene Generation (`sim/mjcf/generate_scenes.py`)**: Generates `paintball_flat.xml`, `paintball_two_level.xml`, and the new `combat_obstacle_course.xml` containing hand-pushable hinged doors (`door_hand_*`), pure-contact foot-kicked breaching doors (`door_kick_*`), movable crates (`movable_crate_*`), hurdles, 2-tier climb crates, stairs/ramps, combat targets, and named waypoint `site`s.
   - **Robot Composition & Collision Geometry (`sim/runners/run_paintball_sim.py`)**: Composes G1 (`thirdparty/GR00T-WholeBodyControl/.../g1_29dof_with_hand.xml`, unmodified) with M4A1 rifle, Inspire hands, **primitive palm/knuckle collision geoms** on `left_wrist_yaw_link` & `right_wrist_yaw_link`, and **toe/instep kick collision geoms** on `left_ankle_roll_link` & `right_ankle_roll_link`. Strictly prohibits all `qfrc_applied` and `xfrc_applied` (zero recoil wrench, `--no-band` default for autonomous/eval runs).
   - **Headless Runtime & Telemetry (`sim/runners/run_paintball_sim.py`, `sim/telemetry.py`)**: Unifies policy routing (`StairPolicyRouter`), physical manipulation (`OffhandManipulator`), projectiles (`BulletSystem`), and per-step MuJoCo contact/force telemetry (`qfrc_applied`, `xfrc_applied`, `mj_contactForce` on hand↔door, foot↔door, hand↔crate) for both interactive GLFW and `--headless` / EGL evaluation.

2. **Policy & Training Layer (`training/`, `policies/`)**
   - **Training (`training/gndm_train/`)**: `mjlab` / MuJoCo-Warp RL tasks running in `.venv_train` (`LD_LIBRARY_PATH=""`) on RTX 5070 (8 GiB VRAM) to train/fine-tune General Soldier skills (combat locomotion/aiming, athletic hurdle/crate traversal, physical foot-kick door breaching, physical hand door-pushing) and export ONNX checkpoints + training progression artifacts.
   - **Runtime Control (`policies/`)**:
     - `policies/stair_policy_router.py`: 500 Hz / 50 Hz multi-skill policy router supporting `COMBAT` (`gndm_unified`), `GENERAL` (`gndm_athletic`), physical `KICK` skill (or unified General Soldier ONNX), `STAIR`, and `SONIC`.
     - `policies/offhand_manipulator.py`: Pure-contact IK/compliance manipulation controller (zero `qfrc_applied`, zero `xfrc_applied`, zero contactless standoff; presses palm/limb physically into door push-zone / crate face).
     - `policies/general_soldier.py` + `sim/runners/run_soldier_course.py`: Autonomous General Soldier Policy executive navigating the Combat Obstacle Course end-to-end across all stages.

3. **Verification & Media Layer (`tests/`, `sim/runners/capture_gifs.py`, `docs/assets/gifs/`, `README.md`)**
   - **Headless EGL GIF Pipeline (`sim/runners/capture_gifs.py`)**: Uses `.venv_sim` (`LD_LIBRARY_PATH="" MUJOCO_GL=egl`) + `mujoco.Renderer` + `BulletSystem` + `PIL`/`ffmpeg` to capture GIFs of training progression, full course traversal, close-up hand door-pushing, close-up foot door-kicking, and combat operations.
   - **Opaque-Box E2E Test Suite (`tests/`, `TEST_INFRA.md`, `TEST_READY.md`)**: Requirement-driven 4-tier test suite verifying zero cheat forces, non-zero hand/foot contact telemetry, full course completion, no regression on existing workflows, GIF/README completeness, and R5 `thirdparty/` + `.venv_sim` immutability.

---

## Feature Inventory

Every feature from the Phase 0 Survey and `ORIGINAL_REQUEST.md` is assigned below:

| # | Feature | Description | Milestone | Source |
|---|---------|-------------|-----------|--------|
| F1 | Zero Cheat Forces Enforcement | Remove all `qfrc_applied` (doors) and `xfrc_applied` (crates, rifle/torso recoil) in GNDM code; disable `elastic_band` (`--no-band`) in autonomous/eval runs; enforce step-level `qfrc_applied == 0` and `xfrc_applied == 0`. | M1 | R1, AC1, Survey 1–3 |
| F2 | Physical Hand & Foot Collision Geometry | Add physical primitive palm/knuckle colliders on `left/right_wrist_yaw_link` (restoring hand collision in `--rifle` mode) and toe/instep kick colliders on `left/right_ankle_roll_link` without modifying `thirdparty/`. | M1 | R1, AC2, AC3, Survey 1–3 |
| F3 | Physical Hand-Pushed Door & Crate Manipulation | Remove `8–10 cm` contactless standoff in `OffhandManipulator`; command palm contact directly into door push-zone / crate face synchronized with body drive so real palm contact opens doors and slides crates. | M1 | R1, AC2, Survey 1–3 |
| F4 | Unified Headless Policy/Telemetry Runtime | Decouple `StairPolicyRouter`, `OffhandManipulator`, and `BulletSystem` from GUI-only `if use_gameplay_viewer:` in `run_paintball_sim.py`; add structured telemetry recorder (`qfrc_applied`, `xfrc_applied`, hand/foot contact forces, joint/door angles, fall detection). | M1 | AC1–AC5, Survey 3 |
| F5 | Physical Kick-Breach Door & Collidable Door/Obstacle Assets | Upgrade `generate_scenes.py` door handles/pushplates (`contype=1 conaffinity=1`), tune hand-door damping/friction, and add `add_kick_door` with collidable steel kickplate and pure-contact latch/detent/breakaway physics requiring genuine foot-kick impact to breach open. | M2 | R1, R3, AC3, Survey 1, 3 |
| F6 | Combat Obstacle Course MJCF (`combat_obstacle_course.xml`) | Build dedicated sequential combat obstacle course scene via `generate_scenes.py` with stage waypoint `site`s: (1) Combat Start/Targets, (2) Hand-Pushed Door, (3) Hurdle + 2-Tier Climb Crate + Movable Crate, (4) Foot-Kicked Breaching Door, (5) Stairs/Ramp + Elevated Combat Finish. Preserve `paintball_flat.xml` & `paintball_two_level.xml`. | M2 | R3, AC4, AC5, Survey 1, 3 |
| F7 | General Soldier Policy Training & Checkpoints (`mjlab`) | Train/fine-tune General Soldier Policy skills in `training/gndm_train/` (`.venv_train`, RTX 5070) covering physical door-pushing, physical foot-kick breaching, athletic obstacle traversal, and combat operations; log training progression and export ONNX checkpoint(s) to `policies/checkpoints/`. | M3 | R2, R4, AC4, Survey 2 |
| F8 | General Soldier Policy Integration & Autonomous Course Runner | Integrate General Soldier Policy into `policies/stair_policy_router.py` + `policies/general_soldier.py` + `sim/runners/run_soldier_course.py` to complete the entire obstacle course autonomously without falling or stalling, preserving existing `paintball-*` / `gr00t-*` combat workflows. | M3 | R2, R3, AC4, AC5, Survey 2, 3 |
| F9 | Process GIF Capture Pipeline & Visual Verification | Create `sim/runners/capture_gifs.py` (`.venv_sim`, `MUJOCO_GL=egl`) to capture GIFs of training progression, full obstacle course, hand door-pushing close-up, foot door-kicking close-up, and combat operations in `docs/assets/gifs/`; extract PNG keyframes and visually verify genuine contact. | M4 | R4, AC6, Survey 2, 3 |
| F10 | README Documentation & Embedded GIFs | Update `README.md` with General Soldier Policy overview, Combat Obstacle Course layout, zero-cheat physical contact verification instructions, and embedded process GIFs. | M4 | R4, AC6, Survey 3 |
| F11 | E2E Verification, Adversarial Hardening & R5 Compliance | Pass 100% of E2E Testing Track (Tiers 1–4), run Tier 5 adversarial coverage hardening, verify zero regression on existing combat workflows, and verify `thirdparty/GR00T-WholeBodyControl`, `thirdparty/unitree_ros`, and `.venv_sim` are completely unmodified. | M5 | R5, AC1–AC7, Survey 1–3 |

---

## Milestones

| # | Name | Scope | Dependencies | Status |
|---|------|-------|-------------|--------|
| M1 | Physical Manipulation & Zero-Cheat Simulation Foundation | F1, F2, F3, F4 (`run_paintball_sim.py`, `offhand_manipulator.py`, `sim/telemetry.py`, configs) | none | IN_PROGRESS (`worker_m1`) |
| M2 | Combat Obstacle Course & Physical Door/Obstacle MJCF | F5, F6 (`sim/mjcf/generate_scenes.py`, `sim/mjcf/scenes/*.xml`) | none | IN_PROGRESS (`worker_m2`) |
| M3 | General Soldier Policy Training & Autonomous Course Integration | F7, F8 (`training/**`, `policies/checkpoints/**`, `policies/stair_policy_router.py`, `policies/general_soldier.py`, `sim/runners/run_soldier_course.py`, `justfile`) | M1, M2 | PLANNED |
| M4 | Process GIFs, Visual Verification & README Integration | F9, F10 (`sim/runners/capture_gifs.py`, `docs/assets/gifs/**`, `README.md`) | M3 | PLANNED |
| M5 | Final Milestone: E2E Pass (Tiers 1–4) & Tier 5 Hardening | F11 (all E2E tiers, regression, visual audit, R5 verification) | M1, M2, M3, M4, `TEST_READY.md` | PLANNED |
| E2E | E2E Testing Track (Opaque-Box Test Suite) | 4-tier requirement-driven test suite (`tests/`, `TEST_INFRA.md`, `TEST_READY.md`) | none (runs in parallel) | IN_PROGRESS (`test_writer_e2e`) |

---

## Interface Contracts

### 1. Environment & Execution Contract
- **Simulation Python**: `docker exec gndm-dev bash -c 'LD_LIBRARY_PATH="" MUJOCO_GL=egl /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python ...'`
- **Training Python**: `docker exec gndm-dev bash -c 'LD_LIBRARY_PATH="" /workspace/.venv_train/bin/python ...'`
- **Hard Constraint (R5)**: NEVER write, modify, or install packages into `thirdparty/GR00T-WholeBodyControl`, `thirdparty/unitree_ros`, or `thirdparty/GR00T-WholeBodyControl/.venv_sim`.

### 2. Combat Obstacle Course MJCF Contract (`sim/mjcf/scenes/combat_obstacle_course.xml` & `generate_scenes.py`)
- Scene key in `sim/mjcf/generate_scenes.py` and `run_paintball_sim.py`: `"course"` / `"combat_obstacle_course"` -> `sim/mjcf/scenes/combat_obstacle_course.xml`.
- **Spawn & Waypoint Sites** (`<site name="wp_*" .../>` in worldbody):
  - `wp_start`: Starting combat firing position `(x, y, z)` facing `+x` (or course axis).
  - `wp_hand_door`: Approach waypoint directly before the hand-pushed door.
  - `wp_after_hand_door`: Exit waypoint past the hand-pushed door.
  - `wp_obstacles`: Traversal zone entry (hurdle / 2-tier climb crate / movable crate).
  - `wp_kick_door`: Approach waypoint directly before the foot-kicked breaching door.
  - `wp_after_kick_door`: Exit waypoint past the foot-kicked door.
  - `wp_finish`: Elevated combat finish platform waypoint (after stairs/ramp) facing final combat target plates.
- **Hand-Pushed Door Naming**:
  - Body: `door_hand_*` (e.g., `door_hand_01`), hinge joint: `door_hand_*_hinge` (`type="hinge" axis="0 0 1"`), collidable panel geom: `door_hand_*_panel`, collidable push-plate/handle geoms: `door_hand_*_handle_pos` / `door_hand_*_handle_neg` / `door_hand_*_pushplate` (`contype="1" conaffinity="1"`).
- **Foot-Kicked Breaching Door Naming**:
  - Body: `door_kick_*` (e.g., `door_kick_01`), hinge joint: `door_kick_*_hinge` (`type="hinge" axis="0 0 1"`), collidable panel geom: `door_kick_*_panel`, collidable kickplate geom: `door_kick_*_kickplate` (`contype="1" conaffinity="1"`, `z ∈ [0.10, 0.45]`).
  - Physical latch/detent mechanism uses ONLY MuJoCo contact/joint physics (zero `qfrc_applied`, zero `xfrc_applied`). Light contact (< threshold) keeps door closed; a genuine foot kick (`F_peak >= 30 N`) breaches the detent and swings `|q_hinge| >= 1.0 rad`.
- **Movable Crate Naming**:
  - Body: `movable_crate_*` with slide joints and collidable box faces.
- **Combat Targets**:
  - Named target bodies/geoms `target_plate_*` (or `combat_target_*`) reachable by `BulletSystem` raycasts at Stage 1 (`wp_start`) and Stage 5 (`wp_finish`).

### 3. Robot Collision Geometry Contract (`sim/runners/run_paintball_sim.py`)
- Left/right wrist links (`left_wrist_yaw_link`, `right_wrist_yaw_link`) MUST carry active collision geoms named `left_hand_palm_col`, `right_hand_palm_col` (and finger/knuckle colliders `left_hand_*_col`, `right_hand_*_col`) with `contype="1" conaffinity="1"`.
- Left/right foot links (`left_ankle_roll_link`, `right_ankle_roll_link`) MUST carry active sole + toe/instep collision geoms (`left_foot_toe_col`, `right_foot_toe_col` in addition to existing sole boxes) with `contype="1" conaffinity="1"`.

### 4. Telemetry & Rollout Contract (`sim/telemetry.py` & `sim/runners/run_soldier_course.py`)
- Every step in simulation evaluation MUST support a telemetry recorder producing JSON/dict summary metrics:
  - `max_abs_qfrc_applied`: `float` (MUST be `0.0` everywhere)
  - `max_abs_xfrc_applied`: `float` (MUST be `0.0` everywhere)
  - `hand_door_max_force_n`: `float` (peak 3D contact force magnitude from `mj_contactForce` between G1 hand/upper-limb geoms and `door_hand_*` geoms)
  - `hand_door_max_angle_rad`: `float` (peak `|qpos|` of `door_hand_*_hinge`)
  - `foot_door_max_force_n`: `float` (peak 3D contact force magnitude from `mj_contactForce` between G1 foot/lower-limb geoms and `door_kick_*` geoms)
  - `foot_door_max_angle_rad`: `float` (peak `|qpos|` of `door_kick_*_hinge`)
  - `hand_crate_max_force_n`: `float` (if crate pushed)
  - `min_pelvis_z_m` / `fell`: `bool` (`fell == False`)
  - `waypoints_reached`: `list[str]`
  - `shots_fired`: `int`, `targets_hit`: `int`
  - `completed`: `bool`, `duration_s`: `float`
- CLI Entrypoint for headless course evaluation:
  `run_soldier_course.py --scene combat_obstacle_course --no-band --headless [--telemetry-out <path.json>] [--max-steps <N>]` returning exit code `0` on full completion and non-zero on fall/stall/cheat-force violation.

### 5. GIF Output & README Contract (`docs/assets/gifs/`, `README.md`)
- GIF files saved under `docs/assets/gifs/`:
  - `training_progression.gif`
  - `obstacle_course_full.gif`
  - `hand_door_push.gif`
  - `foot_door_kick.gif`
  - `combat_operations.gif`
- All 5 GIFs embedded in `README.md` with clear captions and reproducible commands.

---

## Code Layout

```
/home/sgk/Projects/GNDM/
├── PROJECT.md
├── TEST_INFRA.md
├── TEST_READY.md
├── README.md
├── justfile
├── docs/assets/
│   └── gifs/                        # M4: Process & evaluation GIFs
├── policies/
│   ├── offhand_manipulator.py       # M1: Pure-contact physical manipulation (zero cheat forces)
│   ├── stair_policy_router.py       # M3: Multi-skill General Soldier Policy router
│   ├── general_soldier.py           # M3: Autonomous obstacle course executive/FSM + skill orchestration
│   └── checkpoints/                 # M3: Exported ONNX policies + metadata
├── sim/
│   ├── telemetry.py                 # M1: Contact force & zero-cheat-force MuJoCo telemetry collector
│   ├── configs/                     # M1/M3: Policy & simulation YAML/Python configs
│   ├── mjcf/
│   │   ├── generate_scenes.py       # M2: Scene generator (+ kick doors, collidable handles, course)
│   │   └── scenes/                  # M2: paintball_flat.xml, paintball_two_level.xml, combat_obstacle_course.xml
│   └── runners/
│       ├── run_paintball_sim.py     # M1: Headless + GUI unified loop, physical hand/foot colliders, zero xfrc recoil
│       ├── gameplay_viewer.py       # M1: Interactive viewer (synced with zero-cheat manipulation)
│       ├── run_soldier_course.py    # M3: Headless/EGL autonomous General Soldier obstacle course runner
│       └── capture_gifs.py          # M4: Headless EGL GIF capture + keyframe PNG extractor
├── training/
│   ├── gndm_train/                  # M3: mjlab tasks, rewards, terrains for General Soldier Policy
│   └── scripts/                     # M3: Training, warmstart, export, and training-progression rendering
├── tests/                           # E2E Track: Opaque-box 4-tier E2E test suite + runner
└── thirdparty/                      # READ-ONLY (R5: NEVER MODIFY)
    ├── GR00T-WholeBodyControl/      # & .venv_sim (NEVER MODIFY)
    └── unitree_ros/
```
