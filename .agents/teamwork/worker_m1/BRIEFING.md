# BRIEFING — 2026-12-14T17:48:00Z

## Mission
Implement Milestone M1: Physical Manipulation & Zero-Cheat Simulation Foundation (Features F1–F4) with genuine physical hand/foot collisions, zero `qfrc_applied`/`xfrc_applied`, pure-contact hand door-pushing & crate-pushing, unified headless/GUI runtime, and `sim/telemetry.py`.

## 🔒 My Identity
- Archetype: teamwork_worker
- Roles: implementer, qa, specialist
- Working directory: /home/sgk/Projects/GNDM/.agents/teamwork/worker_m1
- Original parent: c09aa002-b712-468a-b21d-6d7eff93149f
- Milestone: M1

## 🔒 Key Constraints
- Exclusive Write Ownership: ONLY modify/create `sim/runners/run_paintball_sim.py`, `sim/runners/gameplay_viewer.py`, `policies/offhand_manipulator.py`, `sim/telemetry.py`, `sim/configs/rifle_config.yaml`.
- NEVER modify `sim/mjcf/*`, `policies/stair_policy_router.py`, `training/*`, `tests/*`, `README.md`, `thirdparty/GR00T-WholeBodyControl`, `thirdparty/unitree_ros`, or `.venv_sim`.
- Zero `qfrc_applied` and zero `xfrc_applied` on robot or manipulated objects at every step (`--no-band` default/clean).
- Genuine physical contact only — no hardcoded outputs, no facades, no cheating.
- Run physics/sim verification inside `gndm-dev` `.venv_sim` with `LD_LIBRARY_PATH="" MUJOCO_GL=egl /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python ...`.

## Current Parent
- Conversation ID: c09aa002-b712-468a-b21d-6d7eff93149f
- Updated: 2026-12-14T17:48:00Z

## Task Summary
- **What to build**: F1 (Zero Cheat Forces), F2 (Hand/Foot Primitive Colliders), F3 (Pure-Contact Hand Door/Crate Pushing in `OffhandManipulator`), F4 (Unified Headless Policy/Telemetry Runtime + `sim/telemetry.py`).
- **Success criteria**: Zero `qfrc_applied`/`xfrc_applied` across all steps; headless MuJoCo rollout on `paintball_flat.xml` pushes hinged door (`hand_door_max_force_n > 5.0 N`, `|q_door| > 1.0 rad`, `fell == False`) and pushes `movable_crate` physically; `thirdparty/*` & `.venv_sim` untouched.
- **Interface contracts**: `/home/sgk/Projects/GNDM/PROJECT.md` § Interface Contracts
- **Code layout**: `/home/sgk/Projects/GNDM/PROJECT.md` § Code Layout

## Key Decisions Made
- Removed every `qfrc_applied`/`xfrc_applied` write in `offhand_manipulator.py` and `run_paintball_sim.py`; set `recoil.external_xfrc_enabled: false` in `rifle_config.yaml` (zeroed kick forces).
- Injected zero-density `contype="1" conaffinity="1"` primitive boxes (`*_hand_palm_col`, `*_hand_fingers_col`, `*_foot_toe_col` at `pos="0.102 0 -0.020" size="0.036 0.028 0.010"`) plus `<exclude>` between `*_knee_link` and `*_ankle_roll_link` to eliminate dorsiflexion shin self-collision.
- Added shoulder-roll abduction floor (`>=0.18` / `<=-0.18` in dual-arm IK) and shoulder-projected 2-hand door targets so both COMBAT and GENERAL door pushing succeed upright without torso self-collision.
- Kept `Lidar3DSensor` unattached when `headless=True` so `_compute_raycast_height_scan` ignores full-height doors/crates as designed; decoupled `create_paintball_runtime()` and `PhysicsTelemetryRecorder` for headless/GUI parity.

## Change Tracker
- **Files modified**:
  - `sim/telemetry.py` (new): `PhysicsTelemetryRecorder` tracking cheat forces, hand/foot door/crate contact forces/impulses, pelvis height, falls, shots, waypoints, JSON export.
  - `policies/offhand_manipulator.py`: removed cheat force writes and `standoff_m`; implemented pure-contact 1-hand & 2-hand door pushing, 2-hand crate pushing, kick-door skipping + `find_nearest_kick_door()`.
  - `sim/runners/run_paintball_sim.py`: added wrist/toe primitive colliders + shin/ankle contact exclude, removed recoil `xfrc_applied`, added `create_paintball_runtime()`, `course` scene alias, `--max-steps`, `--telemetry-out`.
  - `sim/runners/gameplay_viewer.py`: accepts pre-constructed `offhand`, `bullets`, `lidar_3d` from `create_paintball_runtime()`.
  - `sim/configs/rifle_config.yaml`: `recoil.external_xfrc_enabled: false` and zeroed `rifle_kick_*` / `torso_kick_*`.
- **Build status**: `py_compile` PASS; all M1 MuJoCo rollouts & CLI smoke checks PASS.
- **Pending issues**: None (GUI interactive window not launched inside headless container; wired and compile-checked).

## Quality Status
- **Build/test result**: PASS (`1_COMBAT_DOOR_PUSH`: 89.6 N, 1.664 rad, fell=false; `2_GENERAL_DOOR_PUSH`: 325.3 N, 1.674 rad, fell=false; `3_GENERAL_CRATE_PUSH`: 133.5 N, 3.552 m, fell=false; foot kick: 1086.2 N; CLI `flat` & `two-level` smoke tests PASS; `max_abs_qfrc_applied == 0.0`, `max_abs_xfrc_applied == 0.0`).
- **Lint status**: `py_compile` PASS across all 4 Python files; zero non-zero `qfrc_applied`/`xfrc_applied` writes verified by grep.
- **Tests added/modified**: None in `tests/` (per Exclusive Write Ownership); runtime verified in `gndm-dev` `.venv_sim`.

## Loaded Skills
- None

## Artifact Index
- `/home/sgk/Projects/GNDM/.agents/teamwork/worker_m1/DISPATCH.md` — M1 dispatch requirements
- `/home/sgk/Projects/GNDM/.agents/teamwork/worker_m1/progress.md` — Liveness heartbeat
- `/home/sgk/Projects/GNDM/.agents/teamwork/worker_m1/handoff.md` — Final 5-component handoff report
