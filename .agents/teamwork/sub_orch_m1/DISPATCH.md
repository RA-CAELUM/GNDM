# Sub-Orchestrator Dispatch — Milestone M1: Physical Manipulation & Zero-Cheat Simulation Foundation

## Identity & Scope
- **Role**: Sub-orchestrator for Milestone **M1** (Features F1, F2, F3, F4)
- **Working Directory**: `/home/sgk/Projects/GNDM/.agents/teamwork/sub_orch_m1`
- **Parent Conversation ID**: `c09aa002-b712-468a-b21d-6d7eff93149f`

## Mandatory Reading (Read Before Starting)
1. `/home/sgk/Projects/GNDM/.agents/teamwork/ORIGINAL_REQUEST.md`
2. `/home/sgk/Projects/GNDM/PROJECT.md` (especially Architecture, Feature Inventory F1–F4, Interface Contracts §1, §3, §4, Code Layout)
3. Survey reports for reference:
   - `/home/sgk/Projects/GNDM/.agents/teamwork/teamwork_explorer_survey_1/handoff.md`
   - `/home/sgk/Projects/GNDM/.agents/teamwork/teamwork_explorer_survey_3/handoff.md`

## Exclusive Write Ownership
You and your workers may ONLY modify/create:
- `sim/runners/run_paintball_sim.py`
- `sim/runners/gameplay_viewer.py`
- `policies/offhand_manipulator.py`
- `sim/telemetry.py` (new)
- `sim/configs/rifle_config.yaml`

Do NOT modify `sim/mjcf/*`, `policies/stair_policy_router.py`, `training/*`, `tests/*`, `README.md`, `thirdparty/GR00T-WholeBodyControl`, `thirdparty/unitree_ros`, or `.venv_sim`.

## Milestone M1 Requirements
1. **F1 — Zero Cheat Forces Enforcement**:
   - Remove ALL `mj_data.qfrc_applied` (doors) and `mj_data.xfrc_applied` (crates) from `policies/offhand_manipulator.py`.
   - Remove `mj_data.xfrc_applied` gunshot recoil from `sim/runners/run_paintball_sim.py` (`_recoil_sim_step()`), replacing it with pure kinematic/internal joint-level or camera recoil so `mj_data.xfrc_applied` is strictly `0.0` on all bodies at every step.
   - Ensure `--no-band` (or disabling `elastic_band`) cleanly sets `xfrc_applied` on `pelvis` to `0.0` for all physical verification/evaluation rollouts.
2. **F2 — Physical Hand & Foot Collision Geometry**:
   - In `sim/runners/run_paintball_sim.py` (`_attach_rifle_and_inspire_hands` / XML composition), keep heavy Inspire visual STL meshes non-colliding if needed, **and inject lightweight primitive collision geoms** on `left_wrist_yaw_link` (`left_hand_palm_col`, `left_hand_fingers_col`) and `right_wrist_yaw_link` (`right_hand_palm_col`, `right_hand_fingers_col`) with `contype="1" conaffinity="1"` aligned to the Inspire palm/hand geometry.
   - Also inject primitive toe/instep kick collision geoms (`left_foot_toe_col`, `right_foot_toe_col`, `contype="1" conaffinity="1"`) onto `left_ankle_roll_link` and `right_ankle_roll_link` so forward foot kicks make clean physical contact without modifying `thirdparty/`.
3. **F3 — Physical Hand-Pushed Door & Crate Manipulation**:
   - In `policies/offhand_manipulator.py`, remove the `8–10 cm` contactless waving (`standoff_m=0.08/0.10`).
   - Command the palm target physically **into** the door push-zone (and crate near-face) with firm arm PD gains and synchronized forward locomotion velocity (`cmd_vx`), so real palm-to-door/crate physical contact transfers force and swings hinged doors open / slides movable crates with zero `qfrc_applied`/`xfrc_applied`.
   - Note: Since M2 is creating `combat_obstacle_course.xml` in parallel, verify M1 against existing `paintball_flat.xml` doors/crates (after enabling collidable handles/panels in test harness or testing against `*_panel`) AND ensure `OffhandManipulator` auto-discovers both `*_hinge` (`door_hand_*`, `kh_*_door_*`, `fort_*_door_*`) and `door_kick_*` distinction (do NOT hand-push `door_kick_*` doors unless explicitly asked; reserve `door_kick_*` for foot kicking).
4. **F4 — Unified Headless Policy/Telemetry Runtime**:
   - Refactor `sim/runners/run_paintball_sim.py` so `StairPolicyRouter`, `OffhandManipulator`, and `BulletSystem` can run in `--headless` mode (not locked inside `if use_gameplay_viewer:`), and provide a clean programmatic/headless simulation step & telemetry API in `sim/telemetry.py`.
   - `sim/telemetry.py` must inspect `mj_data.qfrc_applied`, `mj_data.xfrc_applied`, and `mj_data.contact[:ncon]` + `mj_contactForce` at every physics step, tracking peak/impulse contact forces between G1 hand/arm geoms and doors/crates, G1 foot/leg geoms and doors, door hinge angles, crate displacement, and robot pelvis height/fall detection.
   - Run automated physics verification in `gndm-dev` `.venv_sim` (`LD_LIBRARY_PATH="" MUJOCO_GL=egl /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python ...`) demonstrating a real headless physical hand door push & crate push with `max_abs_qfrc_applied == 0.0`, `max_abs_xfrc_applied == 0.0`, `hand_door_max_force_n > 5.0`, and `|q_door| > 1.0 rad`.

## Execution Rules
- Follow Project Pattern (`Assess -> Iterate: 3 Explorers -> 1 Worker -> 2 Reviewers -> 2 Challengers -> 1 Forensic Auditor -> Gate in GATE_STATUS.md`).
- Pass `/home/sgk/Projects/GNDM/.agents/teamwork/ORIGINAL_REQUEST.md` in EVERY subagent dispatch.
- Include the MANDATORY INTEGRITY WARNING in Worker dispatch.
- Maintain `BRIEFING.md`, `progress.md`, `SCOPE.md`, and `GATE_STATUS.md` in `/home/sgk/Projects/GNDM/.agents/teamwork/sub_orch_m1/`.
- Write a complete Hard Handoff (`handoff.md`) and send a message to `c09aa002-b712-468a-b21d-6d7eff93149f` when M1 gate passes.
