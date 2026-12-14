# Worker Dispatch — Milestone M1: Physical Manipulation & Zero-Cheat Simulation Foundation

## Identity & Parent
- **Agent**: `worker_m1` (`teamwork_worker`)
- **Working Directory**: `/home/sgk/Projects/GNDM/.agents/teamwork/worker_m1`
- **Parent Orchestrator Conversation ID**: `c09aa002-b712-468a-b21d-6d7eff93149f`

## MANDATORY INTEGRITY WARNING
DO NOT CHEAT. All implementations must be genuine. DO NOT hardcode test results, create dummy/facade implementations, or circumvent the intended task. A teamwork_auditor will independently verify your work. Integrity violations WILL be detected and your work WILL be rejected.

## Mandatory Reading (Read Before Starting)
1. `/home/sgk/Projects/GNDM/.agents/teamwork/ORIGINAL_REQUEST.md`
2. `/home/sgk/Projects/GNDM/PROJECT.md`
3. `/home/sgk/Projects/GNDM/.agents/teamwork/teamwork_explorer_survey_1/handoff.md`
4. `/home/sgk/Projects/GNDM/.agents/teamwork/teamwork_explorer_survey_3/handoff.md`

## Exclusive Write Ownership
You may ONLY modify/create:
- `/home/sgk/Projects/GNDM/sim/runners/run_paintball_sim.py`
- `/home/sgk/Projects/GNDM/sim/runners/gameplay_viewer.py`
- `/home/sgk/Projects/GNDM/policies/offhand_manipulator.py`
- `/home/sgk/Projects/GNDM/sim/telemetry.py` (new)
- `/home/sgk/Projects/GNDM/sim/configs/rifle_config.yaml`

NEVER modify `sim/mjcf/*`, `policies/stair_policy_router.py`, `training/*`, `tests/*`, `README.md`, `thirdparty/GR00T-WholeBodyControl`, `thirdparty/unitree_ros`, or `.venv_sim`.

## Detailed Requirements (Features F1–F4)
1. **F1 — Zero Cheat Forces Enforcement**:
   - In `policies/offhand_manipulator.py`: **delete all writes** to `mj_data.qfrc_applied` (lines ~745, 749, 772) and `mj_data.xfrc_applied` (lines ~681–684). Zero external forces may be applied to doors, crates, or the robot.
   - In `sim/runners/run_paintball_sim.py`: remove `mj_data.xfrc_applied` writes inside `_recoil_sim_step()` (lines ~969–979). Keep recoil purely via internal joint/PD kick (`stair_router.trigger_recoil_kick`) and camera kick, so `mj_data.xfrc_applied` remains strictly identically `0.0` on every body at every simulation step.
   - Ensure `--no-band` cleanly keeps `elastic_band.enable = False` so `base_sim.py` keeps `mj_data.xfrc_applied == 0.0`.
2. **F2 — Physical Hand & Foot Collision Geometry**:
   - In `sim/runners/run_paintball_sim.py` (`_attach_rifle_and_inspire_hands` / XML composition): keep heavy Inspire visual STL meshes non-colliding (`contype="0" conaffinity="0"`), AND inject lightweight primitive collision geoms onto `left_wrist_yaw_link` and `right_wrist_yaw_link`:
     - `left_hand_palm_col`, `right_hand_palm_col` (box/capsule covering the Inspire palm)
     - `left_hand_fingers_col`, `right_hand_fingers_col` (capsule/box covering the knuckle/finger envelope)
     - Both with `contype="1" conaffinity="1"`, `friction="0.9 0.005 0.0001"`, `rgba="0 0 0 0"` (invisible collision geoms). Verify they do NOT collide with G1's own forearm/torso or cause self-collision jitter (tune size/pos carefully or use appropriate `solref`/`solimp` and inspect contacts!).
   - Inject toe/instep collision geoms (`left_foot_toe_col`, `right_foot_toe_col`) onto `left_ankle_roll_link` and `right_ankle_roll_link` (`contype="1" conaffinity="1"`, `rgba="0 0 0 0"`) covering the front toe/instep above the 1 cm sole box so forward foot kicks make crisp, non-tunneling physical contact with doors.
3. **F3 — Pure-Contact Hand Door-Pushing & Crate-Pushing (`policies/offhand_manipulator.py`)**:
   - Remove the `8–10 cm` contactless waving standoff (`standoff_m=0.08/0.10` in `_safe_reach_target`, `REACHING`, `ACTUATING`).
   - Implement genuine physical contact pushing: approach door handle/push-zone, extend palm/forearm physically INTO the door panel contact point (past the surface normal by `+0.04..0.08 m` at `z ≈ 0.96–1.05 m`) with firm arm PD gains and synchronized forward locomotion velocity (`cmd_vx`) while releasing `left_hand_handguard` weld when using the left hand, so real palm-to-door contact pushes the hinged door open (`|q_door| > 1.0 rad`) cleanly!
   - Implement genuine physical contact crate pushing (`PUSHING_CRATE`): place both palms physically against the near face of `movable_crate*` (no `xfrc_applied`) and drive forward locomotion so real palm contact pushes the crate.
   - Note on `door_kick_*` vs `door_hand_*`: In `OffhandManipulator`, skip `door_kick_*` doors in `check_auto_door()` (unless explicitly requested) so kick doors are reserved for physical foot kicking in M3! Existing `kh_*`, `fort_*`, and `door_hand_*` doors should be pushed physically by hand.
   - Add a clean physical foot-kick hook / API or lower-body kick primitive interface if helpful for M3, without modifying `stair_policy_router.py`.
4. **F4 — Headless Policy/Telemetry Runtime & `sim/telemetry.py`**:
   - Decouple `StairPolicyRouter`, `OffhandManipulator`, and `BulletSystem` initialization and stepping in `sim/runners/run_paintball_sim.py` from `if use_gameplay_viewer:` so `--headless` (and programmatic imports) can run the exact same unified policy + manipulation + shooting physics loop!
   - Create `/home/sgk/Projects/GNDM/sim/telemetry.py` providing `PhysicsTelemetryRecorder`:
     - Records step-by-step `max_abs_qfrc_applied`, `max_abs_xfrc_applied` (asserting both stay `0.0`).
     - Inspects `mj_data.contact[:mj_data.ncon]` + `mujoco.mj_contactForce(mj_model, mj_data, i, f6)` to accumulate `hand_door_max_force_n`, `hand_door_impulse_ns`, `foot_door_max_force_n`, `foot_door_impulse_ns`, `hand_crate_max_force_n`, peak `|qpos|` for each door, crate displacement, `min_pelvis_z_m`, `fell`, `waypoints_reached`, and JSON serialization.

## Verification Requirements
Run verification inside `gndm-dev` `.venv_sim`:
`docker exec gndm-dev bash -c 'LD_LIBRARY_PATH="" MUJOCO_GL=egl /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python ...'`
1. Grep check confirming zero `qfrc_applied` / `xfrc_applied` writes in `policies/offhand_manipulator.py` and `sim/runners/run_paintball_sim.py`.
2. Automated headless MuJoCo rollout on `paintball_flat.xml` (walking up to a hinged door and pushing it open physically, plus pushing `movable_crate`) using `PhysicsTelemetryRecorder`, verifying:
   - `max_abs_qfrc_applied == 0.0` and `max_abs_xfrc_applied == 0.0` across all steps
   - `hand_door_max_force_n > 5.0 N` and `|q_door| > 1.0 rad`
   - `fell == False`
   - `thirdparty/GR00T-WholeBodyControl`, `thirdparty/unitree_ros`, `.venv_sim` remain unmodified.

Maintain `/home/sgk/Projects/GNDM/.agents/teamwork/worker_m1/progress.md` (`Last visited: [timestamp]`), write `/home/sgk/Projects/GNDM/.agents/teamwork/worker_m1/handoff.md` with exact commands and outputs, and `send_message` to `c09aa002-b712-468a-b21d-6d7eff93149f` when complete.
