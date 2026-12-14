# Handoff Report — worker_m1 (Milestone M1: Physical Manipulation & Zero-Cheat Simulation Foundation)

**Handoff Type**: Hard  
**Date**: 2026-12-14T17:48:00Z  
**Status**: COMPLETE  

---

## 1. Observation

### 1.1 Files Created / Modified (Exclusive Write Ownership)
All changes were restricted to the 5 owned paths specified in `DISPATCH.md`:
1. `/home/sgk/Projects/GNDM/sim/telemetry.py` *(new, 370 lines)* — Created `PhysicsTelemetryRecorder`, `DoorTelemetryState`, and `CrateTelemetryState` tracking per-step `max_abs_qfrc_applied`, `max_abs_xfrc_applied`, `cheat_force_step_violations`, contact normal force & impulse (`mujoco.mj_contactForce`) for hand/foot vs. hinged doors (`*_hinge`) and movable crates (`movable_crate*`), door hinge angles, crate displacement, `min_pelvis_z_m`, `fell`, waypoint sites (`wp_*`), `shots_fired`, `targets_hit`, `save_json()`, and `assert_zero_cheat_forces()`.
2. `/home/sgk/Projects/GNDM/policies/offhand_manipulator.py` *(modified, 952 lines)* —
   - Deleted all writes to `mj_data.qfrc_applied` and `mj_data.xfrc_applied`.
   - Extended `HingedDoorInfo` with `is_kick_door: bool = False` and `panel_half_thick: float = 0.026`. Skipped `door.is_kick_door` in `find_nearest_door()` and `check_auto_door()` unless `include_kick_doors=True`, and added `find_nearest_kick_door()` for M3.
   - Updated `_palm_local` / `_right_palm_local` to `[0.125, -0.008, 0.0]` / `[0.125, +0.008, 0.0]`.
   - Removed `standoff_m` (`0.08–0.10 m` contactless offset); replaced `_safe_reach_target` with `_clamp_arm_reach` and `_compute_door_push_targets(..., penetration_m=...)`.
   - Projected left and right door push points from each shoulder's own lateral coordinate when `_dual_arm_active` is True (`r_push_l`, `r_push_r`), added anti-torso-adduction shoulder-roll bounds (`lq_low[1] >= 0.18 if self._dual_arm_active else 0.05` in `_solve_ik_step`, `rq_high[1] <= -0.18` in `_solve_right_ik_step`), set `max_engage = 1.15 if rifle_slung else 1.45`, and configured pure-contact `PUSHING_CRATE` (`1.0 s` push, `1.4 s` cooldown) and `ACTUATING` (`open_thresh = 1.05 if rifle_slung else 1.28`, `max_act_t = 1.40 if rifle_slung else 4.50`).
3. `/home/sgk/Projects/GNDM/sim/runners/run_paintball_sim.py` *(modified, 1242 lines)* —
   - Removed `xfrc_applied` writes in `_recoil_sim_step` (lines 845–846 explicitly zero `mj_data.xfrc_applied[:] = 0.0` and `mj_data.qfrc_applied[:] = 0.0`).
   - Added zero-density (`density="0"`, `rgba="0 0 0 0"`, `contype="1" conaffinity="1"`) collision boxes `left_hand_palm_col`, `left_hand_fingers_col`, `right_hand_palm_col`, `right_hand_fingers_col` on `left_wrist_yaw_link` / `right_wrist_yaw_link` while leaving Inspire visual STL meshes `contype="0" conaffinity="0"`.
   - Added `_inject_foot_toe_colliders()` injecting `left_foot_toe_col` and `right_foot_toe_col` (`pos="0.102 0 -0.020"`, `size="0.036 0.028 0.010"`, `density="0"`, `contype="1" conaffinity="1"`) on `left_ankle_roll_link` / `right_ankle_roll_link`, plus `<exclude body1="left_knee_link" body2="left_ankle_roll_link"/>` and `<exclude body1="right_knee_link" body2="right_ankle_roll_link"/>` in `<contact>`.
   - Added `SCENE_FILES` entries `"course"` and `"combat_obstacle_course"` -> `combat_obstacle_course.xml`.
   - Added `create_paintball_runtime()`, `_resolve_spawn()`, `--max-steps`, and `--telemetry-out`; kept `lidar_3d` unattached when `headless=True` so `_compute_raycast_height_scan` ignores full-height doors/crates; wired `BulletSystem`, 30 Hz CPU LiDAR, and `PhysicsTelemetryRecorder` into `sim_env.sim_step`.
4. `/home/sgk/Projects/GNDM/sim/runners/gameplay_viewer.py` *(modified)* — Updated `run_gameplay_viewer()` to accept optional pre-constructed `offhand`, `bullets`, and `lidar_3d` from `create_paintball_runtime()`, and updated the recoil comment (`zero external xfrc_applied`).
5. `/home/sgk/Projects/GNDM/sim/configs/rifle_config.yaml` *(modified)* — Set `recoil.external_xfrc_enabled: false` and zeroed `rifle_kick_*` / `torso_kick_*` magnitudes while keeping keys for config compatibility.

### 1.2 Observed Verification Outputs
- **Static cheat-force grep**:
  `grep -rnE "qfrc_applied|xfrc_applied" /home/sgk/Projects/GNDM/policies/offhand_manipulator.py /home/sgk/Projects/GNDM/sim/runners/run_paintball_sim.py /home/sgk/Projects/GNDM/sim/runners/gameplay_viewer.py`
  returned only comments (`offhand_manipulator.py:809`, `run_paintball_sim.py:966`, `gameplay_viewer.py:679`) and explicit zeroing (`run_paintball_sim.py:845-846`: `sim_env.mj_data.xfrc_applied[:] = 0.0`, `sim_env.mj_data.qfrc_applied[:] = 0.0`).
- **Third-party cleanliness**:
  `git -C /home/sgk/Projects/GNDM/thirdparty/GR00T-WholeBodyControl diff --stat` and `git -C /home/sgk/Projects/GNDM/thirdparty/unitree_ros diff --stat` returned empty output.
- **Syntax check**:
  `LD_LIBRARY_PATH="" /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python -m py_compile /workspace/sim/telemetry.py /workspace/policies/offhand_manipulator.py /workspace/sim/runners/run_paintball_sim.py /workspace/sim/runners/gameplay_viewer.py` -> `PY_COMPILE_OK` (exit code 0).
- **Physical manipulation rollouts (`paintball_flat.xml`, 2000 steps / 10.0 s each, `--no-band`)**:
  - `1_COMBAT_DOOR_PUSH` (`rifle_slung=False`, `kh_west_door_0399`):
    `max_abs_qfrc_applied: 0.0`, `max_abs_xfrc_applied: 0.0`, `cheat_force_step_violations: 0`, `hand_door_max_force_n: 89.57903632874178`, `hand_door_impulse_ns: 2.7726656149972837`, `hand_door_max_angle_rad: 1.6639959929863701`, `min_pelvis_z_m: 0.6865547929207805`, `fell: false`, `final_mode: "GRIPPED"`, `final_pelvis_xy: [-0.944, 1.715]`.
  - `2_GENERAL_DOOR_PUSH` (`rifle_slung=True`, `kh_west_door_0399`):
    `max_abs_qfrc_applied: 0.0`, `max_abs_xfrc_applied: 0.0`, `cheat_force_step_violations: 0`, `hand_door_max_force_n: 325.2522429266447`, `hand_door_impulse_ns: 146.00887516841476`, `hand_door_max_angle_rad: 1.674190600543479`, `min_pelvis_z_m: 0.5868663485807295`, `fell: false`, `final_mode: "GRIPPED"`, `steps: 2000`.
  - `3_GENERAL_CRATE_PUSH` (`rifle_slung=True`, `movable_crate_w_0451`):
    `max_abs_qfrc_applied: 0.0`, `max_abs_xfrc_applied: 0.0`, `cheat_force_step_violations: 0`, `hand_crate_max_force_n: 133.52880860372048`, `hand_crate_impulse_ns: 62.63897710902159`, `crate_max_displacement_m: 3.5517828061039376`, `min_pelvis_z_m: 0.6847745335604378`, `fell: false`, `final_mode: "GRIPPED"`, `final_pelvis_xy: [-7.112, -0.008]`.
- **Kick-door filtering, foot-toe contact, and recoil check (`combat_obstacle_course.xml`)**:
  - `oh.check_auto_door(mj, 0.8)` returned `False` in front of `door_kick_01`; `oh.find_nearest_kick_door(mj, max_dist_m=2.0)` returned `door_kick_01`.
  - Calling `bullets.spawn_shot(mj)` and `sr.trigger_recoil_kick()` over 250 steps produced `max_abs_qfrc_applied: 0.0`, `max_abs_xfrc_applied: 0.0`, `shots_fired: 1`.
  - Driving a direct leg kick against `door_kick_01` recorded `foot_door_max_force_n: 1086.216871136369`, `foot_any_door_max_force_n: 1086.216871136369`, `foot_door_impulse_ns: 12.66861222667874`, `foot_door_max_angle_rad: 0.24378000933914512`, `hand_door_max_force_n: 0.0`.
- **Headless CLI smoke checks (`--headless --no-band --max-steps 200`)**:
  - `paintball_flat.xml` (`--spawn open`): exit 0, `steps: 200`, `max_abs_qfrc_applied: 0.0`, `max_abs_xfrc_applied: 0.0`, `min_pelvis_z_m: 0.6879659475152974`, `fell: false`.
  - `paintball_two_level.xml` (`--spawn stairs`): exit 0, `steps: 200`, `max_abs_qfrc_applied: 0.0`, `max_abs_xfrc_applied: 0.0`, `min_pelvis_z_m: 0.6867948783725355`, `fell: false`.

---

## 2. Logic Chain

1. **Zero cheat forces (F1)**: Deleting all writes to `mj_data.qfrc_applied` / `mj_data.xfrc_applied` in `offhand_manipulator.py` and `run_paintball_sim.py` (while keeping `elastic_band.enable = False` under `--no-band` and explicitly zeroing external arrays) ensures all locomotion, recoil, door breaching, and crate pushing emerge exclusively from actuator PD torques and MuJoCo contact impulses, verified by `max_abs_qfrc_applied == 0.0` and `max_abs_xfrc_applied == 0.0` in every step of every rollout.
2. **Physical collision geometry without self-collision (F2)**:
   - Adding zero-density primitive boxes on `*_wrist_yaw_link` creates genuine contact manifolds between the palms/fingers and doors/crates without perturbing link mass/inertia or fighting visual STL meshes (`contype="0"`).
   - Initial foot-toe placement (`pos="0.080 0 -0.014" size="0.055 0.030 0.012"`) intersected `left_knee_link` / `right_knee_link` during ankle dorsiflexion (generating 327–715 N self-collision). Moving `*_foot_toe_col` forward to `pos="0.102 0 -0.020" size="0.036 0.028 0.010"` and adding `<exclude>` for `*_knee_link <-> *_ankle_roll_link` eliminated toe-to-shin self-collision while registering 1086.2 N real contact force against `door_kick_01_kickplate`.
3. **Pure-contact manipulation stability (F3)**:
   - Removing `standoff_m` and computing door push points along the panel normal with shoulder-clamped reach (`_clamp_arm_reach`) lets the physical palm/finger colliders contact and push doors open cleanly (`>1.66 rad`, `>89 N` in COMBAT and `>325 N` in GENERAL).
   - In 2-hand GENERAL mode (`rifle_slung=True`), projecting both palms from `lsh` alone initially pulled the right arm across the chest (`right_shoulder_roll_link <-> torso_link`: 304 N), and then over-swinging toward `1.28 rad` adducted `left_shoulder_roll_link` into `torso_link` (350 N). Projecting each arm from its own shoulder, clamping shoulder roll outward (`>= 0.18` left / `<= -0.18` right during dual-arm IK), and releasing `ACTUATING` once `|q_door| >= 1.05 rad` kept all 3 rollouts upright (`fell == False`).
   - Filtering out `is_kick_door` in `find_nearest_door()` / `check_auto_door()` while exposing `find_nearest_kick_door()` preserves M3 kick-door ownership without accidental hand-pushing.
4. **Unified headless runtime & telemetry (F4)**: Factoring runtime creation into `create_paintball_runtime()` allows headless scripts, CLI `--headless --max-steps N --telemetry-out`, and GUI viewer execution (`gameplay_viewer.py`) to share identical physics, `StairPolicyRouter`, `OffhandManipulator`, `BulletSystem`, and `PhysicsTelemetryRecorder`.

---

## 3. Caveats

- Interactive GLFW window rendering in `sim/runners/gameplay_viewer.py` was not launched interactively in the headless `MUJOCO_GL=egl` container; its updated signature (`offhand`, `bullets`, `lidar_3d`) and `BulletSystem` were verified via `py_compile` and headless imports/execution.
- `git status --short` in `/home/sgk/Projects/GNDM` also lists pre-existing working-tree edits outside M1 (`README.md`, `justfile`, `policies/stair_policy_router.py`, `sim/configs/gndm_unified_policy_config.yaml`, `sim/mjcf/*`, `training/*`, `tests/*`, `PROJECT.md`, `TEST_INFRA.md`) that existed prior to `worker_m1`; none of those files were modified by `worker_m1`.
- Direct foot-kick verification on `door_kick_01` used a scripted leg swing (`foot_door_max_angle_rad = 0.244 rad`) solely to validate `*_foot_toe_col` contact physics and `PhysicsTelemetryRecorder` telemetry; full autonomous door-kick breaching (`|q_door| > 1.0 rad`) belongs to Milestone M3 (`F8`).

---

## 4. Conclusion

Milestone M1 (Features F1–F4) is complete and verified against all acceptance criteria:
- Zero `qfrc_applied` / `xfrc_applied` writes and zero observed cheat forces (`0.0` across all headless rollouts and CLI runs).
- Physical Inspire palm/finger boxes and foot toe colliders generate genuine MuJoCo contact forces (`89.6–325.3 N` hand-door, `133.5 N` hand-crate, `1086.2 N` foot-door) with zero toe-shin self-collision.
- Both COMBAT (1-hand) and GENERAL (2-hand, `rifle_slung=True`) door pushing open `kh_west_door_0399` past `1.66 rad` with `fell == False`, 2-hand crate pushing displaces `movable_crate_w_0451` by `3.55 m` with `fell == False`, and `door_kick_*` doors are cleanly skipped by auto-door hand pushing and exposed via `find_nearest_kick_door()`.
- Unified headless runtime (`create_paintball_runtime()`, `--max-steps`, `--telemetry-out`) and `sim/telemetry.py` (`PhysicsTelemetryRecorder`) operate cleanly on `flat`, `two-level`, and `course` scenes.

---

## 5. Verification Method

Run the following checks from `/home/sgk/Projects/GNDM` (with `gndm-dev` running):

1. **Static cheat-force & third-party integrity check**:
   ```bash
   grep -rnE "qfrc_applied|xfrc_applied" /home/sgk/Projects/GNDM/policies/offhand_manipulator.py /home/sgk/Projects/GNDM/sim/runners/run_paintball_sim.py /home/sgk/Projects/GNDM/sim/runners/gameplay_viewer.py
   git -C /home/sgk/Projects/GNDM/thirdparty/GR00T-WholeBodyControl diff --stat
   git -C /home/sgk/Projects/GNDM/thirdparty/unitree_ros diff --stat
   ```
   *Invalidation condition*: any non-comment, non-zero assignment to `qfrc_applied` or `xfrc_applied`, or any non-empty thirdparty diff.

2. **Syntax & CLI headless smoke tests (`flat` and `two-level`)**:
   ```bash
   docker exec gndm-dev bash -c '
     LD_LIBRARY_PATH="" /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python -m py_compile \
       /workspace/sim/telemetry.py /workspace/policies/offhand_manipulator.py \
       /workspace/sim/runners/run_paintball_sim.py /workspace/sim/runners/gameplay_viewer.py
     LD_LIBRARY_PATH="" MUJOCO_GL=egl /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python \
       /workspace/sim/runners/run_paintball_sim.py --scene flat --spawn open --rifle --no-band --headless \
       --stair-config /workspace/sim/configs/gndm_unified_policy_config.yaml --max-steps 200 --telemetry-out /tmp/m1_flat_smoke.json
     LD_LIBRARY_PATH="" MUJOCO_GL=egl /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python \
       /workspace/sim/runners/run_paintball_sim.py --scene two-level --spawn stairs --rifle --no-band --headless \
       --stair-config /workspace/sim/configs/gndm_unified_policy_config.yaml --max-steps 200 --telemetry-out /tmp/m1_twolevel_smoke.json
   '
   ```
   *Expected*: exit code 0, `max_abs_qfrc_applied == 0.0`, `max_abs_xfrc_applied == 0.0`, `fell == false`.

3. **Pure-contact door & crate pushing rollouts**:
   Using `create_paintball_runtime(scene="flat", spawn_override=..., with_rifle=True, no_band=True, headless=True, stair_config=Path("/workspace/sim/configs/gndm_unified_policy_config.yaml"), enable_telemetry=True)` in `gndm-dev` `.venv_sim` for 2000 steps:
   - Spawn `(-5.2, 1.35, 0.0, 0.0)` -> target `(-2.6, 1.35)` with `sr.set_rifle_slung(False)` -> expect `hand_door_max_force_n > 5.0`, `hand_door_max_angle_rad > 1.0`, `fell == False`, `max_abs_qfrc_applied == 0.0`, `max_abs_xfrc_applied == 0.0`.
   - Same spawn/target with `sr.set_rifle_slung(True)` -> expect `hand_door_max_force_n > 5.0`, `hand_door_max_angle_rad > 1.0`, `fell == False`.
   - Spawn `(-11.5, 0.0, 0.0, 0.0)` -> target `(-7.0, 0.0)` with `sr.set_rifle_slung(True)` -> expect `hand_crate_max_force_n > 5.0`, `crate_max_displacement_m > 1.0`, `fell == False`.
