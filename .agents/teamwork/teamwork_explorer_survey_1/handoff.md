# Handoff Report — Survey Explorer 1 (Sim, Assets, Physics & Constraints)

**Summary:** The GNDM repository currently relies on cheat external forces (`qfrc_applied` on hinged doors and `xfrc_applied` on movable crates in `policies/offhand_manipulator.py`, plus `xfrc_applied` rifle recoil in `sim/runners/run_paintball_sim.py`), and `--rifle` mode strips all collision geometry from G1's hands (`contype="0" conaffinity="0"`), making genuine physical hand-door/crate contact impossible until hand collision geoms are restored and cheat forces are removed. Both `thirdparty/GR00T-WholeBodyControl` and `thirdparty/unitree_ros` have zero tracked modifications, and `.venv_sim` is intact.

---

## 1. Observation

### 1.1 Repository Structure & Current Working Tree State
Top-level contents of `/home/sgk/Projects/GNDM`:
- `README.md`, `justfile` (324 lines; task runner recipes for Docker, GR00T, paintball sim, training, export)
- `docker/` (`Dockerfile`, `entrypoint.sh`, `sim_bashrc`, `tmux.conf`), `docker-compose.yml` (`gndm-dev` container)
- `docs/assets/`
- `sim/`:
  - `assets/`: `convert_m4a1_usd.py`, `Low-Poly_M4a1 (Copy 1).usdz/`, `m4a1/m4a1_part_00..10.obj`, `m4a1/manifest.json`
  - `configs/`: `rifle_config.py`, `rifle_config.yaml`, `rifle_stance_pose.yaml`, `stair_policy_config.yaml`, `gndm_unified_policy_config.yaml`
  - `mjcf/`: `generate_scenes.py`, `build_g1_rifle_pose.py`, `view_scene.py`, `README.md` (empty, 0 bytes), `scenes/` (`g1_rifle_pose.xml`, `paintball_flat.xml`, `paintball_two_level.xml`, `assets/terrain_two_level.png`)
  - `runners/`: `run_paintball_sim.py`, `gameplay_viewer.py`, `run_rifle_zmq_controller.py`, `run_gr00t_arrow_control.py`, `pose_rifle_stance.py`
  - `sensors/`: `head_rgbd.py`, `lidar_3d.py`
- `policies/`:
  - `offhand_manipulator.py` (untracked `??`), `stair_policy_router.py`
  - `checkpoints/`: `g1_rough_isaaclab/` (gitignored), `gndm_unified/` (`policy.onnx`, `agent.yaml`, `env.yaml` — gitignored), `gndm_athletic/policy.onnx`
- `training/`: `README.md`, `pyproject.toml`, `scripts/` (`setup_train_env.sh`, `train_gndm.py`, `export_to_gndm.py`, `warmstart_expand_obs.py`), `gndm_train/` (`tasks/`, `mdp/`, `terrains/`)
- `scripts/`: `dev.sh`, `setup_thirdparty.sh`, `setup_gr00t_sim.sh`, `kill_procs.sh`, `fetch_stair_policy.py`
- `src/`: empty directory (0 files)
- `thirdparty/`: `COLCON_IGNORE`, `.gitkeep`, `GR00T-WholeBodyControl/`, `unitree_ros/`
- `.venv_train/` (for `mjlab`), `log/` (`latest -> list_2026-12-12_07-28-11`), `MUJOCO_LOG.TXT` (contains NaN/Inf QACC warning from Dec 13).

`git status --short` on `/home/sgk/Projects/GNDM` (HEAD `2177251`):
- 18 modified tracked files (`README.md`, `justfile`, `policies/stair_policy_router.py`, `sim/configs/gndm_unified_policy_config.yaml`, `sim/configs/rifle_config.yaml`, `sim/mjcf/generate_scenes.py`, `sim/mjcf/scenes/paintball_flat.xml`, `sim/mjcf/scenes/paintball_two_level.xml`, `sim/runners/gameplay_viewer.py`, `sim/runners/run_paintball_sim.py`, `training/README.md`, `training/gndm_train/...`, `training/scripts/export_to_gndm.py`).
- Untracked: `.agents/`, `policies/offhand_manipulator.py`, `training/gndm_train/mdp/{athletic_rewards,hurdle_rewards}.py`, `training/gndm_train/tasks/g1_{athletic,hurdle}_env_cfg.py`, `training/gndm_train/terrains/{barrier_hurdles,hurdle_course,parkour_climb}.py`, `training/scripts/warmstart_expand_obs.py`.

---

### 1.2 All Occurrences of `qfrc_applied`, `xfrc_applied`, and External/Kinematic Manipulations

| Location | Mechanism / Target | Exact Code / Values | Context |
|---|---|---|---|
| `policies/offhand_manipulator.py:680-684` | `mj_data.xfrc_applied[crate.body_id, 0/1]` on `movable_crate*` | `mj_data.xfrc_applied[crate.body_id, 0] = float(dir_xy[0] * 38.0)` and `y = float(dir_xy[1] * 38.0)` when `face_dist < 0.62`, else `0.0` | **CHEAT FORCE (R1 violation).** Applied during `PUSHING_CRATE` mode in `step_upper_override()` while palms are commanded with `standoff_m=0.02`. |
| `policies/offhand_manipulator.py:744-749, 772` | `mj_data.qfrc_applied[door.dof_adr]` on `*_hinge` | `door_tau = float(np.clip(12.5 * (self._door_q_ref - cur_q) - 3.2 * cur_dq, -11.0, 11.0))`; `mj_data.qfrc_applied[door.dof_adr] = door_tau` | **CHEAT FORCE (R1 violation).** PD torque applied directly to the door's hinge DOF while hands are held at `standoff_m=0.08` (REACHING, line 701/707) and `standoff_m=0.10` (ACTUATING, line 726/731) — literally waving near the handle without touching it. |
| `sim/runners/run_paintball_sim.py:970-979` | `sim_env.mj_data.xfrc_applied[rifle_body_id]` and `xfrc_applied[torso_body_id]` | `env_scale * recoil_buf["rifle_force"]`, `recoil_torque`, `torso_force` for `physics_duration_s=0.032` | **External wrench (`xfrc_applied`)** on `m4a1_rifle` and `torso_link` for gunshot recoil impulses in `_recoil_sim_step()`. Note R1 specifically prohibits `qfrc_applied`/`xfrc_applied` on both the robot and manipulated objects; verify whether recoil wrench must also be removed or replaced. |
| `thirdparty/GR00T-WholeBodyControl/gear_sonic/utils/mujoco_sim/base_sim.py:412-414` (anchored in `run_paintball_sim.py:781-802`) | `self.mj_data.xfrc_applied[self.band_attached_link]` | Applies `elastic_band.Advance(pose)` to `pelvis` when `elastic_band.enable` is True; sets `np.zeros(6)` when disabled (`9` key or `--no-band`). | Virtual startup support harness; MUST be disabled (`--no-band` / `9`) during physical runs/verification so `xfrc_applied` on robot is zero. |
| `policies/stair_policy_router.py:441-465` | Runtime `mj_model` mutation (`body_mass`, `body_inertia`, `geom_rgba`, `mj_setConst`) + `mj_data.eq_active` | Swaps `1.5 kg` mass between `m4a1_rifle` and `m4a1_rifle_slung` and toggles `left_hand_handguard` weld (`eq_active`) | Not an external force, but mutates `MjModel` mass/inertia at runtime during COMBAT ↔ GENERAL sling switch. |
| `training/gndm_train/mdp/tactical_events.py:76` | `robot.write_root_link_velocity_to_sim(root_vel, env_ids=fire_ids)` | Direct velocity injection on `root_link` during `mjlab` RL training (`apply_rifle_recoil_impulse`) | Training-only recoil disturbance in `GNDM-Paintball-Decoupled-G1-v0`. |
| `training/gndm_train/mdp/tactical_events.py:174-175` & `rifle_aim_command.py:364-365` | `write_root_link_pose_to_sim` & `write_joint_state_to_sim` | Episode-reset Reference State Initialization (RSI) for kneeling | Training reset initialization only (not applied during step). |

No occurrences of `qfrc_applied` or `xfrc_applied` exist in `training/gndm_train/`. `thirdparty/GR00T-WholeBodyControl/decoupled_wbc/control/envs/g1/sim/base_sim.py:309-368` only uses `xfrc_applied` for its `elastic_band`.

---

### 1.3 `sim/` Scripts & Runtime Architecture
1. `sim/mjcf/generate_scenes.py`: Generates `sim/mjcf/scenes/paintball_flat.xml` and `sim/mjcf/scenes/paintball_two_level.xml` (+ `assets/terrain_two_level.png`).
2. `sim/mjcf/build_g1_rifle_pose.py`: Compiles `thirdparty/unitree_ros/robots/g1_description/g1_29dof_rev_1_0_with_inspire_hand_DFQ.urdf` + M4A1 OBJ meshes into `sim/mjcf/scenes/g1_rifle_pose.xml` (53 DOF, collisions disabled on all geoms for posing).
3. `sim/runners/run_paintball_sim.py`:
   - `compose_g1_arena_xml()` (lines 497-635) merges arena XML + `thirdparty/GR00T-WholeBodyControl/gear_sonic/data/robot_model/model_data/g1/g1_29dof_with_hand.xml`, places G1 `pelvis` first (`qpos[0:7]`, 43 robot DOFs), appends dynamic arena bodies (`door`, `movable_crate`) after G1.
   - With `--rifle`, calls `_attach_rifle_and_inspire_hands()` (lines 261-494), attaches `m4a1_rifle` to `right_wrist_yaw_link`, `m4a1_rifle_slung` to `torso_link`, and adds `<weld name="left_hand_handguard" site1="left_palm_site" site2="rifle_handguard_grasp_site"/>`.
   - Wraps `sim_env.compute_body_torques` with `StairPolicyRouter.blend_torques()` (lines 925-929) and wraps `sim_env.sim_step` with `_recoil_sim_step()` (lines 962-982).
   - Launches `gameplay_viewer.py` on main thread and `SimulatorFactory.start_simulator(..., as_thread=True)` in background.
4. `sim/runners/gameplay_viewer.py`: GLFW viewer (60 FPS), UDP input sender (port 5557 -> `run_rifle_zmq_controller.py`), `BulletSystem` (swept `mj_ray` projectiles + tracer capsules + splats), `HeadRGBDSensor` (15 Hz), `Lidar3DSensor` (30 Hz), instantiates `OffhandManipulator(mj_model)` (line 558) and attaches it to `stair_router` (line 564).
5. `policies/stair_policy_router.py`: Blends GEAR-SONIC torques with `gndm_unified/policy.onnx` (`292 -> 12` leg RL + 17-DOF analytical upper-body aiming/gyro) or `gndm_athletic/policy.onnx` (`286 -> 29` full-body RL when `rifle_slung=True` and `not offhand.is_active`), calling `offhand.check_auto_door()` and `offhand.step_upper_override()` at 500 Hz.

---

### 1.4 Physical Collision Geometry on Unitree G1

1. **Base GR00T Model (`thirdparty/GR00T-WholeBodyControl/gear_sonic/data/robot_model/model_data/g1/g1_29dof_with_hand.xml`)**:
   - **Pelvis / Torso / Head** (lines 86, 233, 236, 240, 243): collision meshes for `pelvis_contour_link`, `torso_link`, `logo_link`, `head_link`, `waist_support_link`. (`waist_yaw_link` and `waist_roll_link` have `contype="0" conaffinity="0"`.)
   - **Legs & Feet** (lines 94–203): collision meshes on `hip_pitch`, `hip_roll`, `hip_yaw`, `knee`, `ankle_pitch` links. On `left_ankle_roll_link` (lines 136–142) and `right_ankle_roll_link` (lines 197–203), the foot mesh has `contype="0" conaffinity="0"`, and the ONLY foot collision geom is a thin sole box:
     `<geom type="box" size="0.085 0.03 0.005" pos="0.035 0 -0.03" />` (x in `[-0.05, 0.12]`, y in `[-0.03, 0.03]`, z in `[-0.035, -0.025]`, 1 cm thick).
   - **Arms & Dex3 Hands** (lines 254–540): collision cylinders/meshes on `shoulder_pitch`, `shoulder_roll`, `shoulder_yaw`, `elbow`, `wrist_roll`, `wrist_pitch`, `wrist_yaw`, PLUS Dex3 `hand_palm_link`, `thumb_{0,1,2}`, `middle_{0,1}`, `index_{0,1}`.

2. **CRITICAL DEFECT in `--rifle` mode (`sim/runners/run_paintball_sim.py:310-345, 385-396, 460-494`)**:
   - Lines 313-318: Hides Dex3 `left_hand_palm_link` / `right_hand_palm_link` on `wrist_yaw_link` and sets `contype="0" conaffinity="0"`.
   - Lines 319-324: Sets `contype="0" conaffinity="0"` on ALL `left_hand_*` and `right_hand_*` phalanx geoms.
   - Lines 335-345: Injects all posed 5-finger Inspire STL meshes onto `left_wrist_yaw_link` / `right_wrist_yaw_link` with `contype="0" conaffinity="0"`.
   - Lines 387-395 & 462-494: Attaches `m4a1_rifle` and `m4a1_rifle_slung` geoms with `contype="0" conaffinity="0"`.
   - **Result:** In `--rifle` mode (including `GENERAL` mode when the rifle is slung!), **both hands and all fingers have ZERO collision geometry**. The arm collision stops at `left_wrist_yaw_link` / `right_wrist_yaw_link` (wrist cuff). Hands pass straight through doors and crates without any contact!

3. **Reference `mjlab` Training Model (`.venv_train/lib/python3.11/site-packages/mjlab/asset_zoo/robots/unitree_g1/xmls/g1.xml` & `g1_constants.py`)**:
   - Uses clean primitive collision capsules (`class="collision"`, `group="3"`): `left_hand_collision` / `right_hand_collision` (`size="0.035"`, `fromto="0.07 0 0 0.15 ±0.02 0"` on `*_wrist_yaw_link`, lines 231, 282), 7 `foot[1-7]_collision` capsules per foot (lines 105–112, 154–162), plus shin/thigh/pelvis/torso capsules. Note `g1_constants.py:220-247` defines `FULL_COLLISION`, `FULL_COLLISION_WITHOUT_SELF`, and `FEET_ONLY_COLLISION`.

---

### 1.5 Existing Doors & Obstacles (`sim/mjcf/generate_scenes.py` & `sim/mjcf/scenes/*.xml`)

1. **Hinged Doors** (`add_hinged_door` at `generate_scenes.py:398-474`; `paintball_flat.xml:459-485`; `paintball_two_level.xml:594-620`):
   - 2 doors in `paintball_flat.xml`: `kh_west_door_0399`, `kh_east_door_0409` (`width=1.47 m`, `height=2.09 m`).
   - 2 doors in `paintball_two_level.xml`: `fort_l0_west_door_0533`, `fort_l0_east_door_0543` (`width=1.57 m`, `height=2.02 m`).
   - Hinge joint: `<joint name="*_hinge" type="hinge" axis="0 0 1" limited="true" range="-2.15 2.15" damping="1.2" frictionloss="0.25" armature="0.05" />`.
   - Collision geom: ONLY the main wooden panel (`*_panel`, `type="box"`, `mass="3.0"`, `pos=(width*0.5, 0, 0.03 + height*0.5)`, `size=(width*0.5 - 0.01, 0.026, height*0.5 - 0.01)` — bottom edge is `0.04 m` above floor, `0.052 m` thick).
   - Non-colliding (`contype="0" conaffinity="0"`): `*_kickplate` (`z=0.18 m`, `size_z=0.10 m`), `*_handle_pos`, `*_handle_neg` (`z=0.96 m`). (Note: because `*_kickplate` overlaps the panel box, the panel itself still collides at `z in [0.04, 2.08]`, though the kickplate visual box protrudes slightly further in Y: `0.030` vs `0.026`).
   - **No breakaway / kick-down door mechanism exists** in the repo (doors swing symmetrically `-2.15..+2.15 rad` on a continuous vertical hinge with `frictionloss=0.25`, no latch, no breakaway joint/limit, and no dedicated obstacle course).

2. **Movable Tactical Crates** (`add_movable_crate` at `generate_scenes.py:537-603`; `paintball_flat.xml:527-540`):
   - 2 in flat (`movable_crate_w_0451`, `movable_crate_e_0452`), 2 in two-level (`movable_crate_fort_w_*`, `movable_crate_fort_e_*`).
   - Body `mass="6.50"`, 2 prismatic `<joint type="slide">` (`axis="1 0 0"` and `"0 1 0"`, `range="-3.5 3.5"`, `damping="10.0"`).
   - Collision box `size="0.38 0.52 0.42"` (top at `z=0.84 m`), `friction="0.16 0.005 0.0001"`. Trim stripe has `contype="0" conaffinity="0"`.

3. **Other Obstacles in `generate_scenes.py`**:
   - Hurdles (`add_jump_hurdle`, `0.46 m` tall, `0.22 m` thick, `2.4 m` wide).
   - 2-tier climbable crate stacks (`add_climb_crate_stack`, `0.40 m`/`0.80 m` in flat, `0.42 m`/`0.84 m` in two-level, `friction="1.05 0.005 0.0001"`).
   - Stairs (`16` steps × `0.15 m` rise × `0.32 m` tread, `friction="1.0"`), ~`15.25 deg` ramps (`friction="1.0"`), heightfield terrain, walls, windows, slatted fences, speedball bunkers.

---

### 1.6 Git Status of `thirdparty/` and `.venv_sim` (Constraint R5)
- `thirdparty/GR00T-WholeBodyControl` (git HEAD `1e1ec4f`): `git diff --stat` is empty; `git status --short` shows only `?? motionbricks/motionbricks/motion_backbone/models/__pycache__/`.
- `thirdparty/unitree_ros` (git HEAD `42af079`): `git diff --stat` and `git status --short` are completely empty/clean.
- `thirdparty/GR00T-WholeBodyControl/.venv_sim`: directory present (created Dec 12), untouched.

---

## 2. Logic Chain

1. **Why physical hand manipulation currently fails without cheat forces:**
   - Observation 1.4.2 shows `run_paintball_sim.py:313-345` sets `contype="0" conaffinity="0"` on Dex3 palms/fingers AND adds 5-finger Inspire meshes with `contype="0" conaffinity="0"`.
   - Therefore, in `--rifle` mode (both `COMBAT` and `GENERAL` slung modes), G1 has zero physical contact surfaces distal to `*_wrist_yaw_link` (and even `door_*_handle_*` geoms have `contype="0" conaffinity="0"`).
   - Observation 1.2 shows `offhand_manipulator.py` compensates for this by clamping IK targets with `standoff_m=0.08/0.10` (for doors) and `standoff_m=0.02` (for crates) while injecting `mj_data.qfrc_applied[door.dof_adr]` and `mj_data.xfrc_applied[crate.body_id]`.
   - **Inference:** Removing `qfrc_applied`/`xfrc_applied` alone without adding real collision geometry (e.g., palm/hand capsules on `left_wrist_yaw_link` & `right_wrist_yaw_link` matching G1's Inspire palms/fingers, and optionally enabling handle/foot front-toe collision) will cause G1's hands to pass straight through doors and crates with zero contact force.

2. **Why `xfrc_applied` in `run_paintball_sim.py` and `base_sim.py` must be audited against R1:**
   - Observation 1.2 shows two other `xfrc_applied` sites:
     - `base_sim.py:412`: `elastic_band` applies a virtual support wrench to `pelvis` until disabled via `--no-band` or key `9`. Any evaluation/verification rollout must start with `elastic_band.enable = False`.
     - `run_paintball_sim.py:970-979`: gunshot recoil applies `xfrc_applied` to `m4a1_rifle` and `torso_link`. Under R1 ("zero `qfrc_applied` and zero `xfrc_applied` are applied to the robot and to all manipulated objects... throughout simulation and obstacle course runs"), `_recoil_sim_step()` would violate an automated `xfrc_applied == 0` check whenever a shot is fired unless removed or replaced by non-cheat physics (or internal actuator/projectile impulse without `xfrc_applied`).

3. **Foot-kicking geometry implications:**
   - Observation 1.4.1 shows `g1_29dof_with_hand.xml` only has a thin `1 cm` sole box (`size="0.085 0.03 0.005"`, `pos="0.035 0 -0.03"`) on `*_ankle_roll_link` (`contype="0" conaffinity="0"` on the foot mesh), whereas `ankle_pitch_link` and `knee_link` have mesh collisions.
   - Observation 1.5.1 shows doors currently have `frictionloss="0.25"`, `damping="1.2"`, `mass="3.0"`, and no latch or breakaway mechanism. For a foot kick to look crisp, physically realistic, and reliably register foot-to-door contact forces without foot-edge snagging or tunneling, the foot collision geometry (e.g., toe/instep capsule or thicker sole/foot box) and the kick-door latch/hinge/breakaway physics in the new obstacle course scene should be co-designed.

4. **Constraint R5 compliance:**
   - Because `run_paintball_sim.py` dynamically composes XMLs in `tempfile.gettempdir()` (`line 748`) and hooks `sim_env` in Python, hand/foot collision geoms and removal of `xfrc_applied`/`qfrc_applied` can be implemented cleanly in `sim/runners/run_paintball_sim.py`, `policies/`, and `sim/mjcf/` without touching `thirdparty/GR00T-WholeBodyControl`, `thirdparty/unitree_ros`, or `.venv_sim`.

---

## 3. Caveats

- This was a purely static, read-only codebase inspection; no simulations, Docker commands, or tests were executed.
- `thirdparty/GR00T-WholeBodyControl` contains `motionbricks/motionbricks/motion_backbone/models/__pycache__/` as an untracked cache (already present prior to our investigation); `git diff` is clean in both `thirdparty/` repos.
- `policies/checkpoints/` contains gitignored ONNX models (`g1_rough_isaaclab/policy.onnx`, `gndm_unified/policy.onnx`, `gndm_athletic/policy.onnx`) whose internal weights/training history were not executed.
- `src/` is empty; ROS 2 packages are not populated yet.
- `training/gndm_train/mdp/tactical_events.py:76` uses `write_root_link_velocity_to_sim` (velocity overwrite, not `qfrc_applied`/`xfrc_applied`) during `mjlab` training for recoil; runtime `StairPolicyRouter` does not use that function.

---

## 4. Conclusion

1. **Eliminate all cheat forces:**
   - Remove `mj_data.xfrc_applied[crate.body_id, ...]` (`policies/offhand_manipulator.py:680-684`) and `mj_data.qfrc_applied[door.dof_adr]` (`policies/offhand_manipulator.py:745, 749, 772`).
   - Remove or guard `sim_env.mj_data.xfrc_applied` in `_recoil_sim_step()` (`sim/runners/run_paintball_sim.py:970-979`) so `xfrc_applied` is strictly identically zero on all bodies throughout every rollout.
   - Ensure `elastic_band.enable` is `False` (e.g., `--no-band` / dropped before evaluation) so `base_sim.py:412` leaves `xfrc_applied[pelvis] == 0`.
2. **Restore/add physical hand and foot collision geometry in `run_paintball_sim.py`:**
   - In `_attach_rifle_and_inspire_hands()` (`sim/runners/run_paintball_sim.py:310-345`), do **not** leave `left_wrist_yaw_link` / `right_wrist_yaw_link` without hand collision geoms. Add physical palm/finger collision capsules/boxes (aligned to the posed 5-finger Inspire palm/fingers, similar to `mjlab`'s `left_hand_collision`/`right_hand_collision` capsules, and optionally lightweight rifle collision or keep rifle non-colliding only where needed) so physical pushes against doors and crates transfer real contact forces (`mj_data.contact`, `mj_efcForce`).
   - Consider augmenting `left_ankle_roll_link` / `right_ankle_roll_link` collision geometry (currently only a 1 cm sole box) with a front/toe/instep capsule or box so foot kicks make clean physical contact with kickable doors.
3. **Design physical doors & obstacle course without modifying `thirdparty/`:**
   - Build the combat obstacle course MJCF (e.g. via `sim/mjcf/generate_scenes.py` or a dedicated course generator/scene) with hand-pushable hinged doors, physically latched/kick-down doors (e.g., latch/threshold friction or spring-latch/breakaway mechanism overcome only by real foot-impact impulse), and combat traversal obstacles.
   - Keep all edits strictly within GNDM-owned paths (`sim/`, `policies/`, `training/`, `scripts/`, `README.md`, `justfile`), never modifying `thirdparty/GR00T-WholeBodyControl`, `thirdparty/unitree_ros`, or `.venv_sim`.

---

## 5. Verification Method

Run these read-only commands in `/home/sgk/Projects/GNDM` to verify every claim above:
1. **Verify all `qfrc_applied` / `xfrc_applied` sites in GNDM & thirdparty:**
   ```bash
   grep -rnE "qfrc_applied|xfrc_applied" sim/ policies/ scripts/ training/gndm_train/
   grep -rnE "qfrc_applied|xfrc_applied" thirdparty/GR00T-WholeBodyControl/gear_sonic/ thirdparty/GR00T-WholeBodyControl/decoupled_wbc/
   ```
2. **Verify hand collision disabling in `--rifle` mode:**
   Inspect `sim/runners/run_paintball_sim.py` lines `310-396` and `460-494`, and `thirdparty/GR00T-WholeBodyControl/gear_sonic/data/robot_model/model_data/g1/g1_29dof_with_hand.xml` lines `136-143`, `197-204`, `310-390`, `454-542`.
3. **Verify door and crate definitions:**
   Inspect `sim/mjcf/generate_scenes.py` lines `398-603` and `sim/mjcf/scenes/paintball_flat.xml` lines `459-485, 527-540`.
4. **Verify `thirdparty/` integrity (Constraint R5):**
   ```bash
   git -C thirdparty/GR00T-WholeBodyControl diff --stat
   git -C thirdparty/unitree_ros diff --stat
   ```
   **Invalidation conditions:** Any subsequent edit to `offhand_manipulator.py`, `run_paintball_sim.py`, `generate_scenes.py`, or `thirdparty/` invalidates the corresponding line numbers or status reported above.
