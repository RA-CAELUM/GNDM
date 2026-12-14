# Handoff Report — Survey Explorer 2 (Policies, Training, mjlab & Docker Environment)

**Core Summary:** The GNDM repository already provides a dual-policy MuJoCo runtime (`StairPolicyRouter` switching between a `292→12` `COMBAT` policy and a `286→29` `GENERAL` back-slung-rifle policy) and an operational `mjlab`/MuJoCo-Warp GPU training stack in `gndm-dev` (RTX 5070 8 GiB VRAM, EGL offscreen rendering verified). However, **all current object manipulation (`OffhandManipulator`) relies on cheat external forces (`qfrc_applied` on door hinges and `xfrc_applied` on crates) while `--rifle` mode disables hand collision geoms (`contype="0" conaffinity="0"`)**, and `run_paintball_sim.py` also uses `xfrc_applied` for gunshot recoil.

---

## 1. Observation

### 1.1 `policies/` Directory & Checkpoints

| File / Checkpoint | Architecture / Role | Verified Observations |
|---|---|---|
| `policies/stair_policy_router.py` (1225 lines) | `LoadedRLPolicy` (ONNX Runtime / TorchScript) + `StairPolicyRouter` | Hooks into `sim_env.compute_body_torques()` (`run_paintball_sim.py:925-929`) at 500 Hz physics / 50 Hz RL inference (`control_dt=0.02`). Supports `SONIC`, `STAIR` (`COMBAT` `12`-DOF or IsaacLab `37`-DOF), `ATHLETIC` (`29`-DOF `GENERAL` mode when `rifle_slung=True`), and optional `HURDLE` (`12`-DOF). |
| `policies/offhand_manipulator.py` (792 lines) | `OffhandManipulator` (7-DOF damped-least-squares Jacobian IK via `mujoco.mj_jac`) | Auto-discovers `*_hinge` doors (`lines 149-171`), `*hurdle*_top` / `climb_crate` barriers (`lines 174-224`), and `movable_crate*` bodies (`lines 227-245`). **Cheat forces found:** applies `mj_data.xfrc_applied[crate.body_id, 0:2] = dir_xy * 38.0` (`lines 681-684`) when pushing crates, and `mj_data.qfrc_applied[door.dof_adr] = door_tau` (`lines 745, 749, 772`, up to `±11.0 N·m`) when opening doors while holding hands at `standoff_m=0.08–0.10` (`lines 701, 726`). |
| `policies/checkpoints/gndm_unified/policy.onnx` (1,268,809 B) | `COMBAT` policy (`GNDM-Paintball-Decoupled-G1-v0`, Run 8 `model_14000`) | Verified ONNX I/O: `obs [1, 292] -> actions [1, 12]` (`action_scale=0.25`, `joint_order=mujoco`). `obs_terms` (`observation_names` metadata): `base_lin_vel(3)`, `base_ang_vel(3)`, `projected_gravity(3)`, `joint_pos(29)`, `joint_vel(29)`, `actions(12)`, `command(3)`, `height_scan(187)`, `stance_height_cmd(1)`, `aim_pitch_yaw_cmd(3)`, `upper_body_target(17)`, `lean_cmd(1)`, `jump_cmd(1)` = `292`. Accompanying `env.yaml` & `agent.yaml` present. |
| `policies/checkpoints/gndm_athletic/policy.onnx` (1,265,331 B) | `GENERAL` 29-DOF policy (`GNDM-Athletic-G1-v0`, 8000 cumulative iters) | Verified ONNX I/O: `obs [1, 286] -> actions [1, 29]`. Embedded metadata includes `action_scale` (`0.25` legs/waist, `0.35` shoulders/elbows, `0.15` wrists), `joint_stiffness`, `joint_damping`, `default_joint_pos`. `obs_terms`: `base_lin_vel(3)`, `base_ang_vel(3)`, `projected_gravity(3)`, `joint_pos(29)`, `joint_vel(29)`, `actions(29)`, `command(3)`, `height_scan(187)` = `286`. |
| `policies/checkpoints/g1_rough_isaaclab/policy.onnx` (+ `.onnx.data`, ~1.32 MB) | Pretrained `cagataydev/strands-isaaclab-g1-rough-policy` | Verified ONNX I/O: `obs [1, 310] -> actions [1, 37]`, `joint_order=isaaclab_g1_37`, `env.yaml` + `record.json` present (`policies/checkpoints/README.md`). |
| `policies/checkpoints/gndm_hurdle/policy.onnx` | Specialist hurdling fallback (`stair_policy_router.py:202-216`) | **Not present** in `policies/checkpoints/` (only logged under `training/logs/rsl_rl/gndm_g1_hurdle/2026-12-14_05-39-46/2026-12-14_05-39-46.onnx`). |

- **Dual-mode physical rifle swap (`policies/stair_policy_router.py:441-478`):** Switching `COMBAT <-> GENERAL` swaps geom visibility and moves the `1.5 kg` rifle inertia between `m4a1_rifle` (on `right_wrist_yaw_link`) and `m4a1_rifle_slung` (on `torso_link`) via `mj_setConst` on scratch `MjData`, and toggles the `left_hand_handguard` MuJoCo weld equality constraint (`mj_data.eq_active`).

---

### 1.2 `training/` Directory, `mjlab` Tasks, Rewards, & Logs

- **Package & Entrypoints:**
  - `training/pyproject.toml`: `gndm-train` (`0.1.0`), installed editable in `.venv_train`.
  - `training/scripts/setup_train_env.sh`: creates isolated `.venv_train` (Python 3.11) with `torch==2.11.0+cu128`, `warp-lang>=1.15.0`, `mujoco-warp~=4.0.1`, `mujoco-core[rendering]~=4.0.1`, `rsl-rl-lib==5.5.2`, `mjlab @ git+https://github.com/mujocolab/mjlab.git`, `onnxscript`, `onnxruntime`, `imageio-ffmpeg<0.8`, `mediapy>=1.2.7`.
  - `training/scripts/train_gndm.py`: registers GNDM tasks (`register_gndm_tasks()`), `chdir`s to `training/`, and delegates `train` / `play` / `list` to `mjlab.scripts.train` / `mjlab.scripts.play`.
  - `training/scripts/export_to_gndm.py`: copies exported ONNX + metadata to `policies/checkpoints/gndm_unified/policy.onnx` and generates `sim/configs/gndm_unified_policy_config.yaml`.
  - `training/scripts/warmstart_expand_obs.py`: expands RSL-RL actor/critic input weights & obs normalizers when adding new observation dimensions (e.g., `290 → 292`).

- **Registered `mjlab` Tasks (verified via `train_gndm.py list` in `.venv_train`):**
  1. `GNDM-Paintball-Decoupled-G1-v0` (`training/gndm_train/tasks/g1_paintball_env_cfg.py:377-399`):
     - Extends `mjlab.tasks.velocity.config.g1.env_cfgs.unitree_g1_rough_env_cfg`.
     - Upgrades leg PD gains (`_upgrade_leg_actuators_for_stairs`, lines 70-126): hip pitch/yaw `kp=100, kd=3.5, effort=88`; hip roll `kp=100, kd=4.5, effort=139`; knee `kp=150, kd=4.5, effort=139`; ankle `kp=40, kd=2.0, effort=50`.
     - Actions: `12` leg DOFs (`scale=0.25`); upper 17 DOFs driven each step by `apply_upper_body_aim_targets` (`tactical_events.py:106-129`).
     - Commands (`rifle_aim_command.py`): `twist` (`lin_vel_x` curriculum up to `(-0.9, 1.6) m/s`) + `rifle_aim` (`target_height` 50% stand `0.74 m`, 28% crouch `0.50–0.72 m`, 22% kneel `0.38 m` with 60% RSI; `aim_pitch`, `aim_yaw`, `lean_cmd`, `jump_cmd`, 22% `offhand_reach_prob`).
     - Terrains: `LinearStairsTerrainCfg` (26%), `BarrierHurdleTerrainCfg` (20%), `pyramid_stairs_inv` (18%), `hf_pyramid_slope_inv` (12%), `pyramid_stairs` (10%), `hf_pyramid_slope` (8%), `flat` (6%).
     - PPO (`gndm_paintball_ppo_runner_cfg`, lines 416-452): Actor/Critic MLP `(512, 256, 128)` ELU + `obs_normalization=True`, `num_steps_per_env=24`, `entropy_coef=0.004`, `lr=1e-3` adaptive.
  2. `GNDM-Paintball-Rough-G1-v0` (`g1_paintball_env_cfg.py:401-413`): Full 29-DOF variant with `track_upper_body_rifle` reward (`weight=2.5`).
  3. `GNDM-Athletic-G1-v0` (`training/gndm_train/tasks/g1_athletic_env_cfg.py:1-308`):
     - Full 29-DOF actions (`scale`: `0.25` legs/waist, `0.35` shoulders/elbows, `0.15` wrists); real Unitree effort limits (`88 / 139 / 50 / 25 / 5 N·m`, `hip_roll` `88 N·m`).
     - Terrains: `HurdleCourseTerrainCfg` (38%, concentric 4-sided `0.12–0.48 m` rings), `ClimbBoxesTerrainCfg` (38%, concentric 4-sided `0.14–0.44 m` 1-tier/2-tier crates up to `0.84 m`), `LinearStairsTerrainCfg` (8%), `pyramid_stairs_inv` (5%), `hf_pyramid_slope_inv` (5%), `flat` (6%).
     - Rewards (`athletic_rewards.py`): `athletic_hurdle_clearance` (22.0), `athletic_box_climb` (20.0), `athletic_landing_stability` (1.5), `athletic_hurdle_clip` (-2.0), `athletic_shin_contact` (-2.5), `track_linear_velocity` (8.0), `track_angular_velocity` (4.2), `track_stance_height` (1.20), `upper_body_natural_pose` (0.45).
     - DR: `slung_rifle_torso_mass` (`+0.90..2.30 kg` on `torso_link`) + `inspire_hands_mass` (`+0.20..1.00 kg` on pelvis).
  4. `GNDM-Hurdle-G1-v0` (`training/gndm_train/tasks/g1_hurdle_env_cfg.py:1-152`): 12-DOF specialist hurdling (`obs=292`, `always_jump_mode=True`).

- **Existing Training Logs (`training/logs/rsl_rl/`):**
  - `gndm_g1_paintball_decoupled/2026-12-14_03-48-54`: checkpoints `model_12500.pt` .. `model_14996.pt` + `model_14000.onnx`.
  - `gndm_g1_athletic/2026-12-14_06-57-15`: checkpoints `model_4500.pt` .. `model_7998.pt` + `2026-12-14_06-57-15.onnx`.
  - `gndm_g1_hurdle/2026-12-14_05-39-46`: `model_14000.pt` + `2026-12-14_05-39-46.onnx`.

---

### 1.3 Existing Combat / Locomotion / WBC Workflows & Physical Contact Findings

- **Justfile Workflows (`justfile:72-298`):**
  - **GR00T WBC examples (pure `thirdparty/GR00T-WholeBodyControl`):** `just gr00t-sim` + `just gr00t-deploy` (C++ binary `thirdparty/GR00T-WholeBodyControl/gear_sonic_deploy/target/release/g1_deploy_onnx_ref` exists and is 6.1 MB), `just gr00t-decoupled`, `just gr00t-motionbricks`.
  - **Paintball combat workflows:**
    - `just paintball-sim [scene] [spawn]` + `just paintball-control` (or `just paintball-tmux`): `run_paintball_sim.py` + PTY arrow-key wrapper `run_gr00t_arrow_control.py`.
    - `just paintball-rifle-sim [scene] [spawn]` + `just paintball-rifle-control` (or `just paintball-rifle`): `run_paintball_sim.py --rifle` (launches `gameplay_viewer.py` with `StairPolicyRouter` + `HeadRGBDSensor` + `Lidar3DSensor` + `OffhandManipulator` + `BulletSystem`) + `run_rifle_zmq_controller.py`.
    - `just paintball-stairs`: shortcut for `paintball-rifle two-level stairs` using `sim/configs/stair_policy_config.yaml`.
    - `just paintball-unified [scene] [spawn]`: runs `paintball-rifle-sim` with `--stair-config /workspace/sim/configs/gndm_unified_policy_config.yaml` (sets `default_route_mode: STAIR` -> `blend_alpha = 1.0` immediately, overriding GEAR-SONIC torques in `compute_body_torques()`).
  - **Scene generation & inspection:** `just generate-scenes`, `just view-scene`, `just pose-rifle`.
  - **ROS 2 (`src/`):** `src/` currently contains 0 files (`find_by_name` returned 0 results).

- **All External/Cheat Force (`qfrc_applied` / `xfrc_applied`) Locations Found Outside `thirdparty/`:**
  1. `policies/offhand_manipulator.py:681-684`: `mj_data.xfrc_applied[crate.body_id, 0:2] = dir_xy * 38.0` (crate pushing).
  2. `policies/offhand_manipulator.py:745, 749, 772`: `mj_data.qfrc_applied[door.dof_adr] = door_tau` (door opening).
  3. `sim/runners/run_paintball_sim.py:970-979`: `sim_env.mj_data.xfrc_applied[rifle_body_id, 0:6]` and `sim_env.mj_data.xfrc_applied[torso_body_id, 0:3]` (gunshot physical recoil impulse from `sim/configs/rifle_config.yaml:42-50`).
  4. *(Note inside unmodified `thirdparty/`)*: `thirdparty/GR00T-WholeBodyControl/gear_sonic/utils/mujoco_sim/base_sim.py:412-414` writes `mj_data.xfrc_applied[self.band_attached_link]` when `elastic_band.enable` is True (disabled via `--no-band` CLI flag in `run_paintball_sim.py:652-654,801-802` or pressing `9`).

- **Physical Collision Geometry Audit (for R1):**
  - **Feet (`thirdparty/.../g1_29dof_with_hand.xml:141,202`):** `left_ankle_roll_link` and `right_ankle_roll_link` each have a physical collision box `<geom type="box" size="0.085 0.03 0.005" pos="0.035 0 -0.03" />` (active `contype=1, conaffinity=1`).
  - **Hands in `--rifle` mode (`sim/runners/run_paintball_sim.py:316-345`):** `run_paintball_sim.py` explicitly sets `contype="0" conaffinity="0"` on Dex3 palm/finger geoms (`lines 317-318, 323-324`) AND adds the 5-finger Inspire hand visual meshes with `contype="0" conaffinity="0"` (`lines 343-344`), and `m4a1_rifle` / `m4a1_rifle_slung` geoms also have `contype="0" conaffinity="0"` (`lines 393-394, 468-469`). Only `left_wrist_yaw_link` / `right_wrist_yaw_link` mesh geoms (`g1_29dof_with_hand.xml:311,462`) retain default collision.
  - **Doors & Handles (`sim/mjcf/generate_scenes.py:428-474`):** Hinged `door_*_panel` (`mass="3.0"`, `size=(w/2 - 0.01, 0.026, h/2 - 0.01)`) has collision enabled (`condim="3"` default), hinge joint `damping="1.2"`, `frictionloss="0.25"`, `armature="0.05"`, `range="-2.15 2.15"`. However, `door_*_kickplate` (`lines 451-452`) and `door_*_handle_*` (`lines 464-465`) have `contype="0" conaffinity="0"`.

---

### 1.4 Docker `gndm-dev` Environment, GPU, Venvs, and EGL Rendering

Verified by live execution inside `gndm-dev`:
- **Container status:** `gndm-dev` (`image: gndm-ros2-jazzy:latest`, `Up 14 hours`).
- **Host vs Container command execution:**
  - `just <recipe>` on host checks `[ -f /.dockerenv ]` and automatically delegates to `./scripts/dev.sh exec just <recipe>` (`justfile` + `scripts/dev.sh:106-113`).
  - Direct container execution: `docker exec gndm-dev bash -c '...'`.
- **Critical `LD_LIBRARY_PATH` environment quirk:**
  - `docker/Dockerfile:23` sets `LD_LIBRARY_PATH=/opt/TensorRT/lib:/opt/onnxruntime/lib:/usr/local/cuda/lib64`.
  - Running `nvidia-smi` with that default fails: `nvidia-smi: symbol lookup error: /opt/TensorRT/lib/libc.so.6: undefined symbol: __nptl_change_stack_perm, version GLIBC_PRIVATE`.
  - Running with **`LD_LIBRARY_PATH=""`** resolves this cleanly (matching `justfile:256,277` and `training/scripts/setup_train_env.sh:54`):
    - GPU verified: `NVIDIA GeForce RTX 5070 Laptop GPU, 620.85.02, 8151 MiB, 7767 MiB` free.
- **Python Environments:**
  - **`.venv_train` (`/workspace/.venv_train`, Python 3.11):**
    - `torch==2.11.0+cu128` (`cuda: True`, `NVIDIA GeForce RTX 5070 Laptop GPU`)
    - `mujoco==4.0.1`, `mjlab` (installed at `/workspace/.venv_train/lib/python3.11/site-packages/mjlab/__init__.py`), `rsl-rl-lib`, `mujoco-warp`, `warp-lang`, `PIL`, `imageio`, `mediapy`
    - Offscreen EGL rendering verified with `LD_LIBRARY_PATH="" MUJOCO_GL=egl`: `mujoco.Renderer(m, 64, 64)` returned `(64, 64, 3)` uint8, mean `64.05`.
  - **`.venv_sim` (`/workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim`, Python 3.11, DO NOT MODIFY):**
    - `torch==2.11.0+cu128` (`cuda: True`), `mujoco==4.1.0`, `onnxruntime==1.32.0` (`['AzureExecutionProvider', 'CPUExecutionProvider']`), `PIL`, `cv2`, `av`, `yaml`, `zmq` (`imageio` and `mediapy` are NOT installed in `.venv_sim`; GIFs in `.venv_sim` should use `PIL.Image.save(..., save_all=True)` or `ffmpeg 6.1.1` which is installed in container PATH).
    - Offscreen EGL rendering verified with `LD_LIBRARY_PATH="" MUJOCO_GL=egl`: `mujoco.Renderer(m, 64, 64)` returned `(64, 64, 3)` uint8, mean `64.05`.
- **Current Repo Git Status:**
  - Root repo already has local uncommitted modifications (`README.md`, `justfile`, `policies/`, `sim/`, `training/`) from prior development.
  - `thirdparty/GR00T-WholeBodyControl` shows only `?? motionbricks/motionbricks/motion_backbone/models/__pycache__/` (untracked pycache). `thirdparty/unitree_ros` is clean.

---

## 2. Logic Chain

1. **R1 ("zero `qfrc_applied` and zero `xfrc_applied`" + physical contact) requires targeted code & MJCF/geom fixes:**
   - Because `OffhandManipulator` explicitly writes `mj_data.qfrc_applied[door.dof_adr]` (`offhand_manipulator.py:745`) and `mj_data.xfrc_applied[crate.body_id]` (`lines 681-682`) while stopping the IK hand `0.08–0.10 m` short of the door (`lines 701, 726`), all door and crate manipulation currently bypasses physical contact.
   - Furthermore, because `run_paintball_sim.py:316-345` disables collision (`contype="0" conaffinity="0"`) on all hand/palm/finger geoms in `--rifle` mode, simply removing `qfrc_applied`/`xfrc_applied` without adding/enabling hand/palm/forearm collision geometry would prevent physical hand-to-door or hand-to-crate force transfer.
   - Meanwhile, G1's feet (`g1_29dof_with_hand.xml:141,202`) already have box sole collision geoms, and `door_*_panel` (`generate_scenes.py:429-438`) already has collision enabled, so foot-kicking a door (and optionally enabling kickplate collision) can generate real physical contact forces once the policy/controller drives a physical kick trajectory into the door panel.
   - Lastly, `run_paintball_sim.py:970-979` (`xfrc_applied` on rifle/torso for firing recoil) and `base_sim.py:412` (`elastic_band` unless `--no-band` is passed) also write `xfrc_applied` at runtime; both must be accounted for in R1 compliance and automated zero-cheat-force assertions.
2. **Existing RL policies & `mjlab` training provide a ready foundation for the General Soldier Policy:**
   - `StairPolicyRouter` already executes `gndm_unified` (`292→12` `COMBAT` policy) and `gndm_athletic` (`286→29` `GENERAL` policy) natively in MuJoCo (`blend_alpha=1.0`) without requiring GEAR-SONIC C++ ZMQ processes, making headless automated evaluation and EGL GIF capture in `.venv_sim` straightforward.
   - `.venv_train` + `mjlab` + RTX 5070 (8 GiB VRAM) is already functional with `LD_LIBRARY_PATH=""`, supporting `1024` parallel envs in `GNDM-Paintball-Decoupled-G1-v0` and `GNDM-Athletic-G1-v0`, so new or fine-tuned obstacle/kick/push skills can be trained or integrated cleanly without modifying `.venv_sim` or `thirdparty/`.

---

## 3. Caveats

- `sim/runners/pose_rifle_stance.py`, `sim/mjcf/build_g1_rifle_pose.py`, `sim/mjcf/view_scene.py`, and lines `251–1261` of `sim/runners/gameplay_viewer.py` were not read line-by-line (surveyed via `README.md`, `run_paintball_sim.py`, and `grep_search` for `qfrc_applied`/`xfrc_applied`).
- `policies/checkpoints/gndm_hurdle/policy.onnx` does not exist at the configured fallback path (`stair_policy_router.py:203`), though `training/logs/rsl_rl/gndm_g1_hurdle/2026-12-14_05-39-46/` contains an `.onnx` export.
- `onnxruntime` in `.venv_sim` only advertises `['AzureExecutionProvider', 'CPUExecutionProvider']` (CPU inference for policy ONNX evaluation, which is fast for small MLPs at 50 Hz).
- Live interactive GUI/tmux execution (`just paintball-unified`, `just gr00t-deploy`) was not launched in this read-only survey.

---

## 4. Conclusion

1. **Remove cheat forces and restore physical hand collision:** Eliminate `qfrc_applied` and `xfrc_applied` in `policies/offhand_manipulator.py` (`lines 680-685, 742-773`), address `xfrc_applied` recoil in `sim/runners/run_paintball_sim.py:969-980` (e.g. actuator/joint recoil or ballistic recoil without `xfrc_applied`), run with `--no-band` during zero-cheat-force verification (to keep `base_sim.py` `xfrc_applied == 0`), and add/enable physical collision primitives on the 5-finger Inspire hands / palms (and door kickplates/handles as needed) in `run_paintball_sim.py` / `generate_scenes.py`.
2. **Build General Soldier Policy & Obstacle Course on existing `mjlab` + `StairPolicyRouter` stack:** Use `.venv_train` (`LD_LIBRARY_PATH=""`) with `GNDM-Athletic-G1-v0` (`286→29`) and `GNDM-Paintball-Decoupled-G1-v0` (`292→12`) to train/compose physical door-pushing, door-kicking, crate/hurdle/stair traversal, and combat aiming/shooting, and evaluate headlessly in `.venv_sim` (`LD_LIBRARY_PATH="" MUJOCO_GL=egl`) using `PIL` or `ffmpeg` for GIF capture.
3. **Preserve regression & constraint boundaries:** Keep `thirdparty/GR00T-WholeBodyControl`, `thirdparty/unitree_ros`, and `.venv_sim` untouched, and preserve `just paintball-*` / `just gr00t-*` workflows.

---

## 5. Verification Method

All observations above can be independently verified with read-only commands:
- **Check cheat forces:** `grep -rn "qfrc_applied\|xfrc_applied" /home/sgk/Projects/GNDM/policies /home/sgk/Projects/GNDM/sim /home/sgk/Projects/GNDM/training`
- **Inspect hand collision disabling:** `sed -n '310,346p' /home/sgk/Projects/GNDM/sim/runners/run_paintball_sim.py`
- **Verify `gndm-dev` GPU, tasks, and EGL offscreen rendering:**
  ```bash
  docker exec gndm-dev bash -c '
    LD_LIBRARY_PATH="" nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free --format=csv,noheader &&
    LD_LIBRARY_PATH="" /workspace/.venv_train/bin/python /workspace/training/scripts/train_gndm.py list &&
    LD_LIBRARY_PATH="" MUJOCO_GL=egl /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python -c "import mujoco; m=mujoco.MjModel.from_xml_string(\"<mujoco><worldbody><geom type=\\\"plane\\\" size=\\\"1 1 0.1\\\"/></worldbody></mujoco>\"); d=mujoco.MjData(m); r=mujoco.Renderer(m,64,64); r.update_scene(d); print(r.render().shape)"
  '
  ```
- **Verify ONNX checkpoints:** Inspect shapes and metadata in `/workspace/policies/checkpoints/{gndm_unified,gndm_athletic,g1_rough_isaaclab}/policy.onnx` via `onnxruntime.InferenceSession`.
