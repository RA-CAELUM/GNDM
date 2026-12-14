# Survey Explorer 3 Handoff — Tests, Rendering/GIFs & Requirements Mapping

**Core Finding:** The GNDM repository currently has **zero automated tests, verification scripts, CI workflows, or GIF/video rendering scripts**, and its existing door/crate manipulation in `policies/offhand_manipulator.py` explicitly relies on **contactless hand waving (`8–10 cm` standoff) paired with cheat forces (`qfrc_applied` on door hinges, `xfrc_applied` on crates)** while `sim/runners/run_paintball_sim.py` disables all hand and rifle collision geometry (`contype="0" conaffinity="0"`). Furthermore, no physical foot-kick door breaching mechanism, sequential combat obstacle course, or `README.md` process GIFs exist, though headless `MUJOCO_GL=egl` rendering (`mujoco.Renderer`), `PIL`, `cv2`, and `/usr/bin/ffmpeg` are already available and verified inside `gndm-dev` `.venv_sim`.

---

## 1. Observation

### 1.1 Existing Tests, Verification Harnesses & CI/Dev Workflows
- **File search results (`find_by_name` & `grep_search` across `/home/sgk/Projects/GNDM` excluding `thirdparty/`, `.venv*/`, `.git/`, `training/logs/`):**
  - `*test*`: 0 test files (`log/latest`, `log/latest_list` only).
  - `*verify*`: 0 files.
  - `pytest`: 0 matches in any `.py` file; verified inside running container `gndm-dev` that `pytest` is **NOT installed** in either `.venv_sim` or `.venv_train`.
  - `.github/` or CI config: none present (`src/` is also empty: `0` results).
- **Available workflows (`justfile:1-324`, `scripts/dev.sh:1-152`):**
  - Environment & build: `just check-env`, `just colcon-build`, `just setup-sim`, `just setup-train`.
  - Scene generation & viewing: `just generate-scenes`, `just view-scene {flat|two-level}`.
  - Interactive sims: `just paintball-sim`, `just paintball-rifle`, `just paintball-stairs`, `just paintball-unified {scene} {spawn}`.
  - RL training & export: `just train-paintball`, `just train-athletic`, `just play-paintball`, `just export-paintball-policy`, `just export-athletic-policy`.
- **Headless simulation gap (`sim/runners/run_paintball_sim.py:685-688, 769, 908-1013`):**
  - `run_paintball_sim.py` defines `--headless` (`line 685`), **however** `use_gameplay_viewer = args.rifle and not args.headless and not args.classic_viewer` (`line 769`).
  - `StairPolicyRouter` (`lines 917-930`) and `OffhandManipulator` (attached via `gameplay_viewer.py:558-564`) are **only instantiated inside `if use_gameplay_viewer:`** (`lines 908-1005`). Thus `--headless` bypasses both the unified/athletic policies and offhand manipulation.
- **Uncommitted evaluation claims (`training/README.md:48-68`):**
  - Reports live MuJoCo pass rates (e.g., `10/10` hurdles `30–48 cm`, `10/10` 2-tier crate climbs `50–88 cm`, `2/2` auto-door breaching `-86.7°` to `-97.9°`, `2-hand movable crate pushing +3.50 m`), **but no evaluation scripts exist in the repo** and door/crate tests used the cheat-force code currently on disk.

### 1.2 Rendering, Camera Setup, Video/GIF Capture & `README.md` Media Assets
- **GIF / Video capture scripts:**
  - `find_by_name` for `*gif*`, `*render*`, and `grep_search` for `imageio` in `sim/`: **0 results**.
- **Existing rendering & camera code:**
  - `sim/runners/gameplay_viewer.py:499-1260`: GLFW OpenGL interactive viewport (`1280x720` or `F11` fullscreen) using `MjvScene`, `MjrContext`, `MjvCamera`, smooth third-person over-the-shoulder follow camera (`_update_tpv`, `lines 861-886`, `cam_dist=2.65`, `cam_el=-0.14 rad`), `BulletSystem` dynamic `MjvGeom` tracers/muzzle-flash/splats (`lines 84-356`), `CrosshairHUD` (`lines 443-497`), and `mjr_overlay` HUD (`lines 1192-1248`).
  - `sim/sensors/head_rgbd.py:123-150`: Demonstrates `mjFB_OFFSCREEN` rendering via `mjr_setBuffer` + `mjr_render` + `mjr_readPixels` on the active GLFW context (`160x120` @ 15 Hz) from `head_camera` (`g1_29dof_with_hand.xml:225`).
  - `sim/sensors/lidar_3d.py:115-250`: Uses `mujoco.mj_multiRay` (CPU, zero GL required) + OpenGL radar overlay.
  - `sim/runners/run_paintball_sim.py:804-880`: Attaches `_apply_tpv` follow camera to MuJoCo's viewer when `--classic-viewer` is used.
- **Verified headless offscreen rendering & GIF tooling inside `gndm-dev`:**
  - Executed read-only probe in `gndm-dev`:
    - `.venv_sim` (`/workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python`): `mujoco 4.1.0`, `PIL 13.0.0` (Pillow), `cv2 4.11.0`, `onnxruntime 1.32.0`, `zmq 27.3.0`, `glfw 2.11.1`. (`imageio` missing; `pytest` missing.)
    - Container system binary: `/usr/bin/ffmpeg` installed (`docker/Dockerfile:38`).
    - `MUJOCO_GL=egl` + `mujoco.Renderer(m, height=64, width=64)` succeeded: `EGL offscreen render OK: (64, 64, 3) uint8`.
    - `.venv_train` (`/workspace/.venv_train/bin/python`): `mujoco 4.0.1`, `mjlab`, `torch 2.11.0+cu128`, `PIL 13.0.0`, `mediapy 1.2.7`, `imageio 2.38.2`.
- **Current `README.md` & `docs/assets/`:**
  - `docs/assets/` contains only 3 files: `gndm-banner.svg` (`9,850 B`), `gndm.jpeg` (`2,453,669 B`), `Gemini_Generated_Image.jpeg` (`2,506,189 B`). Zero `.gif` or `.mp4` files exist.
  - `README.md` (`222` lines) embeds only `gndm-banner.svg` (`line 2`) and `gndm.jpeg` (`line 6`). Its workspace tree (`lines 14-58`) omits `training/` and `policies/offhand_manipulator.py`, and there is no Combat Obstacle Course or General Soldier Policy section or GIF gallery.

### 1.3 Cheat Forces, Contactless Waving, Missing Colliders & Door/Obstacle Mechanisms
Direct verbatim findings across the codebase:

1. **Cheat hinge torque on doors (`policies/offhand_manipulator.py:738-750, 771-772`):**
   ```python
   # policies/offhand_manipulator.py:742-745
   cur_q = float(mj_data.qpos[door.qpos_adr])
   cur_dq = float(mj_data.qvel[door.dof_adr])
   door_tau = float(np.clip(12.5 * (self._door_q_ref - cur_q) - 3.2 * cur_dq, -11.0, 11.0))
   mj_data.qfrc_applied[door.dof_adr] = door_tau
   ```
   Also zeroed at `lines 749, 772`.

2. **Cheat external force on movable crates (`policies/offhand_manipulator.py:679-684`):**
   ```python
   # policies/offhand_manipulator.py:679-684
   # Gentle smooth crate glide force ONLY on the crate body (ZERO force on G1!) when palms brace face
   if face_dist < 0.62:
       mj_data.xfrc_applied[crate.body_id, 0] = float(dir_xy[0] * 38.0)
       mj_data.xfrc_applied[crate.body_id, 1] = float(dir_xy[1] * 38.0)
   else:
       mj_data.xfrc_applied[crate.body_id, :2] = 0.0
   ```

3. **Explicit contactless waving standoff (`policies/offhand_manipulator.py:541-555, 701, 726`):**
   ```python
   # policies/offhand_manipulator.py:541-554
   def _safe_reach_target(
       self, mj_data: mujoco.MjData, raw_target_w: np.ndarray, standoff_m: float = 0.08, *, sh_body_id: int | None = None
   ) -> np.ndarray:
       """Clamp target inside comfortable shoulder reach with standoff so arm never jams door or pulls G1."""
   ```
   Called with `standoff_m=0.08` (`line 701`) and `standoff_m=0.10` (`line 726`), intentionally keeping palms 8–10 cm short of the door handle while `qfrc_applied` opens the door.

4. **Hand & rifle collision geometry disabled (`sim/runners/run_paintball_sim.py:310-345, 387-396, 464-471`):**
   - `lines 313-324`: Sets `rgba="0 0 0 0"`, `contype="0"`, `conaffinity="0"` on Dex3 palm meshes (`left_hand_*`, `right_hand_*` on wrist links) and on all Dex3 finger bodies (`left_hand_*`, `right_hand_*`).
   - `lines 335-345`: Injects posed 5-finger Inspire hand meshes onto `left_wrist_yaw_link` / `right_wrist_yaw_link` with `contype="0"`, `conaffinity="0"`.
   - `lines 387-396` and `464-471`: Sets `contype="0"`, `conaffinity="0"` on all `m4a1_rifle` and `m4a1_rifle_slung` meshes.
   - Result: In `--rifle` mode (both `COMBAT` and `GENERAL`), **all palms and fingers have zero collision geometry**; only the wrist stump (`left_wrist_yaw_link` / `right_wrist_yaw_link` in `g1_29dof_with_hand.xml:311, 462`) can collide.

5. **External recoil forces on robot torso & rifle (`sim/runners/run_paintball_sim.py:969-979`):**
   ```python
   # sim/runners/run_paintball_sim.py:969-973
   if rifle_body_id >= 0:
       sim_env.mj_data.xfrc_applied[rifle_body_id, 0:3] = env_scale * recoil_buf["rifle_force"]
       sim_env.mj_data.xfrc_applied[rifle_body_id, 3:6] = env_scale * recoil_buf["rifle_torque"]
   if torso_body_id >= 0:
       sim_env.mj_data.xfrc_applied[torso_body_id, 0:3] = env_scale * recoil_buf["torso_force"]
   ```

6. **Elastic band `xfrc_applied` on pelvis (`sim/runners/run_paintball_sim.py:781-803` & `thirdparty/GR00T-WholeBodyControl/gear_sonic/utils/mujoco_sim/base_sim.py:412`):**
   - `base_sim.py:412`: `self.mj_data.xfrc_applied[self.band_attached_link] = self.elastic_band.Advance(pose)` whenever `elastic_band.enable` is `True`.
   - In `run_paintball_sim.py:801-802`, `band.enable` defaults to `True` unless `--no-band` is passed (or `9` is pressed).

7. **Door & foot geometry (`sim/mjcf/generate_scenes.py:398-475` & `g1_29dof_with_hand.xml:136-143, 197-204`):**
   - `generate_scenes.py:398-475`: `add_hinged_door` builds a `3.0 kg` wooden panel (`range="-2.15 2.15"`, `damping="1.2"`, `frictionloss="0.25"`, `armature="0.05"`). Its `door_kickplate` (`lines 442-453`) has `contype="0" conaffinity="0"`, and `door_handle_*` (`lines 455-466`) also has `contype="0" conaffinity="0"`. There is **no** kick-breach door variant, latch/detent, or breakaway mechanism.
   - `g1_29dof_with_hand.xml:141, 202`: Each foot sole is only a `1 cm`-thick box (`size="0.085 0.03 0.005"` at `pos="0.035 0 -0.03"`), while the visual ankle/shoe mesh (`lines 136, 197`) has `contype="0" conaffinity="0"` — no toe/instep collider exists for forward kicks.

8. **Training tasks (`training/gndm_train/`):**
   - `g1_paintball_env_cfg.py` (`GNDM-Paintball-Decoupled-G1-v0`, checkpoint at `policies/checkpoints/gndm_unified/policy.onnx`): trains 12 leg DOFs + 17 analytical upper-body DOFs on stairs/ramps/hurdles/crouch/kneel/lean; `rifle_aim_command.py:241-250` only randomizes left-arm reaching angles (`offhand_reach_prob=0.22`) without physical door contact; `tactical_events.py:23-76` injects recoil via `write_root_link_velocity_to_sim` during RL training DR (no `qfrc_applied`/`xfrc_applied`).
   - `g1_athletic_env_cfg.py` (`GNDM-Athletic-G1-v0`, checkpoint at `policies/checkpoints/gndm_athletic/policy.onnx`): trains 29 body DOFs on `hurdle_course` (`0.12–0.48 m`), `climb_boxes` (`0.14–0.44 m` 2-tier), `linear_stairs_up`, ramps, flat using pure joint actuators (`88 / 139 / 50 / 25 / 5 Nm`). Neither training env includes hinged doors, movable crates, or kicking.

### 1.4 Hard Constraint Baseline (R5)
- `git status --short` on `/home/sgk/Projects/GNDM`: shows pre-existing uncommitted WIP edits across `README.md`, `justfile`, `policies/`, `sim/`, `training/`.
- `git -C thirdparty/GR00T-WholeBodyControl status --short`: only untracked `motionbricks/motionbricks/motion_backbone/models/__pycache__/`.
- `git -C thirdparty/unitree_ros status --short`: completely clean (empty).
- `gndm-dev` container is running (`Up 14 hours`); `.venv_sim` was probed read-only and remains unmodified.

---

## 2. Logic Chain

### Requirement-to-Codebase Gap Matrix (R1–R5 & Acceptance Criteria)

| ID | Requirement / Acceptance Criterion | Current State | Gap / Root Cause | Evidence |
|---|---|---|---|---|
| **R1** | Physical actuator & limb manipulation only; zero `qfrc_applied`/`xfrc_applied` on robot & objects; physical hand/limb colliders | **BROKEN / VIOLATED** | (1) `qfrc_applied` opens doors; (2) `xfrc_applied` pushes crates; (3) 8–10 cm standoff causes contactless waving; (4) `contype="0" conaffinity="0"` disables all hand/finger/rifle colliders; (5) `xfrc_applied` used for rifle/torso recoil; (6) `elastic_band` applies `xfrc_applied` unless `--no-band`; (7) no foot-kick controller or toe/instep collider. | `policies/offhand_manipulator.py:542,681-684,745`; `run_paintball_sim.py:313-345,387-396,801,969-979`; `base_sim.py:412`; `g1_29dof_with_hand.xml:141,202` |
| **R2** | General Soldier Policy for combat operations (pushing doors, kicking doors, manipulating obstacles, combat) | **PARTIAL** | `gndm_unified` (`COMBAT`) + `gndm_athletic` (`GENERAL`) + `StairPolicyRouter` cover locomotion, stairs, ramps, crouch, kneel, lean, aiming, hurdling, and 2-tier crate climbing. **Missing:** physical hand door-pushing, physical foot door-kicking, physical crate pushing, autonomous/end-to-end course execution, and headless router wiring. | `policies/stair_policy_router.py`; `training/gndm_train/tasks/g1_{paintball,athletic}_env_cfg.py`; `run_paintball_sim.py:769,908` |
| **R3** | Combat obstacle course (hand-pushed doors, foot-kicked doors, combat traversal obstacles) | **PARTIAL** | `paintball_flat.xml` & `paintball_two_level.xml` have scattered hurdles, 2-tier climb crates, movable crates, stairs, ramps, and 2 generic hinged doors. **Missing:** dedicated sequential obstacle course layout/scene for end-to-end policy evaluation and distinct kick-breachable door mechanics (latch/detent + collidable kickplate). | `sim/mjcf/generate_scenes.py:398-535,1003,1026-1033,1341,1367-1373` |
| **R4** | Process GIFs (training/dev, course traversal, hand push, foot kick, combat ops) embedded in `README.md` | **MISSING** | Zero GIFs, zero capture scripts, no obstacle course or General Soldier Policy documentation in `README.md`. EGL + `mujoco.Renderer` + `PIL` + `ffmpeg` are verified ready in `.venv_sim`. | `docs/assets/` (only 3 static files); `README.md:1-222`; container probe |
| **R5** | Leave `thirdparty/GR00T-WholeBodyControl`, `thirdparty/unitree_ros`, `.venv_sim` unmodified | **COMPLIANT (baseline)** | Currently clean; needs automated check in verification suite to enforce post-implementation compliance. | `git -C thirdparty/* status` |
| **AC1** | Automated check confirms zero `qfrc_applied` & `xfrc_applied` on robot & objects | **MISSING (would FAIL)** | No test script exists; 4 active `qfrc_applied`/`xfrc_applied` sources exist in current code. | `offhand_manipulator.py:681,745`; `run_paintball_sim.py:970-973`; `base_sim.py:412` |
| **AC2** | Telemetry verifies non-zero hand/upper-limb ↔ door contact force & door opens | **MISSING (would FAIL)** | No telemetry check; hands lack collision geoms and IK keeps 8–10 cm standoff. | `run_paintball_sim.py:313-345`; `offhand_manipulator.py:542,701,726` |
| **AC3** | Telemetry verifies non-zero foot/lower-limb ↔ door contact force & door breaches/opens | **MISSING** | No foot-kick mechanism, kick door, foot-kick collider, or telemetry check exists. | `generate_scenes.py:398-475`; `g1_29dof_with_hand.xml:141,202` |
| **AC4** | Automated end-to-end rollout completes obstacle course without falling/stalling | **MISSING** | No obstacle course rollout script; `--headless` skips `StairPolicyRouter` & `OffhandManipulator`. | `run_paintball_sim.py:769,908` |
| **AC5** | Existing combat simulation & evaluation workflows run without regression | **PARTIAL / UNTESTED** | Existing `just` recipes work manually, but no automated regression tests exist. | `justfile`; `find_by_name` (`*test*` = 0) |
| **AC6** | GIFs saved in repo, embedded in `README.md`, visually verified for real contact | **MISSING** | No GIF assets or visual verification yet. | `docs/assets/`; `README.md` |
| **AC7** | Repo status confirms `thirdparty/*` & `.venv_sim` unmodified | **CLEAN (needs final check)** | Baseline verified; must re-verify after implementation. | `git -C thirdparty/* status` |

---

## 3. Caveats

1. **Docker container vs. host Python:** `.venv_sim` and `.venv_train` symlinks resolve inside the `gndm-dev` Docker container (where all simulation, training, EGL rendering, and verification commands run), not directly on the NixOS host.
2. **Pre-existing dirty working tree:** `/home/sgk/Projects/GNDM` already has uncommitted modifications from prior development (including `offhand_manipulator.py`, `g1_athletic_env_cfg.py`, etc.). Any verification script checking R5 should check `thirdparty/GR00T-WholeBodyControl`, `thirdparty/unitree_ros`, and `.venv_sim` specifically rather than requiring the entire root repo to be clean of new/modified GNDM files.
3. **Training time vs. budget:** `gndm_athletic` and `gndm_unified` were trained for 8,000 and 14,000 iterations respectively on the RTX 5070 8 GiB GPU. Adding new RL skills (e.g., kicking or physical pushing) requires careful warmstarting (`training/scripts/warmstart_expand_obs.py` already exists!) or modular specialist skills to stay within GPU/time budgets.

---

## 4. Conclusion & Concrete Recommendations

### 4.1 Physical Collision Geometry Fixes (Without Touching `thirdparty/`)
1. **Enable lightweight primitive hand colliders in `sim/runners/run_paintball_sim.py`:**
   - Inside `_attach_rifle_and_inspire_hands`, keep `contype="0" conaffinity="0"` on the heavy visual STL meshes (fast rendering, no mesh snagging), **but add primitive box/capsule collision geoms** on `left_wrist_yaw_link` and `right_wrist_yaw_link` aligned to the Inspire palm/knuckle envelope (e.g., `pos="0.105 0.0 0.0"`, `size="0.055 0.024 0.042"`, `friction="0.9 0.005 0.0001"`, `contype="1"`, `conaffinity="1"`, `rgba="0 0 0 0"` or `group="3"`).
   - Ensure `left_hand_handguard` weld is deactivated during manipulation so the left arm moves freely, and keep `m4a1_rifle` geoms non-colliding during door/crate interactions (or add self-collision-safe `contype`/`conaffinity` bitmasks so the rifle never catches on the robot's own torso/arms while still optionally contacting world obstacles if desired).
2. **Add foot toe/instep collision box in `run_paintball_sim.py` (XML composition):**
   - `g1_29dof_with_hand.xml:141, 202` only provides a `1 cm` sole box (`z=-0.03`). Inject an invisible primitive toe/instep collider onto `left_ankle_roll_link` and `right_ankle_roll_link` (e.g., `pos="0.055 0 -0.015"`, `size="0.095 0.036 0.022"`, `contype="1" conaffinity="1"`, `friction="0.9 0.005 0.0001"`, `rgba="0 0 0 0"`) so forward foot kicks make deterministic, non-tunneling contact with door kickplates while keeping `thirdparty/GR00T-WholeBodyControl` untouched (R5).

### 4.2 Physical Door & Obstacle Mechanisms (Zero Cheat Forces)
1. **Hand-Pushed Door (`policies/offhand_manipulator.py` + `sim/mjcf/generate_scenes.py`):**
   - **Delete** `mj_data.qfrc_applied[door.dof_adr] = door_tau` (`offhand_manipulator.py:745`) and all `qfrc_applied` references.
   - **Remove** the `8–10 cm` contactless standoff (`standoff_m=0.08/0.10` in `_safe_reach_target`, `lines 542, 701, 726`). Instead, command the palm target **into** the door push-zone (e.g., `+0.06 m` past the door panel surface along the desired swing normal at `z ≈ 0.96–1.05 m`), with firm arm PD gains (`kp=60–80`) and synchronized forward pelvis velocity (`cmd_vx ≈ 0.35–0.50 m/s`) so real palm-to-door contact (`F_n ~ 15–50 N`) swings the hinge open (`> 60°`).
   - Enable `contype="1" conaffinity="1"` on `door_handle_*` (or add a dedicated collidable push-plate on the panel), tune door mass (`~2.5 kg`), `damping="0.45"`, `frictionloss="0.08"` so a 25 Nm humanoid arm pushes it smoothly without needing unrealistically high forces.
2. **Foot-Kicked Breaching Door (New Mechanism):**
   - **Door physics in `generate_scenes.py`:** Add a distinct kick-breach door (`add_kick_door` / `breach=True`) with:
     - Collidable steel/hazard kickplate (`contype="1" conaffinity="1"`, `z ∈ [0.10, 0.45]`, distinct red/yellow visual styling).
     - **Pure-contact physical latch/detent** (zero `qfrc_applied`): either (a) a small compliant physical bevel/ball-detent stop geom at the strike edge (`solref="0.015 1.0"`, small `0.015 m` overlap interference or spring-loaded latch pin/hinge) OR (b) elevated static hinge `frictionloss` (`~1.8–2.5 Nm`) + spring-return/breakaway latch body that requires a sharp foot-kick impulse (`F_peak > 40–100 N`) rather than a light brush, then swings wide open (`90°+`) once breached.
   - **Policy/controller for foot-kicking:** Single-leg balance + dynamic forward push-kick (`right_hip_pitch`, `right_knee`, `right_ankle_pitch`) is best handled via:
     - **Recommended:** Train a `kick_cmd`-conditioned RL skill (either in `GNDM-Athletic-G1-v0` via warmstart from `policies/checkpoints/gndm_athletic/policy.onnx`, or a dedicated specialist `GNDM-Kick-G1-v0` checkpoint routed by `StairPolicyRouter` on `kick_cmd`) that rewards left-foot single-leg support + high forward right-foot velocity at `z = 0.20–0.45 m` + crisp recovery, **OR** a closed-loop COM-shift + ballistic leg-swing controller tightly coupled with single-leg stance stabilization. Using `mjlab` RL (warmstarted from `gndm_athletic`) guarantees 100% real-torque stability on uneven/course transitions.
3. **Physical Crate Pushing & Recoil Compliance:**
   - **Delete** `mj_data.xfrc_applied[crate.body_id, :2]` (`offhand_manipulator.py:680-684`). Drive both palms `0.04 m` past the crate's near face (`z ≈ 0.65–0.75 m`) while walking forward (`cmd_vx ≈ 0.45 m/s`); with `mass=6.5 kg` and `friction=0.12–0.16`, real palm/forearm contact pushes the crate smoothly.
   - **Remove `xfrc_applied` recoil (`run_paintball_sim.py:969-979`)**: Keep the kinematic upper-body muzzle-climb (`stair_router.trigger_recoil_kick`) and camera recoil (`gameplay_viewer.py:669-675`), or apply symmetric internal joint-level shoulder/wrist recoil torques via `stair_router` PD targets — ensuring `mj_data.xfrc_applied` stays strictly `0.0` on every body.
   - **Default `--no-band` for autonomous/course verification runs** so `base_sim.py:412` never injects elastic-band `xfrc_applied` on `pelvis`.

### 4.3 Combat Obstacle Course & Policy Integration Architecture
- **Sequential Combat Obstacle Course (`sim/mjcf/generate_scenes.py` -> e.g., `combat_obstacle_course.xml`):**
  - Build a dedicated linear/L-shaped course with clear stage markers (`site` waypoints) combining:
    1. **Stage 1 (Start & Combat Firing):** Spawn grounded (`--no-band`), engage `COMBAT` stance, fire M4A1 at target plates (cover lean `Z`/`X`, crouch/kneel).
    2. **Stage 2 (Hand-Pushed Door):** Closed hinged door (`door_hand_*`) blocking corridor; robot approaches, releases C-clamp (or uses free hands), physically pushes door open with palm contact, traverses doorway.
    3. **Stage 3 (Athletic Traversal):** `40–46 cm` hurdle + `40/80 cm` 2-tier climb crate + pushable crate / low cover obstacle (in `GENERAL` 29-DOF mode).
    4. **Stage 4 (Foot-Kicked Breaching Door):** Latched/heavy `door_kick_*` with collidable kickplate; robot executes physical foot kick (`right_ankle_roll_link` contact force spike) to breach door open and advances.
    5. **Stage 5 (Elevated Combat Finish):** `15 cm` stairs or `15°` ramp to elevated platform, draw M4A1 (`COMBAT`), engage final targets at finish site.
- **Unify Headless & Interactive Execution:**
  - Refactor `StairPolicyRouter`, `OffhandManipulator`, and `BulletSystem` attachment out of `if use_gameplay_viewer:` in `run_paintball_sim.py` so headless rollouts, scripted/autonomous General Soldier Policy state machines, and EGL GIF capture share the exact same physics + control loop.

### 4.4 Telemetry Verification & Headless EGL GIF Pipeline
1. **Automated Verification Suite (`sim/tests/` or `scripts/verify_course.py`, runnable via `python -m unittest` inside `.venv_sim`):**
   - Step-by-step assertions inside the 500 Hz `mj_step` loop:
     - `assert np.allclose(mj_data.qfrc_applied, 0.0)` and `assert np.allclose(mj_data.xfrc_applied, 0.0)` at **every step** (AC1).
     - Contact telemetry parser scanning `mj_data.contact[:mj_data.ncon]` + `mj_contactForce(mj_model, mj_data, i, f6)`:
       - Accumulate `F_hand_door_max`, `impulse_hand_door`, and `max_abs_qpos[hand_door]` -> assert `F_hand_door_max > 5.0 N` & `|q_door| > 1.0 rad` (AC2).
       - Accumulate `F_foot_door_max`, `impulse_foot_door`, and `max_abs_qpos[kick_door]` -> assert `F_foot_door_max > 25.0 N` & `|q_kick_door| > 1.0 rad` (AC3).
     - End-to-end course rollout: assert zero falls (`pelvis_up > 0.70`), all stage waypoints reached within timeout (AC4).
     - Regression smoke tests on `paintball_flat.xml` and `paintball_two_level.xml` headless rollouts (AC5).
     - R5 git/venv integrity check: `git -C thirdparty/GR00T-WholeBodyControl status --porcelain`, `git -C thirdparty/unitree_ros status --porcelain`, and `.venv_sim` untouched (AC7).
2. **Headless EGL GIF Pipeline (`.venv_sim`, zero new packages required):**
   - Run with `MUJOCO_GL=egl`, `mujoco.Renderer(mj_model, height=540, width=960)`, reusing `BulletSystem.render_to_scene(renderer.scene, mj_data)` so tracer trails, muzzle flash, and paintball splats appear in GIFs!
   - Encode frames with `PIL.Image.save(..., save_all=True, ...)` or pipe raw RGB frames to `/usr/bin/ffmpeg` (`palettegen` + `paletteuse`, 15–20 fps) into `docs/assets/gifs/` (e.g., `training_progression.gif`, `obstacle_course_full.gif`, `hand_door_push.gif`, `foot_door_kick.gif`, `combat_operations.gif`).
   - Use dedicated close-up camera tracks for `hand_door_push.gif` and `foot_door_kick.gif` (plus optional MuJoCo contact-force arrow overlay via `renderer.scene` or `opt.flags[mjVIS_CONTACTFORCE]`) so visual inspection unmistakably proves genuine physical contact!

---

## 5. Verification Method

All findings in this report can be independently verified read-only with these exact commands and file inspections:

1. **Verify cheat forces & contactless standoff:**
   - `grep -n "qfrc_applied\|xfrc_applied\|standoff_m" policies/offhand_manipulator.py sim/runners/run_paintball_sim.py`
   - `grep -n "xfrc_applied" thirdparty/GR00T-WholeBodyControl/gear_sonic/utils/mujoco_sim/base_sim.py`
2. **Verify disabled hand/rifle/kickplate collisions:**
   - View `sim/runners/run_paintball_sim.py` lines `310-346`, `385-397`, `460-472`.
   - View `sim/mjcf/generate_scenes.py` lines `442-466`.
   - View `thirdparty/GR00T-WholeBodyControl/gear_sonic/data/robot_model/model_data/g1/g1_29dof_with_hand.xml` lines `136-143`, `197-204`, `303-390`.
3. **Verify absence of tests, GIF scripts, and `README.md` GIFs:**
   - `find . -maxdepth 4 -not -path './thirdparty*' -not -path './.venv*' -not -path './.git*' -not -path './training/logs*' \( -iname '*test*' -o -iname '*verify*' -o -iname '*.gif' -o -iname '*gif*' \)`
   - Inspect `docs/assets/` and `README.md`.
4. **Verify container `.venv_sim` EGL + Pillow + ffmpeg readiness (read-only):**
   - `docker exec gndm-dev bash -c "MUJOCO_GL=egl /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python -c 'import mujoco, PIL, cv2; print(mujoco.__version__, PIL.__version__, cv2.__version__)' && which ffmpeg"`
5. **Verify R5 baseline cleanliness:**
   - `git -C thirdparty/GR00T-WholeBodyControl status --short`
   - `git -C thirdparty/unitree_ros status --short`

**Invalidation conditions:** Any subsequent commits/edits to `policies/offhand_manipulator.py`, `sim/runners/run_paintball_sim.py`, `sim/mjcf/generate_scenes.py`, `README.md`, or creation of test/GIF scripts invalidate the corresponding gap status above and require re-running the verification commands.
