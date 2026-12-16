<p align="center">
  <img src="docs/assets/gndm-banner.svg" alt="gndm banner" width="100%">
</p>

<p align="center">
  <img src="docs/assets/gndm.jpeg" alt="gndm" width="400">
</p>


Humanoid robotics simulation and deployment workspace built on **Ubuntu 24.04**, **ROS 2 Jazzy**, **CUDA 12.8**, **MuJoCo**, and NVIDIA [GR00T-WholeBodyControl](https://github.com/NVlabs/GR00T-WholeBodyControl).

## Workspace Layout

```text
GNDM/
├── justfile                        # Task runner (works on host and inside container)
├── docker/
│   ├── Dockerfile                  # Ubuntu 24.04 + CUDA 12.8.1 + ROS 2 Jazzy + TensorRT 10.13 + ONNX Runtime + uv + tmux + just
│   ├── entrypoint.sh               # Auto-sources ROS 2 Jazzy and workspace overlay
│   ├── sim_bashrc                  # Interactive bashrc for GR00T sim panes (auto-activates .venv_sim + NVIDIA PRIME GLX)
│   └── tmux.conf                   # Preconfigured tmux (mouse, 50k scrollback, intuitive splits)
├── docker-compose.yml              # NixOS CDI NVIDIA GPU passthrough + PRIME GLX + X11/Wayland GUI + host networking
├── docs/                           # Project banners & documentation assets
│   └── assets/gifs/                # Process GIFs (training, course, hand door, foot kick, combat) + keyframes/ + capture_manifest.json
├── sim/                            # Pure MuJoCo / Python sim stack (no ROS 2 needed)
│   ├── assets/                     # Converted M4A1 rifle OBJ meshes & manifest
│   ├── configs/
│   │   ├── rifle_config.yaml            # Tunable rifle properties (RPM, muzzle velocity, recoil, trails, splats, mount)
│   │   ├── rifle_stance_pose.yaml       # Saved 53-DOF 5-finger Inspire bimanual C-clamp rifle stance
│   │   ├── stair_policy_config.yaml     # Drop-in pretrained G1 stair-climbing ONNX/TorchScript policy & router config
│   │   └── gndm_unified_policy_config.yaml  # COMBAT / GENERAL / KICK skill checkpoints for the General Soldier router
│   ├── sensors/
│   │   └── head_rgbd.py                 # Live MuJoCo head RGB-D camera, local height_scan, stair/ramp detector & PiP
│   ├── mjcf/
│   │   ├── generate_scenes.py      # Procedural MJCF paintball arena generator (--seed, --asymmetric)
│   │   ├── build_g1_rifle_pose.py  # Generates 53-DOF 5-finger Inspire G1 + welded M4A1 posing scene
│   │   ├── view_scene.py           # Standalone MuJoCo interactive scene viewer
│   │   └── scenes/
│   │       ├── assets/             # Generated heightfield terrain assets
│   │       ├── g1_rifle_pose.xml        # 5-finger Inspire G1 + welded M4A1 posing studio
│   │       ├── paintball_flat.xml       # Single-level flat CQB / speedball arena (no stairs/inclines)
│   │       ├── paintball_two_level.xml  # Two-level fort + stairs + incline ramps + heightfield terrain
│   │       └── combat_obstacle_course.xml  # General Soldier course: targets, hand door, hurdle, crate, climb, kick door, ramp
│   ├── runners/
│   │   ├── pose_rifle_stance.py         # Interactive MuJoCo rifle posing studio & YAML exporter
│   │   ├── run_paintball_sim.py         # Spawns GR00T G1 (+ optional --rifle & 5-finger hands) in paintball arenas
│   │   ├── run_gr00t_arrow_control.py   # Arrow-key PTY wrapper for GEAR-SONIC keyboard controller
│   │   ├── run_rifle_zmq_controller.py  # Arrow-key + crouch + kneel + rifle-stance ZMQ controller (port 5556)
│   │   ├── run_soldier_course.py        # Headless autonomous General Soldier course rollout (--no-band, --telemetry-out)
│   │   └── capture_gifs.py              # Headless EGL GIF capture + keyframe PNGs from real rollouts (just capture-gifs)
│   ├── telemetry.py                # Zero-cheat-force + hand/foot<->door/crate contact-force telemetry recorder
│   └── envs/                       # (Planned) Multi-agent paintball RL environments (projectiles, hitboxes, rewards)
├── policies/
│   ├── stair_policy_router.py           # Smoothly blends GEAR-SONIC <-> pretrained G1 stair ONNX/PT policy (+ rifle hold, KICK skill)
│   ├── general_soldier.py               # General Soldier Policy: autonomous combat obstacle-course executive (stage FSM)
│   ├── offhand_manipulator.py           # Pure-contact palm door pushing / two-hand crate shoving (zero cheat forces)
│   └── checkpoints/                     # Drop pretrained G1 stair-climbing `.onnx` or `.pt` checkpoint here
├── training/                       # mjlab RL tasks (COMBAT, GENERAL, KICK), train/export/warm-start scripts
│   └── scripts/export_kick_progression_onnx.py  # Intermediate kick checkpoints -> ONNX (training-progression GIF)
├── tests/                          # 4-tier E2E suite (run_e2e.py): course, zero cheat forces, doors, GIFs/README, R5
├── thirdparty.repos                # vcstool manifest (GR00T-WholeBodyControl, etc.)
├── thirdparty/                     # Gitignored external repos (contains COLCON_IGNORE)
├── src/                            # GNDM ROS 2 Jazzy packages (hardware bridges, teleop, visualization)
└── scripts/
    ├── dev.sh                      # Host helper (used by justfile; also runnable directly without just)
    ├── setup_thirdparty.sh         # Runs git lfs install + vcs import + git lfs pull inside container
    ├── setup_gr00t_sim.sh          # Installs all GR00T Python/C++/TensorRT/ONNX/checkpoint dependencies
    └── kill_procs.sh               # Gracefully stops GR00T / MuJoCo / ROS 2 processes (used by `just kill`)
```

## Quick Start

With [`just`](https://github.com/casey/just) installed on the host (e.g., `nix-shell -p just` or `pkgs.just` in NixOS) — or replace `just docker-<cmd>` with `./scripts/dev.sh <cmd>`:

1. **Build and start the dev container:**
   ```bash
   just docker-build
   just docker-up
   ```

2. **Verify GPU, CUDA, ROS 2 Jazzy, and tools:**
   ```bash
   just check-env
   ```

3. **Import third-party repos (`GR00T-WholeBodyControl` + Git LFS assets):**
   ```bash
   just import
   ```

4. **Install all GR00T-WholeBodyControl dependencies** (Python 3.11 `.venv_sim` with CUDA 12.8 PyTorch, `gear_sonic`, `decoupled_wbc`, `motionbricks`, CycloneDDS + `unitree_sdk2_python`, TensorRT 10.13, ONNX Runtime, C++ `gear_sonic_deploy`, and model checkpoints):
   ```bash
   just setup-sim
   ```

5. **Run GR00T simulation examples (no ROS 2 needed):**
   ```bash
   # Open multi-pane tmux workspace inside container
   just docker-sim-tmux

   # Inside Pane 1 & Pane 2 (GEAR-SONIC Sim2Sim):
   just gr00t-sim           # Pane 1: MuJoCo viewer
   just gr00t-deploy        # Pane 2: C++ TensorRT SONIC controller

   # Or standalone Python MuJoCo demos:
   just gr00t-decoupled     # Decoupled WBC keyboard-controlled G1
   just gr00t-motionbricks  # MotionBricks interactive style locomotion
   ```

6. **Kill stuck sim / GR00T / ROS 2 processes (or stop the container):**
   ```bash
   just kill              # stop GR00T / MuJoCo / ROS 2 processes (keeps tmux open)
   just kill --tmux       # also kill all tmux sessions
   just docker-down       # stop and remove the container
   ```

## Paintball Arenas & Arrow-Key GR00T Control

Procedurally generated humanoid-scale MJCF arenas live in `sim/mjcf/scenes/`:
- **`paintball_flat.xml`** — Single-level flat CQB/speedball arena (`32m × 22m`, no stairs or inclines) with central killhouse, shoot-through windows, doorways, slatted fences, speedball snake lane, cover bunkers, and Red/Blue spawn sites.
- **`paintball_two_level.xml`** — Two-level tactical compound (`40m × 28m`) with a two-story fortress (`z = 0m` / `z = 2.4m`), catwalk bridges, flank sniper towers, two humanoid-traversable staircases, two walkable incline ramps (`~15°`), procedural outdoor `<hfield>` terrain hills/berms, windows, and fences.

### Generate or Inspect Scenes
```bash
# Inspect either arena in the MuJoCo interactive viewer
just view-scene flat
just view-scene two-level

# Regenerate randomized arena variants with any seed
just generate-scenes --seed 123
just generate-scenes --seed 7 --asymmetric
```

### Walk Around with GR00T (Arrow Keys)
Launch a 2-pane tmux workspace running the G1 MuJoCo simulator in a paintball arena alongside the arrow-key GEAR-SONIC controller:
```bash
# Single-level flat arena (spawns: red | blue | center | open)
just paintball-tmux flat red

# Two-level arena (spawns: red | blue | center | stairs | ramp | upper)
just paintball-tmux two-level red
just paintball-tmux two-level ramp
just paintball-tmux two-level stairs
just paintball-tmux two-level upper
```
*(Or launch the two panes manually inside the container: `just paintball-sim two-level ramp` and `just paintball-control`.)*

**Controls:**
1. In the **right pane** (controller), press **`]`** to activate the GR00T policy.
2. Click the **MuJoCo viewer window** and press **`9`** to drop G1 onto the ground.
3. Click back into the **right pane**, press **`Enter`** to enable **Planner Mode**, then **`2`** (walk) or **`3`** (run).
4. Drive G1 around the arena:
   - **`↑` / `↓`**: walk forward / backward
   - **`←` / `→`**: steer left / right
   - **`Shift+←` / `Shift+→`** *(or `,` / `.`)*: strafe left / right
   - **`q` / `e`**: turn in place
   - **`n` / `p`**: cycle motion styles (Locomotion, Squat, Boxing, Styled Walk…)
   - **`r`**: instant stop / zero momentum
   - **`o`**: emergency stop & exit *(or run `just kill` anytime)*

### Tactical Rifle Stance + Crouch (Flat Arena)
Equip Unitree G1 with the posed 5-finger Inspire hands + welded M4A1 rifle and drive locomotion, crouching, kneeling, and torso-pitch aiming via GEAR-SONIC's ZMQ planner interface (`--input-type zmq_manager`):
```bash
# Optional: tweak & re-export the 53-DOF bimanual rifle grip in MuJoCo Viewer
just pose-rifle

# Launch 2-pane tmux: G1 + M4A1 in flat paintball arena + WASD/Crouch ZMQ controller
just paintball-rifle             # defaults: flat red
just paintball-rifle flat open   # open mid-field lane
just paintball-rifle flat center # central CQB killhouse
```
*(Or launch the two panes manually: `just paintball-rifle-sim flat red` and `just paintball-rifle-control`.)*

**Controls (drive directly inside the fullscreen-ready MuJoCo gameplay window — zero MuJoCo rendering hotkeys!):**
1. Wait for `[READY (press ])]` in the right pane, then press **`]`** (directly in the gameplay window or terminal) to activate the policy with Planner Mode + C-Clamp Rifle Hold.
2. Press **`9`** in the gameplay window to drop G1 onto the ground.
3. Click inside the gameplay window (or press **`M`**) to lock FPS Mouse Aim, press **`F11`** for fullscreen, and drive:
   - **Left-Click** *(or `F`)*: **Shoot M4A1** with real physics + muzzle-climb recoil, glowing bullet tracer trails, muzzle flash, and paintball impact splats (**`B`** toggles `AUTO` ~650 RPM ↔ `SEMI`)
   - **`W` / `A` / `S` / `D`**: 8-way walk / crouch-walk / strafe (diagonals supported)
   - **`Shift` + `WASD`**: **Sprint** (`RUN`) while held
   - **Mouse Move** *(or `Q` / `E` / `U` / `J`)*: aim center-screen **FPS Crosshair** — the M4A1 barrel actively converges onto the exact 3D world point under the crosshair (works in both GEAR-SONIC & Unified/Stair modes); **`Esc`** unlocks cursor
   - **`T`**: **Toggle `COMBAT` (Shooting/Aiming, M4A1 in hands) ↔ `GENERAL` (M4A1 physically slung on back — 1.5 kg mass transfers to torso, both 5-finger Inspire hands free, 29-DOF Whole-Body RL!)** *(Left-Click/`F` while slung automatically quick-draws M4A1 back into `COMBAT` mode!)*
   - **`Space`**: **Pure-RL 29-DOF Athletic Hurdling & Crate Climbing (100% real Unitree actuator torques — ZERO external forces!)** — in `COMBAT` mode, tapping `Space` auto-slings the M4A1 onto G1's back, executes the 29-DOF whole-body hurdle leap (`46–48 cm` barriers) or 2-tier crate climb (`40–44 cm` steps up to `80–88 cm` sniper perches!), and auto-draws the M4A1 back to `COMBAT` once safely landed! In `GENERAL` mode, G1 hurdles and climbs automatically as you walk/sprint straight at any hurdle or crate!
   - **Two-Handed Tasks (`GENERAL` Mode) & Automatic Door Breaching (`COMBAT` + `GENERAL`)**:
     - Walk/sprint toward any closed hinged door (`< 2.15 m`): auto-opens via 1-arm off-hand IK in `COMBAT` (`-86.7°` to `-97.9°`, `min_up = 0.971`) or **2-arm push** in `GENERAL` (`-97.2°`, `min_up = 0.944`)!
     - Walk into any orange **movable tactical cover crate** in `GENERAL` mode: **both hands reach forward via dual-arm Jacobian IK to push the 6.5 kg crate up to `+3.5 m` across the arena** to reposition mobile cover!
   - **`Z` / `X`**: **Cover Lean / Peek Left / Right** (`+16.3 cm / -11.9 cm` ergonomic lateral peek, crouch/sprint auto-attenuated, `min_up = 0.95–0.98`, with automatic camera corner peek)
   - **`C`** / **`Ctrl`**: toggle **Crouch** (`IDEL_SQUAT` in place, `STEALTH_WALK` crouch-walk when moving)
   - **`K`**: toggle **One-Knee Kneel** (`IDEL_KNEEL` right-knee-down firing stance behind cover; auto-transitions to crouch-walk when moving)
   - **`-` / `=`**: adjust crouch / kneel pelvis height (`0.25–0.80 m`)
   - **`1` / `2` / `3` / `4`**: standing gait (`Slow Walk` / `Walk` / `Run` / `Gun Walk`)
   - **`U` / `J` / `H`**: aim crosshair Up / Down / Reset level
   - **`R`**: instant brake | **`O` / `Ctrl-C`**: emergency stop & exit
   - **`F4`**: toggle **FPS Crosshair & Barrel Pip** | **`F2`**: toggle Head RGB-D PiP | **`F3`**: toggle **360° LiDAR Radar Minimap** | **`L`**: toggle 3D LiDAR Point Cloud | **`V`**: toggle Third-Person ↔ Free Orbit | **`F1`**: toggle HUD | **`G`**: cycle Policy Router (`AUTO` / `STAIR` / `SONIC`) | **`F11`**: toggle Fullscreen

### Head RGB-D Stair Climbing & Pretrained Stair Policy Router
G1's downward-pitched `head_camera` renders live RGB + metric Depth (`160×120` @ 15 Hz) into a rolling world-frame elevation map (`17×11` `height_scan`), classifies `FLAT` / `STAIRS_UP` / `STAIRS_DOWN` / `RAMP_UP` / `RAMP_DOWN`, and auto-routes lower-body locomotion onto a pretrained **Isaac Lab rough-terrain / stair-climbing ONNX policy** (`cagataydev/strands-isaaclab-g1-rough-policy`, trained on 5–23 cm pyramid stairs & slopes) while preserving G1's C-clamp M4A1 rifle hold:
```bash
# Download the 1.3 MB pretrained G1 stair-climbing ONNX checkpoint (once)
just fetch-stair-policy

# Spawn G1 + M4A1 + Head RGB-D + Stair ONNX Router at the 2-level stairs or 15° ramp
just paintball-stairs                 # two-level staircase (16 × 15 cm risers to 2nd floor)
just paintball-rifle two-level ramp   # two-level 15° incline ramp
```
- Toggle the top-right **Head RGB + Depth PiP** with **`F2`** and cycle router mode (**`AUTO`** / **`STAIR`** / **`SONIC`**) with **`G`**.
- Tune speed, routing hysteresis, `height_scan_source` (`rgbd_fused` | `raycast` | `rgbd_only`), or swap in another `.onnx`/`.pt` checkpoint in `sim/configs/stair_policy_config.yaml`.

### Dual-Mode Tactical Humanoid Policies (`just paintball-unified`) & RL Training (`training/`)
Combines TWO trained MuJoCo-native ONNX policies inside `StairPolicyRouter` (**100% real Unitree G1 actuator torques — zero external forces on the robot**):
1. **`COMBAT` / Shooting-Aiming Policy** (`policies/checkpoints/gndm_unified/policy.onnx`, `292 → 12` leg RL + 17-DOF C-clamp aiming + 500 Hz IMU gyro stabilization): stairs (`16 × 15 cm`), 15° ramp, flat walk/sprint, crouch-walk, one-knee kneel, cover lean (`Z`/`X`), mouse aim & recoil shooting, and 1-arm auto-door breaching.
2. **`GENERAL` / 29-DOF Athletic Parkour & Two-Handed Policy** (`policies/checkpoints/gndm_athletic/policy.onnx`, `286 → 29` full-body RL with M4A1 physically slung on back): pure-torque athletic hurdling (`30–48 cm`), 2-tier tactical crate climbing (`40–44 cm` steps up to `80–88 cm` sniper perches), natural arm-swing locomotion, 2-handed door breaching, and 2-handed movable cover crate pushing!
- **Launch right away (both ONNX policies already trained & exported):**
  ```bash
  just paintball-unified flat red           # flat CQB: hurdles, 2-tier climb crates, pushable crates, doors, aim & shoot
  just paintball-unified two-level stairs   # 16 × 15 cm stairs + 2-tier crates + hurdles + live aim & shoot
  just paintball-unified two-level ramp     # 15° incline ramp to 2nd floor + live aim & shoot
  ```
- **Re-train or customize (`training/`):**
  ```bash
  just setup-train                # one-time isolated .venv_train setup (leaves .venv_sim untouched)
  just train-paintball            # trains COMBAT policy: GNDM-Paintball-Decoupled-G1-v0
  just train-athletic             # trains GENERAL 29-DOF policy: GNDM-Athletic-G1-v0
  just export-paintball-policy training/logs/rsl_rl/gndm_g1_paintball_decoupled/<run>
  just export-athletic-policy  training/logs/rsl_rl/gndm_g1_athletic/<run>
  ```
See `training/README.md` for verified live MuJoCo metrics, task architectures, and GPU presets.

## General Soldier Policy & Combat Obstacle Course

The **General Soldier Policy** (`policies/general_soldier.py`) is an autonomous, hierarchical combat policy for the Unitree G1. It completes the `combat_obstacle_course` scene on its own, start to finish. **All manipulation is done physically by the robot's own actuators and limbs**: the left palm pushes a door open, both hands shove a crate, and the right foot kicks a latched door off its detent. No external "cheat" forces are applied at any point.

| Layer | Rate | What it does |
|---|---|---|
| Stage FSM executive (`GeneralSoldierPolicy`) | 50 Hz | Perceives named course features (waypoints, hinges, kickplate, crate, target plates) from the MuJoCo model, follows lines, aims closed-loop on the true barrel frame, and fires `BulletSystem` projectiles. |
| `COMBAT` skill (`gndm_unified` ONNX) | 500 Hz PD | 12-DOF RL legs + C-clamp M4A1 aiming. Pushes the hand door with the left palm through `OffhandManipulator`. |
| `GENERAL` skill (`gndm_athletic` ONNX) | 500 Hz PD | 29-DOF athletic RL with the rifle slung: hurdle, two-hand crate shove, 2-tier crate climb, ramp. |
| `KICK` skill (`gndm_soldier_kick` ONNX) | 500 Hz PD | 29-DOF RL right-foot breaching kick, trained with mjlab (`GNDM-Soldier-Kick-G1-v0`, then `GNDM-Soldier-Kick-Robust-G1-v0`). |

**Course stages** (`sim/mjcf/scenes/combat_obstacle_course.xml`, waypoints `wp_start` → `wp_finish`):
1. **Engage start targets**: two steel plates at 6 m, shot with the M4A1.
2. **Hand-pushed door** `door_hand_01`: one-handed palm push on the push plate, then walk through.
3. **Hurdle**: sling the rifle (COMBAT → GENERAL) and step over the barrier.
4. **Movable crate**: a two-handed physical shove clears the lane (≈1.8 m displacement in the canonical run).
5. **2-tier crate climb**: up 0.38 m and 0.76 m tiers, then step down.
6. **Foot-kicked door** `door_kick_01`: the door is latched by a spring-loaded bolt (detent). The KICK skill strikes the steel kickplate, the impact drives the bolt past its catch, and the door swings open.
7. **Ramp ascent** to the elevated finish deck, then **engage the three finish targets**.

### Zero cheat forces: how physical contact is enforced
- **No `qfrc_applied` / `xfrc_applied` anywhere.** Doors, crates, the robot and recoil are never pushed by an external wrench. `sim/telemetry.py` (`PhysicsTelemetryRecorder`) checks `max|qfrc_applied| == 0` and `max|xfrc_applied| == 0` on every physics step, and the runner exits with code 4 on any violation. The E2E suite also audits every `policies/` and `sim/` source file (AST check) for writes to these fields.
- **`--no-band`**: the GR00T virtual elastic support band is disabled for every autonomous or evaluation run.
- **Real colliders on the limbs**: primitive palm/knuckle collision geoms on `left/right_wrist_yaw_link` and toe/instep kick colliders on `left/right_ankle_roll_link` are injected at compose time (`thirdparty/` stays untouched). Door push plates, handles and kickplates are collidable (`contype=1 conaffinity=1`).
- **Kick-door detent**: `door_kick_01` is held shut only by MuJoCo joint and contact physics (sliding latch bolt + catch, hinge limits). Light contact leaves it shut; only a genuine foot impact breaches it.
- **Telemetry proof**: `mj_contactForce` is logged between hand/foot geoms and door/crate geoms, along with hinge angles, waypoints and fall state. The canonical run below (seed 0, 135 s simulated, default `gndm_unified_policy_config.yaml`) gives:

  | Metric | Value |
  |---|---|
  | `max_abs_qfrc_applied` / `max_abs_xfrc_applied` | **0.0 / 0.0** |
  | Hand ↔ `door_hand_01` peak contact force (hand geoms only) | 88 N, door opened to 1.75 rad (100°) |
  | Foot ↔ `door_kick_01` peak contact force | 326 N, door breached to 1.82 rad (104°) |
  | Movable crate displacement / peak hand↔crate force | 1.83 m / 175 N |
  | Targets hit | 10 / 10 shots |
  | Waypoints / falls | 7 / 7, no fall |

  **Robustness:** with seeded start-pose jitter (`--spawn-jitter 0.15 --seed N`), 25 of 26 runs complete without a fall or stall (96 %: builder seeds 1–22 plus independent auditor seeds 37–40). The single failure (seed 14) is a fall on the crate-climb sprint. An independent audit monitor re-ran seeds 0, 14, 22 and 37–40. It found zero cheat-force steps and no object-state writes in every run. In every run that reached the kick door, the first contact came from the right foot during `KICK`.

### Process GIFs
Every frame below is rendered offscreen (EGL, `mujoco.Renderer`) from the live physics state of a real rollout. Nothing is staged, teleported or re-posed. HUD numbers come from the same `MjData`. Contact arrows/dots are visual-only markers drawn at the real MuJoCo contact points, with length proportional to the `mj_contactForce` magnitude. The GIF HUDs sum the force over *all* robot↔door contacts (palm, fingers, forearm), so their numbers can be slightly higher than the hand-geom-only telemetry in the table above. Provenance for each GIF (rollout exit code, telemetry, per-frame force and door-angle series, keyframe list) is written to the [capture manifest](docs/assets/gifs/capture_manifest.json). Verification keyframes are saved in the [keyframes folder](docs/assets/gifs/keyframes/).

**1. Development / training progression: physical KICK skill.** Intermediate RSL-RL checkpoints (iterations 0, 100, 200, 1700 = end of stage 1, and 2899 = final stage 2) are converted to ONNX by `training/scripts/export_kick_progression_onnx.py`. For iteration 2899 the converter reproduces the shipped `policy.onnx` weights: every initializer tensor matches with max |diff| ≤ 1e-6. The files differ only in ONNX metadata: `training_iteration` is added and `run_path` holds the full checkpoint path.

Each checkpoint goes through the same fixed protocol in the *same* MuJoCo deployment stack:
- Spawn at the executive's `KICK_SETTLE` stance in front of `door_kick_01`.
- Sling the rifle, then stand for 0.4 / 0.8 / 1.2 / 1.6 / 2.0 s (5 trials; the athletic policy creeps slightly while standing, so the strike distance varies).
- Trigger the kick with the executive's target formula.

The GIF shows the 1.2 s trial for every checkpoint. The HUD also reports the 5-trial summary. The green **"LATCH DEFEATED (>20 deg)"** badge means only that the door swung past 20°, the threshold the course executive uses to count a breach. It does *not* by itself mean a full breach or a foot strike: check the foot-force and max-angle lines. The right-hand panel plots the real per-iteration training curves from the tracked [training-metrics CSV](docs/assets/gifs/data/soldier_kick_progression.csv) (a copy of the git-ignored `training/logs` export), with a red cursor at the checkpoint's iteration.

| Iteration | 5-trial protocol: latch defeated / mean max door / mean peak foot force | Shown 1.2 s trial |
|---|---|---|
| 0 | 0/5, 1°, 0 N | the arms flail into the door, the foot never reaches the plate |
| 100 | 0/5, 2°, 0 N | the leg lifts but misses the plate |
| 200 | 2/5, 17°, **0 N** | 37° opening, caused by the **arm/hand bumping the door, not a kick** (0 N foot force) |
| 1700 (end of stage 1, the checkpoint stage 2 resumes from) | 2/5, 23°, 66 N | toe strike, 201 N, 79°. This checkpoint is **weak**: in 3 of 5 trials the door is barely cracked (0–12°) |
| 2899 (final, stage 2 robust) | **5/5**, 50°, 158 N | toe strike, 372 N, 104°. Every trial defeats the latch, but most only to 31–45° from a standing start |

The 1.2 s trial shown in the GIF is the same for every checkpoint. It was picked after a short 3-run probe on iteration 2899 (0.3 s: 32°, 1.5 s: 89°, 2.5 s: 0°), not after these results. It turned out to be the *best* of the five for iterations 200, 1700 and 2899, so read the 5-trial column as the representative result. Per-trial numbers are in `capture_manifest.json`.

The deployment rollouts do **not** improve monotonically with training iteration. Stage 1 optimised toe reach (the toe-target distance converges by about iteration 300), not strike power or robustness. Stage 2 (robust fine-tune, entered from locomotion as on the course) is what produces reliable door defeats. Its course kick (326 N, 1.82 rad / 104°) comes from walking into the stance, which this standing protocol does not replicate.

<p align="center"><img src="docs/assets/gifs/training_progression.gif" alt="KICK skill training progression" width="100%"></p>

**2. Full autonomous obstacle course.** One complete `run_soldier_course.py --no-band` rollout (seed 0, 135 s simulated, default config), played at 7× speed with a tracking camera. Stages, door angles, crate displacement, hits and the zero cheat-force counters update live.

<p align="center"><img src="docs/assets/gifs/obstacle_course_full.gif" alt="General Soldier Policy completing the combat obstacle course" width="100%"></p>

**3. Physical hand door push.** The left palm makes contact with the push plate of `door_hand_01`. Magenta markers show the real contact forces, up to ≈64 N summed over contacts. Contact is impulsive: 11 of 343 frames show contact, and between pushes the light door swings ahead of the hand, which pushes it again as the robot follows it through to about 100°. Playback runs at real time, with 0.25× slow motion around each contact window.

<p align="center"><img src="docs/assets/gifs/hand_door_push.gif" alt="Left palm physically pushing door_hand_01 open" width="80%"></p>

**4. Physical foot door kick.** The KICK skill chambers and strikes the steel kickplate of `door_kick_01` with the right toe. Orange markers show 326 N at impact. The latch bolt is driven off its catch and the door breaches open (0.6° → 104°), then the robot walks through. 0.25× slow motion around the strike.

<p align="center"><img src="docs/assets/gifs/foot_door_kick.gif" alt="Right foot physically kicking door_kick_01 open" width="80%"></p>

**5. Combat operations.** Closed-loop rifle aiming and firing at the start plates and the elevated finish plates. Tracers, impacts and splats are `BulletSystem` ballistic projectiles. No recoil wrench is injected: `xfrc_applied` stays at 0 throughout.

<p align="center"><img src="docs/assets/gifs/combat_operations.gif" alt="Aiming and shooting targets on the course" width="80%"></p>

### Reproduce
```bash
# Autonomous course run (exit 0 = all stages + 7 waypoints, no fall, zero cheat forces)
just soldier-course --telemetry-out /workspace/soldier_course_telemetry.json
#   = python sim/runners/run_soldier_course.py --scene combat_obstacle_course --no-band --headless \
#         --telemetry-out /workspace/soldier_course_telemetry.json   [--seed N --spawn-jitter 0.15]

# Train / export the physical KICK skill (mjlab, .venv_train)
just warmstart-soldier-kick training/logs/rsl_rl/gndm_g1_athletic/<run>/model_<N>.pt
just train-soldier-kick                                   # stage 1: GNDM-Soldier-Kick-G1-v0
just train-soldier-kick-robust <stage1_run> model_1700.pt # stage 2: GNDM-Soldier-Kick-Robust-G1-v0
just export-soldier-kick training/logs/rsl_rl/gndm_g1_soldier_kick/<run>   # -> policies/checkpoints/gndm_soldier_kick/policy.onnx
#   + training/logs/soldier_kick_progression_<run>.csv (git-ignored). The GIF reads the tracked copy, so refresh it with:
#   cp training/logs/soldier_kick_progression_<run>.csv docs/assets/gifs/data/soldier_kick_progression.csv

# Re-capture all 5 GIFs + keyframes + manifest (sequential EGL rollouts, ~15 min)
just export-kick-progression 0 100 200 1700 2899          # intermediate checkpoints -> ONNX (training progression)
just capture-gifs                                         # = MUJOCO_GL=egl python sim/runners/capture_gifs.py
just capture-gifs --only course                           # only the 4 course GIFs (one rollout)
```
`capture_gifs.py` will not publish course GIFs from a rollout that did not complete (`--allow-incomplete` is for debugging only).

### Verify
```bash
just test-e2e                # = MUJOCO_GL=egl python tests/run_e2e.py --tier all -v   (inside gndm-dev, .venv_sim)
just test-e2e 4              # real-world scenarios only: full course, physical doors, GIFs/README, R5 immutability
```
The 4-tier suite (`tests/`, see `TEST_INFRA.md`) runs the course end to end, probes the doors with independent physical strikers, audits the code for cheat-force writes, validates the GIFs and this README, and checks that `thirdparty/` and `.venv_sim` are unmodified.

> **Note:** a headless `just paintball-rifle` (or `paintball-sim`) run *without* an external GR00T deploy/controller goes limp by design. That workflow expects the GR00T deploy and keyboard controller running in tmux, and base_sim auto-resets the fallen robot. For a self-contained headless run, use `just paintball-unified`, which drives the robot with the GNDM ONNX policies, or `just soldier-course`.

### Skylight Court

Run `just view-scene skylight` for a fictional three-storey multiplayer hall. Each floor has 24 furnished rooms around a continuous gallery. Four ramps connect each pair of levels. The coloured panels identify wings and the illuminated bars indicate the floor.

| Atrium | Gallery | Lounge |
|---|---|---|
| ![Atrium](docs/assets/skylight/atrium.png) | ![Gallery](docs/assets/skylight/gallery.png) | ![Lounge](docs/assets/skylight/room.png) |

Regenerate with `python3 sim/mjcf/generate_skylight.py`. Run `python3 -m unittest tests.test_skylight` to check floor support, openings, headroom and 512 stationary capsule proxies. This physics check does not measure network or full robot throughput. Decorative geometry is in viewer group 2.

### Siege of Santa Clara (NVIDIA HQ Campus Map + Levolution)
A siege map of NVIDIA's Santa Clara HQ (Endeavor + Voyager). The exterior is built from the researched spec in `sim/mjcf/data/nvidia_hq_exterior_spec.{json,md}` (OSM extract `osm_nvidia_hq.json`, local ENU metres). The interiors are **INFERRED**, because no floor plans are public. Both buildings get a data center, which is a gameplay invention: no public source places a data center in either one. `sim/mjcf/generate_santa_clara.py` reads the campus footprints from the spec and writes `sim/mjcf/scenes/siege_of_santa_clara.xml`.
Map data © OpenStreetMap contributors, ODbL 1.0 (https://www.openstreetmap.org/copyright).

| OSM overlay (accuracy check) | Aerial | Park + trellis |
|---|---|---|
| ![overlay](docs/assets/siege_of_santa_clara/00_osm_overlay.png) | ![aerial](docs/assets/siege_of_santa_clara/01_aerial.png) | ![park](docs/assets/siege_of_santa_clara/02_park_trellis.png) |
| **Planted bank** | **Garden walk** | **Grove** |
| ![Grassy slope beside the pavilion](docs/assets/siege_of_santa_clara/10_park_grade.png) | ![Paved loop and elevated deck](docs/assets/siege_of_santa_clara/11_park_walk.png) | ![Trees on the raised lawn](docs/assets/siege_of_santa_clara/12_park_grove.png) |
| **Endeavor exterior** | **Voyager exterior** | **Voyager "mountain" (roof hidden)** |
| ![endeavor](docs/assets/siege_of_santa_clara/03_endeavor_exterior.png) | ![voyager](docs/assets/siege_of_santa_clara/04_voyager_exterior.png) | ![mountain](docs/assets/siege_of_santa_clara/07_voyager_mountain.png) |
| **Endeavor living wall** | **Dining hall** | **Meeting room** |
| ![Endeavor living wall](docs/assets/siege_of_santa_clara/13_wall.png) | ![Dining hall](docs/assets/siege_of_santa_clara/14_dining.png) | ![Meeting room](docs/assets/siege_of_santa_clara/15_room.png) |
| **Voyager split staircase** | **Summit café** | **Lounge** |
| ![Voyager split staircase](docs/assets/siege_of_santa_clara/16_green.png) | ![Summit café](docs/assets/siege_of_santa_clara/17_coffee.png) | ![Lounge](docs/assets/siege_of_santa_clara/18_sofa.png) |
| **Pavilion walkway** | **Triangular ceiling** | **Voyager planting** |
| ![Timber handrails leading onto an open deck](docs/assets/siege_of_santa_clara/19_bridge.png) | ![Skylights, joists and deck ribs](docs/assets/siege_of_santa_clara/20_roofin.png) | ![Voyager living wall and terrace planting](docs/assets/siege_of_santa_clara/21_voywall.png) |
| **Retaining walls** | **Garden terraces** | **Inside the pavilion** |
| ![Split-level garden](docs/assets/siege_of_santa_clara/22_beds.png) | ![Stairs and elevated walks](docs/assets/siege_of_santa_clara/23_terraces.png) | ![Across the timber decks](docs/assets/siege_of_santa_clara/24_across.png) |
| **Upper lounge** | **Recessed café** | **Cantilevered balcony** |
| ![Timber alcoves and planters](docs/assets/siege_of_santa_clara/25_upper.png) | ![Upholstered café seating](docs/assets/siege_of_santa_clara/26_seating.png) | ![Balcony above the café](docs/assets/siege_of_santa_clara/27_balc.png) |
| **Curved café seating** | **Folded timber shades** | **Planted pavilions** |
| ![Curved café seating](docs/assets/siege_of_santa_clara/photo_angle.png) | ![Folded timber shades](docs/assets/siege_of_santa_clara/photo_high.png) | ![Planted pavilions](docs/assets/siege_of_santa_clara/photo_park.png) |
| **Bridge paving and parapets** | **Folded façade screens** | **Planted creek banks** |
| ![Bridge paving and parapets](docs/assets/siege_of_santa_clara/photo_cross.png) | ![Folded façade screens](docs/assets/siege_of_santa_clara/photo_avenue.png) | ![Planted creek banks](docs/assets/siege_of_santa_clara/photo_creek.png) |
| **Campus and skyline** | **Office district** | **Landscaped boulevard** |
| ![Campus and skyline](docs/assets/siege_of_santa_clara/city_overview.png) | ![Office district](docs/assets/siege_of_santa_clara/city_town.png) | ![Landscaped boulevard](docs/assets/siege_of_santa_clara/city_verge.png) |
| **Folded solar canopy** | **PRNV lettering** | **Triangular ridges** |
| ![Folded solar canopy](docs/assets/siege_of_santa_clara/prnv_edge.png) | ![PRNV lettering](docs/assets/siege_of_santa_clara/prnv_logo.png) | ![Triangular ridges](docs/assets/siege_of_santa_clara/prnv_high.png) |
| **Plant wall lounge** | **Reading lounge** | **Acoustic panels** |
| ![Plant wall lounge](docs/assets/siege_of_santa_clara/prnv_booth0.png) | ![Reading lounge](docs/assets/siege_of_santa_clara/prnv_booth11.png) | ![Acoustic panels](docs/assets/siege_of_santa_clara/prnv_booth1.png) |
| **Tea kitchen and reading room** | **Reading room and design studio** | **Studio and kitchenette** |
| ![Tea kitchen and reading room](docs/assets/siege_of_santa_clara/studio_0.png) | ![Reading room and design studio](docs/assets/siege_of_santa_clara/studio_4.png) | ![Studio and kitchenette](docs/assets/siege_of_santa_clara/studio_17.png) |
| **Endeavor library shelves** | **Voyager presentation suite** | **Voyager material samples** |
| ![Endeavor library shelves](docs/assets/siege_of_santa_clara/meeting_12.png) | ![Voyager presentation suite](docs/assets/siege_of_santa_clara/meeting_15.png) | ![Voyager material samples](docs/assets/siege_of_santa_clara/meeting_16.png) |
| **Office window** | **Lounge window** | **Café place settings** |
| ![Office window](docs/assets/siege_of_santa_clara/city_office.png) | ![Lounge window](docs/assets/siege_of_santa_clara/city_lounge.png) | ![Café place settings](docs/assets/siege_of_santa_clara/city_close.png) |
| **Endeavor data center (cutaway)** | **Voyager data center (cutaway)** | **Levolution: canopy collapse / aftermath** |
| ![edc](docs/assets/siege_of_santa_clara/05_endeavor_datacenter.png) | ![vdc](docs/assets/siege_of_santa_clara/06_voyager_datacenter.png) | ![fall](docs/assets/siege_of_santa_clara/08_levolution_collapse.png) ![after](docs/assets/siege_of_santa_clara/09_levolution_aftermath.png) |

**What is MEASURED vs SOURCED vs ESTIMATED / INFERRED** (the tags follow the spec):
- **MEASURED (OSM geometry, exact vertex lists):**
  - Footprints:
    - Endeavor outline: way 543998399, 16 vertices.
    - Voyager enclosure: way 1053138344, 10 vertices. The walls stand exactly on this outline.
    - Voyager overhanging roof outline: way 788287633, 20 vertices.
    - Trellis canopy: way 1041619428, 6 vertices.
  - Site features: entrance points, the footbridge over San Tomas Expressway, the park footpath, grass islands, the site boundary, the west parking strip and Voyager's perimeter drive.
  - Surroundings: road, creek and trail centrelines (San Tomas Expwy, Walsh Ave, Central Expwy, San Tomas Aquino Creek trail), and the footprints of NVIDIA buildings A–D / S–U, the garage and the neighbouring data centers. These are visual only.
  - Accuracy, measured in the compiled model:

    | Quantity | Model | OSM / spec |
    |---|---|---|
    | Endeavor roof area | 26,505 m² | 26,505 m² |
    | Voyager roof area | 29,160 m² | 29,160 m² |
    | OSM vertex error, all 36 roof vertices | 0.00 m | – |
    | Voyager wall mullions to the OSM enclosure | 0.00 m | – |
    | Trellis PV tile area | 4,175 m² (tiles inset 1.5 % for gaps) | 4,318 m² |
    | Gap from Voyager's south corner to Endeavor's NE face | 38.4 m | 38.4 m |
- **SOURCED (published figures):**
  - Storeys and heights: Endeavor has 2 storeys and a 72 ft (21.95 m) peak. Voyager has 3 storeys plus mezzanines and a 68 ft (20.74 m) peak, with a 30 ft roof undulation. The model has only one full upper floor in Voyager, the L2 ring at 5.2 m. The third level exists only as the mountain mezzanine (7.8 m) and summit (10.4 m), not as a full L3 slab.
  - Roof: built on the 72 / 70 ft triangular module grid. Skylights: **245** (Endeavor) and **260** (Voyager), exact counts.
  - Trellis: 70 ft (21.34 m) high and PV-clad. The 3 columns come from a weak source (a designer portfolio), as the spec notes. Two 40 ft round "tree houses" sit under it.
  - Façade: sloped curtainwall with soffit, on a 12 ft cassette grid.
  - Interior hints: Endeavor's labs "orbit the opaque core". Voyager's labs sit in a terraced central "mountain", with a bar at the summit.
- **ESTIMATED:**
  - The Endeavor OSM outline is the roof/soffit edge. Its walls are inset **5.34 m**, so the enclosed plate equals the published 250,000 ft² floor plate.
  - Roof heights: eave 12.0 m (Endeavor) and 11.6 m (Voyager), and the shape of the undulation.
  - Curtainwall slope of 15°, floor heights (L2 at 6.1 m in Endeavor; 5.2 / 7.8 / 10.4 m in Voyager), and context building heights.
  - Positions of the trellis columns and tree houses.
  - The game adds a folded solar canopy with a central peak 6.8 m above the original flat panel datum. The lattice, solar strips and fictional “PRNV / PEOPLES REPUBLIC OF NVIDIA” fascia sign are visual meshes. The collision panels remain flat.
  - The default scene includes 30 fictional pairs of rooms on the ground and upper floors of both buildings. Reading rooms, tea kitchens and design studios share timber screens and planters. Their partitions and furniture are visual only.
  - The 28 existing lounge islands now have open-front room surrounds, timber screens, lights and planted panels, shelves or felt artwork. These invented room finishes do not add collision walls.
  - The park grade, planting beds, paved loop and elevated garden walkway are estimates inspired by [NVIDIA’s park photographs](https://nvidianews.nvidia.com/multimedia/santa-clara-headquarters). No elevation survey was available. A 1 m MuJoCo heightfield rises up to 3.23 m above the base plane. Trees follow the grade. The two open pavilions share a 4.4 m deck level. A central bridge and two raised walks connect them to planted retaining terraces. Each stair has a landing at 2.2 m. These dimensions describe the game scene.
- **Fictional city scenery**
  - The default build adds 81 distant buildings, two ridgelines, parked cars and landscaped sidewalks. Nearby office façades include 67 shallow, furnished window displays with workstations or lounge furniture. These decorative meshes have no collision surfaces. The rooms are invented and do not represent actual building layouts.
- **INFERRED (gameplay):**
  - Interior layouts, doors and furniture. The visual finishes draw on [Habitat Horticulture’s Endeavor photos](https://www.habitathorticulture.com/project/nvidia-endeavor), [NVIDIA’s Voyager gallery](https://nvidianews.nvidia.com/multimedia/santa-clara-headquarters) and [One Workplace’s furniture photography](https://www.oneworkplace.com/nvidia-voyager). The living walls, café canopy, ceiling beams, meeting sets and upholstery are noncolliding visual meshes. Their placement and dimensions are inferred.
  - **Endeavor:**
    - Ground floor: an open-office atrium, the 56 m triangular opaque core, two partitioned lab suites around the core, glass meeting rooms, lounges and a dining hall.
    - L2: a 20 m platform ring at 6.1 m, reached by three 41-step grand stairs, with a bridge onto the walkable core roof.
  - **Voyager:**
    - Ground floor: open office around the mountain. The mountain podium holds the data center and a chip-test lab.
    - Mountain: two timber stair flights flank a recessed café. An angular balcony projects over the seating area, with planted wings and timber alcoves above. Staggered seat walls and planted ledges break up the two upper tiers. Glass mid-level labs sit on the 5.2 m terrace, the mezzanine is at 7.8 m, and the summit bar is at 10.4 m.
    - L2: a 16 m ring at 5.2 m with two stairs and a bridge onto the mountain terrace.
  - **Data centers (one per building):** 17 × 22 m halls on a 0.15 m raised floor with perforated-tile texture, reached by a 7° ramp from a vestibule behind a **kick-door secured entrance**.
    - Racks: 4 rows × 8 destructible `lev_rack_*` racks, arranged in cold/hot/cold aisle containment, with a hot-aisle chimney and cable trays. Each 1.2 m aisle is open at one end, so a robot can walk in, and closed at the other end by a breakable glass door.
    - Cooling: 6 CRAH units and 8 PDUs. The Voyager hall adds liquid-cooling loops and CDUs.
    - NOC: a glass-walled observation room with a hand door, a video wall and desks.
- **Omitted:** the two underground parking levels under each building (garage entrances are dark portals only). The footbridge is visual only.

**Levolution (`sim/levolution.py`): destruction that never applies a force.** Destroying something only *removes structure*, either a weld constraint or a static pane's collision. Gravity and MuJoCo contacts do the rest:
- **Glass (558 `lev_glass_*` panes):** the ground-storey curtain wall (every 12 ft bay), meeting, lab and NOC glass, and the containment end doors. One bullet or a hard bump shatters a pane, and bullets then fly through.
- **Drywall partitions (38):** the base blows out, then the upper slab drops and topples.
- **Desks (74) and server racks (64):** the bolts shear and they become loose, pushable cover.
- **Trellis canopy event:** shoot out 2 of the 3 canted columns (40 hits each) and all 22 PV tiles (70 ft modules) crash 21 m into the park.
- **Doors:** 11 hand-pushed doors and 8 foot-kick breaching doors. They use the same mechanisms and doorway geometry as the Combat Obstacle Course.

Damage comes only from measured sources: `BulletSystem` impacts, and `mj_contactForce` impulses against *dynamic* bodies. `qfrc_applied` and `xfrc_applied` stay `0.0`.

The checked-in scene has 5,446 geoms and 201 welded bodies. The 23 existing glass meeting rooms feature fictional displays, bookshelves or sample boards, timber ceiling details and tabletop accessories. These additions are visual only. The dark window grids, white trellis lattice and curved timber pavilion details are modeled after [NVIDIA’s campus photos](https://nvidianews.nvidia.com/multimedia/santa-clara-headquarters). The new café islands, curved benches, folded façade screens, bridge finishes and creek planting are visual details inferred from photographs. They add no collision geometry. The lattice and solar strips move with their panels. The gaps between strips are visual only. The trellis collision tiles, café stools and dining tables retain their original solid collision shapes.

The interior and exterior gallery images above show the detailed model. The data center and collapse shots illustrate earlier simulations. Vegetation and shadows are stylized, and the photos do not establish the dimensions or exact positions of interior features.

The upper-floor ring slabs stop just inside the sloped curtainwall, so their edges no longer show through the glass. Use `python3 sim/mjcf/generate_santa_clara.py --out /tmp/santa-clara.xml` to preview a rebuild without replacing the scene.

Validation:
- Run `python3 -m unittest tests.test_santa_clara_terrain` to compare the published and regenerated terrain, check tree heights and outdoor spawns, drop a contact probe on the highest bank, and sample support and headroom across the pavilion decks, balcony and all 130 new treads.
- **Settle:** 10 s of raw physics; the worst welded body drifts 0.002 mm and the doors stay at 0 rad. Each weld is anchored at its own body, not at the world origin 100+ m away, which keeps it well conditioned.
- **Levolution:** 2 columns shot → group `trellis` released, all 22 tiles destroyed, mean tile height 21.1 m → 2.9 m. One rack shot loose (weld off). One aisle-end glass door shattered, after which a ray passes through it to the wall behind.
- **Robot smoke:** `run_paintball_sim.py --scene santa-clara --rifle --no-band --headless --max-steps 600` ran once for each of the 9 spawns. Every run exited 0 with `fell=false`, qfrc and xfrc at 0, and 0 cheat-force violations. The `flat` regression run (`--spawn open`, 300 steps) also passed.

```bash
just generate-santa-clara                    # regenerate the map (--seed N)
just view-scene santa-clara                  # inspect in the MuJoCo viewer
just siege-santa-clara attackers             # play: attackers | plaza | endeavor | endeavor-upper | endeavor-datacenter | voyager | voyager-datacenter | summit | defenders
```

### Inside the Container
- ROS 2 Jazzy (`rmw_cyclonedds_cpp`) is sourced automatically; run `just colcon-build` to build packages in `src/`.
- Activate the GR00T MuJoCo sim venv with `gr00t-sim`.
- `tmux` shortcuts: `Ctrl-b |` (vertical split), `Ctrl-b -` (horizontal split), `Ctrl-b r` (reload config), mouse scroll & pane resize enabled.

## Training Complex

A non-linear, three-level training and evaluation course for the General Soldier. It covers locomotion, manipulation and combat, and is scored on accuracy, speed, precision and stability. The full spec is in `.agents/teamwork/course_complex/SPEC.md`.

![Training Complex top-down route](docs/assets/training_complex/top_down.png)

| ![southeast](docs/assets/training_complex/persp_southeast.png) | ![northwest](docs/assets/training_complex/persp_northwest.png) | ![switchback](docs/assets/training_complex/persp_switchback.png) |
|---|---|---|

- **Levels**:
  - Ground (z = 0), mezzanine (1.5 m), L2 deck (3 m), switchback landing (4.5 m) and L3 roof (6 m).
  - Straight 20-step stair (0.15 m risers, 0.30 m treads), a 10+10 switchback with a 180° U-turn, a 15° ramp down, stairs down and an 8° ramp down.
  - A 12° ramp branch offers an alternative way up to L2.
  - Rails on every elevated edge.
- **Route**: about 242 m through 45 ordered waypoints (`wp_00`…`wp_44`), plus the branch waypoints `wp_alt_*`. It includes 90° turns in both directions, U-turns, a 30 m sprint lane, a zig-zag slalom, a 6 m narrow beam (0.30 m, then 0.20 m wide), 7 stepping stones and a rubble patch.
- **Manipulation**:
  - Hand doors `door_hand_tc_g1` (ground) and `door_hand_tc_l2` (upper floor).
  - Kick doors `door_kick_tc_g1` and `door_kick_tc_l2`.
  - A pushable crate `movable_crate_tc_01` with a goal bay.
- **Combat**:
  - Six stations at 5–25 m: crouch behind low cover, standing at a window, an elevated parapet firing down, CQB in a room, firing from the stair landing, and kneeling on the roof.
  - 17 static and 4 moving targets. The moving targets are passive spring sliders, so there are no actuators and no applied forces. Phase, amplitude and speed can be randomised per reset; `run_paintball_sim.py --mover-seed N` makes the motion reproducible for evaluation.
- **Spawns**: `start sprint_end range killhouse yard stairs l2 l2_room landing l3 north_landing mezz ramp12 finish`.

```bash
just generate-training-complex                       # sim/mjcf/scenes/training_complex.xml + training_complex_route.json
just check-training-complex                          # 10 s settle, floor probes, path clearance, station line of sight
just render-training-complex                         # previews into docs/assets/training_complex/
just view-scene training-complex                     # interactive viewer
just paintball-unified training-complex l2           # drive the G1 from any spawn (start / l2 / l3 / landing / ...)
```

`training/gndm_train/terrains/training_complex_terrains.py` contains matching mjlab sub-terrains for RL: stairs up and down, switchback, 8/12/15° ramps, beam, stones and rubble. These are not registered with any task yet.
