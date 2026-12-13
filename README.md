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
├── sim/                            # Pure MuJoCo / Python sim stack (no ROS 2 needed)
│   ├── assets/                     # Converted M4A1 rifle OBJ meshes & manifest
│   ├── configs/
│   │   ├── rifle_config.yaml            # Tunable rifle properties (RPM, muzzle velocity, recoil, trails, splats, mount)
│   │   ├── rifle_stance_pose.yaml       # Saved 53-DOF 5-finger Inspire bimanual C-clamp rifle stance
│   │   └── stair_policy_config.yaml     # Drop-in pretrained G1 stair-climbing ONNX/TorchScript policy & router config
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
│   │       └── paintball_two_level.xml  # Two-level fort + stairs + incline ramps + heightfield terrain
│   ├── runners/
│   │   ├── pose_rifle_stance.py         # Interactive MuJoCo rifle posing studio & YAML exporter
│   │   ├── run_paintball_sim.py         # Spawns GR00T G1 (+ optional --rifle & 5-finger hands) in paintball arenas
│   │   ├── run_gr00t_arrow_control.py   # Arrow-key PTY wrapper for GEAR-SONIC keyboard controller
│   │   └── run_rifle_zmq_controller.py  # Arrow-key + crouch + kneel + rifle-stance ZMQ controller (port 5556)
│   └── envs/                       # (Planned) Multi-agent paintball RL environments (projectiles, hitboxes, rewards)
├── policies/
│   ├── stair_policy_router.py           # Smoothly blends GEAR-SONIC <-> pretrained G1 stair ONNX/PT policy (+ rifle hold)
│   └── checkpoints/                     # Drop pretrained G1 stair-climbing `.onnx` or `.pt` checkpoint here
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
   - **`C`** / **`Ctrl`** / **`Space`**: toggle **Crouch** (`IDEL_SQUAT` in place, `STEALTH_WALK` crouch-walk when moving)
   - **`K`**: toggle **One-Knee Kneel** (`IDEL_KNEEL` behind cover; auto-transitions to crouch-walk when moving)
   - **`-` / `=`**: adjust crouch / kneel pelvis height (`0.25–0.80 m`)
   - **`1` / `2` / `3` / `4`**: standing gait (`Slow Walk` / `Walk` / `Run` / `Gun Walk`)
   - **`T`**: toggle Rifle Upper-Body Hold ON / OFF
   - **`U` / `J` / `H`**: aim crosshair Up / Down / Reset level
   - **`R`**: instant brake | **`O` / `Ctrl-C`**: emergency stop & exit
   - **`X`**: toggle **FPS Crosshair & Barrel Pip** | **`F2`**: toggle Head RGB-D PiP | **`F3`**: toggle **360° LiDAR Radar Minimap** | **`L`**: toggle 3D LiDAR Point Cloud | **`V`**: toggle Third-Person ↔ Free Orbit | **`F1`**: toggle HUD | **`G`**: cycle Policy Router (`AUTO` / `STAIR` / `SONIC`) | **`F11`**: toggle Fullscreen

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

### Unified Perceptive Paintball Policy (`just paintball-unified`) & RL Training (`training/`)
A **single trained MuJoCo-native ONNX policy** (`policies/checkpoints/gndm_unified/policy.onnx`, `290 → 12` leg policy co-trained with direct 17-DOF C-clamp rifle aiming via `mjlab` / MuJoCo-Warp + RSL-RL) handles **every terrain & combat stance with zero policy switching**:
- **Launch right away (already trained & exported):**
  ```bash
  just paintball-unified two-level stairs   # 16 × 15 cm stairs to 2nd floor + live aim & shoot
  just paintball-unified two-level ramp     # 15° incline ramp to 2nd floor + live aim & shoot
  just paintball-unified flat red           # flat CQB walk, sprint, crouch-walk, aim & shoot
  ```
- **Re-train or customize (`training/`):**
  ```bash
  just setup-train                # one-time isolated .venv_train setup (leaves .venv_sim untouched)
  just train-paintball            # trains GNDM-Paintball-Decoupled-G1-v0 (1024 envs on RTX 5070)
  just export-paintball-policy training/logs/rsl_rl/gndm_g1_paintball_decoupled/<run>
  ```
See `training/README.md` for verified metrics, task architecture, 29-DOF vs 12-DOF decoupled variants, and GPU presets.

### Inside the Container
- ROS 2 Jazzy (`rmw_cyclonedds_cpp`) is sourced automatically; run `just colcon-build` to build packages in `src/`.
- Activate the GR00T MuJoCo sim venv with `gr00t-sim`.
- `tmux` shortcuts: `Ctrl-b |` (vertical split), `Ctrl-b -` (horizontal split), `Ctrl-b r` (reload config), mouse scroll & pane resize enabled.
