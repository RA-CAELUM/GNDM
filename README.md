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
│   ├── mjcf/
│   │   ├── generate_scenes.py      # Procedural MJCF paintball arena generator (--seed, --asymmetric)
│   │   ├── view_scene.py           # Standalone MuJoCo interactive scene viewer
│   │   └── scenes/
│   │       ├── assets/             # Generated heightfield terrain assets
│   │       ├── paintball_flat.xml       # Single-level flat CQB / speedball arena (no stairs/inclines)
│   │       └── paintball_two_level.xml  # Two-level fort + stairs + incline ramps + heightfield terrain
│   ├── runners/
│   │   ├── run_paintball_sim.py         # Spawns GR00T G1 in paintball arenas (Unitree SDK2 loopback)
│   │   └── run_gr00t_arrow_control.py   # Arrow-key PTY wrapper for GEAR-SONIC keyboard controller
│   └── envs/                       # (Planned) Multi-agent paintball RL environments (projectiles, hitboxes, rewards)
├── policies/                       # (Planned) High-level paintball tactics, aiming, & navigation policies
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

### Inside the Container
- ROS 2 Jazzy (`rmw_cyclonedds_cpp`) is sourced automatically; run `just colcon-build` to build packages in `src/`.
- Activate the GR00T MuJoCo sim venv with `gr00t-sim`.
- `tmux` shortcuts: `Ctrl-b |` (vertical split), `Ctrl-b -` (horizontal split), `Ctrl-b r` (reload config), mouse scroll & pane resize enabled.
