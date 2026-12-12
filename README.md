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
├── justfile                  # Task runner (works on host and inside container)
├── docker/
│   ├── Dockerfile            # Ubuntu 24.04 + CUDA 12.8.1 + ROS 2 Jazzy + vcstool + git-lfs + uv + tmux + just
│   ├── entrypoint.sh         # Auto-sources ROS 2 Jazzy and workspace overlay
│   └── tmux.conf             # Preconfigured tmux (mouse, 50k scrollback, intuitive splits)
├── docker-compose.yml        # NixOS CDI NVIDIA GPU passthrough + X11/Wayland GUI + host networking
├── thirdparty.repos          # vcstool manifest (GR00T-WholeBodyControl, etc.)
├── thirdparty/               # Gitignored external repos (contains COLCON_IGNORE)
├── src/                      # GNDM ROS 2 packages
└── scripts/
    ├── dev.sh                # Host helper (used by justfile; also runnable directly without just)
    ├── setup_thirdparty.sh   # Runs git lfs install + vcs import + git lfs pull inside container
    └── setup_gr00t_sim.sh    # Sets up uv Python 3.11 venv for GR00T MuJoCo sim (with cu128 PyTorch)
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

### Inside the Container
- ROS 2 Jazzy (`rmw_cyclonedds_cpp`) is sourced automatically; run `just colcon-build` to build packages in `src/`.
- Activate the GR00T MuJoCo sim venv with `gr00t-sim`.
- `tmux` shortcuts: `Ctrl-b |` (vertical split), `Ctrl-b -` (horizontal split), `Ctrl-b r` (reload config), mouse scroll & pane resize enabled.
