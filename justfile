# GNDM development task runner (works on both host and inside the Docker container)
set shell := ["bash", "-euo", "pipefail", "-c"]

# Show all available recipes
default:
    @just --list

# ---------------------------------------------------------------------------
# Docker lifecycle (run from host)
# ---------------------------------------------------------------------------

# Build the Ubuntu 24.04 / ROS 2 Jazzy / CUDA 12.8 dev image
docker-build *args:
    ./scripts/dev.sh build {{args}}

# Start the dev container in the background
docker-up *args:
    ./scripts/dev.sh up {{args}}

# Stop and remove the dev container
docker-down *args:
    ./scripts/dev.sh down {{args}}

# Open an interactive bash shell inside the dev container
docker-shell:
    ./scripts/dev.sh shell

# Attach to (or create) a persistent tmux session inside the dev container
docker-tmux session="gndm":
    ./scripts/dev.sh tmux {{session}}

# Open a multi-pane tmux workspace (MuJoCo sim/policy + ROS 2 windows) in the dev container
docker-sim-tmux session="gndm-sim":
    ./scripts/dev.sh sim-tmux {{session}}

# Execute an arbitrary command inside the dev container
docker-exec *cmd:
    ./scripts/dev.sh exec {{cmd}}

# Show dev container status
docker-ps:
    ./scripts/dev.sh ps

# Follow dev container logs
docker-logs:
    ./scripts/dev.sh logs

# ---------------------------------------------------------------------------
# Workspace & GR00T workflows (work from host OR inside the container)
# ---------------------------------------------------------------------------

# Import third-party repos (GR00T-WholeBodyControl + Git LFS assets) via vcstool
import:
    @if [ -f /.dockerenv ]; then \
        bash /workspace/scripts/setup_thirdparty.sh; \
    else \
        ./scripts/dev.sh import; \
    fi

# Set up GR00T MuJoCo Python 3.11 venv with CUDA 12.8 PyTorch (pass --decoupled for decoupled_wbc)
setup-sim *args:
    @if [ -f /.dockerenv ]; then \
        bash /workspace/scripts/setup_gr00t_sim.sh {{args}}; \
    else \
        ./scripts/dev.sh setup-sim {{args}}; \
    fi

# Build ROS 2 packages in src/ using colcon
colcon-build *args:
    @if [ -f /.dockerenv ]; then \
        set +u && source /opt/ros/${ROS_DISTRO:-jazzy}/setup.bash && set -u && \
        colcon build --symlink-install {{args}}; \
    else \
        ./scripts/dev.sh exec bash -c "set +u && source /opt/ros/jazzy/setup.bash && set -u && colcon build --symlink-install {{args}}"; \
    fi

# Kill running GR00T / MuJoCo / ROS 2 processes (pass --tmux to also kill tmux sessions, --dry-run to preview)
kill *args:
    @if [ -f /.dockerenv ]; then \
        bash /workspace/scripts/kill_procs.sh {{args}}; \
    else \
        ./scripts/dev.sh kill {{args}}; \
    fi

# Verify GPU (CUDA/nvidia-smi), ROS 2 Jazzy, vcstool, git-lfs, uv, tmux, and just inside the container
check-env:
    @if [ -f /.dockerenv ]; then \
        set +u && source /opt/ros/${ROS_DISTRO:-jazzy}/setup.bash && set -u && \
        nvidia-smi --query-gpu=name,driver_version --format=csv,noheader && \
        nvcc --version | tail -n 1 && \
        ros2 --help | head -n 1 && \
        echo "ROS_DISTRO=${ROS_DISTRO} | RMW_IMPLEMENTATION=${RMW_IMPLEMENTATION}" && \
        vcs --version && \
        git lfs version && \
        uv --version && \
        tmux -V && \
        just --version; \
    else \
        ./scripts/dev.sh exec just check-env; \
    fi
