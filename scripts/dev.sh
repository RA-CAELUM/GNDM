#!/usr/bin/env bash
# Host-side helper for managing the GNDM ROS 2 Jazzy + CUDA 12.8 Docker dev container.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

export USERNAME="${USERNAME:-$(id -un)}"
export USER_UID="${USER_UID:-$(id -u)}"
export USER_GID="${USER_GID:-$(id -g)}"

cd "${REPO_ROOT}"

allow_x11() {
    if command -v xhost >/dev/null 2>&1 && [ -n "${DISPLAY:-}" ]; then
        xhost +local:docker >/dev/null 2>&1 || true
    fi
}

ensure_running() {
    if [ -z "$(docker compose ps -q dev 2>/dev/null)" ]; then
        allow_x11
        docker compose up -d dev
    fi
}

cmd="${1:-shell}"
shift || true

case "${cmd}" in
    build)
        docker compose build "$@" dev
        ;;
    up)
        allow_x11
        docker compose up -d "$@" dev
        ;;
    down)
        docker compose down "$@"
        ;;
    ps)
        docker compose ps "$@"
        ;;
    logs)
        docker compose logs -f dev "$@"
        ;;
    shell)
        ensure_running
        docker compose exec dev bash "$@"
        ;;
    tmux)
        ensure_running
        session="${1:-gndm}"
        docker compose exec dev bash -lc "
            touch \"\${HOME}/.sudo_as_admin_successful\"
            cp -f /workspace/docker/tmux.conf \"\${HOME}/.tmux.conf\"
            exec tmux new-session -A -s '${session}'
        "
        ;;
    sim-tmux)
        ensure_running
        session="${1:-gndm-sim}"
        docker compose exec dev bash -lc "
            touch \"\${HOME}/.sudo_as_admin_successful\"
            cp -f /workspace/docker/tmux.conf \"\${HOME}/.tmux.conf\"
            if ! tmux has-session -t '${session}' 2>/dev/null; then
                tmux new-session -d -s '${session}' -n sim -c /workspace/thirdparty/GR00T-WholeBodyControl 'bash --rcfile /workspace/docker/sim_bashrc'
                tmux split-window -h -t '${session}:sim' -c /workspace/thirdparty/GR00T-WholeBodyControl 'bash --rcfile /workspace/docker/sim_bashrc'
                tmux new-window -t '${session}' -n ros2 -c /workspace
                tmux select-window -t '${session}:sim'
                tmux select-pane -t '${session}:sim.1'
            fi
            exec tmux attach-session -t '${session}'
        "
        ;;
    paintball-tmux)
        ensure_running
        scene="${1:-flat}"
        spawn="${2:-red}"
        session="gndm-paintball"
        docker compose exec dev bash -lc "
            touch \"\${HOME}/.sudo_as_admin_successful\"
            cp -f /workspace/docker/tmux.conf \"\${HOME}/.tmux.conf\"
            tmux kill-session -t '${session}' 2>/dev/null || true
            tmux new-session -d -s '${session}' -n paintball -c /workspace \"bash --rcfile /workspace/docker/sim_bashrc -ic 'just paintball-sim ${scene} ${spawn}; exec bash --rcfile /workspace/docker/sim_bashrc'\"
            tmux split-window -h -t '${session}:paintball' -c /workspace \"bash --rcfile /workspace/docker/sim_bashrc -ic 'just paintball-control; exec bash --rcfile /workspace/docker/sim_bashrc'\"
            tmux select-pane -t '${session}:paintball.2'
            exec tmux attach-session -t '${session}'
        "
        ;;
    paintball-rifle)
        ensure_running
        scene="${1:-flat}"
        spawn="${2:-red}"
        session="gndm-paintball-rifle"
        docker compose exec dev bash -lc "
            touch \"\${HOME}/.sudo_as_admin_successful\"
            cp -f /workspace/docker/tmux.conf \"\${HOME}/.tmux.conf\"
            tmux kill-session -t '${session}' 2>/dev/null || true
            tmux new-session -d -s '${session}' -n rifle -c /workspace \"bash --rcfile /workspace/docker/sim_bashrc -ic 'just paintball-rifle-sim ${scene} ${spawn}; exec bash --rcfile /workspace/docker/sim_bashrc'\"
            tmux split-window -h -t '${session}:rifle' -c /workspace \"bash --rcfile /workspace/docker/sim_bashrc -ic 'just paintball-rifle-control; exec bash --rcfile /workspace/docker/sim_bashrc'\"
            tmux select-pane -t '${session}:rifle.2'
            exec tmux attach-session -t '${session}'
        "
        ;;
    exec)
        ensure_running
        if [ -t 0 ] && [ -t 1 ]; then
            docker compose exec dev "$@"
        else
            docker compose exec -T dev "$@"
        fi
        ;;
    import)
        ensure_running
        docker compose exec -T dev bash /workspace/scripts/setup_thirdparty.sh "$@"
        ;;
    setup-sim)
        ensure_running
        docker compose exec -T dev bash /workspace/scripts/setup_gr00t_sim.sh "$@"
        ;;
    kill)
        if [ -z "$(docker compose ps -q dev 2>/dev/null)" ]; then
            echo "[OK] Dev container is not running."
            exit 0
        fi
        docker compose exec -T dev bash /workspace/scripts/kill_procs.sh "$@"
        ;;
    *)
        cat <<EOF
Usage: ./scripts/dev.sh <command> [args...]

Commands:
  build             Build the Ubuntu 24.04 / ROS 2 Jazzy / CUDA 12.8 Docker image
  up                Start the dev container in the background
  down              Stop and remove the dev container
  ps                Show container status
  logs              Follow dev container logs
  shell             Open an interactive bash shell inside the dev container (default)
  tmux [session]    Attach to (or create) a persistent tmux session inside the container
  sim-tmux [name]           Open a multi-pane tmux layout (sim/policy + ros2 windows) inside the container
  paintball-tmux [s] [sp]   Open 2-pane tmux for paintball arena + arrow-key GR00T controller
  paintball-rifle [s] [sp]  Open 2-pane tmux for G1 + M4A1 rifle + crouch + WASD ZMQ controller
  exec <cmd>        Run an arbitrary command inside the dev container
  import            Import third-party repos (including Git LFS assets) via vcstool
  setup-sim         Set up the GR00T-WholeBodyControl MuJoCo Python 3.11 venv (with CUDA 12.8 PyTorch)
  kill [--tmux]     Kill running GR00T / MuJoCo / ROS 2 processes inside the container
EOF
        exit 1
        ;;
esac
