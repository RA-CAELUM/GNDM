#!/usr/bin/env bash
# Gracefully stop (SIGTERM, then SIGKILL) running simulation, GR00T, and ROS 2
# processes inside the dev container.
#
# Usage:
#   bash /workspace/scripts/kill_procs.sh [--tmux] [--dry-run]
set -euo pipefail

KILL_TMUX=false
DRY_RUN=false

for arg in "$@"; do
    case "${arg}" in
        --tmux) KILL_TMUX=true ;;
        --dry-run) DRY_RUN=true ;;
        -h|--help)
            cat <<EOF
Usage: kill_procs.sh [--tmux] [--dry-run]

Kills running GR00T, MuJoCo, and ROS 2 processes inside the dev container.
  --tmux     Also terminate all tmux sessions in the container
  --dry-run  Show matching processes without killing them
EOF
            exit 0
            ;;
        *)
            echo "[ERROR] Unknown option: ${arg}"
            exit 1
            ;;
    esac
done

# Patterns covering GR00T, MuJoCo sim, deployment binaries, and ROS 2 nodes/tools
PATTERNS=(
    'run_sim_loop'
    'run_paintball_sim'
    'run_gr00t_arrow_control'
    'run_rifle_zmq_controller'
    'run_g1_control_loop'
    'run_teleop_policy_loop'
    'interactive_demo'
    'view_scene'
    'pose_rifle_stance'
    'motionbricks'
    'gear_sonic'
    'decoupled_wbc'
    'mujoco'
    'eval_agent'
    'pico_manager'
    'g1_deploy'
    'sonic_deploy'
    'deploy_g1'
    'unitree_sdk'
    '/opt/ros/'
    '/workspace/install/'
    '\bros2\b'
    '\brviz2\b'
    'foxglove_bridge'
    'robot_state_publisher'
    'joint_state_publisher'
    'controller_manager'
    'component_container'
    '_ros2_daemon'
)

REGEX="$(IFS='|'; echo "${PATTERNS[*]}")"

# Collect ancestor PIDs (this script and its parents) so we never kill ourselves
ANCESTORS=" $$ $PPID "
cur="${PPID}"
while [ -n "${cur}" ] && [ "${cur}" -gt 1 ] 2>/dev/null; do
    parent="$(ps -o ppid= -p "${cur}" 2>/dev/null | tr -d ' ' || true)"
    [ -z "${parent}" ] && break
    ANCESTORS="${ANCESTORS}${parent} "
    cur="${parent}"
done

mapfile -t MATCHES < <(
    ps -eo pid=,args= | while IFS= read -r line; do
        read -r pid cmd <<< "${line}"

        # Never touch PID 1, ourselves, ancestors, tmux itself, or shell wrappers running kill_procs
        [ -z "${pid}" ] && continue
        [ "${pid}" -le 1 ] && continue
        case "${ANCESTORS}" in *" ${pid} "*) continue ;; esac
        case "${cmd}" in
            *kill_procs.sh*|*sim_bashrc*|tmux\ *|tmux) continue ;;
        esac

        if printf '%s\n' "${cmd}" | grep -Eq "${REGEX}"; then
            printf '%s\t%s\n' "${pid}" "${cmd}"
        fi
    done
)

if [ "${#MATCHES[@]}" -eq 0 ]; then
    echo "[OK] No running sim / GR00T / ROS 2 processes found."
else
    PIDS=()
    echo "[INFO] Matched ${#MATCHES[@]} process(es):"
    for entry in "${MATCHES[@]}"; do
        pid="${entry%%$'\t'*}"
        cmd="${entry#*$'\t'}"
        PIDS+=("${pid}")
        printf '  PID %-7s %s\n' "${pid}" "${cmd}"
    done

    if [ "${DRY_RUN}" = true ]; then
        echo "[DRY-RUN] No processes killed."
    else
        echo "[INFO] Sending SIGTERM..."
        kill -TERM "${PIDS[@]}" 2>/dev/null || true

        # Wait up to 2s for graceful shutdown
        for _ in 1 2 3 4; do
            ALIVE=()
            for pid in "${PIDS[@]}"; do
                if kill -0 "${pid}" 2>/dev/null; then
                    ALIVE+=("${pid}")
                fi
            done
            [ "${#ALIVE[@]}" -eq 0 ] && break
            sleep 0.5
        done

        if [ "${#ALIVE[@]}" -gt 0 ]; then
            echo "[INFO] Force-killing remaining PID(s): ${ALIVE[*]}"
            kill -KILL "${ALIVE[@]}" 2>/dev/null || true
        fi
        echo "[OK] Stopped ${#PIDS[@]} process(es)."
    fi
fi

if [ "${KILL_TMUX}" = true ]; then
    if tmux list-sessions >/dev/null 2>&1; then
        if [ "${DRY_RUN}" = true ]; then
            echo "[DRY-RUN] Would kill tmux sessions:"
            tmux list-sessions
        else
            tmux kill-server 2>/dev/null || true
            echo "[OK] Killed tmux server and all sessions."
        fi
    else
        echo "[OK] No active tmux sessions."
    fi
fi
