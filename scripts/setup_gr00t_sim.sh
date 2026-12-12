#!/usr/bin/env bash
# Sets up an isolated uv-managed Python 3.11 virtual environment for GR00T-WholeBodyControl
# MuJoCo simulation inside the Ubuntu 24.04 / ROS 2 Jazzy / CUDA 12.8 container.
#
# Usage (inside container):
#   bash /workspace/scripts/setup_gr00t_sim.sh [--decoupled]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
GROOT_DIR="${REPO_ROOT}/thirdparty/GR00T-WholeBodyControl"
INSTALL_DECOUPLED=false

for arg in "$@"; do
    case "${arg}" in
        --decoupled) INSTALL_DECOUPLED=true ;;
        *) echo "[ERROR] Unknown option: ${arg}"; exit 1 ;;
    esac
done

if [ ! -d "${GROOT_DIR}/.git" ]; then
    echo "[INFO] GR00T-WholeBodyControl not found in thirdparty/. Running setup_thirdparty.sh first..."
    bash "${SCRIPT_DIR}/setup_thirdparty.sh"
fi

echo "[INFO] Installing uv-managed Python 3.11..."
uv python install 3.11
MANAGED_PY="$(uv python find --no-project 3.11)"
echo "[OK] Using Python: ${MANAGED_PY}"

cd "${GROOT_DIR}"
echo "[INFO] Creating .venv_sim..."
rm -rf .venv_sim
uv venv .venv_sim --python "${MANAGED_PY}" --prompt gr00t_sim
# shellcheck disable=SC1091
source .venv_sim/bin/activate

echo "[INFO] Installing PyTorch with CUDA 12.8 (Blackwell sm_120 compatible)..."
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

echo "[INFO] Installing gear_sonic[sim]..."
uv pip install -e "gear_sonic[sim]"

if [ "${INSTALL_DECOUPLED}" = true ]; then
    echo "[INFO] Installing decoupled_wbc..."
    uv pip install -e "decoupled_wbc"
fi

echo "[INFO] Building CycloneDDS and installing unitree_sdk2_python..."
# shellcheck disable=SC1091
source "${GROOT_DIR}/install_scripts/setup_cyclonedds.sh"
uv pip install --no-cache -e external_dependencies/unitree_sdk2_python

echo ""
echo "================================================================="
echo " GR00T MuJoCo sim environment ready!"
echo " Activate inside the container with:"
echo "   gr00t-sim"
echo "   (or: source /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/activate)"
echo ""
echo " Verify PyTorch + GPU + MuJoCo:"
echo "   python -c \"import torch, mujoco; print(torch.__version__, torch.cuda.get_device_name(0), mujoco.__version__)\""
echo "================================================================="
