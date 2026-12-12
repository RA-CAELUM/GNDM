#!/usr/bin/env bash
# All-in-one setup for thirdparty/GR00T-WholeBodyControl inside the GNDM dev container:
#   1. Imports thirdparty repos via vcstool + Git LFS if not yet present
#   2. Ensures C++ / deployment deps (TensorRT 10.13, ONNX Runtime 1.16.3, cppzmq, msgpack, json, gtest)
#   3. Builds a uv-managed Python 3.11 venv (.venv_sim) with CUDA 12.8 PyTorch +
#      gear_sonic[sim,teleop], decoupled_wbc (+ sim/control deps), motionbricks,
#      CycloneDDS 0.10.x + unitree_sdk2_python, and huggingface_hub
#   4. Builds the gear_sonic_deploy C++ deployment stack (g1_deploy)
#   5. Downloads GEAR-SONIC ONNX deployment checkpoints (Hugging Face) and
#      MotionBricks opt-in Git LFS checkpoints/meshes
#
# Usage (from host via `just setup-sim` or inside container):
#   bash /workspace/scripts/setup_gr00t_sim.sh [--no-models] [--no-cpp]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
GROOT_DIR="${REPO_ROOT}/thirdparty/GR00T-WholeBodyControl"
DEPLOY_DIR="${GROOT_DIR}/gear_sonic_deploy"

DOWNLOAD_MODELS=true
BUILD_CPP=true

for arg in "$@"; do
    case "${arg}" in
        --no-models) DOWNLOAD_MODELS=false ;;
        --no-cpp) BUILD_CPP=false ;;
        --decoupled) ;; # kept for backwards compatibility (always installed now)
        -h|--help)
            cat <<EOF
Usage: setup_gr00t_sim.sh [--no-models] [--no-cpp]

Installs all Python, C++, TensorRT 10.13, ONNX Runtime, CycloneDDS, and model
dependencies required by thirdparty/GR00T-WholeBodyControl (GEAR-SONIC,
Decoupled WBC, and MotionBricks).

Options:
  --no-models   Skip downloading Hugging Face SONIC checkpoints & MotionBricks LFS weights
  --no-cpp      Skip installing TensorRT/ONNX Runtime & building gear_sonic_deploy C++ binary
EOF
            exit 0
            ;;
        *)
            echo "[ERROR] Unknown option: ${arg}"
            exit 1
            ;;
    esac
done

# ── 1. Ensure third-party repo is imported ───────────────────────────────────
if [ ! -d "${GROOT_DIR}/.git" ]; then
    echo "[INFO] GR00T-WholeBodyControl not found in thirdparty/. Running setup_thirdparty.sh first..."
    bash "${SCRIPT_DIR}/setup_thirdparty.sh"
fi

# ── 2. Ensure C++ / TensorRT 10.13 / ONNX Runtime deps for gear_sonic_deploy ─
if [ "${BUILD_CPP}" = true ]; then
    echo "[INFO] Checking C++ & deployment dependencies for gear_sonic_deploy..."
    ARCH="$(uname -m)"

    # Base C++ dev libraries needed by gear_sonic_deploy & decoupled_wbc audio/USB
    MISSING_APT=()
    for pkg in clang libmsgpack-dev nlohmann-json3-dev libgtest-dev zlib1g-dev libusb-1.0-0-dev libasound2-dev; do
        if ! dpkg -s "${pkg}" >/dev/null 2>&1; then
            MISSING_APT+=("${pkg}")
        fi
    done

    # TensorRT 10.13.3.9 (GR00T strictly requires TensorRT 10.13 on x86_64)
    TRT_VER="10.13.3.9-1+cuda12.9"
    TRT_PKGS=(
        "libnvinfer10=${TRT_VER}"
        "libnvinfer-lean10=${TRT_VER}"
        "libnvinfer-dispatch10=${TRT_VER}"
        "libnvinfer-vc-plugin10=${TRT_VER}"
        "libnvinfer-headers-dev=${TRT_VER}"
        "libnvinfer-dev=${TRT_VER}"
        "libnvinfer-plugin10=${TRT_VER}"
        "libnvinfer-headers-plugin-dev=${TRT_VER}"
        "libnvinfer-plugin-dev=${TRT_VER}"
        "libnvonnxparsers10=${TRT_VER}"
        "libnvonnxparsers-dev=${TRT_VER}"
        "libnvinfer-bin=${TRT_VER}"
    )
    NEED_TRT=false
    if [ "${ARCH}" = "x86_64" ] && [ ! -f "/opt/TensorRT/include/NvInfer.h" ]; then
        if ! dpkg -s libnvinfer-dev 2>/dev/null | grep -q "Version: 10\.13\."; then
            NEED_TRT=true
        fi
    fi

    if [ "${#MISSING_APT[@]}" -gt 0 ] || [ "${NEED_TRT}" = true ]; then
        if ! apt-cache show "libnvinfer10=${TRT_VER}" >/dev/null 2>&1; then
            echo "[INFO] Updating apt index..."
            sudo apt-get update
        fi
        if [ "${#MISSING_APT[@]}" -gt 0 ]; then
            sudo DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends "${MISSING_APT[@]}"
        fi
        if [ "${NEED_TRT}" = true ]; then
            echo "[INFO] Installing TensorRT ${TRT_VER}..."
            sudo DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends --allow-downgrades "${TRT_PKGS[@]}"
        fi
    fi

    # Provide standard /opt/TensorRT layout expected by FindTensorRT.cmake & setup_env.sh
    if [ "${ARCH}" = "x86_64" ] && [ ! -f "/opt/TensorRT/include/NvInfer.h" ] && [ -f "/usr/include/x86_64-linux-gnu/NvInfer.h" ]; then
        echo "[INFO] Linking /opt/TensorRT -> system TensorRT 10.13 headers & libs..."
        sudo mkdir -p /opt/TensorRT
        sudo ln -sfn /usr/include/x86_64-linux-gnu /opt/TensorRT/include
        sudo ln -sfn /usr/lib/x86_64-linux-gnu /opt/TensorRT/lib
        sudo ln -sfn /usr/src/tensorrt/bin /opt/TensorRT/bin
    fi

    # Install ONNX Runtime 1.16.3 C++ library at /opt/onnxruntime (required by gear_sonic_deploy)
    ONNX_INSTALL_PATH="${ONNX_INSTALL_PATH:-/opt/onnxruntime}"
    if [ ! -d "${ONNX_INSTALL_PATH}" ]; then
        ONNX_VERSION="1.16.3"
        if [ "${ARCH}" = "x86_64" ]; then
            ONNX_URL="https://github.com/microsoft/onnxruntime/releases/download/v${ONNX_VERSION}/onnxruntime-linux-x64-${ONNX_VERSION}.tgz"
        else
            ONNX_URL="https://github.com/microsoft/onnxruntime/releases/download/v${ONNX_VERSION}/onnxruntime-linux-aarch64-${ONNX_VERSION}.tgz"
        fi
        echo "[INFO] Downloading ONNX Runtime ${ONNX_VERSION} to ${ONNX_INSTALL_PATH}..."
        TMP_ONNX="$(mktemp -d)"
        curl -fL --retry 3 --retry-delay 2 "${ONNX_URL}" -o "${TMP_ONNX}/onnxruntime.tgz"
        tar -xzf "${TMP_ONNX}/onnxruntime.tgz" -C "${TMP_ONNX}"
        ONNX_DIR="$(find "${TMP_ONNX}" -maxdepth 1 -type d -name 'onnxruntime-linux-*' | head -n 1)"
        sudo mv "${ONNX_DIR}" "${ONNX_INSTALL_PATH}"
        sudo ln -sf "${ONNX_INSTALL_PATH}/lib/libonnxruntime.so" /usr/local/lib/ 2>/dev/null || true
        sudo ln -sfn "${ONNX_INSTALL_PATH}/include" /usr/local/include/onnxruntime
        echo "${ONNX_INSTALL_PATH}/lib" | sudo tee /etc/ld.so.conf.d/onnxruntime.conf >/dev/null
        sudo ldconfig
        rm -rf "${TMP_ONNX}"
        echo "[OK] ONNX Runtime ${ONNX_VERSION} installed at ${ONNX_INSTALL_PATH}"
    else
        echo "[OK] ONNX Runtime already present at ${ONNX_INSTALL_PATH}"
    fi

    # Ensure cppzmq C++ headers (zmq.hpp, zmq_addon.hpp) are available in system include path
    if [ ! -f "/usr/include/zmq.hpp" ] && [ ! -f "/usr/local/include/zmq.hpp" ]; then
        echo "[INFO] Installing header-only cppzmq into /usr/local/include..."
        TMP_CPPZMQ="$(mktemp -d)"
        git clone --depth 1 https://github.com/zeromq/cppzmq.git "${TMP_CPPZMQ}"
        sudo cp "${TMP_CPPZMQ}/zmq.hpp" "${TMP_CPPZMQ}/zmq_addon.hpp" /usr/local/include/
        rm -rf "${TMP_CPPZMQ}"
        rm -rf "${DEPLOY_DIR}/third_party/cppzmq"
    fi
fi

# ── 3. Set up uv Python 3.11 venv with ALL GR00T Python dependencies ─────────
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

# Keep numpy/scipy pinned consistently across gear_sonic, decoupled_wbc, and motionbricks
CONSTRAINTS_FILE="$(mktemp)"
cat > "${CONSTRAINTS_FILE}" <<'EOF'
numpy==1.26.4
scipy==1.15.3
EOF
trap 'rm -f "${CONSTRAINTS_FILE}"' EXIT

echo "[INFO] Installing PyTorch with CUDA 12.8 (Blackwell sm_120 compatible)..."
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

echo "[INFO] Installing gear_sonic[sim,teleop]..."
uv pip install -c "${CONSTRAINTS_FILE}" -e "gear_sonic[sim,teleop]"

echo "[INFO] Installing decoupled_wbc and its sim/control/UI dependencies..."
# decoupled_wbc/pyproject.toml references ../README.md which newer setuptools blocks in
# isolated builds; install its deps and expose decoupled_wbc via a .pth file to keep
# thirdparty/GR00T-WholeBodyControl git-clean.
uv pip install -c "${CONSTRAINTS_FILE}" \
    "av>=14.2" \
    "pyttsx3==2.90" \
    "matplotlib" \
    "hydra-core" \
    "omegaconf" \
    "click" \
    "gymnasium" \
    "termcolor" \
    "flask" \
    "python-socketio>=5.13.0" \
    "flask_socketio" \
    "meshcat" \
    "meshcat-shapes" \
    "onnxruntime" \
    "rerun-sdk==0.21.0" \
    "pygame" \
    "sshkeyboard" \
    "PyQt6" \
    "pin-pink" \
    "qpsolvers[osqp,quadprog]" \
    "lark" \
    "pandas" \
    "evdev" \
    "trimesh" \
    "keyboard" \
    "ipdb" \
    "huggingface_hub"
SITE_PACKAGES="$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
echo "${GROOT_DIR}" > "${SITE_PACKAGES}/decoupled_wbc_editable.pth"

echo "[INFO] Installing motionbricks and interactive keyboard deps..."
uv pip install -c "${CONSTRAINTS_FILE}" -e "motionbricks" pynput python-xlib

echo "[INFO] Building CycloneDDS and installing unitree_sdk2_python..."
# shellcheck disable=SC1091
source "${GROOT_DIR}/install_scripts/setup_cyclonedds.sh"
uv pip install --no-cache -c "${CONSTRAINTS_FILE}" -e external_dependencies/unitree_sdk2_python

# ── 4. Build gear_sonic_deploy C++ deployment binary (g1_deploy) ─────────────
if [ "${BUILD_CPP}" = true ]; then
    echo "[INFO] Building gear_sonic_deploy C++ deployment stack..."
    export TensorRT_ROOT="${TensorRT_ROOT:-/opt/TensorRT}"
    export onnxruntime_DIR="${onnxruntime_DIR:-/opt/onnxruntime/lib/cmake/onnxruntime}"
    export LD_LIBRARY_PATH="${TensorRT_ROOT}/lib:/opt/onnxruntime/lib:${LD_LIBRARY_PATH:-}"
    (
        cd "${DEPLOY_DIR}"
        set +u
        # shellcheck disable=SC1091
        source scripts/setup_env.sh
        set -u
        just build
    )
    echo "[OK] gear_sonic_deploy built successfully!"
fi

# ── 5. Download model checkpoints (GEAR-SONIC HF + MotionBricks LFS) ─────────
if [ "${DOWNLOAD_MODELS}" = true ]; then
    echo "[INFO] Downloading GEAR-SONIC ONNX deployment checkpoints from Hugging Face..."
    cd "${GROOT_DIR}"
    python download_from_hf.py

    echo "[INFO] Pulling MotionBricks pretrained checkpoints & G1 meshes via Git LFS..."
    git -C "${GROOT_DIR}" lfs pull --include="motionbricks/out/**,motionbricks/assets/skeletons/g1/meshes/**" --exclude=""
fi

echo ""
echo "================================================================="
echo " GR00T-WholeBodyControl full simulation environment ready!"
echo ""
echo " Examples you can run right now (no ROS 2 needed):"
echo "   1. GEAR-SONIC Sim2Sim (2 panes in 'just docker-sim-tmux'):"
echo "        Pane 1: just gr00t-sim"
echo "        Pane 2: just gr00t-deploy"
echo "   2. Decoupled WBC (single-process Python walking policy):"
echo "        just gr00t-decoupled"
echo "   3. MotionBricks (interactive G1 generative locomotion):"
echo "        just gr00t-motionbricks"
echo "================================================================="
