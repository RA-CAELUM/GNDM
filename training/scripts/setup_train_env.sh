#!/usr/bin/env bash
# Set up an isolated Python 3.11 RL training venv (`.venv_train`) with mjlab (MuJoCo-Warp)
# + RSL-RL + ONNX export WITHOUT touching GR00T's `.venv_sim` or `thirdparty/`.
# Reuses already-cached PyTorch cu128 wheels when available so setup is fast & reliable.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
VENV_DIR="${REPO_ROOT}/.venv_train"

echo "[setup-train] Creating isolated MuJoCo-Warp / mjlab training venv at: ${VENV_DIR}"
if [ ! -x "${VENV_DIR}/bin/python" ]; then
    uv venv --python 3.11 --seed "${VENV_DIR}"
fi

# 1. Install PyTorch cu128 (already cached from .venv_sim -> zero 2 GB re-download!) + core deps
echo "[setup-train] Installing cached PyTorch cu128 + MuJoCo-Warp + RSL-RL + deps..."
UV_HTTP_TIMEOUT=300 UV_CONCURRENT_DOWNLOADS=4 \
uv pip install --python "${VENV_DIR}/bin/python" \
    --link-mode=copy \
    --extra-index-url https://download.pytorch.org/whl/cu128 \
    "torch==2.11.0+cu128" \
    "warp-lang>=1.15.0" \
    "mujoco-warp~=4.0.1" \
    "mujoco-core[rendering]~=4.0.1" \
    "rsl-rl-lib==5.5.2" \
    "tensordict" \
    "tensorboard>=2.20.0" \
    "onnxscript>=0.5.4" \
    "onnxruntime>=1.19.0" \
    "trimesh>=4.8.3" \
    "scipy>=1.15" \
    "tyro>=1.0.1" \
    "prettytable" \
    "tqdm" \
    "torchrunx>=0.3.4" \
    "viser>=1.1.1" \
    "mjviser>=0.0.17" \
    "mediapy>=1.2.7" \
    "imageio-ffmpeg<0.8" \
    "wandb>=0.22.3" \
    "pyyaml>=6.0"

# 2. Install mjlab, pinned to the commit every machine trains with (MJLAB_REV overrides; upstream main moves fast
#    and broke the raycast sensor against mujoco-warp 4.0.1) (no-deps so it uses our cached torch==2.11.0+cu128 cleanly) + local gndm-train
echo "[setup-train] Installing mjlab & gndm-train..."
UV_HTTP_TIMEOUT=300 \
uv pip install --python "${VENV_DIR}/bin/python" \
    --link-mode=copy \
    --no-deps \
    "mjlab @ git+https://github.com/mujocolab/mjlab.git@${MJLAB_REV:-447b0edb93844cc6ea25ff1a0aab8dd8ee173730}" \
    -e "${REPO_ROOT}/training"

echo ""
echo "[setup-train] Verifying GPU + MuJoCo-Warp + GNDM task registration..."
LD_LIBRARY_PATH="" "${VENV_DIR}/bin/python" -c "
import torch, warp, mujoco_warp, mjlab
from gndm_train import register_gndm_tasks
register_gndm_tasks()
print('PyTorch      :', torch.__version__, '| CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')
print('Warp         :', warp.__version__)
print('mjlab        :', getattr(mjlab, '__version__', 'installed'))
print('GNDM tasks   : GNDM-Paintball-Decoupled-G1-v0, GNDM-Paintball-Rough-G1-v0 [OK]')
"
echo "[setup-train] Done! Launch training anytime with: just train-paintball"
