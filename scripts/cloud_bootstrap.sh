#!/usr/bin/env bash
# One-shot setup of a fresh cloud GPU VM (tested target: GCP g2-standard-16/-8, NVIDIA L4, Deep Learning VM image
# with driver + Docker). Run from the repo root on the VM host, right after `git clone`:
#
#   GNDM_BUCKET=gs://<bucket> ./scripts/cloud_bootstrap.sh [PROFILE]        # PROFILE default: gcp_l4
#
# Steps (each is skipped if already done, so re-running is safe):
#   1. checks: GPU driver, Docker, GPU inside Docker (installs nvidia-container-toolkit if that is the only gap)
#   2. machine profile + Docker GPU runtime override (.env)
#   3. build + start the dev container, create the training venv (.venv_train: mjlab, MuJoCo-Warp, RSL-RL)
#   4. motion datasets (LAFAN1 -> G1)
#   5. artifacts from the bucket: exported policies + the runs in configs/cloud/resume_runs.txt
#   6. smoke test: 2 PPO iterations at 64 envs (proves GPU + MuJoCo-Warp + task registry), then removes that run
# EVAL=1 also imports thirdparty/ and builds the GR00T sim venv (course evaluations / unit tests on the VM).
# Then: ./scripts/cloud_train.sh   (runs configs/cloud/plan.txt in tmux)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
PROFILE="${1:-gcp_l4}"
step() { echo; echo "=== [bootstrap] $* ==="; }
in_ctr() { ./scripts/dev.sh exec bash -lc "cd /workspace && $*"; }

step "1/6 checks"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader \
    || { echo "No NVIDIA driver. On a GCP Deep Learning VM run: sudo /opt/deeplearning/install-driver.sh"; exit 1; }
drv=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
if [ "${drv:-0}" -lt 570 ]; then
    echo "WARNING: driver ${drv} < 570. The CUDA 12.8 image + MuJoCo-Warp JIT may fail to load kernels."
    echo "         Use a cu128+ Deep Learning VM image family or upgrade the driver (the smoke test will tell)."
fi
if ! command -v docker >/dev/null; then
    echo "Docker missing -> installing Docker Engine (get.docker.com)"
    curl -fsSL https://get.docker.com | sudo sh
    sudo usermod -aG docker "$USER"
fi
if ! docker info >/dev/null 2>&1; then
    if sudo docker info >/dev/null 2>&1 && ! id -nG | grep -qw docker; then
        sudo usermod -aG docker "$USER"
        echo "Re-running with the new docker group membership"
        exec sg docker -c "$(printf '%q ' "$0" "$@")"
    fi
    echo "Docker daemon not reachable (docker info failed)"; exit 1
fi
if ! docker run --rm --gpus all ubuntu:22.04 bash -c 'ls /dev/nvidia0' >/dev/null 2>&1; then
    echo "GPU not visible in Docker -> installing nvidia-container-toolkit"
    curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
        | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
    curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
        | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
        | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list >/dev/null
    sudo apt-get update -qq && sudo apt-get install -y -qq nvidia-container-toolkit
    sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker
    docker run --rm --gpus all ubuntu:22.04 bash -c 'ls /dev/nvidia0' >/dev/null
fi
command -v just >/dev/null || echo "note: 'just' not installed on the host (optional; scripts here don't need it)"

step "2/6 machine profile ${PROFILE}"
test -f "configs/machines/${PROFILE}.env" || { echo "unknown profile ${PROFILE}"; ls configs/machines/*.env; exit 1; }
echo "${PROFILE}" > .gndm_machine
if [ ! -e /etc/cdi/nvidia.yaml ] && ! grep -q '^COMPOSE_FILE=' .env 2>/dev/null; then
    echo "COMPOSE_FILE=docker-compose.yml:docker-compose.nvidia-runtime.yml" >> .env   # classic runtime (no CDI)
fi

step "3/6 dev container + training venv"
./scripts/dev.sh build
./scripts/dev.sh up
if in_ctr "test -x .venv_train/bin/python"; then echo ".venv_train exists"; else in_ctr "bash training/scripts/setup_train_env.sh"; fi
in_ctr "LD_LIBRARY_PATH= nvidia-smi -L"

step "4/6 datasets"
# bucket first (licensed Mixamo clips can only come from there; AMASS / LAFAN1 copies save the download), then fill
# any gaps from the public sources
[ -n "${GNDM_BUCKET:-}" ] && { bash scripts/artifacts_gcs.sh pull datasets || echo "no datasets in the bucket yet"; }
in_ctr "bash scripts/fetch_datasets.sh"

step "5/6 artifacts from ${GNDM_BUCKET:-<no bucket>}"
if [ -n "${GNDM_BUCKET:-}" ]; then
    bash scripts/artifacts_gcs.sh pull policies
    bash scripts/artifacts_gcs.sh pull resume-set
else
    echo "GNDM_BUCKET not set: skipping. Resume stages in configs/cloud/plan.txt need their runs present."
fi

if [ "${EVAL:-0}" = 1 ]; then
    step "extra: thirdparty + GR00T sim venv (EVAL=1)"
    in_ctr "bash scripts/setup_thirdparty.sh"
    in_ctr "just setup-sim"
fi

step "6/6 smoke test (2 iterations, 64 envs)"
in_ctr "LD_LIBRARY_PATH= WANDB_MODE=disabled timeout 1200 .venv_train/bin/python training/scripts/train_gndm.py train \
    GNDM-Athletic-BackAway-G1-v11 --env.scene.num-envs 64 --agent.max-iterations 2 --agent.logger tensorboard \
    --agent.run-name cloud_smoke > /tmp/cloud_smoke.log 2>&1 && echo SMOKE OK || { tail -30 /tmp/cloud_smoke.log; exit 1; }"
in_ctr "rm -rf training/logs/rsl_rl/gndm_g1_athletic_stairs/*_cloud_smoke"

echo
echo "[bootstrap] done. Next:  ./scripts/cloud_train.sh            (plan: configs/cloud/plan.txt)"
echo "            status:      ./scripts/train_status.sh"
