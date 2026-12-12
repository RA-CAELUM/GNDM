#!/usr/bin/env bash
# Import all repositories listed in thirdparty.repos using vcstool + Git LFS.
# Intended to be run inside the dev container (or on any host with vcs + git-lfs).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPOS_FILE="${REPO_ROOT}/thirdparty.repos"
THIRDPARTY_DIR="${REPO_ROOT}/thirdparty"

if ! command -v vcs >/dev/null 2>&1; then
    echo "[ERROR] 'vcs' (vcstool) not found. Run this inside the Docker container via: ./scripts/dev.sh import"
    exit 1
fi

if ! command -v git-lfs >/dev/null 2>&1; then
    echo "[ERROR] 'git-lfs' not found. Run this inside the Docker container via: ./scripts/dev.sh import"
    exit 1
fi

echo "[INFO] Initializing Git LFS (global config only, skipping parent repo hooks)..."
git lfs install --skip-repo

mkdir -p "${THIRDPARTY_DIR}"
touch "${THIRDPARTY_DIR}/COLCON_IGNORE"

echo "[INFO] Importing repositories from ${REPOS_FILE} into ${THIRDPARTY_DIR}..."
vcs import --input "${REPOS_FILE}" "${THIRDPARTY_DIR}"

echo "[INFO] Pulling Git LFS objects for imported repositories..."
for repo in "${THIRDPARTY_DIR}"/*; do
    if [ -d "${repo}/.git" ]; then
        echo "[INFO] Checking LFS in $(basename "${repo}")..."
        git -C "${repo}" lfs pull
    fi
done

echo "[OK] Third-party repositories ready in ${THIRDPARTY_DIR}"
