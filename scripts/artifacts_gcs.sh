#!/usr/bin/env bash
# Move git-ignored artifacts through a Google Cloud Storage bucket (laptop <-> cloud VM, no SSH between them).
# Never deletes anything on either side.
#
# usage: scripts/artifacts_gcs.sh push|pull WHAT [ARGS]      (bucket: $GNDM_BUCKET, e.g. gs://my-gndm)
#   WHAT
#     policies          policies/checkpoints/ (ONNX + env/agent yaml, ~35 MB)
#     datasets          datasets/ (licensed Mixamo FBX + all converted motion clips; private bucket only)
#     run EXP GLOB      training/logs/rsl_rl/EXP/GLOB: params, ONNX, tensorboard events and only the NEWEST
#                       model_*.pt per run (enough to resume or export)
#     resume-set        every "EXP GLOB" line of configs/cloud/resume_runs.txt (what the cloud plan resumes from)
#     mine              push: every run whose name ends in -$GNDM_HOST_TAG (what this machine trained)
#                       pull: every run in the bucket ending in -TAG (TAG = 3rd arg, default gcp_l4)
#
# Needs the gcloud CLI (preinstalled on GCP Deep Learning VMs; laptop: `gcloud auth login` once).
# On the VM the instance needs storage read-write scope (create it with --scopes=storage-rw or cloud-platform).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
# shellcheck disable=SC1091
source "${ROOT}/scripts/machine_env.sh" >/dev/null 2>&1 || true

dir="${1:-}"; what="${2:-}"
[ -n "${dir}" ] && [ -n "${what}" ] || { sed -n 2,16p "$0"; exit 2; }
B="${GNDM_BUCKET:?set GNDM_BUCKET=gs://<bucket>}"; B="${B%/}/gndm"
command -v gcloud >/dev/null || { echo "gcloud CLI not found"; exit 1; }
RUNS=training/logs/rsl_rl
NOT_CKPT='.*model_[0-9]+\.pt$'

push_run_dir() {  # push_run_dir <local run dir>
    local d="$1" rel newest
    rel="${d#./}"
    gcloud storage rsync --recursive --exclude="${NOT_CKPT}" "${d}" "${B}/${rel}"
    newest=$(ls "${d}"/model_*.pt 2>/dev/null | sort -V | tail -1 || true)
    [ -n "${newest}" ] && gcloud storage cp --no-clobber "${newest}" "${B}/${rel}/"
    echo "[gcs] pushed ${rel} ($(basename "${newest:-no checkpoint}"))"
}

pull_run_dir() {  # pull_run_dir <remote run dir url>
    local u="${1%/}" rel newest
    rel="${u#"${B}/"}"
    mkdir -p "${rel}"
    gcloud storage rsync --recursive --exclude="${NOT_CKPT}" "${u}" "${rel}"
    newest=$(gcloud storage ls "${u}/model_*.pt" 2>/dev/null | sort -V | tail -1 || true)
    [ -n "${newest}" ] && [ ! -s "${rel}/$(basename "${newest}")" ] && gcloud storage cp "${newest}" "${rel}/"
    echo "[gcs] pulled ${rel} ($(basename "${newest:-no checkpoint}"))"
}

remote_dirs() {  # remote_dirs <EXP or *> <RUN_GLOB>: matching run dirs in the bucket, one URL per line.
    # (`gcloud storage ls` has no gsutil-style -d and does not glob prefixes, so list and match in bash.)
    local exp_glob="$1" run_glob="$2" e r
    for e in $(gcloud storage ls "${B}/${RUNS}/" 2>/dev/null); do
        e="${e%/}"; [[ "$(basename "${e}")" == ${exp_glob} ]] || continue
        for r in $(gcloud storage ls "${e}/" 2>/dev/null); do
            r="${r%/}"; [[ "$(basename "${r}")" == ${run_glob} ]] && echo "${r}"
        done
    done
    return 0
}

run_xfer() {  # run_xfer <EXP> <GLOB>
    local exp="$1" glob="$2" d u found=0
    if [ "${dir}" = "push" ]; then
        for d in ${RUNS}/${exp}/${glob}; do [ -d "${d}" ] && { push_run_dir "${d}"; found=1; }; done
    else
        for u in $(remote_dirs "${exp}" "${glob}"); do pull_run_dir "${u}"; found=1; done
    fi
    [ "${found}" = 1 ] || echo "[gcs] WARNING: no run matches ${exp}/${glob}"
}

case "${what}" in
    policies)
        if [ "${dir}" = "push" ]; then gcloud storage rsync --recursive policies/checkpoints "${B}/policies/checkpoints"
        else mkdir -p policies/checkpoints; gcloud storage rsync --recursive "${B}/policies/checkpoints" policies/checkpoints; fi ;;
    datasets)  # everything under datasets/ (Mixamo raw FBX + converted clips, AMASS / LAFAN1 CSVs)
        if [ "${dir}" = "push" ]; then gcloud storage rsync --recursive datasets "${B}/datasets"
        else mkdir -p datasets; gcloud storage rsync --recursive "${B}/datasets" datasets; fi ;;
    run) run_xfer "${3:?EXP}" "${4:?GLOB}" ;;
    resume-set)
        grep -v '^\s*#' configs/cloud/resume_runs.txt | while read -r exp glob; do
            [ -n "${exp:-}" ] && run_xfer "${exp}" "${glob}"
        done ;;
    mine)
        tag="${3:-${GNDM_HOST_TAG:-gcp_l4}}"
        [ "${dir}" = "pull" ] && tag="${3:-gcp_l4}"
        if [ "${dir}" = "push" ]; then
            for d in ${RUNS}/*/*-"${tag}"; do [ -d "${d}" ] && push_run_dir "${d}"; done
        else
            for u in $(remote_dirs "*" "*-${tag}"); do pull_run_dir "${u}"; done
        fi ;;
    *) echo "unknown WHAT '${what}'"; exit 2 ;;
esac
