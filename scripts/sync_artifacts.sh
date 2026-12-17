#!/usr/bin/env bash
# Move git-ignored artifacts between machines over SSH (rsync). Never deletes anything on either side.
#
# usage: scripts/sync_artifacts.sh pull|push REMOTE WHAT [ARGS]
#   REMOTE  user@host:/path/to/GNDM  (or set GNDM_SYNC_REMOTE and pass "-")
#   WHAT
#     policies               policies/checkpoints/ (ONNX + env/agent yaml; small, ~35 MB)
#     datasets               datasets/ (motion data; or re-download with scripts/fetch_datasets.sh)
#     run EXP GLOB           training run dirs training/logs/rsl_rl/EXP/GLOB: params, ONNX, tensorboard events and
#                            only the NEWEST model_*.pt (enough to resume or export; full history stays put)
#
# Examples (on the 4060 laptop):
#   scripts/sync_artifacts.sh pull sgk@laptop5070:/home/sgk/Projects/GNDM policies
#   scripts/sync_artifacts.sh pull - run gndm_g1_paintball_decoupled_v3 '2026-12-17_*_v7_strafe_v4'
# After pulling policies, check them against the registry: scripts/policy_registry.py verify
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

dir="${1:-}"; remote="${2:-}"; what="${3:-}"
[ -n "${dir}" ] && [ -n "${remote}" ] && [ -n "${what}" ] || { sed -n 2,16p "$0"; exit 2; }
[ "${remote}" = "-" ] && remote="${GNDM_SYNC_REMOTE:?set GNDM_SYNC_REMOTE=user@host:/path/to/GNDM}"
host="${remote%%:*}"; rpath="${remote#*:}"
RS=(rsync -a --update --info=stats1,progress2 --human-readable)

xfer() {  # xfer <relative src dir/> <relative dst dir/> [extra rsync args...]
    local src="$1" dst="$2"; shift 2
    if [ "${dir}" = "pull" ]; then
        mkdir -p "${dst}"; "${RS[@]}" "$@" "${host}:${rpath}/${src}" "${dst}"
    else
        ssh "${host}" "mkdir -p '${rpath}/${dst}'"; "${RS[@]}" "$@" "${src}" "${host}:${rpath}/${dst}"
    fi
}

case "${what}" in
    policies) xfer policies/checkpoints/ policies/checkpoints/ ;;
    datasets) xfer datasets/ datasets/ ;;
    run)
        exp="${4:?EXP}"; glob="${5:?GLOB}"
        if [ "${dir}" = "pull" ]; then
            runs=$(ssh "${host}" "cd '${rpath}/training/logs/rsl_rl/${exp}' && ls -d ${glob}" 2>/dev/null || true)
        else
            runs=$(cd "training/logs/rsl_rl/${exp}" && ls -d ${glob} 2>/dev/null || true)
        fi
        [ -n "${runs}" ] || { echo "[sync] no runs match ${exp}/${glob}"; exit 1; }
        for r in ${runs}; do
            rel="training/logs/rsl_rl/${exp}/${r}"
            if [ "${dir}" = "pull" ]; then
                last=$(ssh "${host}" "ls '${rpath}/${rel}' | grep '^model_' | sort -t_ -k2 -n | tail -1" || true)
            else
                last=$(ls "${rel}" | grep '^model_' | sort -t_ -k2 -n | tail -1 || true)
            fi
            echo "[sync] ${dir} ${rel} (latest ${last:-none})"
            xfer "${rel}/" "${rel}/" --exclude 'model_*.pt' --include '*'
            [ -n "${last}" ] && xfer "${rel}/${last}" "${rel}/"
        done
        ;;
    *) echo "[sync] unknown WHAT '${what}'"; exit 2 ;;
esac
