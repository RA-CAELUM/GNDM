#!/usr/bin/env bash
# Sequential, machine-aware training queue (promoted from .agents/teamwork/worker_loco/scratch/queue_stages.sh).
#
# usage: scripts/train_queue.sh [--after PGREP_PATTERN] STAGE [STAGE ...]
#   STAGE = TASK|EXPERIMENT|RESUME_GLOB|RUN_NAME|ITERS[|WARMSTART_ADD|SRC_EXPERIMENT|NUM_ENVS]
#     TASK            registered task id (training/scripts/train_gndm.py list)
#     EXPERIMENT      rsl_rl experiment dir under training/logs/rsl_rl/
#     RESUME_GLOB     run dir glob to resume from (latest match, latest model_*.pt); "-" = train from scratch
#                     use dated globs, e.g. 2026-*_v4_riflecol (a bare *_name also matches warmstart_* dirs)
#     RUN_NAME        new run name; the machine tag is appended (-<GNDM_HOST_TAG>) so runs from different
#                     machines never collide when logs are synced
#     ITERS           iterations to add
#     WARMSTART_ADD   extra obs dims to append via warmstart_append_obs.py (0 = none)
#     SRC_EXPERIMENT  experiment to resume from if different from EXPERIMENT
#     NUM_ENVS        override the profile's NUM_ENVS
#
# Reads the machine profile (scripts/machine_env.sh): NUM_ENVS, MAX_CONCURRENT_TRAININGS, SAVE_INTERVAL,
# TRAIN_TIMEOUT, THERMAL_PAUSE_S. Works inside the gndm-dev container (/workspace) or natively (any repo root
# with .venv_train). Log: training/logs/queue/<host>.log, per-run stdout: training/logs/queue/<run>.log
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck disable=SC1091
source "${ROOT}/scripts/machine_env.sh" || exit 1
MAX_CONCURRENT_TRAININGS="${GNDM_MAX_CONCURRENT:-${MAX_CONCURRENT_TRAININGS}}"  # parallel lanes (cloud_train PARALLEL)
cd "${ROOT}" || exit 1
PY="${GNDM_TRAIN_PY:-${ROOT}/.venv_train/bin/python}"
L="${ROOT}/training/logs/queue"; mkdir -p "${L}"
QLOG="${L}/${GNDM_HOST_TAG}.log"
log() { echo "[queue ${GNDM_HOST_TAG} $(date -u +%F_%T)] $*" | tee -a "${QLOG}"; }

AFTER=""
if [ "${1:-}" = "--after" ]; then AFTER="$2"; shift 2; fi
[ $# -ge 1 ] || { sed -n 2,22p "$0"; exit 2; }

if [ -n "${AFTER}" ]; then
    while pgrep -f "${AFTER}" >/dev/null; do sleep 60; done
fi

first=1
for st in "$@"; do
    IFS='|' read -r task exp glob run iters add srcexp nenv <<< "${st}"
    srcexp="${srcexp:-${exp}}"; add="${add:-0}"; nenv="${nenv:-${NUM_ENVS}}"
    # concurrency limit (counts every train_gndm.py python process on this machine, not its `timeout` wrapper)
    while [ "$(pgrep -fc '^[^ ]*python[^ ]* training/scripts/train_gndm.py train')" -ge "${MAX_CONCURRENT_TRAININGS}" ]; do sleep 60; done
    if [ "${first}" -eq 0 ] && [ "${THERMAL_PAUSE_S:-0}" -gt 0 ]; then
        log "thermal pause ${THERMAL_PAUSE_S}s"; sleep "${THERMAL_PAUSE_S}"
    fi
    first=0
    full_run="${run}-${GNDM_HOST_TAG}"
    resume_args=()
    if [ "${glob}" != "-" ]; then
        d=$(ls -d training/logs/rsl_rl/${srcexp}/${glob} 2>/dev/null | tail -1)
        if [ -z "${d}" ]; then log "no run matching ${srcexp}/${glob} -> abort"; exit 1; fi
        ck=$(ls "${d}" | grep '^model_' | sort -t_ -k2 -n | tail -1)
        if [ "${add}" != "0" ]; then
            ws="training/logs/rsl_rl/${exp}/warmstart_${full_run}"; mkdir -p "${ws}"
            "${PY}" training/scripts/warmstart_append_obs.py "${d}/${ck}" "${ws}/${ck}" --add "${add}" --reset-iter \
                >> "${L}/${full_run}.log" 2>&1 || { log "warm-start failed"; exit 1; }
            d="${ws}"
        fi
        resume_args=(--agent.resume True --agent.load-run "$(basename "${d}")" --agent.load-checkpoint "${ck}")
        log "${task} resume ${d}/${ck} -> ${full_run} (${iters} it, ${nenv} envs)"
    else
        log "${task} from scratch -> ${full_run} (${iters} it, ${nenv} envs)"
    fi
    LD_LIBRARY_PATH="" WANDB_MODE=disabled timeout "${TRAIN_TIMEOUT}" "${PY}" training/scripts/train_gndm.py train "${task}" \
        --env.scene.num-envs "${nenv}" --agent.max-iterations "${iters}" --agent.save-interval "${SAVE_INTERVAL}" \
        --agent.logger tensorboard "${resume_args[@]}" --agent.run-name "${full_run}" >> "${L}/${full_run}.log" 2>&1
    log "${task} exit $?"
done
