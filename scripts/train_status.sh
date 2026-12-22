#!/usr/bin/env bash
# Compact training status for humans and supervising agents (cheap to read: ~30 lines).
# Works on the host or in the container. Exit code: 0 training running, 1 idle, 2 plan done, 3 problem detected.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}" || exit 3
# shellcheck disable=SC1091
source scripts/machine_env.sh >/dev/null 2>&1
L=training/logs/queue
QLOG="${L}/${GNDM_HOST_TAG:-unknown}.log"
now=$(date -u +%s)
echo "== GNDM status $(date -u +%F_%T) machine=${GNDM_MACHINE:-?} =="

if command -v nvidia-smi >/dev/null; then
    LD_LIBRARY_PATH= nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu \
        --format=csv,noheader | sed 's/^/gpu: /'
fi
df -h --output=avail,pcent . | tail -1 | awk '{print "disk free: "$1" (used "$2")"}'

running=0
if pgrep -f 'train_gndm.py train' >/dev/null; then running=1; fi
echo "training process: $([ ${running} = 1 ] && echo RUNNING || echo none)"
pgrep -f 'scripts/train_queue.sh' >/dev/null && echo "queue: active" || echo "queue: not running"
[ -f "${L}/PLAN_DONE" ] && echo "plan: DONE ($(date -u -r "${L}/PLAN_DONE" +%F_%T))"
[ -f "${L}/budget.env" ] && { . "${L}/budget.env"; echo "budget: deadline $(date -u -d "@${DEADLINE_EPOCH}" +%F_%TZ), $(( (DEADLINE_EPOCH - $(date +%s)) / 3600 ))h left, shutdown_when_done=${SHUTDOWN_WHEN_DONE}"; }
[ -f "${L}/DEADLINE" ] && echo "budget: DEADLINE reached ($(date -u -r "${L}/DEADLINE" +%F_%T)) -- do not restart stages"

echo "-- queue log (${QLOG}) --"
[ -f "${QLOG}" ] && tail -4 "${QLOG}" || echo "(none yet)"

run=$(grep -o -- '-> [^ ]* (' "${QLOG}" 2>/dev/null | tail -1 | sed 's/-> //; s/ (//')
rlog="${L}/${run}.log"
problem=0
if [ -n "${run}" ] && [ -f "${rlog}" ]; then
    echo "-- current/last run: ${run} --"
    age=$(( now - $(date -r "${rlog}" +%s) ))
    it=$(grep -a -o 'Learning iteration [0-9]*/[0-9]*' "${rlog}" | tail -1)
    echo "${it:-no iteration yet}   (log updated ${age}s ago)"
    grep -a -E 'Mean reward:|Mean episode length:|Steps per second:|ETA:|error_vel_xy|arm_world_contact' "${rlog}" \
        | tail -6 | sed 's/^ */  /'
    # mean reward trend: first vs last logged value of this run
    first=$(grep -a 'Mean reward:' "${rlog}" | head -1 | awk '{print $NF}')
    last=$(grep -a 'Mean reward:' "${rlog}" | tail -1 | awk '{print $NF}')
    [ -n "${first}" ] && echo "  reward trend: ${first} -> ${last}"
    nan=$(grep -a -c -i -E '\bnan\b|inf reward' "${rlog}")
    tb=$(grep -a -c 'Traceback' "${rlog}")
    oom=$(grep -a -c -i 'out of memory' "${rlog}")
    [ "${nan}${tb}${oom}" != "000" ] && { echo "  PROBLEM: nan=${nan} traceback=${tb} oom=${oom}"; problem=1; }
    if [ ${running} = 1 ] && [ ${age} -gt 900 ]; then echo "  PROBLEM: run log stale for ${age}s (hung?)"; problem=1; fi
    [ ${tb} -gt 0 ] && grep -a -A3 'Traceback' "${rlog}" | tail -6 | sed 's/^/  | /'
fi
grep -a -E 'exit [1-9]|abort' "${QLOG}" 2>/dev/null | tail -2 | sed 's/^/queue error: /'

[ ${problem} = 1 ] && exit 3
[ -f "${L}/PLAN_DONE" ] && exit 2
[ ${running} = 1 ] && exit 0
exit 1
