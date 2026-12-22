#!/usr/bin/env bash
# Run the cloud training plan (configs/cloud/plan.txt, or PLAN=<file>) in a detached tmux session on the VM host.
# Each stage goes through scripts/train_queue.sh inside the dev container. When the plan ends:
#   - with GNDM_BUCKET set, every run this machine trained (-<host tag>) + policies are pushed to the bucket
#   - with SHUTDOWN_WHEN_DONE=1, the VM powers off (a stopped GCE VM bills only its disk)
# MAX_HOURS=<h> is a hard wall-clock budget: at the deadline the running training is stopped (its newest checkpoint,
# saved every SAVE_INTERVAL iterations, is kept), the remaining stages are skipped, and the end-of-plan steps above
# still run (push, then shutdown). With SHUTDOWN_WHEN_DONE=1 an OS-level `shutdown` is also armed for
# MAX_HOURS + 30 min as a backstop, in case the push or anything else hangs.
#
#   GNDM_BUCKET=gs://<bucket> MAX_HOURS=24 SHUTDOWN_WHEN_DONE=1 ./scripts/cloud_train.sh
#   tmux attach -t gndm-train          # watch;  Ctrl-b d to detach
#   ./scripts/cloud_train.sh --stop    # stop the plan and any training it started
#   PARALLEL=4 ./scripts/cloud_train.sh   # train 4 stages at once on the one GPU (round-robin lanes)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
S=gndm-train
BUDGET=training/logs/queue/budget.env   # DEADLINE_EPOCH + SHUTDOWN_WHEN_DONE of the current plan
if [ "${1:-}" = "--stop" ]; then
    tmux kill-session -t "${S}" 2>/dev/null || true
    ./scripts/dev.sh exec bash -lc "pkill -f '[s]cripts/train_queue.sh' ; pkill -f '[t]rain_gndm.py train'" || true
    echo "stopped"; exit 0
fi
if [ "${1:-}" = "--run" ]; then  # body, executed inside tmux
    PLAN="${PLAN:-configs/cloud/plan.txt}"
    mapfile -t stages < <(grep -v '^\s*#' "${PLAN}" | sed '/^\s*$/d')
    [ "${#stages[@]}" -gt 0 ] || { echo "no stages in ${PLAN}"; exit 1; }
    echo "[cloud_train] ${#stages[@]} stage(s) from ${PLAN}"
    rc=0; wd=""; t_start=$(date +%s)
    # The deadline lives in a file, so a restart (e.g. by a supervisor agent after a crash) keeps the original one.
    if [ -f "${BUDGET}" ]; then . "${BUDGET}"; fi
    if [ -n "${DEADLINE_EPOCH:-}" ]; then
        mins=$(( (DEADLINE_EPOCH - $(date +%s)) / 60 ))
        [ "${mins}" -lt 1 ] && mins=1
        echo "[cloud_train] deadline $(date -u -d "@${DEADLINE_EPOCH}" +%F_%TZ) (${mins} min left)"
        if [ "${SHUTDOWN_WHEN_DONE:-0}" = 1 ]; then
            sudo shutdown -h "+$((mins + 30))" "GNDM MAX_HOURS backstop" || true
        fi
        ( sleep $((mins * 60))
          echo "[cloud_train] deadline reached: stopping training, skipping remaining stages"
          touch training/logs/queue/DEADLINE
          ./scripts/dev.sh exec bash -lc "pkill -f '[s]cripts/train_queue.sh' ; pkill -f '[t]rain_gndm.py train'" || true
        ) &
        wd=$!
    fi
    if [ "${PARALLEL:-1}" -gt 1 ]; then
        # PARALLEL=N: stages are dealt round-robin into N lanes; each lane is its own sequential queue, all lanes
        # share the GPU at once (one training per lane). The plan ends when every lane has finished.
        echo "[cloud_train] ${PARALLEL} parallel lanes"
        pids=()
        for ((i = 0; i < PARALLEL; i++)); do
            lane=()
            for ((j = i; j < ${#stages[@]}; j += PARALLEL)); do lane+=("${stages[$j]}"); done
            [ "${#lane[@]}" -gt 0 ] || continue
            ./scripts/dev.sh exec env GNDM_MAX_CONCURRENT="${PARALLEL_MAX:-${PARALLEL}}" \
                bash /workspace/scripts/train_queue.sh "${lane[@]}" &
            pids+=($!)
            sleep 30   # stagger start-up (compilation, GPU memory)
        done
        for p in "${pids[@]}"; do wait "${p}" || rc=$?; done
    else
        ./scripts/dev.sh exec bash /workspace/scripts/train_queue.sh "${stages[@]}" || rc=$?
    fi
    [ -n "${wd}" ] && kill "${wd}" 2>/dev/null || true
    echo "[cloud_train] queue finished rc=${rc} at $(date -u +%F_%T)"
    if [ -n "${GNDM_BUCKET:-}" ]; then
        bash scripts/artifacts_gcs.sh push mine || echo "[cloud_train] WARNING: artifact push failed"
    fi
    touch training/logs/queue/PLAN_DONE
    ran_min=$(( ($(date +%s) - t_start) / 60 ))
    if [ "${SHUTDOWN_WHEN_DONE:-0}" = 1 ] && [ "${rc}" != 0 ] && [ "${ran_min}" -lt 30 ] && [ ! -f training/logs/queue/DEADLINE ]; then
        # an early failure (bad setup, missing checkpoint) must stay debuggable: keep the VM up, but keep the backstop
        echo "[cloud_train] plan failed after ${ran_min} min (rc=${rc}): NOT shutting down; see the log above"
    elif [ "${SHUTDOWN_WHEN_DONE:-0}" = 1 ]; then
        echo "[cloud_train] shutting down in 2 min (cancel: sudo shutdown -c)"; sudo shutdown -c 2>/dev/null || true; sudo shutdown -h +2
    fi
    exit "${rc}"
fi
command -v tmux >/dev/null || { sudo apt-get install -y -qq tmux; }
tmux has-session -t "${S}" 2>/dev/null && { echo "plan already running: tmux attach -t ${S}"; exit 1; }
[ -f training/logs/queue/DEADLINE ] && [ -z "${MAX_HOURS:-}" ] && {
    echo "the MAX_HOURS budget of the last plan ran out; start a new one with MAX_HOURS=<h>"; exit 1; }
mkdir -p training/logs/queue
rm -f training/logs/queue/PLAN_DONE
if [ -n "${MAX_HOURS:-}" ]; then   # a new budget; without MAX_HOURS a restart keeps the saved one (if any)
    rm -f training/logs/queue/DEADLINE
    printf 'DEADLINE_EPOCH=%s\nSHUTDOWN_WHEN_DONE=%s\n' \
        "$(( $(date +%s) + $(awk -v h="${MAX_HOURS}" 'BEGIN{printf "%d", h*3600}') ))" "${SHUTDOWN_WHEN_DONE:-0}" > "${BUDGET}"
fi
tmux new-session -d -s "${S}" \
    "GNDM_BUCKET='${GNDM_BUCKET:-}' SHUTDOWN_WHEN_DONE='${SHUTDOWN_WHEN_DONE:-0}' PLAN='${PLAN:-}' PARALLEL='${PARALLEL:-1}' PARALLEL_MAX='${PARALLEL_MAX:-}' \
     bash scripts/cloud_train.sh --run 2>&1 | tee -a training/logs/queue/cloud_train.log"
echo "plan started in tmux session '${S}'  (tmux attach -t ${S}; status: ./scripts/train_status.sh)"
