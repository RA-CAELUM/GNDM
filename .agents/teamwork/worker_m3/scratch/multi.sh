#!/bin/bash
# usage: multi.sh tag seed1 seed2 ... (jitter 0.15)
tag=$1; shift
for s in "$@"; do
  bash /workspace/.agents/teamwork/worker_m3/scratch/run.sh --quiet --seed $s --spawn-jitter ${JIT:-0.15} --telemetry-out /workspace/.agents/teamwork/worker_m3/scratch/multi_${tag}_$s.json > /workspace/.agents/teamwork/worker_m3/scratch/multi_${tag}_$s.log 2>&1
  echo "seed $s rc=$? $(grep -o '"exit_reason": "[^"]*"' /workspace/.agents/teamwork/worker_m3/scratch/multi_${tag}_$s.log)"
done
