#!/bin/bash
# Exit when the stage queue log gains an "exit" line (a stage finished), or no training/queue remains.
L=/home/sgk/Projects/GNDM/.agents/teamwork/worker_loco/queue_stages.log
n0=$(grep -c " exit " $L)
while true; do
  sleep 60
  n=$(grep -c " exit " $L)
  if [ "$n" -gt "$n0" ]; then grep " exit " $L | tail -$((n - n0)); exit 0; fi
  if ! docker exec gndm-dev pgrep -f "[t]rain_gndm.py|[q]ueue_" >/dev/null 2>&1; then echo "NO TRAINING RUNNING"; exit 0; fi
done
