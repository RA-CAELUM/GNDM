#!/bin/bash
# usage: queue_stages.sh <wait-pgrep-pattern> <stage> [<stage> ...]
# stage = TASK|EXPERIMENT|RESUME_RUN_GLOB|RUN_NAME|ITERS|WARMSTART_ADD(0=none)|SRC_EXPERIMENT(optional)
cd /workspace
L=/workspace/.agents/teamwork/worker_loco
while pgrep -f "$1" >/dev/null; do sleep 60; done
shift
for st in "$@"; do
  IFS='|' read -r task exp glob run iters add srcexp <<< "$st"
  srcexp=${srcexp:-$exp}
  d=$(ls -d training/logs/rsl_rl/$srcexp/$glob 2>/dev/null | tail -1)
  if [ -z "$d" ]; then echo "[queue] no run matching $srcexp/$glob -> abort" >> $L/queue_stages.log; exit 1; fi
  ck=$(ls $d | grep '^model_' | sort -t_ -k2 -n | tail -1)
  if [ "$add" != "0" ]; then
    ws=training/logs/rsl_rl/$exp/warmstart_${run}
    mkdir -p $ws
    /workspace/.venv_train/bin/python training/scripts/warmstart_append_obs.py $d/$ck $ws/$ck --add $add --reset-iter >> $L/$run.log 2>&1 || exit 1
    d=$ws
  fi
  echo "[queue $(date +%F_%T)] $task resume $d/$ck -> $run ($iters it)" | tee -a $L/queue_stages.log > $L/$run.log
  LD_LIBRARY_PATH="" WANDB_MODE=disabled timeout 8h /workspace/.venv_train/bin/python training/scripts/train_gndm.py train $task \
    --env.scene.num-envs 2048 --agent.max-iterations $iters --agent.save-interval 200 --agent.logger tensorboard \
    --agent.resume True --agent.load-run $(basename $d) --agent.load-checkpoint $ck --agent.run-name $run >> $L/$run.log 2>&1
  echo "[queue $(date +%F_%T)] $task exit $?" >> $L/queue_stages.log
done
