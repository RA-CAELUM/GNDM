#!/bin/bash
# $1 wait-pattern  $2 task  $3 experiment  $4 run-dir-glob  $5 iters  $6 run-name  $7 log
cd /workspace
while pgrep -f "$1" >/dev/null; do sleep 60; done
d=$(ls -d training/logs/rsl_rl/$3/$4 | tail -1)
ck=$(ls $d | grep model_ | sort -t_ -k2 -n | tail -1)
echo "resume $d $ck" > $7
LD_LIBRARY_PATH="" WANDB_MODE=disabled timeout 6h /workspace/.venv_train/bin/python training/scripts/train_gndm.py train $2 --env.scene.num-envs 2048 --agent.max-iterations $5 --agent.save-interval 200 --agent.logger tensorboard --agent.resume True --agent.load-run $(basename $d) --agent.load-checkpoint $ck --agent.run-name $6 >> $7 2>&1
