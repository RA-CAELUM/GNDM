#!/bin/bash
# screen_ckpt.sh <model.pt> <tag>
PT=$1; TAG=$2; D=/workspace/.agents/teamwork/worker_loco/fix1/$TAG; mkdir -p $D; cd /workspace
LD_LIBRARY_PATH="" /workspace/.venv_train/bin/python training/scripts/export_ckpt_onnx.py $PT --out $D/src.onnx >/dev/null 2>&1
LD_LIBRARY_PATH="" /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python training/scripts/export_to_gndm.py $D/src.onnx --v2 --sprint-lin-vel-x 3.5 --out-dir $D --config-out $D/config.yaml >/dev/null 2>&1
/workspace/.agents/teamwork/worker_loco/scratch/screen2.sh $D/config.yaml $TAG > $D/summary.txt 2>&1
cat $D/summary.txt
