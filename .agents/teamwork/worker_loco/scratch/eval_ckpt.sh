#!/bin/bash
# usage: eval_ckpt.sh <model.pt> <tag> [sprint] [eval args...]   (run inside gndm-dev)
set -e
PT=$1; TAG=$2; SPRINT=${3:-4.0}; shift 3 || true
D=/workspace/.agents/teamwork/worker_loco/ckpt_eval/$TAG
mkdir -p $D
cd /workspace
LD_LIBRARY_PATH="" /workspace/.venv_train/bin/python training/scripts/export_ckpt_onnx.py $PT --out $D/src.onnx >/dev/null
/workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python training/scripts/export_to_gndm.py $D/src.onnx --v2 --sprint-lin-vel-x $SPRINT --out-dir $D --config-out $D/config.yaml >/dev/null 2>&1
LD_LIBRARY_PATH="" MUJOCO_GL=egl /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python sim/runners/eval_combat_locomotion.py --config $D/config.yaml --json-out $D/eval.json "$@" 2>&1 | grep -E "^\[(sprint|stance|stairs|ramp|flat)\]|wall_s"
