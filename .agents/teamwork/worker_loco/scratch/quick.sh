#!/bin/bash
# quick.sh <pt> <tag>: export + extreme aim + kneel hold
PT=$1; TAG=$2; D=/workspace/.agents/teamwork/worker_loco/fix1/$TAG; mkdir -p $D; cd /workspace
LD_LIBRARY_PATH="" /workspace/.venv_train/bin/python training/scripts/export_ckpt_onnx.py $PT --out $D/src.onnx >/dev/null 2>&1
export LD_LIBRARY_PATH="" MUJOCO_GL=egl; P=/workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python
$P training/scripts/export_to_gndm.py $D/src.onnx --v2 --out-dir $D --config-out $D/config.yaml >/dev/null 2>&1
R=/workspace/.agents/teamwork/reviewer_loco
$P $R/extreme_aim.py $D/config.yaml 2>&1 | grep '^{' | python3 -c "
import sys,json
for l in sys.stdin: d=json.loads(l); print('  EXT',d['aim'],d['turn'],'yaw',d['yaw_rate_meas'],'drift',d['drift'])" &
$P $R/kneel_hold.py $D/config.yaml 2>&1 | grep '^{' | python3 -c "
import sys,json
for l in sys.stdin: d=json.loads(l); print('  KH',d['seed'],d['fell'],d['drift_15s'],d['dyaw'])" &
wait
