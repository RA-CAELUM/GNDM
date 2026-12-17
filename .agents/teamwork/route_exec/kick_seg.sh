#!/bin/bash
# kick_seg.sh <cfg> <tag> <seed> [extra...]: kick prep + kick door g1 segment
CFG=$1; TAG=$2; S=$3; shift 3
O=/workspace/.agents/teamwork/route_exec/eval/kick; mkdir -p $O; cd /workspace
flock /workspace/.agents/sim.lock env LD_LIBRARY_PATH='' MUJOCO_GL=egl timeout 900 /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python sim/runners/run_training_complex.py --policy-config $CFG --spawn-pose 23.3,7.16,0,-2.90 --start-wp wp_13 --max-steps 9000 --seed $S --spawn-jitter 0.05 --telemetry-out $O/${TAG}_s$S.json "$@" > $O/${TAG}_s$S.log 2>&1
echo "$TAG s$S: $(grep -E 'TASK FAILED|kicked|breach|re-square|pivot|back off|-> \[' $O/${TAG}_s$S.log | cut -c1-140 | tail -6 | tr '\n' '|')"
