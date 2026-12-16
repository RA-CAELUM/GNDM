#!/bin/bash
# usage (in container): sweep.sh <model.pt> <tag> <sprint_cmd>
PT=$1; TAG=$2; SP=${3:-3.5}
D=/workspace/.agents/teamwork/worker_loco/ckpt_eval/$TAG
S=/workspace/.agents/teamwork/worker_loco/scratch
PY=/workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python
export LD_LIBRARY_PATH="" MUJOCO_GL=egl
cd /workspace
$S/eval_ckpt.sh $PT $TAG $SP --suite sprint,stance,stairs,ramp,flat --trials 10 --terrain-trials 3 --render-dir $D/img > $D.summary.txt 2>&1
$PY $S/dbg_kneel.py $D/config.yaml 2>&1 | grep pre= >> $D.summary.txt
$PY $S/dbg_kneel_yaw.py $D/config.yaml 2>&1 | grep yaw= >> $D.summary.txt
echo "== $TAG: sprint falls $(grep -c 'fell=True' <(grep '^\[sprint\]' $D.summary.txt))/10, kneel-entry fails $(grep -c 'ok=False' <(grep -E '^(pre|yaw)=' $D.summary.txt))/16, terrain falls $(grep -E '^\[(stairs|ramp)\]' $D.summary.txt | grep -c "'fell': True")/6, stairs top $(grep -E '^\[stairs\]' $D.summary.txt | grep -c "'reached_top': True")/3, ramp top $(grep -E '^\[ramp\]' $D.summary.txt | grep -c "'reached_top': True")/3, flat ok $(grep -c "'ok': True" <(grep '^\[flat\]' $D.summary.txt))"
grep -oE "mean=[0-9.]+" <(grep '^\[sprint\]' $D.summary.txt) | tr '\n' ' '; echo
