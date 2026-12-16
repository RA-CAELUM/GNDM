#!/bin/bash
# screen2.sh <config.yaml> <tag>: reviewer gates (pure MuJoCo, run inside gndm-dev)
C=$1; TAG=$2; R=/workspace/.agents/teamwork/reviewer_loco; O=/workspace/.agents/teamwork/worker_loco/fix1/$TAG
mkdir -p $O; cd /workspace; export LD_LIBRARY_PATH="" MUJOCO_GL=egl
P=/workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python
$P $R/kneel_hold.py $C > $O/kneel_hold.log 2>&1 &
$P $R/kneel_grid.py $C $O/kneel_grid.json grid > $O/kneel_grid.log 2>&1 &
$P $R/extreme_aim.py $C > $O/extreme_aim.log 2>&1 &
$P $R/adv.py --config $C --scen crouch_run_turns --seeds 601,602,603,604,605,606,607,608,609,610 --out $O/crt.json > $O/crt.log 2>&1 &
$P sim/runners/eval_combat_locomotion.py --config $C --suite sprint --trials 10 --seed 77 > $O/sprint.log 2>&1 &
wait
echo "== $TAG"
echo "kneel_hold:"; grep '^{' $O/kneel_hold.log | python3 -c "
import sys,json
for l in sys.stdin: d=json.loads(l); print('  seed',d['seed'],'fell',d['fell'],'drift',d['drift_15s'],'dyaw',d['dyaw'],'maxerr',d['max_heading_err_deg'],'knee',d['knee'])"
echo "kneel_grid: falls $(grep -c '"fell": true' $O/kneel_grid.log)/$(grep -c '^{' $O/kneel_grid.log), max|dyaw| $(grep '^{' $O/kneel_grid.log | python3 -c "
import sys,json; r=[json.loads(l) for l in sys.stdin]; print(max(abs(x['dyaw']) for x in r), 'max drift', max(x['drift'] for x in r))")"
echo "extreme_aim:"; grep '^{' $O/extreme_aim.log | sed 's/^/  /'
echo "crouch_run_turns: falls $(grep -c '"fell": true' $O/crt.log)/$(grep -c '^{' $O/crt.log)"
echo "sprint: falls $(grep '^\[sprint\]' $O/sprint.log | grep -c fell=True)/10  $(grep -oE 'mean=[0-9.]+' $O/sprint.log | tr '\n' ' ')"
