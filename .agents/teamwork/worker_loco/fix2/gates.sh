#!/bin/bash
# gates.sh <config> : reviewer gate screen + 8 jittered course seeds (inside gndm-dev)
C=$1; D=/workspace/.agents/teamwork/worker_loco/fix2; cd /workspace
bash /workspace/.agents/teamwork/worker_loco/scratch/screen2.sh $C cand_fb25 2>&1 | tail -16
export LD_LIBRARY_PATH="" MUJOCO_GL=egl; P=/workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python
for s in 11 12 13 14 15 16 17 18; do
  flock /workspace/.agents/sim.lock timeout 1500 $P sim/runners/run_soldier_course.py --policy-config $C --seed $s --spawn-jitter 0.15 > $D/course_$s.log 2>&1
  echo "seed $s rc=$? $(grep -o '"exit_reason": "[^"]*"' $D/course_$s.log | tail -1) $(grep -o '"fell": [a-z]*' $D/course_$s.log | tail -1) $(grep -o '"max_abs_qfrc_applied": [0-9.]*' $D/course_$s.log | tail -1)"
done
