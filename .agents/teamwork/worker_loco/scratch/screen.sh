#!/bin/bash
# screen.sh <model.pt> <tag>: kneel-rand(28) + straight drift + sprint(20, seed 50)
PT=$1; TAG=$2; D=/workspace/.agents/teamwork/worker_loco/ckpt_eval/$TAG; S=/workspace/.agents/teamwork/worker_loco/scratch
P=/workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python; mkdir -p $D; cd /workspace
export MUJOCO_GL=egl
LD_LIBRARY_PATH="" /workspace/.venv_train/bin/python training/scripts/export_ckpt_onnx.py $PT --out $D/src.onnx >/dev/null 2>&1
export LD_LIBRARY_PATH=""
$P training/scripts/export_to_gndm.py $D/src.onnx --v2 --sprint-lin-vel-x 3.5 --out-dir $D --config-out $D/config_f.yaml >/dev/null 2>&1
K=$($P $S/dbg_kneel_rand.py $D/config_f.yaml 28 2>&1 | grep KNEEL_RAND)
ST=$($P $S/dbg_straight.py $D/config_f.yaml 2>&1 | grep STRAIGHT | awk '{print $NF}' | tr '\n' ' ')
SP=$($P sim/runners/eval_combat_locomotion.py --config $D/config_f.yaml --suite sprint --trials 20 --seed 50 2>&1 | grep "^\[sprint\]" | grep -c "fell=True")
echo "== $TAG $K straight_final_err=[$ST] sprint_falls=$SP/20"
