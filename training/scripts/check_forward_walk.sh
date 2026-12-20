#!/bin/bash
# check_forward_walk.sh CKPT_OR_ONNX [CKPT_OR_ONNX ...]
# Gate for athletic (GENERAL, 286->29) checkpoints before deploying or resuming from them: on the course's flat
# approach to the wp_22 flight the route commands vx +0.65 facing -y; a good policy covers > 1 m forward in 8 s.
# athletic_style_v7 model_22990 (and v8, resumed from it) walked BACKWARD here while training metrics looked fine.
# Run inside the container (gndm-dev). Prints: <name> fwd=<m along heading> -> PASS/FAIL
set -u
cd /workspace
TEMPLATE=policies/checkpoints/gndm_athletic_v7/policy.onnx
BASE=/workspace/sim/configs/stacks/soldier_2026-12-17.yaml
OUT=/tmp/fwd_check; mkdir -p $OUT
rc=0
for src in "$@"; do
  name=$(echo "$src" | sed 's#.*/\([^/]*\)/\([^/]*\)$#\1_\2#; s#[^A-Za-z0-9_.-]#_#g')
  onnx=$src
  if [[ $src == *.pt ]]; then
    onnx=$OUT/$name.onnx
    LD_LIBRARY_PATH= /workspace/.venv_train/bin/python training/scripts/export_ckpt_onnx.py "$src" --template $TEMPLATE --out $onnx >/dev/null || { echo "$name export FAILED"; rc=1; continue; }
  fi
  sed "s#^athletic_checkpoint_path:.*#athletic_checkpoint_path: $(realpath $onnx)#" $BASE > $OUT/$name.yaml
  flock /workspace/.agents/sim.lock env LD_LIBRARY_PATH='' MUJOCO_GL=egl timeout 600 \
    /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python sim/runners/run_training_complex.py \
    --policy-config $OUT/$name.yaml --rifle-collision --spawn-pose 28.95,18.2,0,-1.45 --start-wp wp_22 \
    --max-steps 2200 --seed 0 --debug-every 1 > $OUT/$name.log 2>&1
  python3 - "$OUT/$name.log" "$name" <<'PY' || rc=1
import re, sys, math
rows = re.findall(r"dbg t=\s*([\d.]+)\] wp_22->wp_23\s+pel=\(([-\d.]+),([-\d.]+),[-\d.]+\) yaw=([-+\d.]+)", open(sys.argv[1]).read())
if len(rows) < 3:
    print(sys.argv[2], "no leg telemetry -> FAIL"); sys.exit(1)
t0, x0, y0, _ = map(float, rows[0]); t1, x1, y1, _ = map(float, rows[-1])
h = -1.45  # route heading on this leg (facing -y)
fwd = (x1 - x0) * math.cos(h) + (y1 - y0) * math.sin(h)
ok = fwd > 1.0
print(f"{sys.argv[2]} fwd={fwd:+.2f} m in {t1 - t0:.0f} s -> {'PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
PY
done
exit $rc
