#!/bin/bash
# eval_segments.sh <policy-config.yaml> <tag> [seeds...]: C1 station aim, crate push, S2A switchback flight
CFG=$1; TAG=$2; shift 2; SEEDS=${@:-0 1}
O=/workspace/.agents/teamwork/route_exec/eval/$TAG; mkdir -p $O; cd /workspace
PY="/workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python sim/runners/run_training_complex.py --policy-config $CFG --quiet ${EXTRA:-}"
for s in $SEEDS; do
  for seg in "c1|33.85,-3.78,0,0.99|wp_07|9000" "crate|32.7,3.05,0,3.10|wp_09|7000" "s2a|20.09,-0.30,3.0,-0.02|wp_31|14000"; do
    IFS='|' read -r name pose wp steps <<< "$seg"
    flock /workspace/.agents/sim.lock env LD_LIBRARY_PATH='' MUJOCO_GL=egl timeout 1200 $PY --spawn-pose $pose --start-wp $wp \
      --max-steps $steps --seed $s --spawn-jitter 0.05 --telemetry-out $O/${name}_s$s.json > $O/${name}_s$s.log 2>&1
    /usr/bin/env python3 - $O/${name}_s$s.json "$TAG $name seed=$s" <<'PY'
import json, sys
try:
    r = json.load(open(sys.argv[1]))
except Exception as e:
    print(sys.argv[2], "NO TELEMETRY", e); sys.exit()
m, ex = r["metrics"], r["executive"]
c1 = m["accuracy"]["stations"]["c1"]; st = m["stability"]; cr = m["manipulation"].get("crate", {})
ok = sum(1 for t in ex["tasks"] if t.get("ok"))
print(sys.argv[2], f"tasks_ok={ok} final='{ex['final_task']}' c1={c1['plates_hit']} c1_err={c1['angular_error_deg_mean']} "
      f"crate_err={cr.get('crate_final_err_m')} falls={st['falls']}/{st['falls_recovered']} tilt={st['torso_tilt_rms_deg']:.1f}")
PY
  done
done
