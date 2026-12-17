#!/bin/bash
# s2a_seg.sh <cfg> <tag> <seeds...>: S2A switchback flight segment with fall / get-up stats
CFG=$1; TAG=$2; shift 2
O=/workspace/.agents/teamwork/route_exec/eval/s2a; mkdir -p $O; cd /workspace
for s in "$@"; do
  flock /workspace/.agents/sim.lock env LD_LIBRARY_PATH='' MUJOCO_GL=egl timeout 1500 /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python sim/runners/run_training_complex.py --policy-config $CFG --rifle-collision --spawn-pose 20.09,-0.30,3.0,-0.02 --start-wp wp_31 --max-steps 14000 --seed $s --spawn-jitter 0.05 --telemetry-out $O/${TAG}_s$s.json > $O/${TAG}_s$s.log 2>&1
  python3 - $O/${TAG}_s$s.json "$TAG s$s" $O/${TAG}_s$s.log <<'PY'
import json, re, sys
r = json.load(open(sys.argv[1])); st = r["metrics"]["stability"]; ex = r["executive"]
log = open(sys.argv[3]).read()
gu = re.findall(r"GET-?UP[^\n]*", log, flags=re.I)
print(sys.argv[2], f"ok={sum(1 for t in ex['tasks'] if t.get('ok'))} final='{ex['final_task']}' falls={st['falls']}/{st['falls_recovered']} "
      f"exit='{r.get('exit_reason')}' getup_lines={len(gu)}")
PY
done
