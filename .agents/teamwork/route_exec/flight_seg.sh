#!/bin/bash
# flight_seg.sh <cfg> <tag> <seeds...>: wp_22 -> wp_23 stair flight (handrail-post drift) with fall stats
CFG=$1; TAG=$2; shift 2
O=/workspace/.agents/teamwork/route_exec/eval/flight; mkdir -p $O; cd /workspace
for s in "$@"; do
  flock /workspace/.agents/sim.lock env LD_LIBRARY_PATH='' MUJOCO_GL=egl timeout 1500 /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python sim/runners/run_training_complex.py --policy-config $CFG --rifle-collision --spawn-pose ${SPAWN:-28.95,18.2,0,-1.45} --start-wp ${STARTWP:-wp_22} --max-steps ${STEPS:-12000} --seed $s --spawn-jitter 0.05 --debug-every 2 --telemetry-out $O/${TAG}_s$s.json > $O/${TAG}_s$s.log 2>&1
  python3 - $O/${TAG}_s$s.json "$TAG s$s" $O/${TAG}_s$s.log <<'PY'
import json, re, sys
r = json.load(open(sys.argv[1])); st = r["metrics"]["stability"]; ex = r["executive"]
log = open(sys.argv[3]).read()
tasks = re.findall(r"-> \[\d+\] ([^\n(]+?) \(", log)
stalls = len(re.findall(r"stall in", log)); fell = len(re.findall(r"FELL during", log))
lat = [abs(float(x)) for x in re.findall(r"lat=([-+]?\d*\.\d+)", log)]
past = [t for t in tasks if "wp_22->wp_23" not in t and "flight wp_22" not in t]
print(sys.argv[2], f"falls={st['falls']}/{st['falls_recovered']} FELL={fell} stalls={stalls} max|lat|={max(lat) if lat else 0:.2f} "
      f"next_tasks={past[-3:]} final='{ex['final_task']}' exit='{r.get('exit_reason')}'")
PY
done
