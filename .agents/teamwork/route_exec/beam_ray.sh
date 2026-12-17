#!/bin/bash
# beam_ray.sh: beam segment (wp_17) with fused vs raycast COMBAT height scan
cd /workspace; R=/workspace/.agents/teamwork/route_exec; O=$R/eval/beam; mkdir -p $O
PY="env LD_LIBRARY_PATH= MUJOCO_GL=egl /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python"
A="--spawn-pose 16.5,10.5,0,1.57 --start-wp wp_17 --seed 0 --rifle-collision"
for c in piv3 raycast; do
  CF=$R/cfg_v4_athv6_$c.yaml; [ $c = piv3 ] || true
  ST=9 flock /workspace/.agents/sim.lock $PY $R/scan_probe.py --policy-config $CF $A --max-steps 2000 --quiet > $O/scan_$c.txt 2>&1
  flock /workspace/.agents/sim.lock timeout 900 $PY sim/runners/run_training_complex.py --policy-config $CF $A --max-steps 7000 --debug-every 3 --telemetry-out $O/beam_$c.json > $O/beam_$c.log 2>&1
  echo "== $c"; grep -A12 SCAN $O/scan_$c.txt | head -13; grep -E 'RouteSoldier|FALL' $O/beam_$c.log | cut -c1-120 | tail -5
done
