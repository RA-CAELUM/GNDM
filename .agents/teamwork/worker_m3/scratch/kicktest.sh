#!/bin/bash
ok=0; n=0
for sp in "19.2,0.0,0.0" "18.6,-0.2,-0.1" "19.0,0.2,0.15" "18.4,-0.1,0.05" "18.2,0.25,0.0" "19.4,-0.25,0.1"; do
  out=$(bash /workspace/.agents/teamwork/worker_m3/scratch/run.sh --dev-spawn $sp --dev-start-stage CLIMB_CRATES --max-steps 8000 --telemetry-out /workspace/.agents/teamwork/worker_m3/scratch/kt.json 2>&1)
  n=$((n+1))
  f=$(python3 -c "import json;d=json.load(open('/workspace/.agents/teamwork/worker_m3/scratch/kt.json'));print('foot=%.0f q=%.2f handkick=%.0f fell=%s' % (d['foot_door_max_force_n'], d['foot_door_max_angle_rad'], d['doors']['door_kick_01']['hand_max_force_n'], d['fell']))")
  if echo "$out" | grep -q -- "-> ASCEND_TO_FINISH"; then ok=$((ok+1)); echo "$sp OK $f"; else echo "$sp FAIL: $(echo "$out" | grep -o '"exit_reason": "[^"]*"') $f $(echo "$out" | grep -E 'GeneralSoldier.*->' | tail -2 | tr '\n' ' ' | cut -c1-200)"; fi
done
echo "kick success $ok/$n"
