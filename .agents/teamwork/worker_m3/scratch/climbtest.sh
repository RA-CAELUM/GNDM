#!/bin/bash
ok=0; n=0
for sp in ${SPAWNS:-"18.0,0.0,0.0" "18.0,0.15,0.1" "18.6,-0.2,-0.1" "19.2,0.0,0.0" "19.2,0.2,0.15" "18.4,-0.1,0.05" "19.0,0.1,-0.15" "18.2,0.25,0.0" "19.4,-0.35,0.3" "19.0,0.35,-0.3" "19.5,0.1,0.25" "18.8,-0.3,-0.2"}; do
  out=$(bash /workspace/.agents/teamwork/worker_m3/scratch/run.sh --dev-spawn $sp --dev-start-stage CLIMB_CRATES --max-steps 4500 2>&1)
  n=$((n+1))
  if echo "$out" | grep -q -- "-> KICK_ALIGN"; then ok=$((ok+1)); echo "$sp OK $(echo "$out" | grep -o "off the climb.*")"; else echo "$sp FAIL: $(echo "$out" | grep -o '"exit_reason": "[^"]*"')"; fi
done
echo "climb success $ok/$n"
