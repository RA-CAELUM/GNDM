#!/usr/bin/env bash
# Robot smoke test at every spawn_<name> site of training_complex.xml (run INSIDE gndm-dev; takes the sim lock once).
set -u
cd /workspace
OUT=/workspace/.agents/teamwork/course_complex/smoke
mkdir -p "$OUT"
SPAWNS="start sprint_end range killhouse yard stairs l2 l2_room landing l3 north_landing mezz ramp12 finish"
for s in $SPAWNS; do
  LD_LIBRARY_PATH="" MUJOCO_GL=egl /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python \
    sim/runners/run_paintball_sim.py --scene training-complex --spawn "$s" --rifle --no-band --headless \
    --max-steps 600 --stair-config /workspace/sim/configs/gndm_unified_policy_config.yaml \
    --telemetry-out "$OUT/$s.json" > "$OUT/$s.log" 2>&1
  echo "$s exit=$?" | tee -a "$OUT/exit_codes.txt"
done
