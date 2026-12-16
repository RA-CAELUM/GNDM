#!/usr/bin/env bash
# Fix round 1 smoke: changed spawns + --mover-seed exercise (run INSIDE gndm-dev under flock sim.lock).
set -u
cd /workspace
OUT=/workspace/.agents/teamwork/course_complex/smoke_fix1
mkdir -p "$OUT"; : > "$OUT/exit_codes.txt"
run() {  # name spawn extra...
  local name=$1 spawn=$2; shift 2
  LD_LIBRARY_PATH="" MUJOCO_GL=egl CUDA_VISIBLE_DEVICES="" /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python \
    sim/runners/run_paintball_sim.py --scene training-complex --spawn "$spawn" --rifle --no-band --headless \
    --max-steps 600 --stair-config /workspace/sim/configs/gndm_unified_policy_config.yaml \
    --telemetry-out "$OUT/$name.json" "$@" > "$OUT/$name.log" 2>&1
  echo "$name exit=$?" >> "$OUT/exit_codes.txt"
}
for s in landing l2 l2_room l3 north_landing mezz; do run "$s" "$s"; done
run start_moverseed start --mover-seed 3
