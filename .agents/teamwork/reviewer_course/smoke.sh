#!/usr/bin/env bash
cd /workspace
OUT=/workspace/.agents/teamwork/reviewer_course/smoke
for s in l3 landing north_landing mezz stairs; do
  start=$(date +%s)
  flock /workspace/.agents/sim.lock env CUDA_VISIBLE_DEVICES="" LD_LIBRARY_PATH="" MUJOCO_GL=egl /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python \
    sim/runners/run_paintball_sim.py --scene training-complex --spawn "$s" --rifle --no-band --headless \
    --max-steps 600 --stair-config /workspace/sim/configs/gndm_unified_policy_config.yaml \
    --telemetry-out "$OUT/$s.json" > "$OUT/$s.log" 2>&1
  echo "$s exit=$? wall=$(( $(date +%s)-start ))s" | tee -a "$OUT/exit_codes.txt"
done
