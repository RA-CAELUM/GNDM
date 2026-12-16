#!/usr/bin/env bash
cd /workspace
OUT=/workspace/.agents/teamwork/reviewer_course/smoke_fix1
rm -f $OUT/exit_codes.txt
run() { s=$1; tag=$2; shift 2
  flock /workspace/.agents/sim.lock env CUDA_VISIBLE_DEVICES="" LD_LIBRARY_PATH="" MUJOCO_GL=egl /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python \
    sim/runners/run_paintball_sim.py --scene training-complex --spawn "$s" --rifle --no-band --headless \
    --max-steps 600 --stair-config /workspace/sim/configs/gndm_unified_policy_config.yaml \
    --telemetry-out "$OUT/$tag.json" "$@" > "$OUT/$tag.log" 2>&1
  echo "$tag exit=$?" >> "$OUT/exit_codes.txt"; }
run landing landing
run l2_room l2_room
run l3 l3_seed7 --mover-seed 7
