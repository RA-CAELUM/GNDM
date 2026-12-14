# worker_m3 progress

- [x] Read requirements, PROJECT.md, TEST_INFRA.md, tests, M1/M2 handoffs
- [x] Measured runtime: course timestep 0.005, ~600 steps/s COMBAT, ~350 steps/s GENERAL (raycast)
- [x] Verified: COMBAT auto hand-door push works on door_hand_01 (132 N, 1.75 rad); athletic GENERAL clears hurdle; sprint (1.45 m/s) climbs 2-tier crate + step-down
- [x] Kick task GNDM-Soldier-Kick-G1-v0 registered (mdp/kick_command.py, mdp/kick_rewards.py, tasks/g1_soldier_kick_env_cfg.py), warm-start script (fold athletic height-scan into bias)
- [x] kick_v1 training: no kick discovered by iter 216 (shaping too weak) -> stopped
- [x] kick_v2 (stage 1) trained to iter 1700 (min_strike_dist 0.54 -> 0.04 in training env), stopped at 1700
- [x] kick_v3_robust (stage 2, GNDM-Soldier-Kick-Robust-G1-v0: heading hold, home -8, reach 0.50-0.75, init vel DR) running from model_1700
- [x] BulletSystem target_hits (named target plates), telemetry bullet_impacts/targets_hit split
- [x] Router KICK skill (start_kick, active_skill, 104-D kick obs; training-identical target preview/freeze contract)
- [x] policies/general_soldier.py FSM (shoot, hand door, hurdle, crate flank+shove, climb, kick align COMBAT->GENERAL creep, kick, ramp, finish targets)
- [x] sim/runners/run_soldier_course.py
- [x] FIRST FULL COMPLETION (stage-1 kick model_1700): exit 0, 114.5 s sim / 40.5 s wall, foot 166 N, hand 89 N, all 7 wps, 10/10 hits
- [x] justfile recipes (soldier-course, warmstart/train/train-robust/export-soldier-kick), yaml kick_checkpoint_path
- [x] training/scripts/export_training_metrics.py (tfevents -> CSV)
- [x] stage-2 robust kick finished (iter 2899): mjlab eval min_strike 0.017 m (100% < 6 cm); in MuJoCo sim 0.003-0.034 m -> deployed
- [x] KICK_ALIGN rewritten GENERAL-only (car-like approach + line-follow + backward retreat); climb heading feed-forward
- [x] robustness: canonical run pass; seeded spawn jitter 0.15: 10/12 pass all criteria (fails: seed 8 KICK_ALIGN stall, seed 10 climb fall)
- [x] full test suite: 140 run, 117 pass, 23 fail (all F9/F10/p11/s05 GIF+README, not M3 scope)
- [x] handoff.md, course_telemetry_canonical.json

Lessons: never run two sims concurrently in the container (DDS cross-talk corrupts state). The athletic
policy ignores small velocity commands and barely strafes/turns in place; COMBAT cannot walk backward.
