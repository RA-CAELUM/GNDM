# worker_loco progress (COMBAT v2: sprint + distinct crouch/kneel)

## Baseline (v1 = policies/checkpoints/gndm_unified, measured with sim/runners/eval_combat_locomotion.py, pure-MuJoCo backend)
- v1 "crouch" (0.52) is actually a one-knee kneel: right shank contact 87%, pelvis 0.50, L hip -1.28 -> looks same as kneel (pelvis 0.507, torso 28 deg)
- v1 crouch strafe: ~0 m/s lateral; crouch-walk 1.03 m/s; Shift in crouch -> stands up (0.745 m) and runs 1.68 m/s
- v1 sprint: 1.63-1.70 m/s mean (cmd 1.45), 0/5 falls
- v1 stairs (two-level NW, 15 cm risers): heading drifts, 1/2 fell in harness; ramp: no falls, reached z 2.0-2.16 in 14 s
- Found: mjlab `replace(ROUGH_TERRAINS_CFG)` shares sub_terrains dict across tasks -> later athletic registration clobbers v0's terrains (fixed for v2 via deepcopy only)

## Training
- Task GNDM-Paintball-Decoupled-G1-v2 (training/gndm_train/tasks/g1_paintball_env_cfg.py), warm start v0 model_14000.pt
- 1024 envs (2048+ OOM on 8 GiB), ~0.8 s/it
- run1 (22:08) 14000->14200: curriculum blocked by strict sprint fall gate (0.08) -> relaxed
- run2 14200->14700: rel_err ~0.22 incl. overshoot + mid-turn; deploy harness @2.2 cmd -> 2.5 m/s, 0/5 falls; kneel now 0.435 m, knee contact 100%, torso 10 deg; crouch 0.626 m (too high), no knee contact
- run3 14700->15100: curriculum metric = straight-line shortfall only; stance height std 0.06 w 3.0
- run4 15100->: sprint fall gate 0.42 (env baseline ~0.36), live override json training/logs/rsl_rl/gndm_g1_paintball_decoupled_v2/curriculum_override.json
- run5 15700->16700: added static-crouch (35%) / pure crouch-strafe (20%) modes; sprint_max 2.8 -> 3.7
  - 16100: 10/10 sprint trials ok @cmd3.0 (3.14-3.25 m/s); 16500 @cmd3.5: 8/10 (3.7 m/s, falls on straight w/ overshoot to 4.5)
  - kneel regressed in deploy (3/8 entries fell): cause = router smoothing stance obs through untrained gap 0.45..0.54
    -> router `stance_snap_kneel` (config) + `kneel_entry_via_crouch_s` (enter kneel through crouch)
- run6 16700->: kneel RSI 0.6->0.3, kneel_torso_upright w 4; sprint_max 3.7 -> 4.0 (cap 4.0 via override)
  - 17100 @cmd3.5: 10/10 sprint ok, 3.83-3.89 m/s mean. Kneel w/ via-crouch 1.0 s: 7/8 (yaw 3.0 case fell) -> fragile

## run6 evals (pure-MuJoCo harness)
- 17400 @3.5: sprint 10/10 ok, mean 3.80-3.94 m/s; kneel entries 16/16 ok (via-crouch 0.8 s); stance: crouch 0.583 no knee contact torso 19.6deg; kneel 0.429 knee 100% torso 9.9deg; crouch-run 2.32 (cmd 1.8) ; ramp 3/3 top.
- 17400 @3.7: mean ~4.0 but 2/10 falls -> keep 3.5 cmd.
- stairs 6 trials seed 7: v1 4/6 falls(!), r4_latest 2/6, s17400 1/6 (harness stairs harsh for all; no regression vs v1).
- v1 config stance re-run after router/viewer edits: crouch 0.497 kneel 0.486 torso 28 -> same as baseline (backward compat ok).
- exporter --v2 now carries over kick_* keys from v1 config.
- course (door) runs: .agents/teamwork/worker_loco/course/

## Final selection (00:40 UTC)
- Training stopped at it 19313 (run6). Chosen model_17400 (best kneel + sprint), exported to policies/checkpoints/gndm_unified_v2.
- Found + fixed (router, config-driven): GENERAL sprint was using v2 3.5 m/s (general_cmd_limits), idle creep/yaw drift
  (idle_hold), right-turn/yaw bias at sprint (sprint_yaw_trim), hard-turn falls (sprint_turn_slowdown), kneel barrel low (kneel_aim_pitch_bias_rad).
- Course now completes with v2 config; see course/v2final.txt. Handoff in handoff.md.
