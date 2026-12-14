# worker_m3 handoff — M3 (F7 + F8): General Soldier Policy + physical KICK skill

## Status
- `just soldier-course` (= `sim/runners/run_soldier_course.py --scene combat_obstacle_course --no-band --headless`)
  completes the Combat Obstacle Course autonomously, exit 0, zero cheat forces. ~115-135 s simulated, ~36-45 s wall.
- Robustness: canonical run (no jitter) is deterministic and passes. Seeded start-pose jitter (`--spawn-jitter 0.15 --seed N`)
  batch results are in `scratch/multi_s5_*.log` (see final report for the numbers).
- Full unittest suite: everything passes except F9/F10 (GIFs/README — not M3 scope). See final report.

## Files (new / changed by M3)
- NEW `policies/general_soldier.py` — stage-FSM executive (50 Hz) driving `StairPolicyRouter` via `update_perception`.
- NEW `sim/runners/run_soldier_course.py` — CLI + `run_course()` (also has `step_callback` for GIF capture).
- NEW `training/gndm_train/mdp/kick_command.py`, `training/gndm_train/mdp/kick_rewards.py`,
  `training/gndm_train/tasks/g1_soldier_kick_env_cfg.py` (stage 1 + `robust=True` stage 2)
- NEW `training/scripts/warmstart_kick_from_athletic.py`, `training/scripts/export_training_metrics.py`
- MOD `training/gndm_train/tasks/g1_paintball_env_cfg.py` — registers `GNDM-Soldier-Kick-G1-v0` and
  `GNDM-Soldier-Kick-Robust-G1-v0`.
- MOD `policies/stair_policy_router.py` — KICK skill (29-DOF ONNX, PD torques), `start_kick/abort_kick/kick_phase/
  active_skill/has_kick_skill`, training-identical target preview/freeze contract, `is_general_mode` now reflects the
  *commanded* mode (test_f8_04) + new `general_mode_ready` / `combat_mode_ready` for animation completion.
- MOD `sim/runners/gameplay_viewer.py` (BulletSystem target-plate hit counting), `sim/telemetry.py`
  (bullet_impacts/target_hit_names), `sim/runners/run_paintball_sim.py` (telemetry wiring).
- MOD `sim/configs/gndm_unified_policy_config.yaml` — `kick_checkpoint_path`, `kick_reach_x_range`.
- MOD `justfile` — `soldier-course`, `warmstart-soldier-kick`, `train-soldier-kick`, `train-soldier-kick-robust`,
  `export-soldier-kick`.
- Checkpoint: `policies/checkpoints/gndm_soldier_kick/policy.onnx` (stage-2 final, iter 2899). NOTE: `*.onnx` and
  `training/logs/` are git-ignored in this repo.

## Training artefacts (for the F9 training-progression GIF)
- Stage 1 run: `training/logs/rsl_rl/gndm_g1_soldier_kick/2026-12-14_19-06-53_kick_v2/` (model_0..1700 every 100,
  `stage1_model_1700.onnx`), log `training/logs/train_soldier_kick_v2.log`.
- Stage 2 run: `training/logs/rsl_rl/gndm_g1_soldier_kick/2026-12-14_19-32-05_kick_v3_robust/` (model_1800..2899),
  log `training/logs/train_soldier_kick_v3_robust.log`.
- Failed first attempt (kept for honesty): `.../2026-12-14_19-03-06_kick_v1/`, `train_soldier_kick_v1.log`.
- Per-iteration CSV: `training/logs/soldier_kick_progression.csv` (+ `.summary.json`), produced by
  `training/scripts/export_training_metrics.py`.

## Gotchas
- Never run two sims at once inside the container: the GR00T sim's DDS channels cross-talk and corrupt state.
- Athletic (GENERAL) policy: ignores |cmd| below ~0.2, cannot strafe, barely turns in place (turns fine while walking),
  walks backward fine. COMBAT legs: good turning/strafing-ish, cannot walk backward.
- Rifle draw/sling hand-overs are the riskiest moments (falls); the executive only does them standing still.
- The step-up onto the 0.76 m tier yaws the athletic policy +0.5..1.1 rad; handled by a heading feed-forward and
  a "walk slowly while turning back" mode. Climb exit lateral position still varies ±2 m; KICK_ALIGN copes with
  car-like approach + backward retreat.
