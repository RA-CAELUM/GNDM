# worker_loco handoff: COMBAT v2 (sprint, crouch vs kneel)

## What shipped
- New policy `policies/checkpoints/gndm_unified_v2/policy.onnx` (292-D obs / 12-D leg actions, the same I/O as v0/v1)
  plus `sim/configs/gndm_unified_v2_policy_config.yaml`.
  Source checkpoint: `training/logs/rsl_rl/gndm_g1_paintball_decoupled_v2/2026-12-15_22-52-53_v2_run6/model_17400.pt`
  (warm-started from the deployed v0 `model_14000`).
- v1 files untouched: `policies/checkpoints/gndm_unified/` and `sim/configs/gndm_unified_policy_config.yaml` have the same md5 as before.
- New task `GNDM-Paintball-Decoupled-G1-v2` (experiment `gndm_g1_paintball_decoupled_v2`). The old task defaults are unchanged.

## How to run
- Play: `just paintball-unified-v2`. This is the gameplay viewer with the v2 config. Keys: C crouch, K kneel, Shift sprint
  (Shift while crouched gives a crouch-run).
- Train: `just train-paintball-v2` (1024 envs fit in the 8 GiB card).
- Export: `just export-paintball-v2-policy <model.pt|policy.onnx> [sprint=3.5]` (run inside gndm-dev).
- Eval: `just eval-combat-v2`, or `sim/runners/eval_combat_locomotion.py --config ... --suite sprint,stance,stairs,ramp,flat [--backend groot]`.
  Wrap the groot backend in `flock /workspace/.agents/sim.lock`.

## Measured results (deployment-sim harness; pure MuJoCo and GR00T backend gave the same numbers)
- SPRINT, command 3.5 m/s: 40/40 trials with 0 falls (seeds 11 and 50, plus 12/12 on the GR00T backend).
  Each trial is at least 10 s of sprint with a random start yaw. Transitions tested: stop, 90° right turn, 90° left turn, sprint→crouch→sprint, slow to walk.
  Mean speed 3.81 m/s (range 3.73–3.89). Best 1 s window: mean 3.86, max 3.95 m/s. v1 sprinted at 1.63–1.70 m/s.
  A 3.7 command gives about 4.0 m/s but fell in 2/10 trials, so I set the shipped command to 3.5.
- CROUCH (C): pelvis 0.60 m, 0% knee contact, both feet planted 100% of the time, torso pitched 20° forward.
  - Crouch-walk 1.36 m/s.
  - Crouch-run (Shift+C, command 1.5): 2.02 m/s with the pelvis at 0.58 m.
  - Crouch strafe right is 0.45 m/s lateral but drifts 0.5 m/s forward. **Crouch strafe left does not work** (0.04 m/s).
- KNEEL (K): pelvis 0.43 m, right knee on the ground 98% of the time, left foot planted 99%, torso 11–17°.
  Aiming with recoil while kneeling is OK. Leaving the kneel goes through the crouch and is OK.
  Kneel entry from mixed pre-states (idle, crouch, walk, strafe, crouch-run, sprint): 43/44 OK. The one failure is the random case k=23 (from walking).
- v1 for comparison: its "crouch" is really a kneel (pelvis 0.50, knee contact 72–87%). Its kneel has pelvis 0.49–0.51 and torso 28°.
- Images (I opened both and looked at them):
  - `.agents/teamwork/worker_loco/final/v2_crouch_vs_kneel.png`: v2 crouch and kneel are clearly different.
  - `.agents/teamwork/worker_loco/final/v1_crouch_vs_kneel.png`: v1 crouch and kneel look the same.
- STAIRS (16×15 cm, two-level arena, 24 trials over seeds 0, 7 and 20): v2 fell 9/24 and reached the top 14/24. v1 fell 8/24 and reached the top 8/24.
  The harness walks blind with a fixed command. Both versions are weak here, and I see no regression in fall rate.
- RAMP 15°: v2 had 0 falls in 4+6+3 trials and almost always reached the top.
- Flat aim sweeps, recoil, lean Z/X: OK with no falls.
- Combat obstacle course (`run_soldier_course.py`, includes the auto door push with the off hand, zero cheat forces): completes with the v2 config
  6/6 seeds complete (`.agents/teamwork/worker_loco/course/v2final.txt`). Hand door opens about 1.75 rad.
  Final GR00T-backend gate: `final/groot_v2_final.log` (sprint 12/12, stairs 1 fall in 4, ramp 4/4, flat OK).

## Router/viewer changes (all config-driven; with the v1 config, behaviour is the same as before)
These are all in `policies/stair_policy_router.py`. Every key is absent from the v1 config, so it does nothing there:
- `crouch_waist_pitch_rad`: forward torso pitch in the crouch.
- `policy.crouch_run_lin_vel_x`: Shift+crouch gives a crouch-run instead of standing up.
- `stance_snap_kneel`, `kneel_entry_via_crouch_s` (0.8), `kneel_entry_max_cmd_speed` (0.15): the kneel is a discrete step, entered through the crouch once the velocity command is near rest.
- `sprint_turn_slowdown` (3.0): sheds speed on hard turns at sprint.
- `sprint_yaw_trim` (-0.3): cancels this checkpoint's yaw bias at sprint.
- `idle_hold`: with no move input, holds position and heading using velocity commands only.
  Without it the v2 policy creeps about 0.25 m/s and turns about 15°/s when idle, and the course run fell off the finish platform.
- `kneel_aim_pitch_bias_rad` (-0.12): levels the barrel in the upright kneel.
- `policy.general_cmd_limits`: the GENERAL/athletic policy keeps the v1 sprint of 1.45 and lateral speed of 0.45.
  Without it the athletic climb ran at 3.5 m/s and fell at CLIMB_CRATES.

`sim/runners/gameplay_viewer.py` reads `crouch_height_range_m`, `crouch_height_m` and `crouch_sprint_keeps_crouch` from the router config.
The defaults reproduce v1.

## Caveats
- Checkpoint quality swings a lot between saves, especially for kneel entry. For example, 18300 failed 23/28 kneel entries and 17600 failed 9/16.
  model_17400 was picked by sweeping about 12 checkpoints.
- The policy itself drifts when idle and couples aim yaw into body yaw. The router `idle_hold` hides this. With an extreme aim (yaw ±0.52, pitch -0.6) it still drifts about 0.7–1.0 m in 6 s (v1: about 0.6 m).
- Crouch strafe left is broken. Crouch pelvis is 0.60 m, against a target of 0.57.
- Sprint overshoots the command by about 9% (3.5 → 3.8).
- mjlab bug: `replace(ROUGH_TERRAINS_CFG)` shares the `sub_terrains` dict between tasks. The athletic task registration overwrites the v0 task's terrain mix.
  I deep-copied it for v2 only and did not touch v0.
- Course with v2 completes but runs slower than v1 (150–224 s vs 137 s), and fires 7–8 shots vs 10.
