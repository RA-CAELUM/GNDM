# worker_m4 handoff — F9 + F10

## Status: DONE. Full suite `python -m unittest discover -s /workspace/tests` -> Ran 140, OK.

## Files
- NEW `sim/runners/capture_gifs.py` (`--help` exit 0; `just capture-gifs [--only course|training_progression]`)
- NEW `training/scripts/export_kick_progression_onnx.py` (`just export-kick-progression 0 100 200 1700 2899`, .venv_train)
- NEW `docs/assets/gifs/{training_progression,obstacle_course_full,hand_door_push,foot_door_kick,combat_operations}.gif`,
  `docs/assets/gifs/keyframes/*.png` (41), `docs/assets/gifs/capture_manifest.json`
- MOD `README.md` (new section after the Dual-Mode policies section; Workspace Layout tree entries) — user's edits preserved
- MOD `justfile` (+ `export-kick-progression`, `capture-gifs`, `test-e2e`; existing recipes untouched)
- No changes to policies/, run_soldier_course.py, tests/, thirdparty/, .venv_sim (uses the existing `step_callback` hook).

## How it works
- Course job: one `run_course(step_callback=CourseCapture)` rollout (seed 0, --no-band). Refuses to write GIFs unless exit 0.
  Close-ups use a delay line: real time normally, 0.25x slow motion from 0.25-0.45 s before to 0.35-0.6 s after any
  robot<->door contact. Arrows = visual-only scene geoms at real contact points (mj_contactForce).
- Progression job: each checkpoint in its own subprocess (no concurrent sims): spawn at the executive's KICK_SETTLE stance
  (27.25,-0.19), sling rifle, stand, `router.start_kick(...)` with the executive's target formula, record 3 s.
- Progression ONNX files live in training/logs/.../progression_onnx/ (git-ignored, like all ONNX); regenerate with
  `just export-kick-progression` before `just capture-gifs`.

## Gotchas
- Deterministic: re-running produces byte-identical course GIFs.
- Perimeter fence at y=-3.4 (2.3 m tall) occludes low side cameras; walls at x=9 / x=28 occlude some angles.

## Media fix round (Dec 16) — reviewer_media REJECT(minor) fixes
- README: dropped the "bit-for-bit" claim (now: initializer tensors max|diff| <= 1e-6, bytes differ by added metadata);
  progression table covers all 5 checkpoints incl. weak iter 1700 and iter 200 (opened by arm, 0 N foot);
  badge renamed "LATCH DEFEATED (>20 deg)" and explained; 5-trial protocol (stand 0.4/0.8/1.2/1.6/2.0 s) per checkpoint,
  shown trial = 1.2 s for all, disclosed it is the best trial for 200/1700/2899.
- CSV tracked at docs/assets/gifs/data/soldier_kick_progression.csv; PROGRESSION_CSV points there; README Reproduce has the cp step.
- Encoding: ffmpeg global palettegen (stats_mode=full) + paletteuse dither=none. Course 448x252 @100 ms (7x),
  combat 50 ms, progression 740x360 @50 ms with 0.4x contact slow-mo. Keyframe PNGs curated to 14.
- Recaptured from current audited course code with default gndm_unified_policy_config.yaml (seed 0: 135.4 s, 10/10,
  hand door 1.75 rad, kick door 1.82 rad, foot 326 N, crate 1.83 m, qfrc/xfrc 0/0). README robustness 25/26 = 96 %.
- README note: headless paintball-rifle without GR00T deploy goes limp by design; use paintball-unified / soldier-course.
- All sims run under `flock /workspace/.agents/sim.lock`.
