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
