# reviewer_media handoff: R4 GIFs + README review

## VERDICT: REJECT (minor). The GIF content passes. Only README accuracy, provenance and size fixes are needed. None of them needs a new physics result.

The visual acceptance criterion is met. All 5 GIFs show the robot clearly. They come from real rollouts, the contact markers are drawn at real MuJoCo contact points, the doors open only after limb contact, and the course execution is clear. The README section is well structured, embeds all 5 GIFs with captions, and kept the user's earlier content. It does contain two accuracy problems and one provenance/reproducibility gap. The course GIF is also too large to commit as it is.

## What I saw (own frames, extracted with PIL; scratch: /tmp/claude-1000/s/303560789672/scratchpad/review_frames/)
| GIF | Size / frames | Observation |
|---|---|---|
| hand_door_push.gif | 3.06 MB, 389 fr, 640x360 | f94 (t=20.01): palm in front of the door's push plate, 0 N, 0 deg. f99 (20.06): 56.9 N, 0.1 deg, palm on the plate. f102/108/113/129: palm stays on the plate, 14-41 N, door 0.7 -> 9.2 deg, magenta marker at the palm. f160 (20.67): 0 N while the door is at 20 deg (the leaf swings ahead of the hand). f195 (21.02): 45.8 N at 31.6 deg. f253 (21.60): 94.9 N at 51.4 deg. f288-388: door at 68 -> 98 -> 92.7 deg, robot walks through. Contact is genuine but impulsive: only 13 of 389 frames have contact, and the caption says so honestly. The markers are small and hard to see, because each arrow runs along the forearm and is mostly hidden by the hand from this 3/4 camera. |
| foot_door_kick.gif | 2.28 MB, 228 fr | f72-76: kick chambered, 0 N. f77 (t=90.93): 292.5 N, orange arrow at the right foot on the kickplate, 0.2 deg. f79: 40 N, 1.3 deg. f95: 12 deg. f133: 38 deg. f171: 102.7 deg with the doorway open. f227: robot entering. The strike is real but lasts only 4 frames (0.16 s on screen), and the camera behind the robot partly hides the foot behind the leg. |
| obstacle_course_full.gif | **12.67 MB**, 385 fr, 520x292, 7x | Every stage is legible in order: settle and start targets (f0-25), hand door (f52, door 43 deg), through the doorway (f69), hurdle step-over (f77-88), crate approach, square-up and two-hand shove (f93-151, crate moves 2.95 m), climb over the 2-tier crates (f195-210), kick-door align and breach (f216-266, door 4.8 -> 98.9 deg), ramp to the deck (f280-300), draw rifle, finish targets, COURSE COMPLETE with 10/10 (f325-354, then held). Light dither speckle on the deck surface. |
| combat_operations.gif | 5.46 MB, 580 fr | f61 (t=3.06): tracer from the muzzle to the left plate. f64: impact, hit counter goes 0 -> 1. f278: 4 shots, 4 hits. f349/352 (t=117.4-117.5): tracer to the right finish plate, then an impact. f579: 10 shots, 10 impacts, 10 hits, with splats visible on all three finish plates. Clear and convincing. |
| training_progression.gif | 7.62 MB, 929 fr, 860x360 | Iterations 0 and 100: the leg lifts but never reaches the plate, foot force 0 N, door at 1-2 deg, NO BREACH badge. Iteration 200: 240 N, 104 deg, BREACHED. **Iteration 1700: 66 N, only 32 deg, still badged "BREACHED (>20 deg)"**. Iteration 2899: 201 N, 104 deg, then the robot turns away from the door (f879-928). The curves panel (toe-target distance and toe-reach reward with an iteration cursor) is honest and readable. The rollouts themselves do not get better step by step: iteration 200 beats 1700. |

Cross-checks:
- **Manifest:** manifest values match the HUD numbers: 0/0 qfrc/xfrc, hand 89.06 N (telemetry, hand geoms) / 94.9 N (all robot-limb geoms) / 100.4 deg max, foot 292.5 N / 104.2 deg, crate 2.95 m, 10/10, 7 waypoints, exit 0.
- **capture_gifs.py:** reads `MjData` only. Arrows and spheres are added to the `mjvScene` through `mjv_initGeom` (render-only). The script refuses to publish course GIFs unless `run_course` exits 0. The progression job starts each checkpoint from a reset to `spawn_override=KICK_STANCE`, which is a spawn, not a teleport during the run, and the README discloses it. I found no writes to qpos, qvel or the applied-force fields.
- **Repo status:** the GIFs are not git-ignored. The justfile recipes (`soldier-course`, `warmstart-soldier-kick`, `train-soldier-kick[-robust]`, `export-soldier-kick`, `export-kick-progression`, `capture-gifs`, `test-e2e`) and the CLIs (`--only course|training_progression`, `--iters` nargs+, `--tier 1..4|all`) exist.
- **README diff:** the README diff removes only lines that were rewritten (user's prior edits plus layout-tree additions). Nothing was lost or garbled.

## REQUIRED fixes (prioritized)
1. **README.md, "1. Development / training progression" paragraph: overclaim.** It says the converter "reproduces the shipped `policy.onnx` bit-for-bit". It does not: sha256 differs (`kick_iter_2899.onnx` c9b5f81d… 891,240 B vs `policy.onnx` 0412f3f8… 891,156 B). The script only checks initializer tensors with max|diff| <= 1e-6 (`export_kick_progression_onnx.py:103-111`). **Fix:** reword to "reproduces the shipped `policy.onnx` weights (all initializer tensors, max |diff| <= 1e-6)". Make the same wording change in the script docstring (line 12).
2. **README.md, progression bullets: selective reporting.** The bullets skip iteration 1700, even though the GIF shows it reaching only 32 deg with a 66 N strike. The README calls 1700 "end of stage 1" but does not say that it regressed against 200. **Fix:** add a bullet like "Iteration 1700 (end of stage 1, the checkpoint stage 2 resumes from) only cracks the door to 32 deg (66 N): stage 1 optimised toe reach, not strike power. Stage 2 (robust fine-tune) restores a full 104 deg breach from the course stance." Also explain the `BREACHED (>20 deg)` badge criterion, or rename it to "LATCH DEFEATED (>20 deg)".
3. **Training-curve provenance and reproducibility gap.** The README presents the right-hand panel as "the real per-iteration training curves (`training/logs/soldier_kick_progression.csv`)", but `training/logs/` is git-ignored (`.gitignore:25`), so the data is not in the repo. Also, `just export-soldier-kick` writes `training/logs/soldier_kick_progression_<run>.csv`, while `capture_gifs.py:55` reads `training/logs/soldier_kick_progression.csv`, so the documented reproduce chain does not produce the file the capture needs. **Fix:** move or copy the CSV to `docs/assets/gifs/soldier_kick_progression.csv`, which is tracked. Alternatively, add `!training/logs/soldier_kick_progression.csv` after `.gitignore:25` and point `PROGRESSION_CSV` and the README at the tracked file. Then add a step to the Reproduce block that copies or renames the CSV output of `export-soldier-kick`.
4. **obstacle_course_full.gif is 12.7 MB; all GIFs together are about 31 MB, plus 3.5 MB of keyframes.** Nothing is committed yet, so fixing this now is cheap. Every recapture after a commit adds more permanent binary weight to git history, and a 12.7 MB GIF loads slowly on the README page. The main cause is in `save_gif` (`capture_gifs.py:137`): it builds a separate 256-colour MEDIANCUT palette for every frame with Floyd-Steinberg dither, which breaks LZW compression and inter-frame reuse. **Fix:** use one global palette (quantize a representative frame once, then `quantize(palette=pal, dither=Image.Dither.NONE)` for every frame) and render the course clip at 10 fps (100 ms frames, double the stride so it stays 7x). My scratch re-encode at 10 fps without dither measured 6.1 MB. **Targets:** each GIF <= 6 MB and the total <= 20 MB. For training_progression.gif (7.6 MB), use the same palette fix and a 30 ms -> 50 ms real-time cadence. Re-running `just capture-gifs` is deterministic. Coordinate with the sim auditor so it does not run concurrently.

## Nice-to-haves
- hand_door_push.gif: make the contact more obvious. Draw the arrow outward from the leaf (from `pos` to `pos + u*L` on the door side), or make it thicker or brighter. Add a 2nd shot from directly above or perpendicular to the hinge, so the palm-on-leaf contact is unambiguous.
- foot_door_kick.gif: hold the impact frame (f77) for about 0.5 s. Use a side camera (+y side of the door, low) so the foot is not hidden by the leg.
- README table: say that 89 N counts hand geoms only, while the GIF's 95 N counts all robot<->door contacts, so the two numbers do not look inconsistent.
- training_progression.gif: end each checkpoint segment about 1.5 s after the door settles. The robot turning away from the door at the end of the 2899 segment (f879-928) is distracting.
- Consider keeping only about 10 key PNGs in `keyframes/` (41 files, 3.5 MB).

---

# RE-REVIEW (fix round), 2026-12-16: VERDICT **APPROVE**

I checked everything myself with static inspection only: no simulations, no tests, no project edits. My own frames are in /tmp/claude-1000/s/303560789672/scratchpad/review2/ (course_a/b, hand, kick, combat, train contact sheets).

## Previous REQUIRED items
1. **"bit-for-bit" claim: FIXED.** The README now says the initializer tensors match with max|diff| <= 1e-6. I confirmed that `export_kick_progression_onnx.py` adds `training_iteration` metadata.
   - Residual: the follow-on sentence "bytes differ only by an added `training_iteration` metadata entry" is slightly wrong. A byte diff shows the existing `run_path` metadata value also differs: the full `training/logs/.../model_2899.pt` path vs the short run name. The difference starts at byte 889152, and the files are 891,240 vs 891,156 bytes.
   - This is a non-blocking wording fix: change it to "differ only in metadata (`training_iteration` added, `run_path` holds the full checkpoint path)".
2. **Progression honesty: FIXED.**
   - The manifest now holds a 5-trial protocol per checkpoint (stand 0.4/0.8/1.2/1.6/2.0 s). The README table matches it exactly: 0/5 1° 0 N; 0/5 2° 0 N; 2/5 17° 0 N; 2/5 23° 66 N; 5/5 50° 158 N. The shown trial is 37° / 201 N 79° / 372 N 104°.
   - The README states that iteration 200 is opened by the arm/hand at 0 N foot force, that 1700 is weak, and that the shown 1.2 s trial is the best of five for 200, 1700 and 2899. It tells readers to treat the 5-trial column as the representative result.
   - The GIF HUD also prints the 5-trial summary on every frame, so it does not mislead even outside the README. The badge is renamed "LATCH DEFEATED (>20 deg)" and explained.
   - I judge the best-of-5 framing honest.
   - One claim I could not verify from the artifacts: that 1.2 s was chosen from a 3-run probe (0.3/1.5/2.5 s) before these results. It is plausible and harmless, but nothing records it.
3. **CSV provenance: FIXED.**
   - `docs/assets/gifs/data/soldier_kick_progression.csv` has 2,901 lines and is not git-ignored (`git check-ignore` rc=1).
   - `PROGRESSION_CSV` points at it (`capture_gifs.py:57`).
   - The Reproduce block documents the `cp` refresh step.
4. **Sizes: FIXED.**

   | GIF | Size | Resolution, frames, frame time |
   |---|---|---|
   | course | 5.75 MB | 448x252, 208 frames, 100 ms |
   | training_progression | 4.66 MB | 740x360, 540 frames, 50 ms |
   | combat | 3.76 MB | 640x360, 451 frames, 50 ms |
   | hand | 2.59 MB | 640x360, 343 frames, 40 ms |
   | kick | 2.24 MB | 640x360, 233 frames, 40 ms |

   The total is 19.0 MB, and keyframes are down to 14 PNGs (about 1.1 MB). All of this meets the targets (each <= 6 MB, total <= 20 MB).

## Legibility at the new resolution (looked at frames)
- **Course GIF:** the HUD text is small but readable. The robot is visible at every stage:
  - start targets (f0-22)
  - hand-door push at 25.2 s (f35)
  - hurdle (f47)
  - crate two-hand shove, 1.37 -> 1.83 m (f80-87)
  - 2-tier climb (f112-118)
  - kick-door align and breach (f124-145, kick door 82.9 deg)
  - ramp (f150-160)
  - finish targets, then 10/10 COURSE COMPLETE at 135.1 s (f190-207)

  The deck still shows light speckle, which is cosmetic only.
- **Hand GIF:**
  - f99 (26.81 s): 60.9 N, palm on the push plate, magenta marker.
  - f102-109: 11.8-29.4 N while the door goes 0.7 -> 2.4 deg.
  - f173-178: second push, 63.8 N, 20.9 -> 22.9 deg.
  - The door then swings on to 88.7 deg (f260) and ends at 95.9 deg (f342) with the robot through.
  - Contact is genuine and impulsive. The caption says "11 of 343 frames", which matches the manifest.
- **Kick GIF:**
  - f86: chambered.
  - f87 (102.44 s): 325.9 N, orange arrow at the right foot on the kickplate, 0.6 deg.
  - f88: 72 N, 1.5 deg.
  - The door goes 8.3 -> 32 -> 100.5 deg (f95-160), and the robot enters.
  - The clip ends at 77.7 deg after the door rebounds. The README's 0.6 -> 104 deg correctly uses the maximum from telemetry.
- **Combat GIF:**
  - Tracer to a start plate at f37-40.
  - 4/4 hits at f297.
  - Finish-plate tracer at f314-318.
  - 10 shots, 10 impacts, 10 hits at f450, with splats visible.
- **Progression GIF:** legible at 740 px, with the curves panel and the red iteration cursor readable. What it shows: arm-flail no-breach at iterations 0 and 100, an arm-caused 37 deg opening at 200 (foot force 0 N on the HUD), a toe strike at 1700, and a 372 N toe strike breaching to 104 deg at 2899.

## README numbers vs the canonical rollout manifest (all consistent)
| Metric | Manifest / clip | README |
|---|---|---|
| Duration | 135.42 s, exit 0, no fall | 135 s |
| Hand | 88.4 N, 1.751 rad | 88 N, 1.75 rad (100 deg) |
| Foot | 325.9 N, 1.822 rad | 326 N, 1.82 rad (104 deg) |
| Crate | 1.83 m / 174.6 N | 1.83 m / 175 N, stage list "≈1.8 m" |
| Shots / waypoints | 10/10, 7 waypoints, 0/0 qfrc/xfrc | 10/10, 7 waypoints, 0/0 |
| Hand-clip peak | 63.8 N, 11 contact frames | ≈64 N, 11/343 |

- The README explains the GIF HUD (all robot<->door contacts) vs hand-geom-only telemetry.
- The 25/26 robustness claim belongs to the integrity auditor and is out of my scope.

## Remaining nice-to-haves (non-blocking)
- Fix the "bytes differ only by …" sentence (see 1).
- Kick clip: hold the impact frame for about 0.5 s. Only 2 contact frames, about 80 ms on screen.
- Hand clip: thicker or brighter contact markers.
- Make sure `docs/assets/gifs/data/` and the 14 keyframes are actually `git add`-ed when committing.
