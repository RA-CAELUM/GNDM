# reviewer_loco: independent review of COMBAT v2 (gndm_unified_v2)

## Verdict: REJECT (close, but not ready to ship)

Sprint, crouch and kneel all meet the user's requirements in isolation. Two things block approval:
- a new obstacle-course failure mode when the start pose is jittered
- the kneel does not hold its heading or position while aiming

Both of these are regressions against v1. All numbers below are my own runs, with seeds different from the builder's.
Scratch scripts and logs are in this directory.

## Measured numbers
### Integrity / v1 compatibility
- v1 files `policies/checkpoints/gndm_unified/{policy.onnx,agent.yaml,env.yaml}` and `sim/configs/gndm_unified_policy_config.yaml`
  have no git diff against HEAD. The onnx md5 is 2052278269becd83e2a9d0161caef8b3. OK.
- I ran the v1 config through the HEAD router and the working-tree router in the same harness (`v1_compat.py`) for 18 s:
  sprint, stop, crouch, Shift+crouch, kneel with aim. The two trajectories are bit-identical until the first recoil kick.
  After that, the recoil RNG makes even working-tree vs working-tree runs differ.
  This is strong evidence that v1 behaviour is unchanged. OK.
- I read the router diff by hand. Every new branch is gated on a config key that is absent from the v1 YAML. OK.

### Sprint (pure-MuJoCo harness; 0 falls in every run below)
| Test | Trials | Speed |
|---|---|---|
| Builder suite, seeds 101 and 211 (stop / turn90 R / turn90 L / sprint→crouch→sprint / decel) | 20 | mean 3.74–3.89 m/s, peak 1 s 3.96 |
| GR00T backend (under lock), seed 900 | 5 | mean 3.78–3.85 |

My adversarial scenarios (`adv.py`):

| Scenario | Trials | Speed |
|---|---|---|
| Raw turn key held L/R at sprint | 3 | 3.72 after |
| ±46° zig-zag every 1.5 s | 3 | mean 3.2 |
| Sprint → instant reverse | 3 | |
| Sprint + strafe | 3 | |
| 0.6 m/s lateral velocity kicks ×4 | 3 | |
| Sprint → K (kneel) directly | 9 | |

- Sprint requirement: **PASS.** ~3.8 m/s is about 2× v1 and faster than a human, and it was stable in everything I tried.

### Crouch vs kneel
| Stance | Pelvis | Contacts | Torso pitch |
|---|---|---|---|
| Crouch | 0.587–0.604 m | both feet 100%, knees 0% | 19.5° |
| Kneel | 0.435 m | R-knee 97.6%, L-foot 98.6% | 17.4° |
| v1 "crouch" (for comparison) | 0.497–0.50 m | R-knee 72–100% | same as v1 kneel |

- Kneel entry from sprint: 9/9 reached 0.41–0.44 m. Knee contact was ≥0.89 in 6 of them and 0.58–0.61 in 3, which looks sloppy.
- Crouch-walk 1.36 m/s.
- Crouch-run 1.96–2.02 m/s at pelvis 0.59 (max 0.62).
  - With ±40° heading changes it **fell 1/9** (seed 601).
- Crouch strafe: left 0.04 m/s (broken). Right 0.45 m/s lateral, plus 0.5 m/s of forward drift.
- Images (`montage_v2.png` / `montage_v1.png`, which I looked at): the v2 crouch is a two-foot squat and the v2 kneel has the rear shin flat on the ground.
  They are clearly different stances. The v1 crouch and kneel are both kneels.

### Kneel while aiming (my main finding)
| Test | v2 | v1 |
|---|---|---|
| Gameplay-like: crosshair fixed, pitch ±0.4, 50 recoil kicks over 15 s (`kneel_hold.py`) | drift 0.11–0.38 m; heading rotates 14–39° right; max crosshair error 30–43° (beyond the ±30° aim range, so the barrel cannot reach the target) | drift 0.005–0.04 m; heading error 4–29° |
| Open-loop aim grid: pitch {-0.6..0.5} × yaw {-0.5,0,+0.5}, 5 s each, with/without recoil (`kneel_grid.py`) | **5/28 falls**; any aim_yaw ≤ 0 spins the robot 50–170° with 0.4–0.95 m knee slide | 0/28 falls, ≤0.12 m |
| Crosshair flicks ±0.4 rad + bursts (`kneel_grid.py play`) | 0/6 falls, drift 0.14–0.39 m, 22–44° yaw | **3/6 falls** |

- On the flick test v2 is better than v1. In general, though, the v2 kneel is not "static and stable while aiming": the knee slides and the body pivots.

### Idle
- Stand, 10 s with aim 0.2/0.3 and recoil:
  - with `idle_hold`: 0.05 m / 3°
  - without it: 0.62 m / 54°
- Crouch: 0.02 m / -5° with `idle_hold`, 0.79 m / 90° without.
- `idle_hold` uses velocity commands only and works, but it is disabled in the kneel, which is exactly where the drift remains.
- Extreme aim (pitch -0.62, yaw ±0.52) standing, 6 s:
  - v2 drifts 0.8–1.35 m.
  - Turn-in-place commands are ignored or reversed. turn +0.6 measured -0.11 rad/s. v1 measured 0.0, so v1 also tracks poorly here.

### Regression suites (pure MuJoCo, seed 303, 4 trials)
| Suite | v2 | v1 |
|---|---|---|
| Stairs | 2/4 falls, top 3/4 | 2/4 falls, top 0/4 (no regression) |
| Ramp | 4/4 top, 0 falls | 2/4 top, 0 falls |
| Flat aim/recoil/lean | OK | OK |
| Turn-in-place + aim + recoil (`turn_place.py`, 6 seeds) | 0 falls, drift 0.06–0.45 | 0 falls, drift 0.14–1.79 |

### Obstacle course (`run_soldier_course.py --headless`, under `flock`, always 0.0 qfrc/xfrc_applied)
| Config | Runs | Result |
|---|---|---|
| v2, no jitter | seeds 0, 1 | 2/2 complete (163 s and 224 s, 8 shots each) |
| v2, `--spawn-jitter 0.15` | seeds 11–18 | **5/8 complete** |
| v1, jitter 0.15 | seeds 11, 16, 17 (the seeds where v2 failed) | **3/3 complete** (126–149 s, 10 shots each) |

- The v2 jitter failures:
  - seeds 11 and 16: fell during ENGAGE_FINISH_TARGETS
  - seed 17: fell during CRATE_CLEAR
- The builder's "6/6 seeds" were all run with jitter 0.0. That seed only changes the projectile spread, so it is essentially one start condition repeated.
- I re-ran seed 16 with `--debug-every 0.25` (`course_v2_s16_dbg.log`):
  - On the finish platform the executive commands turn=-0.6 (right) with the aim saturated at (-0.62, -0.52).
  - The v2 body instead rotates **left** about 2.6 rad and walks about 4 m in 8 s until it falls off the platform. It never fired a shot at the finish.
  - This is the extreme-aim yaw-coupling defect above, and it is visible in the real course.
- v2 is also slower: 161–199 s and 8 shots, against v1's 137–149 s and 10 shots.

## Required fixes
1. **Course regression at the finish platform.** Make v2 complete jittered runs (`--spawn-jitter 0.15`, ≥8 seeds) at least as often as v1, with no ENGAGE_FINISH_TARGETS falls.
   - The root cause is the policy rotating and walking against the turn command when the aim is saturated (pitch about -0.6, yaw ±0.52).
   - Options:
     - router: when the aim is saturated, cap the aim and turn the body first
     - router: keep `idle_hold` position-hold active during turn-in-place, and check its sign under turning
     - retrain with extreme aim plus turn-in-place
   - Report jittered results, not only jitter 0.
2. **Kneel heading/position hold while aiming.** With a fixed crosshair, the v2 kneel slides 0.1–0.4 m and pivots up to 43° in 15 s, which takes the target outside the ±30° aim range. v1 stays within 0.04 m.
   - Open-loop aim_yaw ≤ 0 spins and topples it (5/28 falls).
   - Fix with a kneel yaw trim or heading hold in the router, if the kneel policy responds to yaw commands, or with training (kneel + aim-yaw randomisation, penalise knee slip and yaw rate).
   - Target: <0.1 m drift and <10° heading error over 15 s of kneel aiming with recoil, and 0 falls on the `kneel_grid.py` grid.
3. **Crouch-run with heading changes fell 1/9** (`adv.py --scen crouch_run_turns --seeds 601`). Crouch-run is the user's "run crouched to avoid fire" feature and needs to be as robust as the sprint: 0 falls in ≥10 trials with turns.

## Nice-to-haves
- Crouch strafe left is dead (0.04 m/s), and crouch strafe right drifts forward 0.5 m/s. Dodging fire while crouched means strafing. This is not a v1 regression, since v1 was also ~0.
- Sprint→kneel knee contact is only ~0.6 in 3/9 entries. The kneel is still reached, but the knee rocks for a while.
- `sprint_turn_slowdown` is evaluated after `sprint_yaw_trim`, so the slowdown is asymmetric:
  - a full right turn caps at 2.0 m/s
  - a full left turn caps at about 2.75 m/s
  Apply the slowdown on the untrimmed turn.
- Sprint overshoots its command by about 9% (3.5 → 3.8). It is harmless, but the command and the actual speed differ.
- The builder's harness only tests seed-varied start yaw. Add the `adv.py` / `kneel_grid.py` style cases (extreme aim, fixed crosshair kneel, crouch-run turns) to `eval_combat_locomotion.py` so regressions are caught.

## On the masking mitigations
- These are acceptable for gameplay:
  - `idle_hold`: velocity commands only, no external forces. It also doesn't fight user input.
  - `sprint_yaw_trim`
  - `general_cmd_limits`
  - kneel entry gating
- They do hide real policy defects: idle creep is 0.6–0.8 m / 54–90° per 10 s without the hold.
  The same defect class (aim→yaw coupling) is not covered where the hold is off (kneel) or where turning re-anchors it (finish platform).
  That is where both blocking failures come from.
