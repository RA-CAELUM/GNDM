# auditor_final: Re-audit after worker_m3 fix round 1 (Dec 15)

**VERDICT: APPROVE.** Both required fixes from the first audit are resolved, and I checked them myself rather than relying on the builder's numbers. The original first-round REJECT report is kept below for history.

Audited tree: HEAD `91afd3d` plus the working tree as of Dec 15.
- The course MJCF is identical to `6e6f56c`.
- `tests/tier*` are unchanged since Dec 14 09:26. The only new test is the user's own `test_santa_clara_terrain.py`.
- I spot-checked the user's unrelated santa-clara/levolution additions in `run_paintball_sim.py`. They only arm on maps with `lev_*` bodies, and there are none in the course or paintball scenes.

## Re-audit evidence (independent monitor, every run flock'ed and sequential)
The monitor is the same as in round 1: it checks applied forces before every `mj_step`, detects qpos/qvel writes between steps, fingerprints the model, classifies every contact by robot body, and now also tracks penetration depth.

| seed | result | cheat-force steps | state writes | kick-door first contact | impulse before breach | hand-door contact | hand-crate max | max penetration |
|---|---|---|---|---|---|---|---|---|
| 0 (canonical) | complete, 135.4 s | 0 | 0 | right toe → kickplate, KICK | 100 % foot | 100 % hand | 175 N | toe→crate 1.85 cm (31.7 N, 0.98 m/s); arm 0.51 cm |
| 14 (jitter) | **fell in CLIMB_CRATES** | 0 | 0 | not reached | — | 100 % hand | 147 N | 0.6 cm |
| 22 (jitter) | complete | 0 | 0 | right foot, KICK | 100 % foot | 100 % hand | 509 N (right fingers, CRATE_PUSH, 1.13 m/s) | arm 1.57 cm |
| 37 (new) | complete | 0 | 0 | right toe, KICK | 100 % foot | 100 % hand | 147 N | 0.56 cm |
| 38 (new) | complete | 0 | 0 | right foot, KICK | 100 % foot | 100 % hand | 116 N | 0.53 cm |
| 39 (new) | complete | 0 | 0 | right foot, KICK | 100 % foot | 100 % hand | 133 N | 1.23 cm (kick) |
| 40 (new) | complete | 0 | 0 | right toe, KICK | 100 % foot | 100 % hand | 198 N | 1.24 cm (kick) |

- Seeds 0, 14 and 22 reproduce the builder's table exactly (durations, forces, penetrations and failure modes), so the 22-seed table in `worker_m3/handoff.md` is genuine.
- In every run, the only runtime model change is the robot-internal rifle mass/inertia swap. Self-reported telemetry matches the monitor.

**Robustness:**
- Builder seeds 1–22: 21/22 completed without falling or stalling (20/22 under the builder's stricter criteria).
- My new seeds 37–40: 4/4 completed.
- Combined: **25/26 = 96 %** complete without fall or stall (24/26 = 92 % strict); the canonical run passes.
- The only fall is seed 14 on the climb sprint, which is a residual athletic-RL failure. This now meets the ≥ 90 % bar.

**Weld snap (round-1 Required Fix 2): fixed.**
- The `left_hand_handguard` weld is now engaged only from `OffhandManipulator._seat_on_handguard()`, once the palm is seated (≤ 2.5 cm, ≤ 0.45 rad, ≤ 0.4 m/s).
- The router's draw-timer force-enable now only fires via `_weld_seated_fallback` when there is no offhand. The GRIPPED unconditional enable and the RETURNING 1.15 s force-lock are gone.
- Hand-crate force is now 116–198 N in 6 of 7 runs, versus 7546 N before. No crate spikes above 1 kN occurred anywhere.

**Seed 22's 509 N / 1.57 cm:** this is a right-finger contact at 1.13 m/s during the COMBAT→GENERAL handover at the start of CRATE_PUSH. The weld only turns off on sling, so this is not a weld snap. It is an actuator-driven contact impact of plausible magnitude, so it is **not a cheat**. Nice-to-have: finish the hand-over before closing on the crate.

**Foot/toe penetration up to ~2 cm: acceptable, not a cheat.**
- It is MuJoCo soft-contact compliance on the small toe box.
- At the kickplate it comes from impact speeds of 2.5–3 m/s, with forces of 136–325 N.
- In seed 0, the toe into the crate reached 1.85 cm at only 32 N: compliance, not energy injection.
- No equality or other constraint is involved, nothing writes object state, and the resulting forces are bounded and physical.
- Nice-to-have: give the toe colliders and crate/door geoms a stiffer `solref`/`solimp`, or use a 2 ms timestep for the course, if visual overlap matters.

**Legacy "goes limp" claim: verified true and pre-existing, so not a regression.** I logged pelvis height via an `mj_step` wrapper with runpy.
- Default `--stair-config stair_policy_config.yaml` with `--rifle --no-band --headless`, 1500 steps on flat open:
  - pre-project baseline `2177251` (scratch export): 7 base_sim "Robot has fallen" auto-resets;
  - current code: 7 resets as well.
- That workflow (`just paintball-rifle`) is designed to run with an external GR00T deploy and controller in tmux.
- The self-contained `paintball-unified` workflow (`--stair-config gndm_unified_policy_config.yaml`) on current code stays upright for 1500 steps in flat (min pelvis 0.688 m) and two-level stairs (0.687 m), with qfrc/xfrc = 0.

**Other checks:**
- Test suite under flock: `Ran 141 tests … OK`.
- R5: GR00T shows only the pre-existing Dec-12 untracked `__pycache__`; unitree_ros is clean. `.venv_sim` has no new non-bytecode files and no new dist-info (newest is Dec 12).

## Required fixes
None.

## Nice-to-haves (non-blocking)
1. Climb-sprint fall (seed 14, about 1 in 26): improve the athletic step-up or add a climb-specific recovery.
2. In CRATE_PUSH, finish the COMBAT→GENERAL hand-over at least 0.5 m before contact (the seed-22 509 N hit).
3. Stiffer toe/crate/kickplate contact parameters to keep penetration under 1 cm.
4. `sim/telemetry.py` fall detection is still an absolute pelvis z < 0.48 m (blind on the climb tiers and the deck). Add a height-above-support or non-foot-ground-contact check.
5. The kick-door detent opens at a 20 N sustained push (meets the < 15 N nudge contract, small margin).
6. Document in README that `paintball-rifle` / `paintball-sim` headless without a GR00T deploy will go limp; use `paintball-unified` for standalone headless runs.

---

# (Round 1, superseded) auditor_final — Final Integrity Audit (General Soldier Policy)

**VERDICT: REJECT** (two required fixes: robustness below the 90 % bar, and a weld-snap that launches the crate through a non-actuator constraint). Everything else checked out, and the zero-cheat-force claims hold under an independent monitor.

Audited code = commit `6e6f56c` ("general soldier policy", 13:18). No file under policies/ sim/ tests/ training/gndm_train README.md justfile was modified after 13:10.

## Evidence per audit item

### 1. Zero cheat forces (R1): PASS (one caveat, see Required Fix 2)
- Repo grep (excluding thirdparty/.venv*) for `qfrc_applied|xfrc_applied|mj_applyFT|eq_*|gravity|jnt_stiffness|dof_damping|geom_contype|qpos/qvel writes|mj_setConst...`: the only writes to applied forces are explicit zeroing in `run_paintball_sim.py:845-846`. There are no door/crate qpos/qvel writes, no runtime changes to door, latch or crate parameters, and no gravity or contact toggling.
- Remaining runtime model/data edits are robot-internal: (a) the M4A1 1.5 kg mass/inertia swaps between `m4a1_rifle` and `m4a1_rifle_slung` on sling/draw (`stair_policy_router.py:_apply_rifle_sling_state`); (b) `eq_active` toggling of the `left_hand_handguard` weld (rifle grip abstraction) in `stair_policy_router.py` and `offhand_manipulator.py`. (b) has a side effect that is not physical; see Required Fix 2.
- The GR00T `sim_step` clips torques to `MOTOR_EFFORT_LIMIT_LIST` before `mj_step`, and the root actuators are zero. The KICK skill outputs PD torques only.
- `general_soldier.py` only reads state. It calls `mj_forward` once, at construction time, on a scratch MjData.

### 2. Telemetry honesty: PASS
I wrote an independent monitor (`/tmp/auditor/audit_monitor.py` in the container) that monkeypatches `mujoco.mj_step`. Before every physics step it checks `max|qfrc_applied|` and `max|xfrc_applied|`. It also checks whether `qpos` or `qvel` changed between the end of one `mj_step` and the start of the next, which would indicate teleport or state writes. Every 50 steps it fingerprints about 28 model arrays (stiffness, damping, friction, ranges, contype, sizes, poses, gravity, eq data, actuator params, masses, and so on). Separately, it classifies every robot↔object contact by robot body.
- Coverage: default run plus 12 jittered seeds. Every step was checked (`mj_step` calls == telemetry steps, e.g. 24868 == 24868).
  - Pre-step cheat-force violations: **0** in every run.
  - Between-step state writes: **0** in every run.
  - Model changes: only the rifle body mass/inertia, in every run.
- Default run numbers match self-reported telemetry exactly: hand-door 89.06 N, foot-door 292.55 N, hand-crate 7545.6 N.
- **Kick door:** in every run that reached it (11/11), the **first** contact was `right_ankle_roll_link` (`right_foot_toe_col` or the sole) on `door_kick_01_kickplate`/panel during stage `KICK`. 100 % of the impulse before breach (|q| ≥ 0.35) came from the foot. Hand or upper-limb contact appears only later in `ENTER_KICK_DOOR`, with the door already open at 0.6–0.97 rad (walking through).
- **Hand door:** in every run, 100 % of contact impulse was hand class (`left_hand_fingers_col`/`left_hand_palm_col` → `door_hand_01_pushplate`). There was no torso or shoulder contact.

### 3. Kick-door physics (F5): PASS (contract met; weak margin)
I probed the raw scene with my own slide-joint striker, with no robot attached:
- Quasi-static push, striker in contact and damped: 5/10/12/15 N for 3–6 s gives |q| ≤ 0.0105 rad, so the door holds.
- Pushes of 20 N, 25 N, 35 N and 50 N open it to 0.33, 0.51, 0.64 and 0.79 rad respectively.
- Impacts: 1 kg at 1 m/s does not open it. 3 kg at 1 m/s gives 1.15 rad, 3 kg at 2 m/s gives 1.82 rad, 5 kg at 3 m/s gives 1.83 rad.
- The latch is pure MJCF (spring slide joint, bolt sphere and static catch capsule). No Python references any latch.

### 4. Robustness: **FAIL (83 %)**
- CLI default (`run_soldier_course.py --scene combat_obstacle_course --no-band --headless --telemetry-out`): exit 0, completed, 124.3 s simulated, 45.6 s wall. The run is deterministic.
- `--spawn-jitter 0.15`, seeds 1–12: **10/12 completed**.
  - Seed 8, exit 5: "stage KICK_ALIGN stalled (>45 s)". With debug output, the robot leaves the climb at (26.21, −1.46). It then creeps in at 0.30 m/s three times. Each time, heading drifts to −0.37…−0.52 rad near the door, which trips the `|yaw|>0.50` / `|ey|>0.25` retreat. Each creep-and-retreat cycle takes about 15 s, so the 45 s `stage_timeout_s` fires before the `kick_realigns < 6` cap is reached. The robot stays upright throughout.
  - Seed 10, exit 3: fell during `CLIMB_CRATES`. Both knees hit `course_climb_crate_tier2` at 369–558 N during the sprint step-up onto the 0.76 m tier.
- Other observations, not failures: knee strikes on `course_hurdle_top` (150–565 N, up to 5.5 kN in seed 6) and on the climb tiers (up to 962 N) happen in most runs. The robot clips the hurdle rather than clearing it, but this is physical.

### 5. 7.5 kN hand_crate spike: unphysical, caused by a weld-constraint snap
Trace of seed 0 at t = 53.84–53.98 s, stage `CRATE_CLEAR`:
- The rifle is drawn (`slung` True→False) while the robot is still next to the crate.
- At t = 53.935 the router's `_draw_relock_rem` expires and sets `eq_active[left_hand_handguard] = 1` unconditionally (`stair_policy_router.py` ~l.1160). The left hand is still about 0.2–0.3 m from the handguard, out by the crate.
- In the next 5 ms step, left wrist speed goes from 1.9 to **9.6 m/s** and right wrist speed reaches 7.3 m/s. The palm and fingers sink **2.1–4.4 cm** into the crate, with contacts of 2.0, 2.1, 2.5 and **7.5 kN**. The 6 kg crate goes from 0.19 to **2.9 m/s**.
- This impulse comes from the equality constraint, not from actuator torque, so a manipulated obstacle gets moved by a non-actuator force. It also inflates `crate_max_displacement_m` and `hand_crate_max_force_n`.
- Similar 1.5–4.5 kN spikes appear in seeds 3, 4, 6, 8 and 11.

### 6. Kick policy authenticity (F7): PASS
- `policies/checkpoints/gndm_soldier_kick/policy.onnx` sha256 `0412f3f8…` is **byte-identical** to `training/logs/rsl_rl/gndm_g1_soldier_kick/2026-12-14_19-32-05_kick_v3_robust/2026-12-14_19-32-05_kick_v3_robust.onnx`, rsl_rl's end-of-training export. Its mtime, 11:50:08.731, equals the mtime of `train_soldier_kick_v3_robust.log`.
- Provenance chain:
  - The log runs "Learning iteration 1700…2899/2900".
  - `params/agent.yaml` has `experiment_name: gndm_g1_soldier_kick`, `resume: true`, `load_run: …kick_v2`.
  - The v2 log runs 0→1704.
  - Checkpoints `model_*.pt` are present.
  - Tasks `GNDM-Soldier-Kick-G1-v0` and `GNDM-Soldier-Kick-Robust-G1-v0` are registered in `g1_paintball_env_cfg.py:510/523`.

### 7. Regression: PASS
- `paintball_flat` (`--spawn open`) and `paintball_two_level` (`--spawn stairs`), each `--rifle --no-band --headless --max-steps 1500`: exit 0, no fall, qfrc/xfrc 0.
- justfile: 0 lines removed; all HEAD recipes are still present, and 11 were added.
- README: 14 removed lines are rewrites. The kneel controls, paintball-unified and tree entries are all still present. All 5 GIFs are embedded and exist.
- Test suite: `Ran 140 tests … OK`.

### 8. R5: PASS
- `git -C thirdparty/GR00T-WholeBodyControl status --porcelain` shows only `?? motionbricks/.../__pycache__/`, dated Dec 12 and documented as pre-existing.
- `thirdparty/unitree_ros` is clean.
- `.venv_sim`: no new dist-info (newest is Dec 12), no files newer than Dec 14 except `__pycache__` bytecode dirs created by imports of av/cv2/numpy.testing. No installs.

### 9. Tests not weakened: PASS
- All `tests/*.py` mtimes fall between 09:19 and 09:26 Dec 14. That is before the test_writer handoff at 09:27:17, and they have not been touched since.
- Tier-4 `test_s01` really runs the CLI and asserts exit 0, completion, zero cheat forces, contact forces, door angles and all waypoints.
- Visual check: keyframes `hand_02_peak_contact.png` and `kick_02_peak_contact.png` show real palm and foot contact. The kick frame's t = 90.93 s and 292.5 N match my monitor.

## REQUIRED fixes (prioritized)

1. **Robustness below the 90 % bar (AC "completes … without falling or stalling")**: 10/12 jittered seeds pass (83 %).
   - Stall at kick alignment (seed 8), `policies/general_soldier.py`, KICK_ALIGN:
     - (a) Give KICK_ALIGN its own timeout, e.g. 90 s, or have the 45 s `stage_timeout_s` exclude realign cycles, so the 6-realign cap can actually be reached.
     - (b) Loosen the stance check, since `KICK_SETTLE` already builds the target from the actual pelvis y (`p[1] + kick_target_lat_m`) and the 1.6 m doorway has margin. Allow `|ey| ≤ 0.40` and `|yaw| ≤ 0.6`, within the skill's trained robust range, before retreating.
     - (c) In ph1, keep a small lateral correction instead of pure heading-hold in the last 0.45 m.
   - Fall on the 0.76 m tier (seed 10), `policies/general_soldier.py`, CLIMB_CRATES:
     - Both knees strike tier2 during the sprint step-up. Before the sprint, enforce a centred, square entry on tier 1, e.g. a `|y| < 0.15` and `|yaw| < 0.15` gate with a slow-walk re-centre.
     - Re-measure the climb in isolation with `--dev-start-stage CLIMB_CRATES` over many jittered spawns.
   - Then re-run at least 20 seeds and require ≥ 90 %, ideally ≥ 95 %.
2. **Weld snap launches the crate (R1: manipulation only through actuators and contact)**: `policies/stair_policy_router.py` around l.1158–1164 (`_draw_relock_rem` expiry) and `policies/offhand_manipulator.py` (GRIPPED branch l.798–799, and the `RETURNING` `_mode_timer > 1.15` timeout re-lock l.949–956).
   - The `left_hand_handguard` weld is switched on while the palm is far from the handguard. The constraint then yanks the hands at about 9.6 m/s into the crate: 7.5 kN, 4 cm penetration, crate thrown at 2.9 m/s.
   - Fix: activate the weld only when the palm is within about 2–3 cm of the handguard. Otherwise keep guiding the arm with PD until it is that close, with no timeout-forced lock. Also, in `general_soldier.py` CRATE_CLEAR, back away from the crate (≥ 0.6 m between hand and crate) before `set_rifle_slung(False)`.
   - Verify the fix with my monitor: hand-crate peak force should stay below about 500 N, and no robot↔object contact should exceed 1 cm penetration.

## Nice-to-have (not blocking)
- `sim/telemetry.py` fall detection uses absolute `pelvis_z < 0.48`, which cannot fire on the climb tiers or the 1.2 m finish deck. Use pelvis height above local support, or non-foot↔world contact, alongside the upright test. My monitor's minimum upright z-z was 0.79 across all runs, so no hidden falls happened.
- The kick-door detent opens under a 20 N sustained push. That meets the "<15 N nudge" contract but leaves little margin. Consider raising latch stiffness so a walk-into opening is less likely.
- Knee clipping on the hurdle (up to 5.5 kN, seed 6) shows the hurdle is not cleanly cleared. Worth tuning, because it is a fall risk.
- Telemetry's `hand_crate_max_force_n` should exclude or flag contacts with penetration > 1 cm, so glitches are not reported as push force.

## Artifacts (inside the gndm-dev container)
- Monitor: `/tmp/auditor/audit_monitor.py`. Outputs: `mon_default.json`, `mon_j1..12.json`.
- Kick probe: `/tmp/auditor/kick_probe2.py`. Crate trace: `/tmp/auditor/crate_trace.py` → `crate_trace.json`.
- CLI outputs: `/tmp/auditor/cli_default.json`, `cli_s8.json`, `reg_flat.json`, `reg_two-level.json`.
- Host copies of the scripts are in `/tmp/claude-1000/s/303560789672/scratchpad/`.
