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

## Fix round 1 (auditor REJECT -> fixes)
### Weld snap (crate thrown by a 7.5 kN C-clamp weld)
- The `left_hand_handguard` weld is now engaged ONLY when the left palm site is seated on the handguard grasp site
  (<= 2.5 cm, <= 0.45 rad, relative speed <= 0.4 m/s): `OffhandManipulator._seat_on_handguard()` / `weld_seated()`.
  Removed: the router's draw re-lock timer force-enable, the GRIPPED-branch unconditional enable and the RETURNING
  1.15 s timeout force-lock. If the palm never seats, the weld simply stays off (rifle held one-handed).
- Seating is actuator-only: left arm = nominal C-clamp joint pose + integrated prioritized IK correction (palm ->
  handguard); right arm = nominal aim pose + integrated IK bringing the handguard toward the palm / its usual two-hand
  position. On a draw the 1.5 kg rifle mass stays on the back sling body until the weld engages (<= 5 s timeout, then
  moves to the hand anyway) - same mass-relocation mechanism as before, only re-timed.
- Soldier waits (standing, <= 5 s) for `router.rifle_two_hand_ready` after the crate-stage and finish draws.
- CRATE_CLEAR walks backward (GENERAL) until >= 1.0 m from the crate face before drawing.
- Telemetry: `max_robot_object_penetration_m` (+ `_pair` = geoms@time) and `max_arm_object_penetration_m`
  (arms/hands only - the weld-snap signature). Every weld engagement in the canonical run happens at gap 2.0-2.5 cm.
  Remaining robot-object penetration > 1 cm is always a foot/toe impact (kick strike or a step into the crate):
  at ~3 m/s toe speed one 5 ms physics step is ~1.5 cm, so it is discrete-time impact overlap, not a constraint snap
  (I tried a stiffer solimp on the door/crate geoms - it did not change these numbers and made kicks less reliable,
  so the course MJCF is unchanged / identical to the generator output).
### Robustness
- KICK_ALIGN: own 110 s budget; accepts ey in [-0.26, +0.25] m (keeps the strike on the kickplate; at -0.28 the
  strike drifted toward the hinge and a hand ended up opening the door) and |yaw| <= 0.35 (kicks at |yaw| ~0.5 only
  graze the plate - data from 80 kicks); strong steering + 0.15 rad left bias in the final 0.45 m creep; the creep line
  is shifted by a lateral offset learned from each missed stop (0.7 x ey, clipped +-0.35 m) because the slow athletic
  creep has a run-dependent sideways drift that heading control does not remove; near-miss -> short straight back-up,
  then re-square (ph 5, ~5 s) instead of the full ~15 s retreat; retreat floor kept off the step-down crate (8 s cap);
  kick target y aimed at the latch-side door point inside the trained band; if the door is ever unlatched before any
  kick (incidental contact) the run fails honestly instead of walking through.
- ENTER_KICK_DOOR: doorway lane y = -0.05 (clear of the door stop), unjam (walk back 2 s, <= 2) if stuck with the
  door open, re-kick if the leaf is only partly open.
- HURDLE: if no forward progress for 4 s before clearing the hurdle (stumbled / pinned against its end at an angle),
  walk backward steering toward the axis, re-approach centred via a point 1 m before the hurdle (<= 2 retries).
- CLIMB_CRATES: line-up gate 2.5 m before tier 1 (|y| < 0.15 m, |yaw| < 0.25 rad, else back off & re-centre, <= 3
  tries) so the sprint always has a full run-up; yaw feed-forward faded out when already right of the axis; slide-off
  recovery (walk back behind the gate and retry, <= 2).
- CRATE_FACE: gentler turns; re-approach via the flanking path if the lateral offset will not close (<= 3).
- CRATE_CLEAR: stop, back off >= 1.0 m from the crate face (GENERAL walks backward), stop, draw, wait for the
  two-hand seat (<= 5 s), walk to the climb gate; final hold accepts |yaw| < 0.08 & |ey| < 0.2 (or < 0.15 after 6 s).
- DRAW_RIFLE at the finish: stand 0.8 s before drawing (a draw while still walking ~0.6 m/s toppled one run).
- Target engagement re-aims (<= 3) instead of skipping a plate it never got a firing solution on.
- `run_soldier_course.py --max-steps` default 60000 (300 s simulated).
- All sims are run under `flock /workspace/.agents/sim.lock` (scratch/run.sh).

### Fix round 1 - final results (code md5 33f8a52d general_soldier.py; batch `h`, sequential, flock'ed)
`--spawn-jitter 0.15`, seeds 1-22, plus canonical seed 0 without jitter. Strict PASS = course complete, zero qfrc/xfrc,
no fall, a foot force on the kick door, hand-crate < 500 N, arm-object penetration <= 1 cm, and all 5 targets hit.

| seed | result | sim s | foot N | kick door rad | hand door rad | hits | hand-crate max N | max arm-object pen (cm) | max any robot-object pen (cm) | stage at end |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | PASS | 198.3 | 218 | 1.82 | 1.75 | 10/10 | 148 | 0.49 | 0.62 | COURSE_COMPLETE |
| 2 | PASS | 143.0 | 122 | 1.82 | 1.75 | 10/10 | 145 | 0.64 | 0.64 | COURSE_COMPLETE |
| 3 | PASS | 108.4 | 339 | 1.82 | 1.75 | 10/10 | 144 | 0.37 | 0.91 | COURSE_COMPLETE |
| 4 | PASS | 183.4 | 229 | 1.82 | 1.75 | 10/10 | 135 | 0.54 | 1.18 | COURSE_COMPLETE |
| 5 | PASS | 126.7 | 324 | 1.82 | 1.75 | 10/10 | 155 | 0.53 | 1.73 | COURSE_COMPLETE |
| 6 | PASS | 185.1 | 252 | 1.82 | 1.75 | 10/10 | 139 | 0.43 | 1.40 | COURSE_COMPLETE |
| 7 | PASS | 129.1 | 426 | 1.82 | 1.75 | 10/10 | 133 | 0.42 | 1.64 | COURSE_COMPLETE |
| 8 | PASS | 123.3 | 287 | 1.82 | 1.75 | 10/10 | 175 | 0.62 | 1.08 | COURSE_COMPLETE |
| 9 | PASS | 127.8 | 390 | 1.82 | 1.75 | 10/10 | 132 | 0.49 | 1.23 | COURSE_COMPLETE |
| 10 | PASS | 140.3 | 292 | 1.82 | 1.75 | 10/10 | 158 | 0.59 | 2.17 | COURSE_COMPLETE |
| 11 | PASS | 149.4 | 140 | 1.82 | 1.75 | 10/10 | 116 | 0.43 | 0.43 | COURSE_COMPLETE |
| 12 | PASS | 129.1 | 318 | 1.82 | 1.75 | 10/10 | 167 | 0.62 | 0.76 | COURSE_COMPLETE |
| 13 | PASS | 158.9 | 191 | 1.82 | 1.75 | 10/10 | 151 | 0.44 | 0.49 | COURSE_COMPLETE |
| 14 | FAIL: robot fell during CLIMB_CRATES | 142.6 | 0 | 0.00 | 1.75 | 4/4 | 147 | 0.60 | 0.60 | CLIMB_CRATES |
| 15 | PASS | 133.9 | 102 | 1.82 | 1.75 | 10/10 | 93 | 0.36 | 0.59 | COURSE_COMPLETE |
| 16 | PASS | 137.7 | 457 | 1.82 | 1.75 | 10/10 | 128 | 0.40 | 0.86 | COURSE_COMPLETE |
| 17 | PASS | 126.4 | 189 | 1.82 | 1.75 | 10/10 | 124 | 0.60 | 0.67 | COURSE_COMPLETE |
| 18 | PASS | 137.6 | 210 | 1.81 | 1.75 | 10/10 | 155 | 0.46 | 1.06 | COURSE_COMPLETE |
| 19 | PASS | 131.6 | 318 | 1.83 | 1.75 | 10/10 | 88 | 0.42 | 0.97 | COURSE_COMPLETE |
| 20 | PASS | 160.2 | 200 | 1.82 | 1.75 | 10/10 | 118 | 0.49 | 0.77 | COURSE_COMPLETE |
| 21 | PASS | 146.5 | 291 | 1.82 | 1.75 | 10/10 | 112 | 0.43 | 1.21 | COURSE_COMPLETE |
| 22 | FAIL: course complete | 138.0 | 269 | 1.82 | 1.75 | 10/10 | 509 | 1.57 | 1.57 | COURSE_COMPLETE |

PASS 20/22  max hand-crate 509 N  max pen 2.17 cm
| seed | result | sim s | foot N | kick door rad | hand door rad | hits | hand-crate max N | max arm-object pen (cm) | max any robot-object pen (cm) | stage at end |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | PASS | 135.4 | 326 | 1.82 | 1.75 | 10/10 | 175 | 0.51 | 1.85 | COURSE_COMPLETE |

PASS 1/1  max hand-crate 175 N  max pen 1.85 cm

- **Jittered: 20/22 = 90.9 %** strict, and the canonical run passes. Failures:
  - seed 14: fall on the climb sprint, a residual athletic-policy failure;
  - seed 22: completed, but a 509 N / 1.57 cm right-hand-fingers impact on the crate 0.14 s into CRATE_PUSH
    (COMBAT -> GENERAL hand-over right next to the crate). This is a contact impact, not the weld; the old snap was 7546 N.
- Weld: hand-crate max over the 21 other runs is 88-175 N (previously 7546 N). Every weld engagement happens at a 2.0-2.5 cm
  palm gap.
- Any robot-object penetration > 1 cm happens only as foot/toe impacts: the kick strike on the kickplate, or a toe stepping into the
  crate during the push. Max is 2.17 cm, which matches one 5 ms step of a ~3 m/s toe. Stiffer contact solimp did not
  change it, so it is not met strictly. Arm/hand penetration stays <= 0.64 cm everywhere except seed 22.
- Test suite (flock'ed): `Ran 141 tests ... OK`.
- Legacy `run_paintball_sim.py --rifle --no-band --headless --max-steps 1500`:
  - flat `--spawn open` and two-level `--spawn stairs` both exit 0 with qfrc/xfrc = 0;
  - but the robot goes limp and falls (base_sim "Robot has fallen" -> reset). The headless legacy loop has no
    controller unless an external GR00T deploy process publishes lowcmd, and the router passes SONIC torques until
    STAIR is selected;
  - an A/B with the policies/ files from commit 6e6f56c gives a bit-identical pelvis trajectory, so this is
    not caused by this fix round.
