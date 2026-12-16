# Reviewer verdict: Training Complex. FIX ROUND 1 RE-REVIEW

**VERDICT: APPROVE.** All 4 required fixes from round 0 are confirmed by my own independent runs. There are no new required fixes. The round-0 verdict is kept below for history.

## Verified (re-run by me, not taken from the builder's report)
- **Generator:** two fresh runs (`fix1_a/`, `fix1_b/`) give byte-identical XML and JSON, and both match the committed scene and route.
- **`check_training_complex.py`:** PASS (`check_fix1.log`). Settle, floors, paths, line of sight, movers and seeded mover randomisation all pass. The door sweep is clear for 12 of 12 cases, and the edge scan finds 0 unguarded cells out of 33,517.
- **Checker sensitivity:** I copied the new checker into a scratch tree containing my *old* `gen1` scene (`oldroot/`, `check_old.log`). It **FAILs**, flagging:
  - D4 at 1.2, 1.57 and 2.15 rad, and D2 at 1.2 rad;
  - the L3 north gap (6 m drop);
  - both mezzanine gaps;
  - the S2 slot;
  - the R12 and S3 rail-end slivers;
  - the S2 top landing.

  The new checks detect exactly the issues I reported.
- **My own `door_sweep.py` on the new scene:** every door at 1.57 rad and at its maximum is clear for all later legs.
  - At 1.0 rad the doors still partly block their own through-leg. That is expected, and SPEC now defines "open" as ≥1.3 rad.
- **My own `edge_scan_fix1.py`:**
  - The only remaining flag is a 0.10 m sliver at the L2 north-east corner (29.89–30.04, y=10), which has been there since round 0. It is too narrow for a foot, so it is not blocking.
  - The new S2 flights (1.2 m wide) have uniform 0.15/0.30 m steps at three lateral offsets with no headroom conflict. S1 and S3 are unchanged and OK.
- **Renders, all viewed:**
  - `docs/assets/training_complex/l2_d4_open.png`: the D4 leaf hangs south of the room wall, and the corridor to S2 passes south of its tip.
  - My CPU renders `r1_fix1_{s2,s2_side,l3n,mezz,d4_corr}.png`:
    - S2: the flights share a wall with no slot, the inset rail sits on flight B, and the landing parapet and rails are in place.
    - L3: the north corner rail `rail_l3_n0` closes the gap.
    - Mezzanine: `rail_mz_w1` and `rail_mz_w2` close both gaps beside S3.
- **Robot smoke**, under `flock` with `CUDA_VISIBLE_DEVICES=""`, unified config, `--rifle --no-band --headless --max-steps 600`:
  - `landing` (moved to y −2.4), `l2_room`, and `l3 --mover-seed 7`.
  - All exit 0 with `fell=False`, qfrc = xfrc = 0, and pelvis 0.65–0.69 m above the floor.
- **`--mover-seed`:** the `[MOVERS]` log lines print. Seeds 3 and 7 give different values, and seed 7 run twice gives the same values. The module writes only slider qpos/qvel and spring stiffness: no actuators and no applied forces.
- **Terrain (`.venv_train`, CPU):**
  - The full generator compiles (3,292 geoms).
  - Switchback: no slot, outer walls 1 m above the top, and a divider parapet between the flights.
  - `tc_ramp_up` reaches 15° with a 2.36 m rise. Beam is 0.30/0.20 m. Stairs are 0.15 ±0.01 m.
- **SPEC §3.4.4:** the perturbation flag now comes from environment events only. The brace reward is capped at ≤0.5× the concurrent stability penalty and paid at most once per push. §2.4 adds the `braces` vs `rail_contacts` rule, with a brace costing 0.5× a fault. The hacking hole is closed.
  - The eval-only CoM/capture-point branch in §2.4(a) feeds no reward, so it is acceptable.
- **Full test suite** under `flock`: **Ran 141 tests, OK** (`unittest_fix1.log`).
- **Sprint band 3.5–3.8 m/s:** accepted as the orchestrator's decision, and it is marked sim-only.

## Nice-to-haves (non-blocking)
- Close the 0.10 m L2 north-east sliver (x 29.85–30.0 at y=10) for completeness.
- Movers at the tested seeds peak at about 0.5–0.9 m/s. If faster targets are wanted for hard curriculum levels, widen the speed scale range.
- The smoke tests still only stand the robot still. A real route traversal still needs the `wp_*` route-following executive.

---

# Reviewer verdict: Training Complex (course_complex phase 1)

**VERDICT: REJECT.** The required fixes are small. The design is strong and almost everything checks out. Four required items remain: one route-blocking defect, two unguarded drops, and one reward-hacking hole in SPEC. Each fix is a few lines.

## What I verified myself (all scratch work is in this directory)
- **Generator.** I ran it twice into `gen1/` and `gen2/`. The output is byte-identical (deterministic) and identical to the committed `training_complex.xml` and `training_complex_route.json`.
- **`check_training_complex.py`.** PASS. Settle drift is 0, qfrc/xfrc is 0, all 48 floor probes pass, path checks pass, all 21 line-of-sight checks pass, and the movers pass.
- **`edge_scan.py` (my own check).**
  - Every flight has uniform risers and treads: S1 20×0.15/0.30, S2A 10, S2B 10, S3 10, measured at three lateral offsets.
  - No headroom conflicts on any stair.
  - Ramp slopes measure exactly 15.00°, 8.00° and 12.00°.
- **Layout.** The route is genuinely non-linear: a sprint, a 90° turn, a slalom, many 90° and 180° turns, a switchback U-turn, and a branch. It has 3 main levels plus a mezzanine and a landing. It includes stairs up (S1, S2) and down (S3), ramps up (R12) and down (R15, R8), a 0.30→0.20 m beam, and stones at 0.58 m pitch with 0.16–0.20 m gaps.
- **Doors and crate.** These use the same `ArenaBuilder.add_hinged_door`, `add_kick_door` and `add_movable_crate` as `combat_obstacle_course`, with the same widths, the same hinge offset (s0+0.06) and the same latch (2600 N/m, about 30 N kick threshold).
  - Both kick doors open away from the approach direction: D2 opens west, D4 opens south.
  - Hand doors are ±2.15.
  - `OffhandManipulator.find_nearest_door` is 3-D (shoulder to handle, 1.75 m), so D2 and D3, which are stacked vertically, do not cross-trigger. `find_nearest_kick_door` (xy-only) has no callers.
- **Movers (`mover_check.py`).**
  - In the composed robot model, the mover joints have damping, frictionloss and armature all at 0. The robot's defaults do not leak into them. The composed model keeps the arena's 0.002 s Euler setting.
  - After 600 s the amplitude is still exactly the full design range (Euler and implicitfast). They do **not** damp out.
- **Robot smoke.** I ran 5 spawns under `flock sim.lock` with `CUDA_VISIBLE_DEVICES=""`: l3, landing, north_landing, mezz and stairs. I used `--rifle --no-band --headless --max-steps 600` with `gndm_unified_policy_config.yaml`.
  - All exited 0 with `fell=False` and qfrc = xfrc = 0.
  - Pelvis height above the floor was 0.65–0.69 m.
- **Existing scenes.** flat, course, santa-clara and training-complex all load and compose with the robot (`load_scenes.py`).
- **Test suite.** Run under the lock: **Ran 141 tests, OK** (`unittest.log`).
- **Terrains (`terrain_check.py`, `.venv_train`, CPU).**
  - The module imports and the full generator compiles (2690 geoms).
  - At difficulty 1: stair risers 0.14–0.16 m (0.15 ± 0.01 jitter), ramps snap to 4→8→12→15°, beam 0.30 then 0.20 m.
- **Sources.** Spot-checked online: Arellano & Kram 2014, JEB 217:2456 (about 3% saving, reduced torso rotation) and Li et al. arXiv:2401.16889 (Cassie, IJRR). Both are real and correctly described. The other citations are consistent with my own knowledge.

## REQUIRED fixes
1. **The open D4 kick door blocks the next leg of the route.**
   - The hinge is at the east jamb, at (14.74, 2.0, z3). At q = 1.57, the natural kicked state, the leaf lies along x = 14.74 for y 0.56→2.0. Leg `wp_30 (14,0.7) → wp_31 (20.25,0.5)` runs straight into it, 0.7 m after the exit.
   - At q = 2.15 it still blocks the +0.3 m lateral lane (`door_sweep.py`).
   - The checker misses this because it excludes door bodies on every leg.
   - Fix: re-route `wp_30`/`wp_31` to y ≈ 0.0, which gives about 0.25 m clearance each side between the leaf tip and the S2 landing block. Alternatively, move D4 or the corridor so the opened leaf is off the path.
2. **The checker does not check opened doors.** Add a check that sets every door to q ∈ {1.2, 1.57, q_max} and ray-checks every *subsequent* leg. That would have caught item 1.
3. **Unguarded drops contradict "Railings cover every elevated edge".**
   - **L3 north edge, x 9.94–10.49 at y = 10:** a 0.45 m gap between `rail_l3_w2`, which ends at (10, 10), and the R15 west ramp rail at x = 10.45. The drop is **6 m**, about 1 m from `wp_38`.
   - **Mezzanine west edge, beside the S3 stair foot:** two 0.45 m gaps, y 21.6–22.15 and 23.85–24.4 at x = 18.5, each a 1.5 m drop.
   - Fix: add short rails, then re-run `edge_scan.py` (copy it into the checker if useful).
4. **SPEC §3.4 item 4 has a reward-hacking hole.** The perturbation flag can be set by "a measured torso tilt-rate spike … or a foot slip". The policy can cause those itself, and the flag then (a) cuts every arm-stability penalty to 0.1× for 1 s and (b) unlocks a *positive* brace reward for hand–rail contact.
   - The likely learned behaviour is jerking or slipping on purpose and grabbing rails. It would also conflict with `rail_contacts` being scored as a stability fault.
   - Fix: during training, the flag must come only from exogenous, environment-applied pushes or perturbations. Cap the brace reward below the stability penalty it offsets, and state how a deliberate brace is told apart from a `rail_contacts` fault in evaluation.

## Nice-to-haves (not blocking)
- **Movers.** They are passive, undamped sinusoids that start at `y_min` at t = 0, so they are fully predictable. A policy could learn timing rather than lead. In the RL env, randomise phase, amplitude and speed per reset (the handoff already notes this). For `run_paintball_sim` evaluation, consider a `--mover-phase` seed. Speed is zero at the track ends and peaks mid-track, which is fine for lead training.
- **`TcSwitchbackStairsTerrainCfg` at difficulty 1.** There is a **0.2 m open slot down to z = 0** between flights A and B, and flight B and the top platform have unguarded **3 m** inner and outer cliffs. The outer edges have only 0.10 m curbs. The course has rails at these places, so the terrain is harsher than the course and has a foot-trap. Fill the slot and add rails or walls, or at least low parapets.
- **`tc_stones` (mjlab) is harder than the course and differs from it.** At difficulty 1 the gap is about 0.30 m (course 0.16–0.20) and the gaps are 0.5 m-deep pits. The course stones sit 0.08–0.20 m above flat ground. "Hardest level = course" is not exact here. Ramps are only about 3.8 m long in the terrain (course 10.7–14.1 m); the angle matches, which is acceptable.
- **SPEC realism and conflicts.**
  - The sprint target of 2.5–3.5 m/s exceeds G1's published walking and running capability (about 2 m/s; the 3.3 m/s record is the H1). Anchor it to measured G1 sprint numbers from `eval-combat-v2`.
  - `−Σ max(0, F_n − 2.5 mg)` together with `contact_impulse_spikes > 2.5×BW` will penalise every running footfall, because running peak GRF is about 2.5–3×BW. Make the threshold speed-dependent so it does not fight the flight-phase term.
  - The bent-elbow band of 70–100° applies at all locomotion speeds. At a walk that is close to a tuck; make the band speed-dependent (more extended when walking).
  - Define the cadence term as step or stride frequency.
  - The reach probe at p = 0.02 per step is about once per second at 50 Hz, which is probably too frequent during sprints.
- **Smaller items.**
  - There is a 0.2 m gap between the S2A and S2B flights at the landing. It is railed on both sides, but a foot could still enter it.
  - The kick-door `|q| ≥ 1.0` success threshold matches the course, but legs `wp_09→10`, `wp_13→14` and `wp_26→27` are still partly blocked at q = 1.0. Consider 1.3 rad for "door open" in metrics.
  - The smoke test is stand-only. A route-following executive for `wp_*` is still needed for a real traversal test (noted by the builder).

## Scratch files
`.agents/teamwork/reviewer_course/`: `gen1/`, `gen2/`, `edge_scan.py`, `door_sweep.py`, `mover_check.py`, `terrain_check.py`, `load_scenes.py`, `render_rev.py` and renders `*.png`, `smoke/`, `unittest.log`.
