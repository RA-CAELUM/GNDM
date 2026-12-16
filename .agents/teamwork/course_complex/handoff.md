# Handoff: Training Complex (phase 1: course build). The RL phase comes next.

## Files
New:
- `sim/mjcf/generate_training_complex.py`: generator. `TrainingComplexBuilder(ArenaBuilder)` reuses `add_hinged_door`, `add_kick_door`, `add_movable_crate` and `add_wall_segment`.
- `sim/mjcf/scenes/training_complex.xml`: 533 geoms, 12 bodies, 0 actuators, 0 equality constraints.
- `sim/mjcf/scenes/training_complex_route.json`: waypoints, segments, stations and targets (range, relative height, mover params), doors, crate, beam, stones, rubble and spawns.
- `sim/mjcf/check_training_complex.py`: settle, floor probe, path clearance, line of sight and mover check. Pure MuJoCo; no lock needed.
- `sim/mjcf/render_training_complex.py` → `docs/assets/training_complex/{top_down,persp_southeast,persp_northwest,persp_switchback}.png`
- `training/gndm_train/terrains/training_complex_terrains.py`: `TcStraightStairsTerrainCfg`, `TcSwitchbackStairsTerrainCfg`, `TcRampTerrainCfg` and `TcNarrowBeamTerrainCfg`, plus mjlab stepping-stone and random-grid presets. Also `training_complex_sub_terrains()` and `training_complex_terrain_generator_cfg()`. Not registered, and `terrains/__init__.py` is not edited, so import the module directly.
- `.agents/teamwork/course_complex/{SPEC.md, progress.md, smoke_spawns.sh, smoke/, tc_terrain_test.py, tc_terrain_render.py, tc_terrains_preview.png}`

Edited, minimal and additive:
- `sim/runners/run_paintball_sim.py`: `SCENE_FILES` (`training-complex` / `training_complex`), `scene_key` branch and argparse choices.
- `sim/mjcf/view_scene.py`: alias.
- `justfile`: `generate-training-complex`, `check-training-complex`, `render-training-complex`.
- `README.md`: new "Training Complex" section appended at the end. No other sections touched.

## Checks
- `just check-training-complex` → PASS.
  - 10 s settle: every door hinge and latch q = 0.000000, all body drift 0.0000 mm, qfrc/xfrc = 0.
  - 48 waypoint floor probes within 3 cm, with ≥ 2 m headroom.
  - Flat-segment path clearance OK.
  - Line of sight OK for all 17 static targets and all 4 mover tracks.
  - Movers oscillate across their full designed range.
- Robot smoke: `flock sim.lock`, `--rifle --no-band --headless --max-steps 600` with the unified config, at 14 spawns. All exit 0, `fell=false`, max qfrc/xfrc = 0, min pelvis above the floor 0.65–0.73 m (table in `smoke/summary.md`).
- Terrains: import, every sub-terrain compiles at difficulty 0 and 1, and the full generator compiles (CPU, `.venv_train`).

## What the RL phase needs
1. Build a task with `training_complex_terrain_generator_cfg()` (12×12 m patches, 8 columns). The rows end at the exact course dimensions: 0.15/0.30 stairs, the 10+10 switchback, 8/12/15° ramps, and the 0.30→0.20 m beam.
2. Observations and commands: next waypoints from the route JSON plus a segment one-hot. For GENERAL mode, add the manipulation and perturbation flags, hand state in the torso frame, and centroidal angular momentum (SPEC §3.4).
3. Rewards: SPEC §3. Stability terms outweigh everything else. Running shaping comes from the real-humanoid and biomech sources in §4. The slung-arm terms are ready envelope plus smoothness residual plus perturbation release plus a reach-readiness probe. None of them is a fixed tuck pose.
4. On-course evaluation: `run_paintball_sim.py --scene training-complex --spawn <name>`. The executive in `policies/general_soldier.py` is hard-wired to `combat_obstacle_course` (+x axis, `COURSE_WAYPOINTS`), so a route-following executive for `wp_00..wp_44` is still needed (not in my scope). The door, crate and target names follow the existing conventions, so OffhandManipulator, kick telemetry and BulletSystem pick them up.
5. Moving targets are passive springs that start at t = 0 from `y_min`. Randomise phase by setting `qpos`/`qvel` of `target_mover_*_slide` at reset. Do not add arena actuators: `compose_g1_arena_xml` puts arena actuators before the robot's and would shift robot ctrl indices.
6. Muzzle heights used for line of sight (stand 1.20 / crouch 1.00 / kneel 0.85 m) are design estimates. Re-measure them with the real rifle FK, then re-run `check_training_complex.py`. C6 (kneel over the 0.55 m parapet) has the smallest margin, about 0.1–0.2 m.

---

## Fix round 1 (reviewer REJECT → all 4 required items fixed, plus the nice-to-haves)

### Required
1. **The opened D4 kick door blocked the next leg.**
   - The S2 flights are now 1.2 m wide and side by side with no slot. The landing and top landing moved south, giving a 1.7 m L2 corridor.
   - `wp_30` → `wp_31` now runs at y ≈ −0.2 / −0.3, south of the leaf tip (y ≥ 0.56 for any q in [1.2, 2.15]).
   - The hand-door and D2 exit waypoints moved past the leaf sweep (x 28.6→28.3, 18.6→18.3, 18.7→18.3).
   - C5 station and spawn are now at y −2.4.
   - Render: `docs/assets/training_complex/l2_d4_open.png` (D3 and D4 at 1.57 rad).
2. **The checker now sweeps opened doors** (`check_training_complex.py` §6).
   - Each door is set to q = 1.2, 1.57 and q_max in its opening direction.
   - Every leg after the door's exit waypoint is ray-checked at robot width: ±0.3 m lanes at 0.35/0.9/1.35 m.
   - Result: all 12 door/angle cases are clear.
3. **Unguarded drops are fixed and now machine-checked** (§7).
   - Rails added:
     - `rail_l3_n0`: the L3 north corner gap of 0.45 m.
     - `rail_mz_w1` and `rail_mz_w2`: the mezzanine gaps beside S3.
     - Overlaps at the R12 mouth, the S3 rails and the S2 top landing.
   - The S2 slot is gone: the flights now share a boundary. Flight A's inner side is flight B's solid flank, and flight B has an inset rail.
   - The edge scan works like this:
     - A 0.1 m grid covers every elevated walkable geom.
     - Standable cells (0.2 m footprint) are flood-filled from the waypoints, with links blocked by rails and walls.
     - Any reachable cell with a drop of more than 0.5 m within 0.3 m and no guard within 0.45 m fails the check.
   - Result: 0 unguarded out of 33,517 cells.
   - Validation: the same checker run on the reviewer's old `gen1` scene flags all of the reviewer's findings:
     - D4 at 1.2, 1.57 and 2.15 rad, and D2 at 1.2 rad;
     - the L3 north gap;
     - both mezzanine gaps;
     - the S2 slot;
     - the R12 and S3 rail-end slivers.
4. **SPEC §3.4 item 4:**
   - The perturbation flag now comes ONLY from environment-applied pushes, never from robot state.
   - The brace reward is capped at ≤ 0.5 × the concurrent stability penalty, and paid at most once per push.
   - §2.4 now has a `braces` vs. `rail_contacts` classification rule for evaluation, using the eval push log. A brace costs 0.5× a fault.

### Also done
- **Movers:** `sim/training_complex_movers.py::randomize_moving_targets(model, data, rng|seed)`.
  - Randomises phase, amplitude (0.6–1.0 A) and speed (stiffness × s², s in 0.8–1.25).
  - It only sets the initial slider qpos/qvel and the stiffness, with no actuators.
  - `run_paintball_sim.py --mover-seed N` gives seeded evaluation.
  - The route JSON lists the per-mover joint, stiffness, mass and amplitude.
  - The checker verifies seeded reproducibility and that the movers stay on their tracks.
- **Terrain:**
  - Switchback: no slot, full stairwell walls, an inset sloped 0.9 m parapet on flight B over flight A, a lane divider and an end wall. The width is now 1.2 m to match the course.
  - Stones at difficulty 1: gaps of 0.16–0.26 m (mean 0.21), a 0.14 m drop, and no deep pits.
  - Ramps: new `tc_ramp_up` and `tc_ramp_down` (single long ramps, up to 8.8 m on 12 m patches; use `size=(16, 16)` for about 12.8 m). Square patches are needed because mjlab's BoxRandomGrid requires them.
- **SPEC realism:**
  - Speed-dependent impact threshold: (1.8 + 0.45 v)·BW.
  - Speed-dependent elbow band: 20–60° walk, 45–90° jog, 70–100° run.
  - Cadence defined as steps per second.
  - The reach probe is rare: once per episode, or at most every 10 s, and never while sprinting.
  - "Door open" means ≥ 1.3 rad.
  - Sprint band is 3.5–3.8 m/s, marked sim-only and above the real G1's published speed.

### Re-verified
- `just check-training-complex`: PASS. Settle drift 0, qfrc/xfrc 0, floors, paths, line of sight for all targets, movers plus seeded randomisation, the door sweep, and 0 unguarded edges.
- Renders re-generated and viewed: top_down, persp_*, persp_switchback, and the new l2_d4_open.
- Robot smoke under `flock` at landing, l2, l2_room, l3, north_landing and mezz, plus start with `--mover-seed 3`: all exit 0, `fell=False`, qfrc/xfrc = 0 (`smoke_fix1/summary.md`).
- Terrains: every sub-terrain compiles at difficulty 0 and 1, and the full generator compiles (3,292 geoms, CPU, `.venv_train`).
- Scene: 549 geoms, 0 actuators, primary route 241.7 m.
