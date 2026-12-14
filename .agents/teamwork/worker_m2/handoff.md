# Handoff Report — worker_m2 (Milestone M2: Combat Obstacle Course & Physical Door/Obstacle MJCF)

**Status:** COMPLETE (Hard Handoff)  
**Scope:** Features F5 (`add_hinged_door` collidable handles/pushplate + tuned dynamics, pure-contact `add_kick_door` latching/breach mechanism) and F6 (`sim/mjcf/scenes/combat_obstacle_course.xml` + regenerated `paintball_flat.xml` and `paintball_two_level.xml`).

---

## 1. Observation

### 1.1 Files Modified / Created (Strict Exclusive Write Ownership Compliance)
- Modified `/home/sgk/Projects/GNDM/sim/mjcf/generate_scenes.py`:
  - `ArenaBuilder.add_hinged_door` (lines 412–485):
    - Added optional `exact_name: str | None = None` parameter.
    - Tuned hinge dynamics (`damping="0.45"`, `frictionloss="0.08"`, `armature="0.04"`) and panel (`mass="2.5"`, `contype="1"`, `conaffinity="1"`, `0.04 m` bottom clearance).
    - Enabled collisions (`contype="1" conaffinity="1"`) on `*_kickplate`, `*_handle_pos`, `*_handle_neg`, and added collidable `*_pushplate` (`pos=(width*0.68, 0, 1.00)`, `size=(width*0.24, 0.032, 0.18)`).
  - `ArenaBuilder.add_kick_door` (lines 487–639):
    - Creates `door_kick_*` body with `door_kick_*_hinge` (`range="-0.04 2.15"`, `damping="0.16"`, `frictionloss="0.04"`, `armature="0.03"`), collidable `door_kick_*_panel` (`mass="2.2"`), collidable hazard `door_kick_*_kickplate` (`z ∈ [0.11, 0.45] m`, `contype="1" conaffinity="1"`), visual `door_kick_*_breach_stripe` (`mat_bunker_red`), and site `kick_zone_{door_tag}` (deliberately omitting `door_handle_*` sites).
    - Pure-contact physical bevel/ball-detent latch: child body `door_kick_*_latch` with `slide` joint `door_kick_*_latch_slide` (`axis="-1 0 0"`, `range="0 0.035"`, `stiffness="2600"`, `damping="12"`, `springref="0"`) and `sphere` geom `door_kick_*_latch_bolt` (`size="0.018"`, `friction="0.30 0.005 0.0001"`), engaging static worldbody `capsule` `door_kick_*_latch_catch` (`size="0.018"`) plus static doorstop `door_kick_*_stop`. Zero `qfrc_applied`, zero `xfrc_applied`, zero Python cheats.
  - `ArenaBuilder.add_movable_crate` (lines 697–767):
    - Added optional `exact_name`, `damping`, and `friction` parameters.
  - `generate_combat_obstacle_course` + `parse_args` `--scene` selector (lines 1879–2150):
    - Sequential Combat Obstacle Course along `+X` (`x ∈ [-3.5, 47.0]`, `y ∈ [-3.4, +3.4]`, `z = 0.0` ground):
      1. Stage 1 (`wp_start` at `[0.0, 0.0, 0.02]`): side sandbag firing cover, `target_plate_start_01` (`[6.20, +1.65, 1.15]`), `target_plate_start_02` (`[6.20, -1.65, 1.15]`).
      2. Stage 2 (`wp_hand_door` at `[7.75, 0.0, 0.02]` -> `door_hand_01` at `x=9.0` in `1.60 m` doorway -> `wp_after_hand_door` at `[10.90, 0.0, 0.02]`).
      3. Stage 3 (`wp_obstacles` at `[12.40, 0.0, 0.02]`): `0.36 m` hurdle (`2.60 m` wide), `movable_crate_course_01` (`[17.20, 0.0]`, `6.0 kg`, `damping=8.5`, `friction=0.14`), and 2-tier climb crate (`0.38 m` / `0.76 m` + `0.38 m` step-down, `friction=1.05`).
      4. Stage 4 (`wp_kick_door` at `[26.75, 0.0, 0.02]` -> `door_kick_01` at `x=28.0` in `1.60 m` doorway -> `wp_after_kick_door` at `[29.90, 0.0, 0.02]`).
      5. Stage 5: centered `12.53°` ramp (`x: 31.20 -> 36.60`, `z: 0.0 -> 1.20`, `width=2.40 m`) + parallel staircase (`8 steps × 0.15 m rise × 0.34 m tread`, `width=1.60 m`) -> elevated finish deck (`z = 1.20 m`, `wp_finish` at `[38.60, 0.0, 1.22]`) -> `target_plate_finish_01..03` (`x=45.00`, `y=-1.60, 0.0, +1.60`, `z=2.35`).
    - CLI supports `--scene all|flat|two-level|two_level|combat_obstacle_course|course` (defaults to `all`).
- Created `/home/sgk/Projects/GNDM/sim/mjcf/scenes/combat_obstacle_course.xml`.
- Regenerated `/home/sgk/Projects/GNDM/sim/mjcf/scenes/paintball_flat.xml` and `/home/sgk/Projects/GNDM/sim/mjcf/scenes/paintball_two_level.xml`.

### 1.2 Direct Verification Outputs (`gndm-dev` `.venv_sim`, MuJoCo 4.1.0, `MUJOCO_GL=egl`)
- Scene generation (`generate_scenes.py` and `--scene course`):
  - `[OK] Generated single-level flat paintball arena: /workspace/sim/mjcf/scenes/paintball_flat.xml`
  - `[OK] Generated two-level paintball arena (stairs + ramps + terrain): /workspace/sim/mjcf/scenes/paintball_two_level.xml`
  - `[OK] Generated combat obstacle course: /workspace/sim/mjcf/scenes/combat_obstacle_course.xml`
- 500-step MuJoCo stability & zero-cheat-force check:
  - `[PASS] Scene load & 500-step stability: /workspace/sim/mjcf/scenes/paintball_flat.xml (nbody=5, ngeom=559, njnt=6, nsite=15)`
  - `[PASS] Scene load & 500-step stability: /workspace/sim/mjcf/scenes/paintball_two_level.xml (nbody=5, ngeom=901, njnt=6, nsite=16)`
  - `[PASS] Scene load & 500-step stability: /workspace/sim/mjcf/scenes/combat_obstacle_course.xml (nbody=5, ngeom=429, njnt=5, nsite=11)`
- Required elements verified in `combat_obstacle_course.xml`:
  - All `wp_*` sites (`wp_start`, `wp_hand_door`, `wp_after_hand_door`, `wp_obstacles`, `wp_kick_door`, `wp_after_kick_door`, `wp_finish`), `door_handle_door_hand_01_{pos,neg}`, `door_hand_01*`, `door_kick_01*`, `movable_crate_course_01*`, `target_plate_start_01..02`, `target_plate_finish_01..03` exist and all door/crate/target geoms have `contype=1, conaffinity=1`.
- Pure-contact physical door tests inside `combat_obstacle_course.xml` (using colliding actuator-driven foot/hand proxies, `max_abs_qfrc_applied == 0.0`, `max_abs_xfrc_applied == 0.0`):
  - `[KICK TEST] Gentle nudge (<15N): peak_F=13.82 N, max_|q|=0.0112 rad, end_q=-0.0098 rad`
  - `[KICK TEST] Foot-kick impact (>=35N): peak_F=199.77 N, max_|q|=1.8188 rad, end_q=1.7553 rad`
  - `[HAND TEST] Physical hand push on door_hand_01: peak_F=63.86 N, max_|q|=1.7616 rad`
- G1 + M4A1 rifle composition & 100-step simulation regression check (`compose_g1_arena_xml`):
  - `[PASS] Regression G1+rifle compose+step: flat (nq=56, nv=55, nu=43)`
  - `[PASS] Regression G1+rifle compose+step: two_level (nq=56, nv=55, nu=43)`
  - `[PASS] Regression G1+rifle compose+step: course (nq=55, nv=54, nu=43)`
- `OffhandManipulator` auto-discovery check on composed course XML:
  - `door=door_hand_01 is_kick_door=False pos_site=15 neg_site=16 half_t=0.026`
  - `door=door_kick_01 is_kick_door=True pos_site=-1 neg_site=-1 half_t=0.026`
- EGL offscreen rendering check:
  - `[PASS] EGL offscreen render of combat_obstacle_course.xml: shape=(480, 854, 3), mean=104.78, std=37.84` (and visually inspected rendered `540x960` PNG preview confirming all 5 stages, fences, doors, crates, hurdle, ramp, and stairs).
- R5 & Exclusive Write Ownership check:
  - `git -C thirdparty/GR00T-WholeBodyControl diff --stat` -> empty; `git -C thirdparty/unitree_ros diff --stat` -> empty; `git status --short sim/mjcf/` -> only `generate_scenes.py`, `paintball_flat.xml`, `paintball_two_level.xml`, `combat_obstacle_course.xml`.

---

## 2. Logic Chain

1. Enabling `contype="1" conaffinity="1"` on `add_hinged_door` handles/kickplate/pushplate and lowering hinge `damping=0.45`, `frictionloss=0.08`, `mass=2.5` ensures physical hand/palm contact (Obs 1.1, 1.2) transfers torque directly to the door without `qfrc_applied` (`peak_F=63.86 N` swings `door_hand_01` to `1.7616 rad`).
2. Using a spring-loaded sliding ball-detent latch (`door_kick_01_latch_slide`, `stiffness=2600`, `range="0 0.035"`) engaging a static jamb catch capsule (`door_kick_01_latch_catch`) with zero rest interpenetration keeps `door_kick_01` stably closed at `q ≈ 0` against light nudges (`peak_F=13.82 N -> max_|q|=0.0112 rad`), while a genuine kick impact (`>= 35 N`, e.g., `199.77 N` at `0.51*W`) retracts the latch past the catch and swings the door open (`1.8188 rad`, settling at `1.7553 rad`) using 100% pure MuJoCo contact/joint physics (Obs 1.2).
3. Naming `door_kick_01` without `door_handle_*` sites and placing all `wp_*`, `door_hand_01`, `movable_crate_course_01`, hurdle, 2-tier climb+stepdown crate, ramp/stairs, and `target_plate_*` along an unobstructed `+X` lane satisfies `PROJECT.md` §2 and `OffhandManipulator` auto-discovery contracts (Obs 1.2).

---

## 3. Caveats

- Full closed-loop Unitree G1 bipedal policy rollout through `combat_obstacle_course.xml` (walking, aiming, pushing `door_hand_01`, kicking `door_kick_01`, climbing/ramp) is Milestone M3 scope (`worker_m3`), which depends on M1 + M2; M2 verified G1+rifle XML composition, `OffhandManipulator` discovery, and physical door contact thresholds using colliding actuator-driven proxies.
- `thirdparty/GR00T-WholeBodyControl` retains pre-existing untracked `motionbricks/motionbricks/motion_backbone/models/__pycache__/` (already noted in Survey 1); zero tracked or source files were modified in `thirdparty/` or `.venv_sim`.

---

## 4. Conclusion

Milestone M2 (Features F5 & F6) is complete and verified: `sim/mjcf/generate_scenes.py` and the three MJCF scenes (`paintball_flat.xml`, `paintball_two_level.xml`, `combat_obstacle_course.xml`) satisfy every geometric, naming, pure-contact physics, EGL rendering, and R5 constraint, and are ready for Milestone M3 (`worker_m3`) integration and policy rollout.

---

## 5. Verification Method

Run inside `/home/sgk/Projects/GNDM`:
1. **Regenerate all 3 scenes & syntax check**:
   ```bash
   docker exec gndm-dev bash -c 'LD_LIBRARY_PATH="" /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python -m py_compile /workspace/sim/mjcf/generate_scenes.py && /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python /workspace/sim/mjcf/generate_scenes.py'
   ```
2. **Load, step 500 steps, verify sites/geoms/colliders, physical nudge/kick & hand-push tests, and EGL render**:
   Execute the verification snippet in `gndm-dev` `.venv_sim` (`LD_LIBRARY_PATH="" MUJOCO_GL=egl /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python ...`) against `/workspace/sim/mjcf/scenes/{paintball_flat,paintball_two_level,combat_obstacle_course}.xml`.
3. **Verify R5 & Exclusive Write Ownership**:
   ```bash
   git -C thirdparty/GR00T-WholeBodyControl diff --stat
   git -C thirdparty/unitree_ros diff --stat
   git status --short sim/mjcf/
   ```
**Invalidation conditions:** Any subsequent edit to `sim/mjcf/generate_scenes.py` or `sim/mjcf/scenes/*.xml` requires re-running steps 1–3.
