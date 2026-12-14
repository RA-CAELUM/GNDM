# BRIEFING — 2026-12-14T17:23:00Z

## Mission
Implement Milestone M2 (Features F5 & F6): upgrade door/obstacle colliders & dynamics in `sim/mjcf/generate_scenes.py`, build pure-contact physical kick-breaching door (`add_kick_door`), and create `sim/mjcf/scenes/combat_obstacle_course.xml` while regenerating `paintball_flat.xml` and `paintball_two_level.xml`.

## 🔒 My Identity
- Archetype: teamwork_worker (`worker_m2`)
- Roles: implementer, qa, specialist
- Working directory: /home/sgk/Projects/GNDM/.agents/teamwork/worker_m2
- Original parent: c09aa002-b712-468a-b21d-6d7eff93149f
- Milestone: M2

## 🔒 Key Constraints
- Exclusive Write Ownership: ONLY modify/create `sim/mjcf/generate_scenes.py`, `sim/mjcf/scenes/combat_obstacle_course.xml`, `sim/mjcf/scenes/paintball_flat.xml`, `sim/mjcf/scenes/paintball_two_level.xml`, `sim/mjcf/scenes/assets/*`.
- NEVER modify `sim/runners/*`, `policies/*`, `training/*`, `tests/*`, `README.md`, `thirdparty/GR00T-WholeBodyControl`, `thirdparty/unitree_ros`, or `.venv_sim`.
- Pure-contact physics ONLY: zero `qfrc_applied`, zero `xfrc_applied`, zero Python cheats for door/latch mechanics.
- Run all MuJoCo / EGL verifications in `gndm-dev` `.venv_sim`: `docker exec gndm-dev bash -c 'LD_LIBRARY_PATH="" MUJOCO_GL=egl /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python ...'`.

## Current Parent
- Conversation ID: c09aa002-b712-468a-b21d-6d7eff93149f
- Updated: 2026-12-14T17:23:00Z

## Task Summary
- **What to build**: F5 (`add_hinged_door` collidable handles + tuned dynamics, `add_kick_door` with collidable kickplate & pure-contact latch/detent), F6 (`combat_obstacle_course.xml` with `wp_*` sites, `door_hand_01`, `door_kick_01`, `movable_crate_course_01`, hurdle, 2-tier climb crate, ramp/stairs, `target_plate_start_*` & `target_plate_finish_*`), plus regenerated `paintball_flat.xml` & `paintball_two_level.xml`.
- **Success criteria**: All 3 scenes load & step 500 steps in MuJoCo with zero NaNs/warnings; kick-door stays closed (`|q_kick| < 0.15 rad`) under `< 15 N` nudge and breaches open (`|q_kick| > 1.0 rad`) under `>= 35 N` foot-kick impact; EGL render succeeds; R5 clean.
- **Interface contracts**: `/home/sgk/Projects/GNDM/PROJECT.md` (§2 Combat Obstacle Course MJCF Contract)
- **Code layout**: `/home/sgk/Projects/GNDM/PROJECT.md` (§ Code Layout)

## Change Tracker
- **Files modified**:
  - `sim/mjcf/generate_scenes.py` — Upgraded `add_hinged_door`, added pure-contact `add_kick_door`, added `exact_name` to `add_movable_crate`, added `generate_combat_obstacle_course` and `--scene` CLI option.
  - `sim/mjcf/scenes/combat_obstacle_course.xml` — Generated new sequential Combat Obstacle Course MJCF.
  - `sim/mjcf/scenes/paintball_flat.xml` — Regenerated with upgraded collidable door handles & dynamics.
  - `sim/mjcf/scenes/paintball_two_level.xml` — Regenerated with upgraded collidable door handles & dynamics.
- **Build status**: PASS (all 3 scenes generated & stepped 500 steps with 0 NaNs/warnings; G1+rifle composed & stepped cleanly).
- **Pending issues**: none

## Quality Status
- **Build/test result**: PASS (scene generation, 500-step stability, kick-door threshold/breach, hand-door physical push, G1+rifle composition, OffhandManipulator discovery, EGL offscreen render).
- **Lint status**: `py_compile` clean.
- **Tests added/modified**: N/A (per Exclusive Write Ownership, `tests/*` untouched).

## Key Decisions Made
- Implemented `add_kick_door` with a pure-contact spring-loaded ball-detent slide latch (`door_kick_01_latch_slide`, `stiffness=2600`, `damping=12`, `range="0 0.035"`) engaging a static jamb catch capsule (`door_kick_01_latch_catch`) with zero `qfrc_applied`/`xfrc_applied` and zero rest interpenetration.
- Named kick-door site `kick_zone_door_kick_01` (not `door_handle_*`) and body/joint `door_kick_01` / `door_kick_01_hinge` so `OffhandManipulator` classifies it as `is_kick_door=True` while `door_hand_01` has `is_kick_door=False` with double-sided `door_handle_door_hand_01_{pos,neg}` sites.
- Added a `0.38 m` step-down box (`course_climb_crate_stepdown`) after `course_climb_crate_tier2` (`0.76 m`) so G1 traverses up and down without a blind 0.76 m cliff drop.

## Artifact Index
- `/home/sgk/Projects/GNDM/.agents/teamwork/worker_m2/DISPATCH.md` — Worker M2 dispatch
- `/home/sgk/Projects/GNDM/.agents/teamwork/worker_m2/progress.md` — Liveness heartbeat
- `/home/sgk/Projects/GNDM/.agents/teamwork/worker_m2/handoff.md` — Final 5-component handoff report
