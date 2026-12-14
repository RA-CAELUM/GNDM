# Sub-Orchestrator Dispatch — Milestone M2: Combat Obstacle Course & Physical Door/Obstacle MJCF

## Identity & Scope
- **Role**: Sub-orchestrator for Milestone **M2** (Features F5, F6)
- **Working Directory**: `/home/sgk/Projects/GNDM/.agents/teamwork/sub_orch_m2`
- **Parent Conversation ID**: `c09aa002-b712-468a-b21d-6d7eff93149f`

## Mandatory Reading (Read Before Starting)
1. `/home/sgk/Projects/GNDM/.agents/teamwork/ORIGINAL_REQUEST.md`
2. `/home/sgk/Projects/GNDM/PROJECT.md` (especially Architecture, Feature Inventory F5–F6, Interface Contracts §1, §2, Code Layout)
3. Survey reports for reference:
   - `/home/sgk/Projects/GNDM/.agents/teamwork/teamwork_explorer_survey_1/handoff.md`
   - `/home/sgk/Projects/GNDM/.agents/teamwork/teamwork_explorer_survey_3/handoff.md`

## Exclusive Write Ownership
You and your workers may ONLY modify/create:
- `sim/mjcf/generate_scenes.py`
- `sim/mjcf/scenes/combat_obstacle_course.xml` (new)
- `sim/mjcf/scenes/paintball_flat.xml`
- `sim/mjcf/scenes/paintball_two_level.xml`
- `sim/mjcf/scenes/assets/*`

Do NOT modify `sim/runners/*`, `policies/*`, `training/*`, `tests/*`, `README.md`, `thirdparty/GR00T-WholeBodyControl`, `thirdparty/unitree_ros`, or `.venv_sim`.

## Milestone M2 Requirements
1. **F5 — Physical Kick-Breach Door & Collidable Door/Obstacle Assets**:
   - In `sim/mjcf/generate_scenes.py`:
     - Upgrade `add_hinged_door` so `door_*_handle_pos` / `door_*_handle_neg` (and/or a dedicated pushplate geom) have `contype="1" conaffinity="1"` (collidable) and tune door hinge damping/frictionloss/mass (`mass ~ 2.5-3.0 kg`, `damping ~ 0.45-0.6`, `frictionloss ~ 0.08-0.12`) so genuine humanoid hand contact pushes it open smoothly without cheat forces.
     - Implement `add_kick_door` producing bodies named `door_kick_*` with hinge joint `door_kick_*_hinge` (`type="hinge" axis="0 0 1"`), collidable panel `door_kick_*_panel`, and collidable steel/hazard kickplate `door_kick_*_kickplate` (`contype="1" conaffinity="1"`, spanning `z ∈ [0.10, 0.45]`).
     - Design a **pure-contact physical latch/detent or breakaway mechanism** (zero `qfrc_applied`, zero `xfrc_applied`!): e.g. a compliant physical bevel/ball-detent stop geom at the strike edge or calibrated static frictionloss/spring-loaded latch pin so light touch (< ~15 N) keeps the door closed/latched, whereas a genuine humanoid foot kick impulse (`F_peak >= 30 N` on the kickplate/panel) cleanly overcomes the latch and swings the door open (`|q_hinge| >= 1.0 rad`, e.g., latching open or swinging wide). Verify the latch physics directly in MuJoCo (`.venv_sim`) with both a gentle push test (stays shut) and a physical foot-impact impulse/pendulum test (breaches open cleanly with zero NaNs/instabilities).
2. **F6 — Combat Obstacle Course MJCF (`sim/mjcf/scenes/combat_obstacle_course.xml`)**:
   - Add a new scene target in `generate_scenes.py` (`combat_obstacle_course` / `course`) generating `sim/mjcf/scenes/combat_obstacle_course.xml`.
   - Design a clear, spacious, realistic sequential **Combat Obstacle Course** with named waypoint `<site name="wp_*" .../>` markers:
     1. `wp_start`: Combat Start & Firing Lane (cover wall/bunker + `target_plate_*` combat targets at realistic range)
     2. `wp_hand_door` -> `door_hand_01` -> `wp_after_hand_door`: Corridor/doorway with hand-pushed hinged door (`door_hand_01`, `door_hand_01_hinge`, `door_hand_01_panel`, collidable pushplate/handles)
     3. `wp_obstacles`: Combat Traversal Zone containing a jump/step hurdle (~`0.35–0.42 m` tall, wide enough for clean clearance), a movable tactical crate (`movable_crate_course_01`), and/or 2-tier climb crate (`0.40 m / 0.80 m`) or low wall traversal obstacle matching G1 athletic capabilities
     4. `wp_kick_door` -> `door_kick_01` -> `wp_after_kick_door`: Breaching doorway with `door_kick_01` (latched kick-breach door with hazard kickplate)
     5. `wp_finish`: Stairs (`15 cm` rise) or `15°` ramp leading up to an elevated finish platform with final `target_plate_*` combat targets
   - Regenerate `paintball_flat.xml` and `paintball_two_level.xml` cleanly and verify all 3 XMLs load in MuJoCo (`mj_model`, `mj_step`, EGL offscreen render sanity check) with zero warnings/errors and zero regression to existing flat/two-level spawn positions.

## Execution Rules
- Follow Project Pattern (`Assess -> Iterate: 3 Explorers -> 1 Worker -> 2 Reviewers -> 2 Challengers -> 1 Forensic Auditor -> Gate in GATE_STATUS.md`).
- Pass `/home/sgk/Projects/GNDM/.agents/teamwork/ORIGINAL_REQUEST.md` in EVERY subagent dispatch.
- Include the MANDATORY INTEGRITY WARNING in Worker dispatch.
- Maintain `BRIEFING.md`, `progress.md`, `SCOPE.md`, and `GATE_STATUS.md` in `/home/sgk/Projects/GNDM/.agents/teamwork/sub_orch_m2/`.
- Write a complete Hard Handoff (`handoff.md`) and send a message to `c09aa002-b712-468a-b21d-6d7eff93149f` when M2 gate passes.
