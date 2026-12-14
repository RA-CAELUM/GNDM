# Worker Dispatch — Milestone M2: Combat Obstacle Course & Physical Door/Obstacle MJCF

## Identity & Parent
- **Agent**: `worker_m2` (`teamwork_worker`)
- **Working Directory**: `/home/sgk/Projects/GNDM/.agents/teamwork/worker_m2`
- **Parent Orchestrator Conversation ID**: `c09aa002-b712-468a-b21d-6d7eff93149f`

## MANDATORY INTEGRITY WARNING
DO NOT CHEAT. All implementations must be genuine. DO NOT hardcode test results, create dummy/facade implementations, or circumvent the intended task. A teamwork_auditor will independently verify your work. Integrity violations WILL be detected and your work WILL be rejected.

## Mandatory Reading (Read Before Starting)
1. `/home/sgk/Projects/GNDM/.agents/teamwork/ORIGINAL_REQUEST.md`
2. `/home/sgk/Projects/GNDM/PROJECT.md`
3. `/home/sgk/Projects/GNDM/.agents/teamwork/teamwork_explorer_survey_1/handoff.md`
4. `/home/sgk/Projects/GNDM/.agents/teamwork/teamwork_explorer_survey_3/handoff.md`

## Exclusive Write Ownership
You may ONLY modify/create:
- `/home/sgk/Projects/GNDM/sim/mjcf/generate_scenes.py`
- `/home/sgk/Projects/GNDM/sim/mjcf/scenes/combat_obstacle_course.xml` (new)
- `/home/sgk/Projects/GNDM/sim/mjcf/scenes/paintball_flat.xml`
- `/home/sgk/Projects/GNDM/sim/mjcf/scenes/paintball_two_level.xml`
- `/home/sgk/Projects/GNDM/sim/mjcf/scenes/assets/*`

NEVER modify `sim/runners/*`, `policies/*`, `training/*`, `tests/*`, `README.md`, `thirdparty/GR00T-WholeBodyControl`, `thirdparty/unitree_ros`, or `.venv_sim`.

## Detailed Requirements (Features F5–F6)
1. **F5 — Physical Kick-Breach Door & Collidable Door/Obstacle Assets**:
   - In `sim/mjcf/generate_scenes.py`:
     - Upgrade `add_hinged_door` so `*_handle_pos` / `*_handle_neg` (and/or a dedicated pushplate geom) have `contype="1" conaffinity="1"` (collidable) and tune door dynamics (`mass ~ 2.5 kg`, `damping ~ 0.45`, `frictionloss ~ 0.08`, panel bottom clearance ~0.04 m) so a real humanoid hand push swings it open smoothly without cheat forces.
     - Implement `add_kick_door` creating bodies named `door_kick_*` with:
       - Hinge joint `door_kick_*_hinge` (`type="hinge" axis="0 0 1"`, swinging open along the course forward axis, e.g. `range="-2.15 2.15"` or `"-0.08 2.15"` with physical doorstop jamb).
       - Collidable panel `door_kick_*_panel` and distinct collidable steel/hazard kickplate `door_kick_*_kickplate` (`contype="1" conaffinity="1"`, `z ∈ [0.10, 0.48]`, distinct yellow/red tactical visual).
       - **Pure-contact physical latch/detent mechanism** (ZERO `qfrc_applied`, ZERO `xfrc_applied`, ZERO Python script cheats!): e.g. a compliant physical bevel/ball-detent latch geom on the door strike edge engaging a jamb catch geom (`solref`/`solimp` tuned so light contact < ~15 N holds the door closed near `q ≈ 0`, while a genuine foot-kick impact `F_peak >= 30 N` pushes past the compliant bevel detent and swings the door wide open `|q| >= 1.0 rad`, with optional magnetic/friction open-catch or wide swing). Tune and test this carefully in MuJoCo so it is 100% deterministic, zero NaN/QACC instability, and holds against gentle nudges while breaching cleanly on a real kick!
2. **F6 — Combat Obstacle Course MJCF (`sim/mjcf/scenes/combat_obstacle_course.xml`)**:
   - Add `"combat_obstacle_course"` (with `"course"` alias if supported by CLI) to `sim/mjcf/generate_scenes.py`.
   - Build a clean, realistic, well-spaced **Combat Obstacle Course** (e.g., along `+X` corridor/arena with clear lane walls, lighting, tactical cover, and crisp visual aesthetics for GIF recording!):
     - Include named `<site name="wp_*" .../>` markers in worldbody:
       1. `wp_start`: Starting combat firing position facing `+X`, with tactical cover wall/bunker and `target_plate_start_*` reactive/visibly marked steel/paintball targets (`z ≈ 1.0–1.4 m`) at ~5–8 m range.
       2. `wp_hand_door` -> `door_hand_01` (`door_hand_01_hinge`, `door_hand_01_panel`, collidable handles/pushplate, wide `~1.4–1.6 m` doorway frame so G1 passes cleanly with zero shoulder snagging) -> `wp_after_hand_door`.
       3. `wp_obstacles`: Traversal zone with:
          - A low hurdle (`~0.34–0.40 m` tall, wide lane `>= 2.2 m`)
          - A movable tactical crate (`movable_crate_course_01`, slide joints, `mass ~ 5.5–6.5 kg`, clear push lane)
          - A 2-tier climb/step crate (`0.38 m` / `0.76 m` or step-up box matching G1 climb capability) OR spaced cleanly along the lane so G1 can traverse every obstacle sequentially without deadlock.
       4. `wp_kick_door` -> `door_kick_01` (`door_kick_01_hinge`, `door_kick_01_panel`, `door_kick_01_kickplate`, wide `~1.4–1.6 m` doorway frame) -> `wp_after_kick_door`.
       5. Ramp (`~12–15°`) or stairs (`0.15 m` rise, `0.34 m` tread) leading up to an elevated finish platform with `wp_finish` and final `target_plate_finish_*` combat targets!
   - Also regenerate `sim/mjcf/scenes/paintball_flat.xml` and `sim/mjcf/scenes/paintball_two_level.xml` so existing scenes stay in sync and regress-free.

## Verification Requirements
Run inside `gndm-dev` `.venv_sim`:
`docker exec gndm-dev bash -c 'LD_LIBRARY_PATH="" MUJOCO_GL=egl /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python ...'`
1. Regenerate all 3 scenes (`paintball_flat.xml`, `paintball_two_level.xml`, `combat_obstacle_course.xml`).
2. Load all 3 scenes in MuJoCo, step 500 steps, confirm zero warnings/NaNs, verify all `wp_*` sites, `door_hand_01*`, `door_kick_01*`, `movable_crate_*`, and `target_plate_*` bodies/geoms/joints exist.
3. Run a physical MuJoCo physics test on `door_kick_01` in `combat_obstacle_course.xml` using a colliding test sphere/foot-proxy actuator (NOT `qfrc_applied`/`xfrc_applied`):
   - Gentle nudge (`< 15 N`): door stays closed (`|q_kick| < 0.15 rad`).
   - Sharp foot-kick impact (`>= 35 N`): door breaches past latch and swings open (`|q_kick| > 1.0 rad`).
4. Verify EGL offscreen render of `combat_obstacle_course.xml` produces a valid non-blank image, and check `thirdparty/` + `.venv_sim` untouched.

Maintain `/home/sgk/Projects/GNDM/.agents/teamwork/worker_m2/progress.md` (`Last visited: [timestamp]`), write `/home/sgk/Projects/GNDM/.agents/teamwork/worker_m2/handoff.md`, and `send_message` to `c09aa002-b712-468a-b21d-6d7eff93149f` when complete.
