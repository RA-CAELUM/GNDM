# Test Writer Dispatch — E2E Testing Track (Opaque-Box 4-Tier Suite)

## Identity & Parent
- **Agent**: `test_writer_e2e` (`teamwork_test_writer`)
- **Working Directory**: `/home/sgk/Projects/GNDM/.agents/teamwork/test_writer_e2e`
- **Parent Orchestrator Conversation ID**: `c09aa002-b712-468a-b21d-6d7eff93149f`

## MANDATORY INTEGRITY WARNING
DO NOT CHEAT. All tests must enforce genuine physical manipulation, zero cheat forces, real MuJoCo contact telemetry, and genuine obstacle-course completion. Do NOT weaken assertions, skip real physics checks, or hardcode passing values. A teamwork_auditor will independently verify the test suite.

## Mandatory Reading (Read Before Starting)
1. `/home/sgk/Projects/GNDM/.agents/teamwork/ORIGINAL_REQUEST.md`
2. `/home/sgk/Projects/GNDM/PROJECT.md` (Architecture, Feature Inventory F1–F11, Interface Contracts §1–§5)
3. `/home/sgk/Projects/GNDM/.agents/teamwork/teamwork_explorer_survey_3/handoff.md`

## Exclusive Write Ownership
You may ONLY create/modify:
- `/home/sgk/Projects/GNDM/TEST_INFRA.md`
- `/home/sgk/Projects/GNDM/tests/**` (all E2E test modules and runner)

(Do NOT create `TEST_READY.md` yet — `TEST_READY.md` will be published after Review/Audit gating or once the full suite is verified.)
NEVER modify `sim/`, `policies/`, `training/`, `README.md`, `thirdparty/GR00T-WholeBodyControl`, `thirdparty/unitree_ros`, or `.venv_sim`.

## Requirements
1. **Create `/home/sgk/Projects/GNDM/TEST_INFRA.md`** following the template in the Project Pattern (Test Philosophy, Feature Inventory coverage matrix F1–F11, Test Architecture using `unittest` in `.venv_sim`, Real-World Application Scenarios Tier 4, Coverage Thresholds).
2. **Design & Implement Opaque-Box 4-Tier `unittest` Suite under `/home/sgk/Projects/GNDM/tests/`**:
   - Must run in `gndm-dev` `.venv_sim` via:
     `LD_LIBRARY_PATH="" MUJOCO_GL=egl /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python -m unittest discover -s /workspace/tests -v`
     AND support filtering by tier (e.g., `tests/tier1_*.py`, `tests/tier2_*.py`, `tests/tier3_*.py`, `tests/tier4_*.py` or `tests/run_e2e.py --tier 1|2|3|4|all`).
   - **Important**: `pytest` is NOT installed in `.venv_sim` and `.venv_sim` MUST NOT be touched — use Python standard-library `unittest` + `mujoco` + `numpy` + `PIL` + `subprocess`/`json`!
   - **No internal implementation coupling**: Test against `PROJECT.md § Interface Contracts` (MJCF scenes & sites, robot collision geoms, telemetry JSON metrics, `run_soldier_course.py` CLI, `run_paintball_sim.py --headless`, `docs/assets/gifs/` & `README.md`, `git status` on `thirdparty/`).
   - **Coverage Requirements (N = 11 features)**:
     - **Tier 1 (`tests/tier1_features.py`, >= 55 checks/subtests across F1–F11, >= 5 per feature)**:
       - F1: Zero `qfrc_applied`/`xfrc_applied` static code audit + runtime rollout zero-force checks.
       - F2: Presence & `contype`/`conaffinity` checks for `left_hand_palm_col`, `right_hand_palm_col`, `left_hand_fingers_col`, `right_hand_fingers_col`, `left_foot_toe_col`, `right_foot_toe_col` in composed G1 `--rifle` XML.
       - F3: Hand-pushed door opening & crate pushing telemetry checks (`hand_door_max_force_n > 5.0`, `|q_door| > 1.0`, `qfrc_applied == 0`).
       - F4: Headless policy/telemetry runtime check (`sim/telemetry.py`, `--headless` execution).
       - F5: Kick-breach door collidable kickplate & physical latch behavior (holds under light nudge `< 15 N`, opens `|q| > 1.0 rad` under kick impact `>= 30 N`).
       - F6: `combat_obstacle_course.xml` existence & named `wp_*`, `door_hand_*`, `door_kick_*`, `movable_crate_*`, `target_plate_*` elements.
       - F7: General Soldier Policy checkpoint(s) & `mjlab` training task registration/artifacts.
       - F8: `run_soldier_course.py` & `StairPolicyRouter` mode switching (`COMBAT`, `GENERAL`).
       - F9: Process GIF files exist, valid animated GIFs (`n_frames > 5`, non-blank).
       - F10: `README.md` embeds all 5 GIFs and documents course/policy/verification.
       - F11: `thirdparty/GR00T-WholeBodyControl`, `thirdparty/unitree_ros`, `.venv_sim` unmodified + `paintball_flat`/`paintball_two_level` valid.
     - **Tier 2 (`tests/tier2_boundaries.py`, >= 55 boundary/corner checks across F1–F11)**:
       - Light touch on kick door stays shut; `--no-band` vs elastic band; zero standoff contact; invalid scene/CLI error handling; NaN/Inf QACC checks; joint limit safety; empty/corrupt telemetry detection; GIF resolution/duration bounds; etc.
     - **Tier 3 (`tests/tier3_pairwise.py`, >= 11 cross-feature pairwise integration tests)**:
       - Hand door push + combat mode transition; Foot kick + hurdle/crate traversal; Movable crate push + zero `xfrc_applied`; Combat firing + zero recoil `xfrc_applied`; Headless rollout + EGL offscreen render; Course completion + `paintball_flat` regression; etc.
     - **Tier 4 (`tests/tier4_scenarios.py`, >= 6 real-world application scenarios)**:
       - End-to-end obstacle course rollout (`run_soldier_course.py --scene combat_obstacle_course --no-band --headless`) verifying zero falls, all waypoints reached, zero `qfrc_applied`/`xfrc_applied`, non-zero hand-door & foot-door contact forces, doors opened/breached; Legacy `paintball_flat` & `paintball_two_level` regression rollouts; Full media & R5 acceptance scenario.

3. **Run the test suite once in `.venv_sim`** (`--tier 1`..`4` or `unittest discover`) to verify the test suite itself has zero syntax/import bugs (note: tests covering M1–M4 artifacts not yet finished should FAIL cleanly with assertion errors or missing-file assertions, NOT Python syntax/NameError crashes!).

Maintain `/home/sgk/Projects/GNDM/.agents/teamwork/test_writer_e2e/progress.md` (`Last visited: [timestamp]`), write `/home/sgk/Projects/GNDM/.agents/teamwork/test_writer_e2e/handoff.md`, and `send_message` to `c09aa002-b712-468a-b21d-6d7eff93149f` when complete.
