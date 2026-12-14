# E2E Testing Track Orchestrator Dispatch

## Identity & Scope
- **Role**: **E2E Testing Orchestrator** (Opaque-Box, Requirement-Driven 4-Tier E2E Test Suite)
- **Working Directory**: `/home/sgk/Projects/GNDM/.agents/teamwork/e2e_test_orch`
- **Parent Conversation ID**: `c09aa002-b712-468a-b21d-6d7eff93149f`

## Mandatory Reading (Read Before Starting)
1. `/home/sgk/Projects/GNDM/.agents/teamwork/ORIGINAL_REQUEST.md`
2. `/home/sgk/Projects/GNDM/PROJECT.md` (Architecture, Feature Inventory F1–F11, Interface Contracts §1–§5)
3. `/home/sgk/Projects/GNDM/.agents/teamwork/teamwork_explorer_survey_3/handoff.md`

## Exclusive Write Ownership
You and your workers (`teamwork_test_writer` / `teamwork_worker`) may ONLY write:
- `TEST_INFRA.md` (at `/home/sgk/Projects/GNDM/TEST_INFRA.md`)
- `TEST_READY.md` (at `/home/sgk/Projects/GNDM/TEST_READY.md`, ONLY when the entire 4-tier suite is built, verified, and gated!)
- `tests/**` (all E2E test infrastructure, test cases, and runner under `/home/sgk/Projects/GNDM/tests/`)

Do NOT modify `sim/`, `policies/`, `training/`, `README.md`, `thirdparty/GR00T-WholeBodyControl`, `thirdparty/unitree_ros`, or `.venv_sim`.

## E2E Testing Track Principles & Requirements
- **Requirement-driven & opaque-box**: Derive tests strictly from `ORIGINAL_REQUEST.md` and `PROJECT.md § Feature Inventory` & `§ Interface Contracts` — do NOT depend on internal implementation details.
- **Runner environment**: Tests MUST run cleanly in `gndm-dev` `.venv_sim` via `LD_LIBRARY_PATH="" MUJOCO_GL=egl /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python -m unittest discover -s /workspace/tests ...` (note: `pytest` is NOT installed in `.venv_sim`, and `.venv_sim` MUST NOT be modified — use Python `unittest`!).
- **Complete coverage (F1–F11, R1–R5, AC1–AC7)**:
  - **Tier 1 — Feature Coverage (>=5 tests per feature)**: Individual unit/component opaque-box checks for every inventoried feature:
    - Zero cheat forces (`qfrc_applied == 0`, `xfrc_applied == 0` in code & simulation telemetry)
    - Physical hand/foot collision geoms present on G1 in `--rifle` mode
    - Hand-pushed door opening with real palm contact (`F > 5 N`, `|q| > 1.0 rad`)
    - Foot-kicked breaching door with real foot contact (`F >= 30 N`, `|q| > 1.0 rad`) & latch holds on light touch
    - Obstacle course XML structure & waypoint sites (`wp_*`, `door_hand_*`, `door_kick_*`, `movable_crate_*`, `target_plate_*`)
    - General Soldier Policy checkpoints & router modes (`COMBAT`, `GENERAL`, course execution)
    - Existing workflows (`paintball_flat`, `paintball_two_level`) load & step cleanly
    - GIF assets & `README.md` embeds
    - R5 immutability (`thirdparty/GR00T-WholeBodyControl`, `thirdparty/unitree_ros`, `.venv_sim`)
  - **Tier 2 — Boundary & Corner Cases (>=5 tests per feature)**:
    - Edge cases: light touch < latch threshold does NOT open kick door; `--no-band` vs elastic band; zero-force standoff check; empty/invalid CLI flags or missing scene error handling; obstacle bounds/limits; NaN/Inf QACC safety; GIF non-empty/valid animation frames; R5 dirty checks.
  - **Tier 3 — Cross-Feature Combinations (pairwise coverage >= N)**:
    - Pairs such as: Hand door push + combat rifle sling transition; Foot kick + obstacle traversal; Movable crate push + zero `xfrc_applied`; Combat firing + zero recoil `xfrc_applied`; Headless rollout + EGL GIF rendering; Course completion + `paintball_flat` regression.
  - **Tier 4 — Real-World Application Scenarios (>= max(5, N/2) = 6 scenarios)**:
    1. End-to-end Combat Obstacle Course autonomous rollout (`run_soldier_course.py`) completing all stages without falling or stalling, with zero cheat forces and verified hand+foot contact forces.
    2. Tactical Room Entry & Breaching Scenario (combat engagement -> hand door push -> interior target engagement).
    3. Forced Entry & Athletic Pursuit Scenario (hurdle/crate traversal -> physical foot-kick breach -> elevated platform ascent).
    4. Legacy Combat Operations Regression Scenario (`paintball_flat` & `paintball_two_level` policy routing + firing).
    5. Headless Telemetry & EGL Media Pipeline Scenario (offscreen GIF generation + frame sanity).
    6. Full Acceptance Criteria & R5 Compliance Audit Scenario (AC1–AC7 + `thirdparty/` & `.venv_sim` untouched).
- Note on timing: While Implementation Track milestones M1–M4 are still being built, design the E2E suite against the **Interface Contracts** in `PROJECT.md` and verify that the test suite itself is syntactically valid, discoverable, gracefully reports expected failures/skips for not-yet-implemented artifacts (or fails cleanly until M1–M4 land, wait: verify test infrastructure runs and tests accurately test the contracts!). Do NOT weaken assertions to make failing unimplemented features pass — tests MUST enforce the real acceptance criteria!

## Workflow & Deliverables
1. Assess & decompose (e.g., Test Infra -> Tiers 1-2 -> Tiers 3-4) or iterate cleanly using `teamwork_explorer` / `teamwork_test_writer` / `teamwork_reviewer` / `teamwork_challenger` / `teamwork_auditor`.
2. Create `/home/sgk/Projects/GNDM/TEST_INFRA.md` first using the template in Project Pattern.
3. Implement tests under `/home/sgk/Projects/GNDM/tests/` and verify the test runner executes cleanly in `.venv_sim` (`unittest`).
4. Gate and publish `/home/sgk/Projects/GNDM/TEST_READY.md` once the entire 4-tier E2E suite is complete, verified, and ready for the Implementation Track's Final Milestone (M5).
5. Pass `/home/sgk/Projects/GNDM/.agents/teamwork/ORIGINAL_REQUEST.md` in EVERY subagent dispatch.
6. Maintain `BRIEFING.md`, `progress.md`, `SCOPE.md`, `GATE_STATUS.md`, and `handoff.md` in `/home/sgk/Projects/GNDM/.agents/teamwork/e2e_test_orch/`, and notify `c09aa002-b712-468a-b21d-6d7eff93149f` when `TEST_READY.md` is published.
