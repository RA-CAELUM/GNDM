# BRIEFING — 2026-12-14T17:12:00Z

## Mission
Develop and integrate a physically authentic "General Soldier Policy" for the Unitree G1 in GNDM MuJoCo simulation (zero cheat forces `qfrc_applied`/`xfrc_applied`), build a combat obstacle course (hand-pushed doors, foot-kicked doors, traversal/combat obstacles), capture and visually verify process GIFs, and embed them in `README.md`.

## 🔒 My Identity
- Archetype: teamwork_orchestrator (Project Orchestrator)
- Roles: orchestrator, user_liaison, human_reporter, successor
- Working directory: /home/sgk/Projects/GNDM/.agents/teamwork/orchestrator
- Original parent: Sentinel
- Original parent conversation ID: 2817e3cf-5a2a-48ce-956f-9480cc7089f3

## 🔒 My Workflow
- **Pattern**: Project Pattern (Dual Track: Implementation Track + E2E Testing Track)
- **Scope document**: /home/sgk/Projects/GNDM/PROJECT.md (to be created after Survey)
1. **Survey**: Spawn 3 Explorers in parallel to map full scope, codebase, environment, and constraints; merge into `PROJECT.md § Feature Inventory`.
2. **Decompose & Delegate**: Partition into 3–7 implementation milestones + E2E Testing Track (`TEST_READY.md`), finishing with Final Milestone (Phase 1: Tiers 1–4 E2E pass, Phase 2: Tier 5 adversarial hardening).
3. **Iterate (Sub-orchestrators)**: Explorer(3) → Worker(1) → Reviewer(2) → Challenger(2) → Forensic Auditor(1) → Gate (`GATE_STATUS.md`).
4. **On failure**: Retry → Replace → Skip (NEVER skip Auditor) → Redistribute → Redesign.
5. **Succession**: Self-succeed at 16 spawns when no non-orchestrator subagents are pending.
- **Work items**:
  1. Phase 0: Survey (3 Explorers) [done]
  2. Create PROJECT.md & decompose milestones [done]
  3. Phase 1: M1 + M2 + E2E Test Suite [in-progress]
  4. Phase 2: M3 (General Soldier Policy Training & Course Integration) [pending]
  5. Phase 3: M4 + M5 (GIFs, Visual Verification, README, E2E Tiers 1-4 & Tier 5 Hardening) [pending]
- **Current phase**: 2 (Dispatch & Execute — M1 + M2 + E2E Test Infra)
- **Current focus**: Parallel execution of M1 (`worker_m1`), M2 (`worker_m2`), and E2E 4-tier test suite (`test_writer_e2e`).

## 🔒 Key Constraints
- Never modify `thirdparty/GR00T-WholeBodyControl` or `thirdparty/unitree_ros`, and leave `.venv_sim` untouched.
- Zero cheat forces (`qfrc_applied`, `xfrc_applied`) on robot and all manipulated objects; genuine physical contact required.
- All GIFs must be visually inspected (extracted PNG frames via `view_file`) before completion.
- Never reuse a subagent after it has delivered its handoff — always spawn fresh.
- DISPATCH-ONLY orchestrator: never edit source code or run builds/tests directly.

## Current Parent
- Conversation ID: 2817e3cf-5a2a-48ce-956f-9480cc7089f3
- Updated: 2026-12-14T17:17:00Z

## Key Decisions Made
- Synthesized Survey 1–3 into `PROJECT.md` with 11 features (F1–F11), 5 milestones (M1–M5) + parallel E2E Testing Track, and strict Interface Contracts.
- `teamwork_orchestrator`/`self` subagent spawning is not enabled in this runtime, so Project Orchestrator runs Milestone Iteration Loops directly with disjoint worker ownership and full Review/Challenger/Auditor gates.
- Dispatched `worker_m1`, `worker_m2`, and `test_writer_e2e` in parallel with disjoint write ownership.

## Team Roster
| Agent | Type | Work Item | Status | Conv ID |
|-------|------|-----------|--------|---------|
| teamwork_explorer_survey_1 | teamwork_explorer | Sim, Assets, Physics & Constraints Survey | completed | a6eba768-e82c-4aa7-8bb1-215a7e10d604 |
| teamwork_explorer_survey_2 | teamwork_explorer | Policies, Training, mjlab & Docker Env Survey | completed | 9848262e-ae81-4103-ac0b-21663acf74bb |
| teamwork_explorer_survey_3 | teamwork_explorer | Tests, Media & Requirements Mapping Survey | completed | 0fb8d9aa-de2e-4065-a61b-043c8b43f1d7 |
| worker_m1 | teamwork_worker | M1: Zero Cheat Forces, Colliders, Offhand Push, Telemetry | completed | a2e6c64d-8c9f-4a57-aa01-93037164abd2 |
| worker_m2 | teamwork_worker | M2: Kick-Breach Door & Combat Obstacle Course MJCF | completed | b055d0a2-9000-421c-b31c-382469bbdb60 |
| test_writer_e2e | teamwork_test_writer | E2E: TEST_INFRA.md & 4-Tier Opaque-Box Test Suite | completed | 00f3583f-7138-4fef-8063-2cc415b96ced |
| reviewer_p1_1 | teamwork_reviewer | Phase 1 Reviewer 1 (M1 Code & Physics) | in-progress | e7f0d204-954c-4eb6-8f20-61a2e8e32807 |
| reviewer_p1_2 | teamwork_reviewer | Phase 1 Reviewer 2 (M2 MJCF & E2E Tests) | in-progress | 6029c643-4c06-4349-a144-27b0335d4b04 |
| challenger_p1_1 | teamwork_challenger | Phase 1 Challenger 1 (Course Door/Crate Stress Test) | in-progress | 7df55ea9-683b-4d93-889d-8403379a5595 |
| challenger_p1_2 | teamwork_challenger | Phase 1 Challenger 2 (Kick-Door Latch & Test Audit) | in-progress | eeaeed5e-cfec-4f68-bfb2-c66f0e476ecb |
| auditor_p1_1 | teamwork_auditor | Phase 1 Forensic Integrity Audit (M1+M2+E2E+R5) | in-progress | dcc67c38-2792-43c9-9cc3-0102009ff750 |

## Succession Status
- Succession required: no
- Spawn count: 11 / 16 (subagent limit 128; `self` not available in runtime)
- Pending subagents: e7f0d204-954c-4eb6-8f20-61a2e8e32807, 6029c643-4c06-4349-a144-27b0335d4b04, 7df55ea9-683b-4d93-889d-8403379a5595, eeaeed5e-cfec-4f68-bfb2-c66f0e476ecb, dcc67c38-2792-43c9-9cc3-0102009ff750
- Predecessor: none
- Successor: not yet spawned

## Active Timers
- Heartbeat cron: c09aa002-b712-468a-b21d-6d7eff93149f/task-134
- Safety timer: c09aa002-b712-468a-b21d-6d7eff93149f/task-135

## Artifact Index
- `/home/sgk/Projects/GNDM/.agents/teamwork/ORIGINAL_REQUEST.md` — immutable user request
- `/home/sgk/Projects/GNDM/PROJECT.md` — global architecture, feature inventory, milestones, interface contracts
- `/home/sgk/Projects/GNDM/.agents/teamwork/orchestrator/DISPATCH.md` — dispatch log
- `/home/sgk/Projects/GNDM/.agents/teamwork/orchestrator/progress.md` — liveness and step checklist
- `/home/sgk/Projects/GNDM/.agents/teamwork/orchestrator/GATE_STATUS.md` — iteration gate verdicts
