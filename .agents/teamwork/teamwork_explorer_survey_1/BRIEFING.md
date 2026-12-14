# BRIEFING — 2026-12-14T17:16:30Z

## Mission
Read-only survey of `/home/sgk/Projects/GNDM` covering repo structure, `sim/` scripts, MuJoCo XML scene/robot models (G1 collision geoms, doors/obstacles), all `qfrc_applied`/`xfrc_applied`/cheat forces, and git status of `thirdparty/` and `.venv_sim`.

## 🔒 My Identity
- Archetype: Explorer (teamwork_explorer_survey_1)
- Roles: Codebase Explorer, Synthesis
- Working directory: /home/sgk/Projects/GNDM/.agents/teamwork/teamwork_explorer_survey_1
- Original parent: c09aa002-b712-468a-b21d-6d7eff93149f
- Milestone: Initial Survey

## 🔒 Key Constraints
- Read-only investigation ONLY. Do NOT modify any source files, tests, `thirdparty/GR00T-WholeBodyControl`, `thirdparty/unitree_ros`, or `.venv_sim`.
- Update `progress.md` with `Last visited: [timestamp]` at each meaningful step.
- Write complete evidence-backed report to `handoff.md`.

## Current Parent
- Conversation ID: c09aa002-b712-468a-b21d-6d7eff93149f (note: DISPATCH.md mentions c09aa002-b712-48ce-956f-9480cc7089f3)
- Updated: 2026-12-14T17:16:30Z

## Investigation State
- **Explored paths**: Top-level layout, `README.md`, `justfile`, `.gitignore`, `docker-compose.yml`, `scripts/`, `sim/` (`runners/`, `mjcf/`, `sensors/`, `configs/`), `policies/` (`offhand_manipulator.py`, `stair_policy_router.py`), `training/` (`g1_athletic_env_cfg.py`, `g1_paintball_env_cfg.py`, `tactical_events.py`, `rifle_aim_command.py`), `thirdparty/GR00T-WholeBodyControl` (`g1_29dof_with_hand.xml`, `base_sim.py`), `thirdparty/unitree_ros` (`g1_29dof_rev_1_0_with_inspire_hand_DFQ.urdf`), `.venv_train` (`mjlab` `g1.xml` & `g1_constants.py`).
- **Key findings**:
  1. Cheat forces exist in `policies/offhand_manipulator.py` (`xfrc_applied` on `movable_crate` at L681-684; `qfrc_applied` on `door` hinge at L745-772) and `sim/runners/run_paintball_sim.py` (`xfrc_applied` on `m4a1_rifle`/`torso_link` recoil at L970-979), plus `base_sim.py:412` (`elastic_band` when enabled).
  2. `--rifle` mode (`run_paintball_sim.py:310-345`) disables all Dex3 hand/palm collisions and adds Inspire meshes with `contype="0" conaffinity="0"`, leaving zero hand collision geometry.
  3. `thirdparty/GR00T-WholeBodyControl` and `thirdparty/unitree_ros` have zero tracked diffs; `.venv_sim` is untouched.
- **Unexplored areas**: Runtime execution / simulation rollout (out of scope for static survey).

## Key Decisions Made
- Completed survey and documented all exact file paths, line numbers, XML properties, and proposed architectural fixes in `handoff.md`.

## Artifact Index
- `/home/sgk/Projects/GNDM/.agents/teamwork/teamwork_explorer_survey_1/DISPATCH.md` — task assignment
- `/home/sgk/Projects/GNDM/.agents/teamwork/teamwork_explorer_survey_1/progress.md` — liveness heartbeat
- `/home/sgk/Projects/GNDM/.agents/teamwork/teamwork_explorer_survey_1/handoff.md` — complete 5-component survey report
