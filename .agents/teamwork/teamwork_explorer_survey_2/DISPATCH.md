# Task Assignment — Survey Explorer 2 (Policies, Training, mjlab & Docker Env)

## Objective
Read `/home/sgk/Projects/GNDM/.agents/teamwork/ORIGINAL_REQUEST.md` and thoroughly investigate the `/home/sgk/Projects/GNDM` repository and execution environment focusing on:
1. `policies/` and `training/` directories: all existing policies, controllers, architectures, observation/action spaces, checkpoints, reward functions, task definitions, and `mjlab` configuration/scripts.
2. Docker container `gndm-dev` and Python environments (`.venv_sim`, `.venv_train`): inspect how commands are run inside `gndm-dev` (or host vs container), GPU availability (RTX 5070 8 GiB VRAM), installed packages (`mujoco`, `mjlab`, `torch`, etc.), and offscreen EGL rendering support. Note: Do NOT modify `.venv_sim`, `thirdparty/GR00T-WholeBodyControl`, or `thirdparty/unitree_ros`.
3. Existing combat operations, locomotion/WBC behaviors, and evaluation workflows in the repo (so we know what must run without regression and what can be built upon or trained for the General Soldier Policy).

## Output
Write a comprehensive, evidence-backed report (with exact file paths, line numbers, config keys, CLI commands, and environment check outputs) to `/home/sgk/Projects/GNDM/.agents/teamwork/teamwork_explorer_survey_2/handoff.md`.
Maintain `/home/sgk/Projects/GNDM/.agents/teamwork/teamwork_explorer_survey_2/progress.md` with `Last visited: [timestamp]`.
Send a concise completion message back to `c09aa002-b712-48ce-956f-9480cc7089f3` referencing your `handoff.md`.
