# BRIEFING — 2026-12-14T17:13:24Z

## Mission
Investigate `policies/`, `training/`, `mjlab` config/scripts/tasks/rewards, checkpoints, existing combat/locomotion/WBC workflows, and the `gndm-dev` Docker environment (`.venv_sim`, `.venv_train`, GPU, EGL) in `/home/sgk/Projects/GNDM` (read-only).

## 🔒 My Identity
- Archetype: explorer
- Roles: Codebase Explorer
- Working directory: /home/sgk/Projects/GNDM/.agents/teamwork/teamwork_explorer_survey_2
- Original parent: c09aa002-b712-48ce-956f-9480cc7089f3
- Milestone: Initial Codebase & Environment Survey

## 🔒 Key Constraints
- Read-only investigation ONLY — do NOT implement or modify any source files or tests
- NEVER modify `thirdparty/GR00T-WholeBodyControl`, `thirdparty/unitree_ros`, or `.venv_sim`
- Update `progress.md` with `Last visited: [timestamp]` at each meaningful step
- Write final evidence-backed report to `handoff.md` and notify `c09aa002-b712-48ce-956f-9480cc7089f3` (and note caller `c09aa002-b712-468a-b21d-6d7eff93149f` if needed)

## Current Parent
- Conversation ID: c09aa002-b712-48ce-956f-9480cc7089f3
- Updated: 2026-12-14T17:13:24Z

## Investigation State
- **Explored paths**: `justfile`, `docker-compose.yml`, `docker/Dockerfile`, `README.md`, `policies/stair_policy_router.py`, `policies/offhand_manipulator.py`, `policies/checkpoints/**`, `training/README.md`, `training/gndm_train/**`, `training/scripts/**`, `training/logs/**`, `sim/configs/**`, `sim/runners/run_paintball_sim.py`, `sim/runners/gameplay_viewer.py`, `sim/runners/run_rifle_zmq_controller.py`, `sim/runners/run_gr00t_arrow_control.py`, `sim/mjcf/generate_scenes.py`, `sim/sensors/head_rgbd.py`, `sim/sensors/lidar_3d.py`, `scripts/dev.sh`, `scripts/fetch_stair_policy.py`, `thirdparty/GR00T-WholeBodyControl/.../g1_29dof_with_hand.xml`, `gndm-dev` container (`.venv_sim`, `.venv_train`, GPU, EGL).
- **Key findings**:
  1. **Cheat forces found**: `policies/offhand_manipulator.py` applies `mj_data.qfrc_applied[door.dof_adr]` (lines 745, 749, 772) for door opening (with 8–10 cm hand standoff) and `mj_data.xfrc_applied[crate.body_id, 0:2]` (lines 681–684) for crate pushing. Also `sim/runners/run_paintball_sim.py:970-979` uses `xfrc_applied` on `m4a1_rifle` and `torso_link` for shooting recoil, and `thirdparty/.../base_sim.py:412-414` uses `xfrc_applied` for the virtual `elastic_band` unless `--no-band` or `9` disables it.
  2. **Hand collision disabled in `--rifle` mode**: `sim/runners/run_paintball_sim.py:316-345` sets `contype="0" conaffinity="0"` on Dex3 palms/fingers AND on the 5-finger Inspire visual meshes, and `generate_scenes.py:449-466` disables collision on door kickplates/handles. Feet (`g1_29dof_with_hand.xml:141,202`) have box sole collision geoms (`0.085 x 0.03 x 0.005` m).
  3. **Existing ONNX policies & mjlab training**: 3 checkpoints in `policies/checkpoints/` (`gndm_unified` 292->12, `gndm_athletic` 286->29, `g1_rough_isaaclab` 310->37). 4 `mjlab` tasks registered (`GNDM-Paintball-Decoupled-G1-v0`, `GNDM-Paintball-Rough-G1-v0`, `GNDM-Athletic-G1-v0`, `GNDM-Hurdle-G1-v0`).
  4. **Docker `gndm-dev` verified**: Running (`Up 14 hours`), RTX 5070 Laptop GPU (8151 MiB VRAM), EGL offscreen rendering works in both `.venv_sim` and `.venv_train` when `LD_LIBRARY_PATH="" MUJOCO_GL=egl` is set (required because `/opt/TensorRT/lib` in default `LD_LIBRARY_PATH` breaks `nvidia-smi` with GLIBC_PRIVATE symbol lookup error).
- **Unexplored areas**: `sim/runners/pose_rifle_stance.py`, `sim/mjcf/build_g1_rifle_pose.py`, `sim/mjcf/view_scene.py`, `sim/runners/gameplay_viewer.py` lines 251–1261 (HUD/input details), `thirdparty/` internal `gear_sonic` / `decoupled_wbc` source details.

## Key Decisions Made
- Completed full read-only survey of `policies/`, `training/`, `sim/` configs/runners/scenes, and `gndm-dev` environment; ready to deliver `handoff.md`.

## Artifact Index
- `/home/sgk/Projects/GNDM/.agents/teamwork/teamwork_explorer_survey_2/BRIEFING.md` — Persistent working memory
- `/home/sgk/Projects/GNDM/.agents/teamwork/teamwork_explorer_survey_2/progress.md` — Liveness heartbeat
- `/home/sgk/Projects/GNDM/.agents/teamwork/teamwork_explorer_survey_2/handoff.md` — Complete 5-component survey report
