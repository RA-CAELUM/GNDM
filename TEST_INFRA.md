# GNDM E2E Test Infrastructure (`TEST_INFRA.md`)

## 1. Test Philosophy & Integrity Rules

This test suite is an **opaque-box, requirement-driven 4-tier E2E verification suite** written against `PROJECT.md` (Features `F1–F11`, Interface Contracts `§1–§5`) and `ORIGINAL_REQUEST.md` (Requirements `R1–R5`, Acceptance Criteria `AC1–AC7`).

### Core Integrity Invariants (Zero Cheating)
1. **Zero Cheat Forces (`R1`, `AC1`)**: Every static check and every MuJoCo runtime rollout enforces `qfrc_applied == 0.0` and `xfrc_applied == 0.0` on **every** DOF and **every** body (robot torso, rifle, pelvis, doors, movable crates, and obstacles). Autonomous and evaluation runs must use `--no-band` so the virtual elastic band never injects pelvis forces.
2. **Real Physical Limb & Actuator Contact (`R1`, `AC2`, `AC3`)**: Hand-pushed door opening, movable crate pushing, and foot-kicked door breaching are verified via real MuJoCo `mj_contactForce` readings on G1's collision geoms (`left_hand_palm_col`, `right_hand_palm_col`, `left_hand_*_col`, `right_hand_*_col`, `left_foot_toe_col`, `right_foot_toe_col`) — never via contactless waving (`standoff_m`) or external wrenches.
3. **Genuine Kick-Door Detent Physics (`F5`, `AC3`)**: The foot-kicked breaching door must resist light contact nudges (`< 15 N` keeps `|q_hinge| < 0.25 rad`) and breach open (`|q_hinge| >= 1.0 rad`) solely under genuine high-force physical impact (`>= 30 N`) with zero `qfrc_applied`/`xfrc_applied`.
4. **Independent Verification**: Tests inspect compiled MuJoCo models (`MjModel`/`MjData`), run isolated CLI subprocesses (`run_soldier_course.py`, `run_paintball_sim.py`, `generate_scenes.py`, `capture_gifs.py`), and never trust self-reported telemetry without independent structural/physics checks.
5. **Hard Repository Constraint (`R5`, `AC7`)**: Automated tests verify that `thirdparty/GR00T-WholeBodyControl`, `thirdparty/unitree_ros`, and `.venv_sim` remain completely unmodified.

---

## 2. Execution Environment & Runner Commands

All tests use Python standard-library `unittest` (note: `pytest` is intentionally NOT installed in `.venv_sim`) plus `mujoco`, `numpy`, `PIL`, `yaml`, `onnxruntime`, `subprocess`, and `json`.

### Run Full Suite (`unittest` discovery in `gndm-dev` `.venv_sim`)
```bash
docker exec gndm-dev bash -c 'LD_LIBRARY_PATH="" MUJOCO_GL=egl /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python -m unittest discover -s /workspace/tests -v'
```

### Run via Tiered Runner (`tests/run_e2e.py`)
```bash
# Run all tiers
docker exec gndm-dev bash -c 'LD_LIBRARY_PATH="" MUJOCO_GL=egl /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python /workspace/tests/run_e2e.py --tier all -v'

# Filter by individual tier (1, 2, 3, or 4)
docker exec gndm-dev bash -c 'LD_LIBRARY_PATH="" MUJOCO_GL=egl /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python /workspace/tests/run_e2e.py --tier 1 -v'
docker exec gndm-dev bash -c 'LD_LIBRARY_PATH="" MUJOCO_GL=egl /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python /workspace/tests/run_e2e.py --tier 2 -v'
docker exec gndm-dev bash -c 'LD_LIBRARY_PATH="" MUJOCO_GL=egl /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python /workspace/tests/run_e2e.py --tier 3 -v'
docker exec gndm-dev bash -c 'LD_LIBRARY_PATH="" MUJOCO_GL=egl /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python /workspace/tests/run_e2e.py --tier 4 -v'
```

### Direct `unittest` Module Filtering
```bash
docker exec gndm-dev bash -c 'LD_LIBRARY_PATH="" MUJOCO_GL=egl /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python -m unittest tests/test_tier1_features.py -v'
```

---

## 3. 4-Tier Architecture & Coverage Matrix (`F1–F11`)

| Tier | Module | Scope & Purpose | Minimum Required | Implemented |
|------|--------|-----------------|------------------|-------------|
| **Tier 1** | `tests/test_tier1_features.py` | Feature behavior & contract checks (`>= 5` checks per feature `F1–F11`) | >= 55 tests | 66 tests (6 per feature) |
| **Tier 2** | `tests/test_tier2_boundaries.py` | Boundary, edge-case, error-path, and physical threshold checks across `F1–F11` | >= 55 tests | 56 tests (5–6 per feature) |
| **Tier 3** | `tests/test_tier3_pairwise.py` | Cross-feature pairwise integration tests (physics + router + EGL + telemetry + CLI) | >= 11 tests | 12 tests |
| **Tier 4** | `tests/test_tier4_scenarios.py` | Real-world E2E scenarios (full course completion, legacy regressions, physical door checks, GIF/README, R5) | >= 6 scenarios | 6 scenarios |
| **Total** | `tests/` | Complete 4-tier opaque-box E2E suite | >= 127 tests | **140 tests** |

### Feature Coverage Matrix (`F1–F11`)

| Feature | Description | Tier 1 | Tier 2 | Tier 3 | Tier 4 |
|---------|-------------|--------|--------|--------|--------|
| **F1** | Zero Cheat Forces Enforcement (`qfrc_applied == 0`, `xfrc_applied == 0`, `--no-band`, no standoff) | `test_f1_01..06` | `test_f1_b1..b5` | `p01, p04, p07, p12` | `s01, s02, s03, s04` |
| **F2** | Physical Hand & Foot Collision Geometry (`*_palm_col`, `*_fingers_col`/`*_col`, `*_foot_toe_col`) | `test_f2_01..06` | `test_f2_b1..b5` | `p01, p02, p03` | `s04` |
| **F3** | Physical Hand-Pushed Door & Crate Manipulation (real palm contact `> 5 N`, `|q| >= 1.0 rad`) | `test_f3_01..06` | `test_f3_b1..b5` | `p02, p04, p10` | `s01, s04` |
| **F4** | Unified Headless Policy/Telemetry Runtime (`sim/telemetry.py`, `--headless` decoupled) | `test_f4_01..06` | `test_f4_b1..b5` | `p05, p08, p10` | `s01, s02, s03` |
| **F5** | Physical Kick-Breach Door & Collidable Assets (`door_kick_*`, `<15 N` hold, `>=30 N` breach) | `test_f5_01..06` | `test_f5_b1..b6` | `p03` | `s01, s04` |
| **F6** | Combat Obstacle Course MJCF (`combat_obstacle_course.xml`, `wp_*`, obstacles, targets) | `test_f6_01..06` | `test_f6_b1..b5` | `p05, p09` | `s01, s04` |
| **F7** | General Soldier Policy Training & Checkpoints (`mjlab` tasks, ONNX checkpoints, logs) | `test_f7_01..06` | `test_f7_b1..b5` | `p06` | `s01` |
| **F8** | General Soldier Policy Integration & Course Runner (`run_soldier_course.py`, `StairPolicyRouter`) | `test_f8_01..06` | `test_f8_b1..b5` | `p06, p07, p10` | `s01` |
| **F9** | Process GIF Capture Pipeline & Visual Assets (`capture_gifs.py`, 5 valid animated GIFs) | `test_f9_01..06` | `test_f9_b1..b5` | `p08, p11` | `s05` |
| **F10** | README Documentation & Embedded GIFs (`README.md` embeds all 5 GIFs + course/cheat-free docs) | `test_f10_01..06` | `test_f10_b1..b5` | `p11` | `s05` |
| **F11** | E2E Verification, Legacy Regression & R5 Compliance (`thirdparty/*`, `.venv_sim`, `paintball_*`) | `test_f11_01..06` | `test_f11_b1..b5` | `p09, p12` | `s02, s03, s06` |

---

## 4. Real-World Application Scenarios (Tier 4)

1. **`test_s01_full_combat_obstacle_course_autonomous_completion`**: Runs `sim/runners/run_soldier_course.py --scene combat_obstacle_course --no-band --headless --telemetry-out <json>` and verifies exit code `0`, `completed == True`, `fell == False`, `min_pelvis_z_m >= 0.45`, zero `qfrc_applied`/`xfrc_applied`, non-zero hand-door (`>= 5.0 N`) and foot-door (`>= 30.0 N`) contact forces, both doors opened `>= 1.0 rad`, all 7 waypoints reached, `shots_fired >= 1`, `targets_hit >= 1`, and `duration_s > 2.0`.
2. **`test_s02_legacy_paintball_flat_headless_regression`**: Verifies `paintball_flat.xml` loads with composed G1 `--rifle` and steps headlessly (`--no-band`) with zero NaNs, zero cheat forces, and stable pelvis height.
3. **`test_s03_legacy_paintball_two_level_stairs_and_ramp_regression`**: Verifies `paintball_two_level.xml` at `stairs` and `ramp` spawns loads with `StairPolicyRouter` and steps headlessly (`--no-band`) with zero NaNs and zero cheat forces.
4. **`test_s04_physical_door_breach_and_push_physics_verification`**: Independently verifies `door_hand_*` and `door_kick_*` inside `combat_obstacle_course.xml` using direct MuJoCo physical contact probes (light nudge holds kick door shut; `>= 30 N` kick breaches it; palm contact opens hand door; zero `qfrc_applied`/`xfrc_applied`).
5. **`test_s05_media_gifs_and_readme_acceptance`**: Validates all 5 required GIFs in `docs/assets/gifs/` (`training_progression.gif`, `obstacle_course_full.gif`, `hand_door_push.gif`, `foot_door_kick.gif`, `combat_operations.gif`) for format, resolution, frame count, non-blank RGB content, inter-frame motion, and `README.md` embedding.
6. **`test_s06_r5_repository_and_venv_immutability_acceptance`**: Audits `git status` on `thirdparty/GR00T-WholeBodyControl` and `thirdparty/unitree_ros`, `.venv_sim` package immutability, and `justfile` recipe integrity.

---

## 5. Pass / Release Thresholds

- **Syntax & Discovery**: 100% of test modules must import and execute cleanly via `python -m unittest discover -s /workspace/tests -v` inside `gndm-dev` `.venv_sim` without `SyntaxError`, `ImportError`, or `NameError`.
- **Final Release Gate (M5)**: **100% pass rate (140/140)** across Tiers 1–4, with zero skipped integrity checks and zero modifications to `thirdparty/` or `.venv_sim`.
