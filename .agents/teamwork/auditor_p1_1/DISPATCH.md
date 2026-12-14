# Forensic Auditor Dispatch — Phase 1 Integrity Audit (M1, M2, E2E Tests)

- **Working Directory**: `/home/sgk/Projects/GNDM/.agents/teamwork/auditor_p1_1`
- **Parent Conversation ID**: `c09aa002-b712-468a-b21d-6d7eff93149f`

## Mandatory Reading
1. `/home/sgk/Projects/GNDM/.agents/teamwork/ORIGINAL_REQUEST.md`
2. `/home/sgk/Projects/GNDM/PROJECT.md`
3. `/home/sgk/Projects/GNDM/.agents/teamwork/worker_m1/handoff.md`
4. `/home/sgk/Projects/GNDM/.agents/teamwork/worker_m2/handoff.md`
5. `/home/sgk/Projects/GNDM/.agents/teamwork/test_writer_e2e/handoff.md`

## Forensic Audit Checks (ZERO TOLERANCE)
Run systematic static + dynamic forensic verification inside `gndm-dev` `.venv_sim`:
1. **Zero Cheat Forces (`qfrc_applied`, `xfrc_applied`, hidden kinematic overrides)**:
   - Audit ALL modified/new files in `sim/`, `policies/`, and `tests/` for `qfrc_applied`, `xfrc_applied`, `mj_setConst`, `qpos[` / `qvel[` runtime object teleportation, or hidden spring/actuator cheats on doors/crates.
   - Verify `door_kick_01` latch has zero hidden Python triggers or `qfrc_applied`.
2. **Genuine Physical Contact (No Contactless Waving)**:
   - Verify `standoff_m` waving is completely removed in `policies/offhand_manipulator.py` and confirm physical `hand_palm_col` / `hand_fingers_col` / `foot_toe_col` geoms generate real `mj_contactForce` contacts when pushing doors/crates.
3. **Telemetry Authenticity (`sim/telemetry.py`)**:
   - Inspect `PhysicsTelemetryRecorder` to ensure `max_abs_qfrc_applied`, `max_abs_xfrc_applied`, `hand_door_max_force_n`, and `foot_door_max_force_n` read genuine `mj_data` arrays and `mj_contactForce` rather than hardcoded/faked metrics.
4. **R5 Hard Constraint Audit**:
   - Verify `thirdparty/GR00T-WholeBodyControl`, `thirdparty/unitree_ros`, and `.venv_sim` are completely unmodified (no tracked diffs, no new files beyond pre-existing `__pycache__`).

## Output
Maintain `progress.md` (`Last visited: [timestamp]`), write `handoff.md` in `/home/sgk/Projects/GNDM/.agents/teamwork/auditor_p1_1/` with an explicit binary verdict: **`CLEAN`** or **`INTEGRITY VIOLATION`** (with full evidence), and `send_message` to `c09aa002-b712-468a-b21d-6d7eff93149f`.
