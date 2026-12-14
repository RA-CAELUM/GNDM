# Challenger Dispatch — Phase 1 Challenger 1 (Empirical M1 Cross-Scene & Contact Stress Test)

- **Working Directory**: `/home/sgk/Projects/GNDM/.agents/teamwork/challenger_p1_1`
- **Parent Conversation ID**: `c09aa002-b712-468a-b21d-6d7eff93149f`

## Mandatory Reading
1. `/home/sgk/Projects/GNDM/.agents/teamwork/ORIGINAL_REQUEST.md`
2. `/home/sgk/Projects/GNDM/PROJECT.md`
3. `/home/sgk/Projects/GNDM/.agents/teamwork/worker_m1/handoff.md`
4. `/home/sgk/Projects/GNDM/.agents/teamwork/worker_m2/handoff.md`

## Challenge Scope
Empirically stress-test M1 + M2 integration inside `gndm-dev` `.venv_sim`:
1. Write & run an adversarial verification script (in `/tmp` inside container, do NOT leave scratch files in repo!) testing G1 in `combat_obstacle_course.xml` approaching `door_hand_01` (both COMBAT and GENERAL modes) and `movable_crate_course_01`:
   - Does G1 physically push `door_hand_01` open (`|q| > 1.0 rad`) with real palm contact (`hand_door_max_force_n > 5.0 N`), zero falls, and `0.0` `qfrc_applied`/`xfrc_applied`?
   - Does G1 physically push `movable_crate_course_01` with real palm contact and zero `xfrc_applied`?
   - Does firing `BulletSystem` shots + recoil kick keep `xfrc_applied == 0.0`?
   - Are there any large unintended self-collision spikes on the newly added hand/foot colliders during walking/turning?

## Output
Maintain `progress.md` (`Last visited: [timestamp]`), write `handoff.md` in `/home/sgk/Projects/GNDM/.agents/teamwork/challenger_p1_1/` with verdict **`APPROVE`** or **`REJECT`** (with exact telemetry numbers), and `send_message` to `c09aa002-b712-468a-b21d-6d7eff93149f`.
