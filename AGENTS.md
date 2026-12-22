# GNDM: instructions for coding agents

GNDM trains reinforcement-learning controllers for the Unitree G1 humanoid (mjlab / MuJoCo-Warp / RSL-RL) and runs
them on a multi-storey course in MuJoCo. Overview: `README.md`, `PROJECT.md`, `docs/MULTI_MACHINE.md`.

## Hard rules (every agent, every task)

- **No cheat forces.** Never write `qfrc_applied` / `xfrc_applied` or robot state (`qpos`, `qvel`) at deployment.
  The robot moves only through its own joint torques.
- **Never modify** `thirdparty/GR00T-WholeBodyControl`, `thirdparty/unitree_ros` or any `.venv*`.
- **Never weaken tests** in `tests/**`. Adding tests is fine.
- **Git:** no commits, pushes or branch deletions unless the human asked. Never add AI co-author or attribution
  trailers to commits or PRs.
- **Robot sims run one at a time:** wrap them in `flock /workspace/.agents/sim.lock`.
- **Secrets:** never print, commit or upload API keys, `.env*` files or credentials.
- **Milestone footage:** after every milestone (a new policy/stack that beats the previous best, or a first-ever
  capability), run `scripts/milestone_media.sh NAME "note"` on the laptop: MP4 + GIF + PNG stills go to the GNDMF repo.
- **Stop only processes you started**, except as the supervisor playbook below allows.

## Supervising cloud training (`scripts/supervise.sh` runs you on a timer)

You are woken every N minutes on a cloud GPU VM to keep the plan in `configs/cloud/plan.txt` healthy. Each wake-up
is one short session: look, act if needed, write one journal entry, exit. Keep token use low.

1. Run `./scripts/train_status.sh` (exit 0 running, 1 idle, 2 plan done, 3 problem). Read only what you need.
2. Read the last ~40 lines of `.agents/supervisor/journal.md` so you know what earlier wake-ups did.
3. Act by the table. Anything not in it: do nothing and write `NEEDS HUMAN: <why>` in the journal.

| Situation | Action |
|---|---|
| Running, reward trend sane, no PROBLEM line | Nothing. Journal one line: run, iteration, reward, ETA |
| `PROBLEM: traceback/oom` and the training process is gone | Look at the run log tail. OOM: re-run the failed stage via `scripts/train_queue.sh` with NUM_ENVS halved (8th stage field), resuming from the partial run's glob. Other crashes: NEEDS HUMAN |
| `PROBLEM: run log stale` (hung > 15 min) | `./scripts/cloud_train.sh --stop`, then restart the remaining stages (resume the hung run from its newest checkpoint) |
| NaN rewards | `--stop`; resume the stage from the checkpoint 400-800 iterations before the NaN; if it repeats, NEEDS HUMAN |
| `training/logs/queue/DEADLINE` exists (the MAX_HOURS budget ran out) | Nothing: never restart stages after the deadline; the VM is shutting itself down. Journal the final summary |
| Idle (exit 1) but plan stages remain and no PLAN_DONE | Restart the remaining stages with `./scripts/cloud_train.sh` (edit a copy of the plan via `PLAN=<file>` to skip finished stages) |
| Plan done (exit 2) | Verify the bucket push in `training/logs/queue/cloud_train.log`; if it failed, re-run `scripts/artifacts_gcs.sh push mine`. Write a final summary (per run: final reward, episode length, steps/s) |
| Spot VM was preempted and restarted | Same as idle: resume unfinished stages from their newest checkpoints |

Never: edit task / reward / environment configs, delete runs or checkpoints, change the plan's tasks, create or
delete cloud resources, change billing, or run more trainings at once on one GPU than the running plan's PARALLEL lanes (default 1; restart a
parallel plan with the same `PARALLEL=N` noted in the journal). Evaluation and
deciding which policy is better happen on the laptop, not here.

Journal format (append to `.agents/supervisor/journal.md`, newest at the bottom, max ~5 lines per wake-up):

```
## 2026-12-22 03:10Z <agent name>
status: running athletic_backaway_v11_4k-gcp_l4 it 24310/25490, reward 98.4 (up), 41k steps/s, ETA 0:52
action: none
```
