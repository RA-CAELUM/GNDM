# Training (mjlab / MuJoCo-Warp / RSL-RL)

PPO training for the G1 skills used by the router. Everything runs in `.venv_train`, separate from GR00T's
`.venv_sim`. `python scripts/train_gndm.py list` prints every registered task.

## Main tasks

| Task | Joints | Skill |
|---|---|---|
| `GNDM-Paintball-Decoupled-G1-v0` ... `-v7c` | 12 legs (arms aimed analytically) | COMBAT: walk, sprint, crouch, kneel, lean, stairs and ramps with the weapon raised, recoil |
| `GNDM-Combat-MultiWeapon-G1-v0` | 12 legs | COMBAT fine-tune across all 17 weapon holds, payloads and recoil levels |
| `GNDM-Combat-MultiWeaponStride-G1-v0` ... `-v5` | 12 legs | Gait fixes: one swing per foot per gait-clock cycle, step length, walking speed |
| `GNDM-StairSoldier-G1-v0`, `-v1` | 12 legs | Stair specialist (flights, switchbacks) with the weapon held |
| `GNDM-Athletic-G1-v0` | 29 | GENERAL: rifle slung; hurdles, crate climbs, two-handed crate push and doors |
| `GNDM-Hurdle-G1-v0` | 29 | Hurdle clearance from terrain vision |
| `GNDM-Soldier-Kick-G1-v0`, `-Robust-G1-v0` | 29 | Right-foot door kick |
| `GNDM-GetUp-G1-v0`, `GNDM-GetUp-Terrain-G1-v1` | 29 | Fall recovery |
| `GNDM-PalmPush-G1-v*` | 29 | Palm door push |
| `GNDM-MagDraw-*`, `GNDM-MagInsert-*`, `GNDM-HolsterDraw-*` | arms + Inspire hands | Reload and draw work, parked (see `docs/RELOADING.md`) |

## Use

```bash
just setup-train                   # once: mjlab, MuJoCo-Warp, RSL-RL into .venv_train
just train-paintball               # COMBAT on the laptop preset
just train-paintball <TASK> --env.scene.num-envs 4096 --agent.max-iterations 5000
just play-paintball <TASK> --checkpoint-file training/logs/rsl_rl/<experiment>/<run>/model_<N>.pt
```

Sequential, machine-aware runs (resume, run naming, env count):

```bash
scripts/train_queue.sh "TASK|EXPERIMENT|RESUME_GLOB|RUN_NAME|ITERS|0|SRC_EXPERIMENT|NUM_ENVS"
```

Export a checkpoint to ONNX for the sim stack (the template supplies input/output names and metadata):

```bash
python training/scripts/export_ckpt_onnx.py <run>/model_<N>.pt \
  --template policies/checkpoints/gndm_unified_v4/policy.onnx --norm-eps 0.01 --out policies/checkpoints/<name>/policy.onnx
```

GPU-parallel evaluation under training conditions (fall rate, distance, posture and tracking error per terrain):

```bash
python training/scripts/eval_parallel.py <TASK> <run>/model_<N>.pt --num-envs 512 --steps 2000 --out eval.json
```

Logs go to `training/logs/rsl_rl/<experiment>/`.

## Layout

- `gndm_train/tasks/`: environment configs and task registration (`g1_paintball_env_cfg.py` holds COMBAT, the
  multi-weapon and stride tasks and the stair specialist).
- `gndm_train/mdp/`: commands (aim / stance, gait clock, stair paths), rewards (gait, aiming, posture), events
  (recoil, payload randomisation).
- `gndm_train/terrains/`: straight stairs, hurdles and the Training Complex terrains (flights, switchback, ramps).
- `scripts/`: training entry point, ONNX export, warm-start helpers, parallel evaluation, rendering.

All training uses the robot's own actuators; no external forces are applied to the robot in any task.
