# Training on several machines

The soldier (low-level policies) and the commander / behaviour layer train on different machines, in parallel.
They meet at two pinned surfaces:

| Surface | File | Rule |
|---|---|---|
| Command contract | `policies/soldier_interface.py` (`SoldierCommand`, `SoldierState`, `INTERFACE_VERSION`) | bump major on breaking change |
| Soldier version | `policies/registry.yaml` stacks (e.g. `soldier-2026-12-17`) + `sim/configs/stacks/*.yaml` | stacks are immutable |

A commander run names the stack it trains against. The soldier machine keeps training and publishes *new* stacks.
The commander moves to a new stack when you decide to, not when the soldier changes.

## Machines

| Profile | GPU | Default role | Envs / run | Concurrent runs |
|---|---|---|---|---|
| `rtx5070_laptop` | RTX 5070 Laptop 8 GB | soldier | 2048 | 1 |
| `rtx4060_laptop` | RTX 4060 Laptop 8 GB | commander / behaviour | 1024 | 1 |
| `h100` | H100 80 GB | soldier at scale | 8192 | 3 |
| `gcp_l4` | L4 24 GB (GCP g2-standard-16) | soldier (cloud) | 4096 | 1 |

Each checkout selects its profile once: `just machine rtx4060_laptop` (writes the git-ignored `.gndm_machine`).
Laptop profiles pause 5 min between queued stages (`THERMAL_PAUSE_S`) to let the laptop cool.

## What lives where

| What | How it moves |
|---|---|
| Code, task configs, stack configs, `policies/registry.yaml` | git |
| Exported policies `policies/checkpoints/**.onnx` (~35 MB) | `scripts/sync_artifacts.sh ... policies` |
| Training runs `training/logs/rsl_rl/...` (GBs) | `scripts/sync_artifacts.sh ... run EXP GLOB` (newest checkpoint only) |
| Motion data `datasets/` | `just fetch-datasets` (re-download) or sync |

Run names get the machine tag appended (`v7_strafe-rtx5070_laptop`), so runs from different machines never collide.

Cloud GPU (Google Cloud L4, bucket-based artifacts, AI supervisors): see [CLOUD.md](CLOUD.md).

## Set up the 4060 laptop (once)

```bash
git clone git@github.com:RA-CAELUM/GNDM.git && cd GNDM
just machine rtx4060_laptop
# GPU passthrough: NixOS / CDI hosts use docker-compose.yml as is. Other hosts (Ubuntu, Arch, WSL):
echo "COMPOSE_FILE=docker-compose.yml:docker-compose.nvidia-runtime.yml" >> .env
./scripts/dev.sh build && ./scripts/dev.sh up
just import                     # thirdparty/ (GR00T-WholeBodyControl, unitree_ros)
just setup-sim                  # GR00T .venv_sim (sim + router + course runner)
just setup-train                # .venv_train (mjlab, MuJoCo-Warp, RSL-RL)
just fetch-datasets
just sync pull sgk@<5070-host>:/home/sgk/Projects/GNDM policies
just registry-verify soldier-2026-12-17
./scripts/dev.sh exec bash -lc 'cd /workspace && LD_LIBRARY_PATH= MUJOCO_GL=egl thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python -m unittest discover -s tests'
```

SSH between the laptops (Tailscale makes this easy on changing networks) is all `sync_artifacts.sh` needs.

## Day to day

Soldier machine (5070 / H100):

```bash
just train-queue 'GNDM-Paintball-Decoupled-G1-v7|gndm_g1_paintball_decoupled_v3|2026-*_v4_riflecol|v7_strafe|2000'
# evaluate, then publish what the commander should use
.venv_train/bin/python scripts/policy_registry.py register gndm_unified_v8 --role combat --source-run ...
cp sim/configs/stacks/soldier_2026-12-17.yaml sim/configs/stacks/soldier_<date>.yaml   # edit the copy
.venv_train/bin/python scripts/policy_registry.py stack soldier-<date> --config sim/configs/stacks/soldier_<date>.yaml
git add policies/registry.yaml sim/configs/stacks/ && git commit && git push
```

Commander machine (4060):

```bash
git pull && just sync pull <soldier-host>:<path> policies && just registry-verify soldier-<date>
```

Git: keep soldier work and commander work on separate branches (e.g. `soldier/*`, `commander/*`) and merge into
`main` through PRs. `registry.yaml` only gains entries, so merges are simple.

The sim lock (`.agents/sim.lock`) and the GPU limits apply to one machine only. Each machine has its own.

## Training the commander

The full-physics course runs at about real time for one robot. That is far too slow to train squad tactics from.
Use two stages:

1. **Abstract environment** (fast, thousands of envs on the 4060): units move, turn, crouch, aim and fire as a
   capability model of the soldier. That means speed limits, turn rates and accuracy versus motion and stance,
   *measured* from the pinned stack (strafe probe, course telemetry). The commander's actions are `SoldierCommand`s.
2. **Full-physics fine-tune and evaluation**: the same commander drives real soldiers through `SoldierInterface` on
   the pinned stack (MuJoCo, the 64v64 battle runtime later). This catches the gaps the capability model misses.

Re-measure the capability model whenever you move the commander to a new stack.
