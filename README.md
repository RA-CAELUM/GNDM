<p align="center">
  <img src="docs/assets/gndm-banner.svg" alt="gndm banner" width="100%">
</p>

<p align="center">
  <img src="sim/assets/classes_thumbnail_breakstuff.png" alt="gndm">
</p>

GNDM trains reinforcement-learning controllers for an armed Unitree G1 humanoid and runs them on simulated combat
courses in MuJoCo. The robot aims and fires, climbs stairs, vaults obstacles, kicks doors open, pushes crates and gets
up after a fall, using only its own joint torques. It is built on Ubuntu 24.04, ROS 2 Jazzy, CUDA 12.8, MuJoCo /
MuJoCo-Warp, [mjlab](https://github.com/mujocolab/mjlab), RSL-RL and NVIDIA
[GR00T-WholeBodyControl](https://github.com/NVlabs/GR00T-WholeBodyControl). Everything is simulation; nothing here
has run on hardware.

## Layout

```text
GNDM/
├── justfile              task runner (host or container)
├── docker/               dev image: Ubuntu 24.04, CUDA 12.8, ROS 2 Jazzy, TensorRT, ONNX Runtime
├── sim/
│   ├── mjcf/             scene generators and scenes (arenas, obstacle course, Training Complex, maps)
│   ├── runners/          sim entry points, course runners, GIF capture
│   ├── weapons/          weapon specs, mechanisms and per-weapon course configs
│   ├── fire_control/     fire-control interfaces, sensors, engagement logger, benchmark
│   ├── sensors/          head RGB-D camera and terrain classifier
│   └── telemetry.py      zero-applied-force and contact-force recorder
├── policies/             policy router, course executives, off-hand manipulation
├── training/             mjlab tasks, rewards, terrains, train / export scripts
├── tests/                end-to-end test suite
├── scripts/              container, training queue and cloud helpers
└── thirdparty/           external repos (not tracked, never modified)
```

## Quick start

With [`just`](https://github.com/casey/just) on the host (or use `./scripts/dev.sh <cmd>` instead of `just docker-<cmd>`):

```bash
just docker-build && just docker-up   # build and start the dev container
just check-env                        # GPU, CUDA, ROS 2 and tools
just import                           # third-party repos + Git LFS assets
just setup-sim                        # GR00T-WholeBodyControl dependencies (.venv_sim)
just setup-train                      # mjlab training environment (.venv_train)
```

GR00T examples, no ROS 2 needed:

```bash
just docker-sim-tmux     # tmux workspace in the container
just gr00t-sim           # pane 1: MuJoCo viewer
just gr00t-deploy        # pane 2: C++ TensorRT SONIC controller
just kill                # stop sim / GR00T / ROS 2 processes
```

## Policies

| Skill | Checkpoint | Controls | What it does |
|---|---|---|---|
| COMBAT | `gndm_unified_v4`, multi-weapon fine-tunes | 12 leg joints, analytic arm aiming | Walk, sprint, crouch, kneel, lean, stairs and ramps with the weapon raised; absorbs recoil |
| Stair specialist | `gndm_stair_soldier_v1*` | 12 leg joints | Stair flights and switchbacks while holding and aiming the weapon |
| GENERAL / athletic | `gndm_athletic` | 29 joints | Rifle slung: hurdles, two-tier crate climbs, two-handed crate push and door opening |
| KICK | `gndm_soldier_kick` | 29 joints | Right-foot door breach |
| Get-up | `gndm_getup_v3` | 29 joints | Fall recovery |

`policies/stair_policy_router.py` runs the active skill at 50 Hz with 500 Hz PD, blends between skills and keeps the
weapon hold. A route executive (`policies/route_soldier.py`) follows the course, picks the skill per segment, aims
and fires.

Interactive play in the arenas (keyboard and mouse aim, stance keys, sling / draw, hurdles, doors):

```bash
just paintball-unified flat red          # flat close-quarters arena
just paintball-unified two-level stairs  # two-level arena, stairs
just paintball-unified training-complex l2
```

Training is covered in [training/README.md](training/README.md), the multi-machine setup in
[docs/MULTI_MACHINE.md](docs/MULTI_MACHINE.md) and cloud training in [docs/CLOUD.md](docs/CLOUD.md).

## General Soldier Policy and the combat obstacle course

The General Soldier Policy (`policies/general_soldier.py`) runs the `combat_obstacle_course` scene from start to finish
on its own: it shoots two plates, pushes a door open with the left palm, slings the rifle and clears a hurdle, shoves
a crate aside with both hands, climbs a two-tier crate, kicks a latched door open with the right foot, walks up a ramp
and shoots three more plates.

| Layer | Rate | Role |
|---|---|---|
| Stage executive (`GeneralSoldierPolicy`) | 50 Hz | Reads course features from the MuJoCo model, follows lines, aims on the barrel frame and fires `BulletSystem` projectiles |
| COMBAT (`gndm_unified`) | 500 Hz PD | Legs plus rifle aiming; pushes the hand door through `OffhandManipulator` |
| GENERAL (`gndm_athletic`) | 500 Hz PD | Rifle slung: hurdle, crate shove, crate climb, ramp |
| KICK (`gndm_soldier_kick`) | 500 Hz PD | Right-foot breaching kick, trained in two stages (`GNDM-Soldier-Kick-G1-v0`, then `-Robust-G1-v0`) |

### Physical contact only

- No `qfrc_applied` or `xfrc_applied` anywhere. `sim/telemetry.py` checks both are zero on every physics step and the
  runner exits with code 4 if not. The test suite also scans the `policies/` and `sim/` sources for writes to them.
- The GR00T elastic support band is off (`--no-band`) in every autonomous and evaluation run.
- Palm and knuckle colliders on the wrists and toe colliders on the ankles are added when the scene is composed, so
  `thirdparty/` stays untouched.
- The kick door is held shut by a sliding latch bolt and catch. Light contact leaves it closed; only a real foot strike
  opens it.

Canonical run (seed 0, 135 s simulated):

| Metric | Value |
|---|---|
| `max_abs_qfrc_applied` / `max_abs_xfrc_applied` | 0.0 / 0.0 |
| Peak hand force on the hand door | 88 N, door opened to 100° |
| Peak foot force on the kick door | 326 N, door opened to 104° |
| Crate displacement / peak hand force | 1.83 m / 175 N |
| Targets / waypoints | 10/10 shots, 7/7 waypoints, no fall |

With start-pose jitter (`--spawn-jitter 0.15`), 25 of 26 seeded runs finished without a fall or stall. The one failure
(seed 14) was a fall on the crate-climb sprint.

### Process GIFs

Every frame is rendered offscreen from the physics state of a real rollout. Contact markers are drawn at real MuJoCo
contact points, scaled by `mj_contactForce`. Provenance for each GIF is in the
[capture manifest](docs/assets/gifs/capture_manifest.json), with keyframes in
[the keyframes folder](docs/assets/gifs/keyframes/).

**1. KICK skill training progression.** Checkpoints from iterations 0, 100, 200, 1700 (end of stage 1) and 2899
(end of stage 2), converted to ONNX and run through the same protocol in front of the kick door: five trials with
0.4 to 2.0 s of standing before the kick. The plot on the right is the real training curve from the
[training metrics CSV](docs/assets/gifs/data/soldier_kick_progression.csv).

| Iteration | Latch defeated / mean max door angle / mean peak foot force (5 trials) |
|---|---|
| 0 | 0/5, 1°, 0 N: arms flail, foot never reaches the plate |
| 100 | 0/5, 2°, 0 N: leg lifts but misses |
| 200 | 2/5, 17°, 0 N: the door moved because the arm bumped it, not a kick |
| 1700 | 2/5, 23°, 66 N: toe strikes, but weak |
| 2899 | 5/5, 50°, 158 N: every trial defeats the latch |

Progress is not monotonic: stage 1 learned to reach the plate, stage 2 learned to hit it reliably from a walk.

<p align="center"><img src="docs/assets/gifs/training_progression.gif" alt="KICK skill training progression" width="100%"></p>

**2. Full autonomous obstacle course** (`run_soldier_course.py --no-band`, seed 0, 7x speed).

<p align="center"><img src="docs/assets/gifs/obstacle_course_full.gif" alt="General Soldier Policy completing the combat obstacle course" width="100%"></p>

**3. Hand door push.** The left palm pushes the plate of `door_hand_01` (up to about 64 N summed over contacts).

<p align="center"><img src="docs/assets/gifs/hand_door_push.gif" alt="Left palm pushing door_hand_01 open" width="80%"></p>

**4. Foot door kick.** The right toe strikes the kickplate of `door_kick_01` at 326 N; the bolt clears its catch
and the door opens from 0.6° to 104°.

<p align="center"><img src="docs/assets/gifs/foot_door_kick.gif" alt="Right foot kicking door_kick_01 open" width="80%"></p>

**5. Shooting.** Closed-loop aiming at the start and finish plates. Tracers and impacts are `BulletSystem`
projectiles; no recoil force is injected.

<p align="center"><img src="docs/assets/gifs/combat_operations.gif" alt="Aiming and shooting targets on the course" width="80%"></p>

### Reproduce

```bash
# autonomous course run (exit 0 = all stages, 7 waypoints, no fall, no applied forces)
just soldier-course --telemetry-out /workspace/soldier_course_telemetry.json
#   = python sim/runners/run_soldier_course.py --scene combat_obstacle_course --no-band --headless \
#         --telemetry-out /workspace/soldier_course_telemetry.json   [--seed N --spawn-jitter 0.15]

# KICK skill training and export
just warmstart-soldier-kick training/logs/rsl_rl/gndm_g1_athletic/<run>/model_<N>.pt
just train-soldier-kick                                    # stage 1
just train-soldier-kick-robust <stage1_run> model_1700.pt  # stage 2
just export-soldier-kick training/logs/rsl_rl/gndm_g1_soldier_kick/<run>

# re-capture the GIFs (about 15 min)
just export-kick-progression 0 100 200 1700 2899
just capture-gifs            # = MUJOCO_GL=egl python sim/runners/capture_gifs.py
```

### Tests

```bash
just test-e2e      # = MUJOCO_GL=egl python tests/run_e2e.py --tier all -v   (in the container, .venv_sim)
just test-e2e 4    # end-to-end scenarios only
```

The suite runs the course end to end, probes the doors with independent strikers, audits the code for applied-force
writes, checks the GIFs and this README, and checks that `thirdparty/` and `.venv_sim` are unmodified. See
[TEST_INFRA.md](TEST_INFRA.md).

## Training Complex

A three-level course for locomotion, manipulation and shooting, scored on accuracy, speed, precision, stability and
manipulation.

![Training Complex top-down route](docs/assets/training_complex/top_down.png)

| ![southeast](docs/assets/training_complex/persp_southeast.png) | ![northwest](docs/assets/training_complex/persp_northwest.png) | ![switchback](docs/assets/training_complex/persp_switchback.png) |
|---|---|---|

- **Levels:** ground, a 1.5 m mezzanine, a 3 m deck, a 4.5 m switchback landing and a 6 m roof. A straight 20-step
  stair (0.15 m risers), a 10+10 switchback, ramps of 8°, 12° and 15°, and rails on every elevated edge.
- **Route:** about 242 m through 47 waypoints (`wp_00` to `wp_46`) with turns, a 30 m sprint lane, a slalom, a narrow
  beam, stepping stones and rubble.
- **Manipulation:** two hand doors, two kick doors and a crate to push into a bay.
- **Shooting:** 7 stations at 5 to 25 m (crouch behind cover, standing at a window, firing down from a parapet,
  close quarters, the stair landing, kneeling on the roof), 24 plates of which 4 move on passive spring sliders.
  `--mover-seed N` makes the movers reproducible.

```bash
just generate-training-complex       # scene + route JSON
just check-training-complex          # settle test, floor probes, clearance, station line of sight
just view-scene training-complex
python sim/runners/run_training_complex.py --policy-config <stack.yaml> --record run.mp4
```

Best full run so far: route completed, 21 of 24 plates, no falls, score 68.91, with the multi-weapon COMBAT
policy (stride fine-tune) and the v1c stair specialist.

## Weapons

All 17 weapons in `sim/assets/` run on the course (`--weapon <id>`): pistols, SMGs, rifles, an LMG, a pump shotgun,
bolt-action sniper rifles, a rocket launcher, a revolver grenade launcher, and the XM29 with its 20 mm grenade module
(`--fire-mode alt`). Hold, mass, sensor mount, ballistics, action, magazine and recoil come from data files, so adding
a weapon needs no code. Reloading is a timed state for now. See [docs/WEAPONS.md](docs/WEAPONS.md) and
[docs/RELOADING.md](docs/RELOADING.md).

## Fire control (prepared)

Interfaces, a laser rangefinder and bore-aligned gun cameras on every weapon, an engagement logger and a per-station
benchmark are in place. The fire-control algorithm itself is not written yet. See
[docs/FIRE_CONTROL.md](docs/FIRE_CONTROL.md).

## Procedural theater maps

`sim/mjcf/generate_theater.py` generates open-country maps for large engagements, for example 128 infantry per side
plus tanks and drones. Each seed gives a new map, so tactics can be trained across many maps.

**Size from the order of battle.** `TheaterConfig.for_forces(infantry, mbt, drones)` sizes the map from each side's
force: about 7 m of frontage per rifleman and 60 m per tank; depth of two bases plus 600 m between them, 3 m per
rifleman and 80 m per tank; about 0.12 km² of sky per drone. Settlements, relief and heightfield resolution scale with
the area.

| Per side | Map | Settlements |
|---|---|---|
| 16 infantry, 2 drones | 1.2 x 0.8 km | 3 |
| 128 infantry, 8 tanks, 6 drones | 2.2 x 1.7 km | 8 |
| 256 infantry, 16 tanks, 24 drones | 3.2 x 3.0 km | 21 |
| 512 infantry, 32 tanks, 64 drones | 5.4 x 5.8 km | 61 |

**Contents:** noise-based terrain with a river and fords; a town and villages with enterable buildings; roads graded
to 10% with bridges; forests, hedgerows and berms; walled team bases with spawns, tank slots and drone pads;
objectives at the town, villages, bridges and the highest hill.

**Outputs:** the MJCF and heightfield, a semantic JSON, and 4 m grids (height, slope, cover, infantry and vehicle
passability, roads, water) for fast unit-level training. Generated maps are not tracked in git.

```bash
just generate-theater 3                                      # 128 v 128 + 8 tanks + 6 drones per side
just generate-theater 7 "--infantry 256 --mbt 16 --drones 24"
python sim/mjcf/generate_theater.py --seed 7 --layout-only   # semantic map and grids only, about 1 s
python3 -m unittest tests.test_theater
```

## Container notes

- ROS 2 Jazzy (`rmw_cyclonedds_cpp`) is sourced automatically; `just colcon-build` builds the packages in `src/`.
- `gr00t-sim` activates the GR00T MuJoCo venv.
- A headless `just paintball-rifle` run without the GR00T deploy and controller goes limp by design. For a
  self-contained headless run use `just paintball-unified` or `just soldier-course`.
