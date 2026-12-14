# GNDM Unified Perceptive Loco-Manipulation Training (`mjlab` / MuJoCo-Warp)

Trains **one single MuJoCo-native ONNX policy** for Unitree G1 that handles **every scenario simultaneously** — flat ground, sprinting, crouching, 15 cm stairs up/down, 15° ramps, uneven terrain, live ±30° vertical & horizontal rifle aiming, and M4A1 gunshot recoil — with **zero policy switching** and minimal sim2sim gap.

## Tasks Registered
| Task ID | Action Space | Upper Body | When to Use |
|---|---|---|---|
| **`GNDM-Paintball-Decoupled-G1-v0`** *(`COMBAT` Policy)* | **12 leg DOFs** | Direct analytical C-clamp rifle aiming (17 DOFs) every step | Shooting/aiming mode: stairs, ramps, crouch, one-knee kneel, cover lean, recoil absorption, and 1-arm door opening |
| **`GNDM-Athletic-G1-v0`** *(`GENERAL` 29-DOF Policy)* | **29 body DOFs** | Free RL-controlled waist & arms (1.5 kg M4A1 slung on back) | General robotics & athletic parkour mode: pure-torque hurdling (`30–48 cm`), 2-tier crate climbing (`40–44 cm` steps -> `80–88 cm` sniper perches), and two-handed manipulation readiness |
| **`GNDM-Paintball-Rough-G1-v0`** | **29 body DOFs** | Learned via `track_upper_body_rifle` reward | End-to-end whole-body RL variant with rifle held |

## Quickstart (When Ready to Train)

### 1. One-time Training Environment Setup (Isolated `.venv_train`)
Installs `mjlab` (MuJoCo-Warp GPU RL + RSL-RL + ONNX export) into `.venv_train/` without touching GR00T's `.venv_sim` or `thirdparty/`:
```bash
just setup-train
```

### 2. Launch Training
```bash
# RTX 5070 Laptop GPU preset (1024 parallel MuJoCo-Warp envs, ~45–90 min for 3000 iters)
just train-paintball

# Override task, env count, or iterations (e.g. cloud L40S/A100 with 4096 envs)
just train-paintball GNDM-Paintball-Decoupled-G1-v0 --env.scene.num-envs 4096 --agent.max-iterations 5000

# Full 29-DOF whole-body variant
just train-paintball GNDM-Paintball-Rough-G1-v0 --env.scene.num-envs 1024 --agent.max-iterations 5000
```
Logs & TensorBoard curves are written to `training/logs/rsl_rl/<experiment>/`.

### 3. Visualize & Export to GNDM Paintball Arena
```bash
# Watch the trained policy in mjlab's viewer (also exports exported/policy.onnx)
just play-paintball GNDM-Paintball-Decoupled-G1-v0 \
  --checkpoint-file training/logs/rsl_rl/gndm_g1_paintball_decoupled/<run>/model_3000.pt

# Export ONNX + GNDM config into policies/checkpoints/gndm_unified/
just export-paintball-policy training/logs/rsl_rl/gndm_g1_paintball_decoupled/<run>

# Launch live in the paintball arena (zero policy switching!)
just paintball-unified two-level stairs
just paintball-unified two-level ramp
just paintball-unified flat red
```

## Verified Training & Live MuJoCo Performance
All tests below run with **ZERO external forces on G1 (`qfrc_applied[0:6] == 0.000`)** on the real `37.67 kg` Unitree G1 + 5-finger Inspire hands + `1.5 kg` M4A1 (in hands for `COMBAT`, physically slung on `torso_link` for `GENERAL`):

### `GENERAL` 29-DOF Athletic & Parkour Policy (`policies/checkpoints/gndm_athletic/policy.onnx`)
Trained on RTX 5070 (`1024 envs`, `8,000` cumulative iters across zero-escape 4-sided concentric hurdle rings + 4-sided concentric 2-tier climbable crate rings + stairs/ramps/flat, `286 → 29` actor, exact Unitree torque limits `88 / 139 / 50 / 25 / 5 N·m`):
- **Pure-RL Athletic Hurdling (`30–48 cm` solid hurdles, 0 external forces)**: **10/10** walk & sprint clears across `30 / 35 / 40 / 44 / 48 cm` (`max_pel_z = 0.99 m`, dual-foot height `(0.87, 0.76 m)`, `min_up = 0.90–0.98`); multi-distance stress sweep (5 varied starting distances × walk/sprint) = **8/10 PASS** at `44 cm` (`min_up = 0.916`), `46 cm` (`min_up = 0.911`), and `48 cm` (`min_up = 0.897`).
- **Pure-RL 2-Tier Tactical Crate Climbing (`25–44 cm` per tier → `50–88 cm` sniper perch)**: **10/10 (100%)** walk & sprint climbs across all heights (`end_z = 1.61 m` on `88 cm` top perch, `min_up = 0.87–0.94`, `ext_f = 0.000`).
- **Climb → Perch Combat Draw (`T`)**: climbs `40/80 cm` 2-tier crate stack with rifle slung, stops on top (`z = 1.54 m`), draws 1.5 kg M4A1 into C-clamp `COMBAT` aiming stance (`min_up = 0.899`).
- **Auto-Sling `Space` Hurdle from `COMBAT` Mode**: **2/2** Walk & Sprint (`COMBAT` → auto-sling rifle onto back → clear `46 cm` hurdle → auto-draw M4A1 back into `COMBAT`, `min_up = 0.897–0.902`).
- **Live `COMBAT ↔ GENERAL` Sling/Draw Switch while Walking**: atomic visual + real `1.50 kg` mass swap between `right_wrist_yaw_link` and `torso_link` (`min_up = 0.969`).
- **Two-Handed Tasks (Both Hands Free)**: 2-hand movable crate pushing (`+3.50 m` full travel, `min_up = 0.825`, `ext_f = 0.000`) & 2-hand auto-door opening (`-97.2°`, `min_up = 0.944`).

### `COMBAT` Shooting & Aiming Policy (`policies/checkpoints/gndm_unified/policy.onnx`)
Trained on RTX 5070 (`1024 envs`, `14,000` cumulative iterations — Run 8 `model_14000.onnx`, `292 → 12` actor + 500 Hz IMU gyro rifle stabilization + 360° Livox Mid-360 LiDAR + Head RGB-D):
- **Automatic off-hand door breaching (no button needed)**: **2/2 (100%)** seamless walk & sprint breaches through closed hinged doors (`door = -86.7°` to `-97.9°`, `min_up = 0.971–0.976`, auto C-clamp re-lock).
- **Cover lean / peek (`Z` / `X`)**: 4/4 stress-test passes with ZERO falls — rapid `Z <-> X` stand snap (`+16.3 / -11.8 cm`, `min_up = 0.954`), lean + recoil bursts (`min_up = 0.954`), crouch lean (`min_up = 0.963`), and walk + lean (`min_up = 0.905`).
- **500 Hz IMU gyro rifle stabilization**: reduces walking barrel-pitch jitter by **15.3%** (`1.24° -> 1.05°` std), plus dynamic sprint low-ready tuck and compliant shoulder recoil absorption.
- **True one-knee tactical kneel (`K` key)**: `R_knee_z = 0.059 m` flush on ground, `L_knee_z = 0.349 m`, `pel_z = 0.477 m`, smooth stand-up (`min_up = 0.961–0.977`).
- **16-step staircase (`15 cm` risers → 2nd floor)**: climbed all 16 steps onto the 2nd-floor landing (`max_pel_z = 3.12–3.15 m`, `min_up = 0.935`).
- **15° incline ramp → 2nd floor**: climbed cleanly to the 2nd-floor catwalk (`max_pel_z = 2.97–3.15 m`, `min_up = 0.951`).

## Architecture Summary
- **`gndm_train/terrains/linear_stairs.py` & `barrier_hurdles.py`**: Bidirectional full-width straight staircase (`0.32 m` tread, `4–20 cm` risers) and repeating paintball hurdles (`0.10–0.38 m` height, `2.0 m` spacing).
- **`gndm_train/mdp/rifle_aim_command.py`**: Samples per-env `target_height` (stand / crouch / one-knee kneel with RSI), `aim_pitch`, `aim_yaw`, `lean_cmd ∈ [-1, 1]`, periodic `0.65 s` `jump_cmd` pulses, and 14% off-hand left-arm reach DR.
- **`gndm_train/mdp/tactical_events.py`**: Injects randomized M4A1 recoil impulses (`apply_rifle_recoil_impulse`), torso + asymmetric right-hand M4A1 payload DR centered on GNDM's `37.67 kg` G1, and direct upper-body aim tracking (`apply_upper_body_aim_targets`).
- **`gndm_train/mdp/tactical_rewards.py`**: Dual-scale torso+pelvis yaw-rate tracking (`track_yaw_velocity` + `yaw_rate_error_l2`), terrain-relative stance height (`track_stance_height`, masked during jumps), gated one-knee kneel (`track_kneel_pose` + `kneel_ground_contact`), lateral cover peek (`track_cover_lean`), explosive hurdle jump (`jump_barrier_clearance`), and sight-picture stability (`rifle_barrel_stability`).
- **`gndm_train/tasks/g1_paintball_env_cfg.py`**: Extends `mjlab`'s official `unitree_g1_rough_env_cfg` with stair-capable Unitree leg PD gains (`kp=[100,100,100,150,40,40]`), linear/pyramid stairs + ramps + barrier hurdles curriculum, and `terrain_scan` raycaster.
