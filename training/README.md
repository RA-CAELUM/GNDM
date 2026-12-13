# GNDM Unified Perceptive Loco-Manipulation Training (`mjlab` / MuJoCo-Warp)

Trains **one single MuJoCo-native ONNX policy** for Unitree G1 that handles **every scenario simultaneously** — flat ground, sprinting, crouching, 15 cm stairs up/down, 15° ramps, uneven terrain, live ±30° vertical & horizontal rifle aiming, and M4A1 gunshot recoil — with **zero policy switching** and minimal sim2sim gap.

## Tasks Registered
| Task ID | Action Space | Upper Body | When to Use |
|---|---|---|---|
| **`GNDM-Paintball-Decoupled-G1-v0`** *(Recommended)* | **12 leg DOFs** | Direct analytical C-clamp rifle aiming (17 DOFs) every step | Best aim precision + fastest convergence; legs natively learn stairs, ramps, crouch height, aim COM shifts, and recoil absorption |
| **`GNDM-Paintball-Rough-G1-v0`** | **29 body DOFs** | Learned via `track_upper_body_rifle` reward | End-to-end whole-body RL if you also want RL-adapted arm compliance |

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

## Verified Training & Live MuJoCo Performance (`gndm_unified/policy.onnx`)
Trained on RTX 5070 Laptop GPU (`1024 envs`, `~30–33k steps/s`, `10,000` total iterations, `Mean reward = 135.5`, `Mean ep len = 932/1000`, `track_kneel_pose = 1.19`, `kneel_ground_contact = 0.55`, terrain curriculum `linear_stairs_up = 5.90`, `pyramid_stairs = 6.27`, `hf_pyramid_slope_inv = 6.19` out of `9.0`) and live-verified with 5-finger Inspire hands + 1.5 kg M4A1 C-clamp + 360° Livox Mid-360 LiDAR + Head RGB-D (`96.6–98.0%` sensor coverage):
- **True one-knee tactical kneel (`K` key)**: drops from standing to a 3-point right-knee-down firing stance in `~1.0 s` (`R_knee_z = 0.064 m` flush on ground, `L_knee_z = 0.330 m`, `pel_z = 0.50 m`, `up = 1.00`) while sweeping aim ±30° and absorbing recoil, then stands cleanly back up (`0.743 m`) and walks away (`0.99 m/s`) on `WASD`.
- **16-step staircase (`15 cm` risers → 2nd floor)**: climbed all 16 steps onto the 2nd-floor landing (`max_z = 3.20 m`, `end_pos = (-3.31, +5.36, 3.08)`) while actively aiming and firing.
- **15° incline ramp → 2nd floor**: climbed cleanly to the 2nd-floor catwalk (`max_z = 3.03 m`, `min_up = 0.93`) while aiming & shooting.
- **Flat walk / sprint / turns / crouch-walk**: walk (`max 1.04 m/s`), sprint (`max 1.77 m/s`), crisp left/right yaw turns (`+0.88 / -0.48 rad/s`), and tactical crouch-walk (`0.63 m`, `min_up = 0.95`).

## Architecture Summary
- **`gndm_train/terrains/linear_stairs.py`**: Bidirectional full-width straight staircase (`LinearStairsTerrainCfg`, `0.32 m` tread, `4–20 cm` risers) matching `paintball_two_level.xml`.
- **`gndm_train/mdp/rifle_aim_command.py`**: Samples per-env `target_height` (`[0.48, 0.75]` m crouch↔stand), `aim_pitch` (`[-0.48, +0.42]` rad), `aim_yaw` (`[-0.52, +0.52]` rad), and `rifle_hold` (88% C-clamp pose loaded from `sim/configs/rifle_stance_pose.yaml`).
- **`gndm_train/mdp/tactical_events.py`**: Injects randomized M4A1 recoil impulses (`apply_rifle_recoil_impulse`), torso + asymmetric right-hand M4A1 payload DR centered on GNDM's `37.67 kg` G1, and direct upper-body aim tracking (`apply_upper_body_aim_targets`).
- **`gndm_train/mdp/tactical_rewards.py`**: Dual-scale torso+pelvis yaw-rate tracking (`track_yaw_velocity` + `yaw_rate_error_l2`), terrain-relative stance height tracking (`track_stance_height`), sight-picture stability (`rifle_barrel_stability`), and upper-body pose tracking (`track_upper_body_rifle_pose`).
- **`gndm_train/tasks/g1_paintball_env_cfg.py`**: Extends `mjlab`'s official `unitree_g1_rough_env_cfg` with stair-capable Unitree leg PD gains (`kp=[100,100,100,150,40,40]`), linear + pyramid stairs & ramp curriculum, and `terrain_scan` raycaster.
