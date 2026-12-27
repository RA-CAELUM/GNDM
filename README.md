<p align="center">
  <img src="docs/assets/gndm-banner.svg" alt="gndm banner" width="100%">
</p>

<p align="center">
  <img src="sim/assets/classes_thumbnail_breakstuff.png" alt="gndm">
</p>

RL controllers for projectile evasion, cover inference, and parkour on a 29-DOF Unitree G1 humanoid in MuJoCo / MuJoCo-Warp (`mjlab`, RSL-RL, `instantACP`, `perceptive_cbf_rl`). No cheat forces (`qfrc_applied == 0`, `xfrc_applied == 0`) — all motion is joint torques only. Simulation only; nothing here has run on hardware.

## Footage

**Cover inference + full-body dodging under 700 RPM fire** ([assault_gauntlet_full_physics.mp4](docs/assets/videos/assault_gauntlet_full_physics.mp4)):
<p align="center">
  <video src="docs/assets/videos/assault_gauntlet_full_physics.mp4" controls autoplay loop muted playsinline width="85%"></video>
</p>

**PAC-MAN full-body dodging on 19 mm Nerf Mega darts** ([pacman_nerf_mega_it3000.mp4](docs/assets/videos/pacman_nerf_mega_it3000.mp4)):
<p align="center">
  <video src="docs/assets/videos/pacman_nerf_mega_it3000.mp4" controls autoplay loop muted playsinline width="85%"></video>
</p>

**High-speed projectile dodging — 40 fps & 50 fps Nerf Mega:**
| [40 fps](docs/assets/videos/fastdodge_v2_40fps.mp4) | [50 fps Nerf Mega](docs/assets/videos/nerf_mega_50fps.mp4) |
|---|---|
| <video src="docs/assets/videos/fastdodge_v2_40fps.mp4" controls autoplay loop muted playsinline width="100%"></video> | <video src="docs/assets/videos/nerf_mega_50fps.mp4" controls autoplay loop muted playsinline width="100%"></video> |

## What's in here

- **Evasion (`thirdparty/perceptive_cbf_rl/`):** Full-body AMP + CBF dodging (`PAC-MAN`) fine-tuned on `19 mm` Nerf Mega darts with quadratic air drag ($k = 0.0451\text{ m}^{-1}$) and `250–340 fps` muzzle velocities. Training scripts in `thirdparty/perceptive_cbf_rl/train_runs/`.
- **Cover inference & arenas (`sim/tactical_evasion/`):** `CoverInferenceNet` (`cover_net.py`, `train_cover_net.py`) predicts an egocentric `21×21` cover/threat floor map and switches between advancing, dodging, and taking cover. Evaluated in `run_speedball_arena.py`.
- **Parkour (`instantACP`):** Stage 1 tracker trained on `php_parkour_refined` (`296/296` solved); Stage 2 contact planner + tracker co-training.
- **Blaster handling (`sim/weapons/`):** Halo CE Magnum (`halo_ce_magnum`) with a reciprocating blowback slide (`3.0 cm`), bore-axis recoil via internal actuators, and proximity-gated 1-hand ↔ 2-hand bracing (`test_magnum_physics_recoil.py`, `test_magnum_1h_2h_transition.py`).

## Running

```bash
# Train CoverInferenceNet v2
docker exec gndm-dev /workspace/thirdparty/perceptive_cbf_rl/.venv/bin/python \
  /workspace/sim/tactical_evasion/train_cover_net.py

# Train unified PAC-MAN Run-and-Dodge (RTX 5070)
docker exec gndm-dev bash \
  /workspace/thirdparty/perceptive_cbf_rl/train_runs/pacman_run_dodge_5070.sh

# Run Speedball / CQB arena (--mode full | dodge_only | blind_sprint)
docker exec gndm-dev flock /workspace/.agents/sim.lock bash -c \
  "cd /workspace/thirdparty/perceptive_cbf_rl && \
   PYTHONPATH=/workspace:/workspace/thirdparty/perceptive_cbf_rl MUJOCO_GL=egl \
   /workspace/thirdparty/perceptive_cbf_rl/.venv/bin/python \
   /workspace/sim/tactical_evasion/run_speedball_arena.py --mode full"

# CPU-only 1H vs 2H Magnum recoil & dynamic transition tests
docker exec gndm-dev /workspace/.venv_train/bin/python \
  /workspace/sim/weapons/test_magnum_physics_recoil.py
docker exec gndm-dev env PYTHONPATH=/workspace /workspace/.venv_train/bin/python \
  /workspace/sim/weapons/test_magnum_1h_2h_transition.py
```
