<p align="center">
  <img src="docs/assets/gndm_thumbnail.png" alt="gndm" width="100%">
</p>

RL controllers for projectile evasion, cover inference, and parkour on a 29-DOF Unitree G1 humanoid in MuJoCo / MuJoCo-Warp (`mjlab`, RSL-RL, `instantACP`, `perceptive_cbf_rl`, `MotionBricks`, `GR00T SONIC`). No cheat forces (`qfrc_applied == 0`, `xfrc_applied == 0`) — all motion is joint torques only. Simulation only; nothing here has run on hardware.

## Footage

**31-DOF Unitree G1+ zero-weld CQB course — `GR00T SONIC` + native `Kimodo-G1` + 2-DOF active-vision head (`head_rgbd` RGB+Depth) + 20-hull CoACD Inspire DFQ `DexGraspNet` hands:**
<p align="center">
  <img src="docs/assets/gifs/sonic_kimodo_g1_plus_cqb_course.gif" alt="Unitree G1+ SONIC, Kimodo-G1, and 2-DOF active-vision head CQB course" width="85%">
</p>

**Closed-loop Speedball arena — `CoverInferenceNet v2` + online `MotionBricks-G1` → `GR00T SONIC` (60 fps darts, zero training):**
<p align="center">
  <img src="docs/assets/gifs/motionbricks_speedball_60fps.gif" alt="MotionBricks and GR00T SONIC Speedball arena" width="85%">
</p>

**Cover inference + full-body dodging under 700 RPM fire** (`sim/tactical_evasion/`):
<p align="center">
  <img src="docs/assets/gifs/assault_gauntlet_full_physics.gif" alt="Assault gauntlet with CoverInferenceNet and PAC-MAN" width="85%">
</p>

**PAC-MAN full-body dodging on 19 mm Nerf Mega darts** (`thirdparty/perceptive_cbf_rl/`):
<p align="center">
  <img src="docs/assets/gifs/pacman_nerf_mega_it3000.gif" alt="PAC-MAN Nerf Mega dart dodging" width="85%">
</p>

**Parkour + 50 fps Nerf Mega evasion course:**
<p align="center">
  <img src="docs/assets/gifs/php_parkour_nerf_mega_50fps.gif" alt="Parkour and 50 fps Nerf Mega evasion" width="85%">
</p>

**High-speed projectile dodging — 40 fps & 50 fps Nerf Mega:**
| 40 fps | 50 fps Nerf Mega |
|---|---|
| ![40 fps dodge](docs/assets/gifs/fastdodge_v2_40fps.gif) | ![50 fps Nerf Mega dodge](docs/assets/gifs/nerf_mega_50fps.gif) |

## What's in here

The [Ringfront map pack](sim/mjcf/README.md) adds eight single-storey MuJoCo environments for the G1, with ground-level views and a route atlas.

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

## References

- **PAC-MAN:** L. Yang, J. Li, and A. D. Ames, *PAC-MAN: Perception-Aware CBF-RL for Whole-Body Safety in Humanoid Dodgeball*, Caltech AMBER Lab, 2026. [[arXiv:2607.28623]](https://arxiv.org/abs/2607.28623) [[code]](https://github.com/lzyang2000/perceptive_cbf_rl)
- **Beyond Dodge Rate:** K. Kuan, S. J. Chew, K. L. Aw, and B. Ong, *Beyond Dodge Rate: Testing Humanoid Dodgeball Under Camera Failures*. [[code]](https://github.com/Hebbian-Robotics/beyond-dodge-rate)
- **Attention-based Contacts (`instantACP`):** J. He, K. Wen, C. Zhang, C. Schwarke, Z. Zhang, K. Qu, S. Hu, M. Müller, V. Koltun, and M. Hutter, *Humanoid Mobility via Attention-based Contacts*. [[instantACP]](https://github.com/RoboticsResearchHubVN/instantACP)
- **Perceptive Humanoid Parkour:** Z. Wu, X. Huang, L. Yang, Y. Zhang, X. Chen, P. Abbeel, R. Duan, A. Kanazawa, C. Sferrazza, G. Shi, and C. K. Liu, *Perceptive Humanoid Parkour: Chaining Dynamic Human Skills via Motion Matching*. [[code]](https://github.com/amazon-far/php_parkour)
- **MotionBricks:** NVIDIA Research, *MotionBricks: Composable Online Humanoid Motion Synthesis*. [[code]](https://github.com/NVlabs/motionbricks)
- **GR00T WholeBodyControl (SONIC):** NVIDIA GEAR, *GR00T-WholeBodyControl*. [[code]](https://github.com/NVlabs/GR00T-WholeBodyControl)
- **Simulation & RL:** [mjlab](https://github.com/mujocolab/mjlab) (MuJoCo-Warp), [rsl_rl](https://github.com/leggedrobotics/rsl_rl).
