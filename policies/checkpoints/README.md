# Pretrained G1 Stair-Climbing Checkpoints

## Default Wired Checkpoint (`g1_rough_isaaclab/policy.onnx`)
Run `just fetch-stair-policy` (or `python scripts/fetch_stair_policy.py`) to download the verified pretrained checkpoint from Hugging Face:

- **Source:** [`cagataydev/strands-isaaclab-g1-rough-policy`](https://huggingface.co/cagataydev/strands-isaaclab-g1-rough-policy) (`Isaac-Velocity-Rough-G1`, trained in NVIDIA Isaac Lab on pyramid stairs `[5–23 cm]`, inverted stairs, boxes, slopes, and rough terrain)
- **Format:** ONNX Runtime (`policy.onnx` + `policy.onnx.data`, ~1.3 MB total)
- **I/O:** `obs [1, 310]` (`base_lin_vel(3)`, `ang_vel(3)`, `projected_gravity(3)`, `commands(3)`, `dof_pos(37)`, `dof_vel(37)`, `actions(37)`, `height_scan(187)` on `17×11` `[-0.8..+0.8] × [-0.5..+0.5]` `xy` grid) → `actions [1, 37]` @ 50 Hz
- **Config:** wired into `sim/configs/stair_policy_config.yaml` with `height_scan_source: rgbd_fused` (live Head RGB-D rolling world elevation map + `mj_ray` fill for occluded rear cells), stiff `waist_roll`/`waist_pitch`, and preserved 14-DOF C-clamp M4A1 rifle pose.

## Using Any Other Checkpoint
Drop another pretrained Unitree G1 `.onnx` or TorchScript `.pt` checkpoint here and update `checkpoint_path`, `obs_terms`, `joint_order` (`isaaclab_g1_37` | `isaaclab` | `mujoco`), `action_dof` (`12` | `29` | `37`), and PD gains in `sim/configs/stair_policy_config.yaml`.
