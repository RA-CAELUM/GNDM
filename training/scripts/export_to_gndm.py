#!/usr/bin/env python3
"""Export a trained GNDM mjlab checkpoint into `policies/checkpoints/gndm_unified/`.

Finds either `exported/policy.onnx` or `<run_name>.onnx` inside the mjlab run dir,
reads embedded ONNX `custom_metadata_map` (action_scale, default_joint_pos, PD gains,
obs layout), copies the checkpoint to `policies/checkpoints/gndm_unified/policy.onnx`,
and writes a ready-to-run GNDM policy config at:
    sim/configs/gndm_unified_policy_config.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil

import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_DIR = REPO_ROOT / "policies" / "checkpoints" / "gndm_unified"
DEFAULT_CFG_OUT = REPO_ROOT / "sim" / "configs" / "gndm_unified_policy_config.yaml"


def _parse_csv_floats(meta: dict[str, str], key: str) -> list[float] | None:
    raw = meta.get(key)
    if not raw:
        return None
    return [float(x.strip()) for x in raw.split(",") if x.strip()]


def _find_onnx(run_dir: Path) -> Path:
    if run_dir.is_file() and run_dir.suffix == ".onnx":
        return run_dir
    for cand in (run_dir / "exported" / "policy.onnx", run_dir / f"{run_dir.name}.onnx"):
        if cand.exists():
            return cand
    found = sorted(run_dir.glob("*.onnx"))
    if found:
        return found[-1]
    raise FileNotFoundError(
        f"No .onnx file found under {run_dir}. "
        "Run `just play-paintball` or finish training to emit the ONNX policy."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "run_dir",
        type=Path,
        help="Path to mjlab RSL-RL run directory (or direct .onnx path)",
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--config-out", type=Path, default=DEFAULT_CFG_OUT)
    parser.add_argument(
        "--v2",
        action="store_true",
        help="COMBAT v2 (GNDM-Paintball-Decoupled-G1-v2) semantics: distinct crouch/kneel, crouch-run, fast sprint",
    )
    parser.add_argument("--sprint-lin-vel-x", type=float, default=None, help="Shift-sprint top speed (m/s)")
    parser.add_argument("--crouch-run-lin-vel-x", type=float, default=1.5, help="v2 Shift+crouch speed (m/s)")
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    src_onnx = _find_onnx(run_dir)
    if run_dir.is_file():
        run_dir = run_dir.parent

    out_dir: Path = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    dst_onnx = out_dir / "policy.onnx"
    shutil.copy2(src_onnx, dst_onnx)
    print(f"[export] Copied {src_onnx} -> {dst_onnx} ({dst_onnx.stat().st_size / 1024:.1f} KiB)")

    src_data = src_onnx.with_suffix(".onnx.data")
    if src_data.exists():
        shutil.copy2(src_data, out_dir / "policy.onnx.data")
        print(f"[export] Copied {src_data.name}")

    for extra in ("params/env.yaml", "params/agent.yaml", "params/deploy.yaml"):
        p = run_dir / extra
        if p.exists():
            shutil.copy2(p, out_dir / p.name)
            print(f"[export] Copied {extra}")

    # Read embedded mjlab ONNX metadata so deployment matches training 100% identically
    import onnxruntime as ort

    sess = ort.InferenceSession(str(dst_onnx), providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    out = sess.get_outputs()[0]
    obs_dim = int(inp.shape[-1])
    act_dim = int(out.shape[-1])
    meta = sess.get_modelmeta().custom_metadata_map
    print(f"[export] Verified ONNX graph: {inp.name}{inp.shape} -> {out.name}{out.shape}")

    action_scale = _parse_csv_floats(meta, "action_scale") or [0.5] * act_dim
    default_pos_29 = _parse_csv_floats(meta, "default_joint_pos") or [
        -0.312, 0.0, 0.0, 0.669, -0.363, 0.0,
        -0.312, 0.0, 0.0, 0.669, -0.363, 0.0,
        0.0, 0.0, 0.0,
        0.2, 0.2, 0.0, 0.6, 0.0, 0.0, 0.0,
        0.2, -0.2, 0.0, 0.6, 0.0, 0.0, 0.0,
    ]
    stiffness_29 = _parse_csv_floats(meta, "joint_stiffness") or [
        40.179, 99.098, 40.179, 99.098, 28.501, 28.501,
        40.179, 99.098, 40.179, 99.098, 28.501, 28.501,
        40.179, 28.501, 28.501,
        14.251, 14.251, 14.251, 14.251, 14.251, 16.778, 16.778,
        14.251, 14.251, 14.251, 14.251, 14.251, 16.778, 16.778,
    ]
    damping_29 = _parse_csv_floats(meta, "joint_damping") or [
        2.558, 6.309, 2.558, 6.309, 1.814, 1.814,
        2.558, 6.309, 2.558, 6.309, 1.814, 1.814,
        2.558, 1.814, 1.814,
        0.907, 0.907, 0.907, 0.907, 0.907, 1.068, 1.068,
        0.907, 0.907, 0.907, 0.907, 0.907, 1.068, 1.068,
    ]

    # Map mjlab obs names to StairPolicyRouter obs_terms
    mjlab_to_router = {
        "base_lin_vel": "base_lin_vel",
        "base_ang_vel": "ang_vel",
        "projected_gravity": "projected_gravity",
        "joint_pos": "dof_pos",
        "joint_vel": "dof_vel",
        "actions": "actions",
        "command": "commands",
        "height_scan": "height_scan",
        "stance_height_cmd": "stance_height_cmd",
        "aim_pitch_yaw_cmd": "aim_pitch_yaw_cmd",
        "upper_body_target": "upper_body_target",
        "lean_cmd": "lean_cmd",
        "jump_cmd": "jump_cmd",
    }
    raw_obs = [s.strip() for s in meta.get("observation_names", "").split(",") if s.strip()]
    obs_terms = [mjlab_to_router.get(n, n) for n in raw_obs] if raw_obs else list(mjlab_to_router.values())
    raw_scales = _parse_csv_floats(meta, "observation_terms_scale") or [1.0] * len(obs_terms)
    hs_scale = 0.2
    for name, sc in zip(obs_terms, raw_scales):
        if name == "height_scan":
            hs_scale = sc

    # Use firmer upper-body PD for crisp, level M4A1 hold while preserving exact leg PD from training
    upper_kps = [80.0, 60.0, 60.0, 45.0, 45.0, 45.0, 45.0, 25.0, 25.0, 25.0, 45.0, 45.0, 45.0, 45.0, 25.0, 25.0, 25.0]
    upper_kds = [4.0, 3.5, 3.5, 3.0, 3.0, 3.0, 3.0, 1.8, 1.8, 1.8, 3.0, 3.0, 3.0, 3.0, 1.8, 1.8, 1.8]

    cfg = {
        "checkpoint_path": str(dst_onnx.relative_to(REPO_ROOT)),
        "athletic_checkpoint_path": "policies/checkpoints/gndm_athletic/policy.onnx",
        "router": {
            "auto_route": False,
            "default_route_mode": "STAIR",  # Unified policy runs everywhere (flat, stairs, ramps, crouch, sprint, aim!)
            "route_on_ramps": True,
            "enter_confirm_frames": 1,
            "exit_flat_hold_s": 9999.0,
            "blend_duration_s": 0.25,
            "preserve_upper_body_rifle": True,
            "stabilize_rifle_gyro": True,
            "allow_policy_waist_yaw": False,
            "max_aim_pitch_rad": 0.62,
            "max_aim_yaw_rad": 0.52,
            "aim_pitch_level_bias_rad": 0.0,
            "aim_shoulder_ratio": 0.72,
            "aim_waist_pitch_ratio": 0.28,
            "max_waist_pitch_rad": 0.22,
            "stand_height_m": 0.74,
            "crouch_height_m": 0.52,
            "kneel_height_m": 0.38,
        },
        "policy": {
            "control_dt": 0.02,
            "action_dof": act_dim,
            "obs_dof": 29,
            "joint_order": "mujoco",
            "history_length": 1,
            "history_layout": "frame_major",
            "action_scale": action_scale,
            "clip_actions": 100.0,
            "clip_obs": 100.0,
            "cmd_slew_rate": 3.5,
            "max_lin_vel_x": 0.85,
            "sprint_lin_vel_x": 1.45,
            "max_lin_vel_y": 0.45,
            "max_ang_vel_z": 0.85,
            "height_scan_source": "lidar_rgbd_fused",
            "height_scan_frame": "pelvis",
            "height_scan_offset": 0.0,
            "height_scan_clip": 5.0,
            "height_scan_min_dist": 0.30,
            "height_scan_max_dist": 1.30,
            "obs_terms": obs_terms,
            "obs_scales": {
                "base_lin_vel": 1.0,
                "ang_vel": 1.0,
                "projected_gravity": 1.0,
                "cmd_lin_vel": 1.0,
                "cmd_ang_vel": 1.0,
                "dof_pos": 1.0,
                "dof_vel": 1.0,
                "height_scan": hs_scale,
            },
            "default_leg_angles": default_pos_29[:12],
            "default_upper_angles": default_pos_29[12:],
            "leg_kps": stiffness_29[:12],
            "leg_kds": damping_29[:12],
            "upper_kps": upper_kps,
            "upper_kds": upper_kds,
        },
    }
    if args.v2:
        cfg["router"].update(
            {
                "crouch_height_m": 0.57,           # planted-feet tactical crouch (pelvis above ground)
                "crouch_height_range_m": [0.54, 0.66],
                "crouch_max_height_m": 0.70,       # stance cmd below this = crouch posture class
                "kneel_height_m": 0.38,            # one-knee kneel CODE (policy plants right shank, pelvis ~0.43 m)
                "kneel_max_height_m": 0.45,
                "crouch_waist_pitch_rad": 0.12,    # torso pitched forward in crouch (shoulders keep barrel level)
                "crouch_sprint_keeps_crouch": True,  # Shift while crouched = crouch-RUN
                "stance_snap_kneel": True,         # kneel code is a discrete step (as trained), no smoothing via gap
                "crouch_min_height_m": 0.54,
                "kneel_entry_via_crouch_s": 0.8,   # K from standing: drop into the crouch first, then kneel
                "kneel_entry_max_cmd_speed": 0.15,  # ...and only once the velocity command has slewed ~to rest
                "sprint_turn_slowdown": 3.0,       # shed sprint speed during hard turns (m/s per rad/s of yaw rate above 0.3)
                "sprint_yaw_trim": -0.15,           # cancel the shipped checkpoint's yaw-rate bias at full sprint
                "kneel_zero_twist": True,          # the kneel is static (trained with zero twist)
                "kneel_aim_pitch_bias_rad": -0.12,  # level the barrel in the upright one-knee kneel (matches standing)
                # no move input -> closed-loop hold of position/heading via velocity commands (policy creeps otherwise)
                "idle_hold": {"kp_pos": 2.0, "kp_yaw": 1.5, "max_v": 0.35, "max_wz": 0.5, "leash_m": 0.25, "deadband_m": 0.03, "hold_pos_while_turning": False},
            }
        )
        cfg["policy"]["sprint_lin_vel_x"] = 4.0
        cfg["policy"]["crouch_run_lin_vel_x"] = float(args.crouch_run_lin_vel_x)
        cfg["policy"]["max_lin_vel_y"] = 0.50
        # the 29-DOF GENERAL/athletic policy (rifle slung) keeps the v1 command limits
        cfg["policy"]["general_cmd_limits"] = {"sprint_lin_vel_x": 1.45, "max_lin_vel_y": 0.45}
        # Carry over sibling-skill keys (kick breach etc.) from the v1 config so the v2 config is a drop-in.
        if DEFAULT_CFG_OUT.exists():
            base = yaml.safe_load(DEFAULT_CFG_OUT.read_text(encoding="utf-8")) or {}
            for key, val in base.items():
                if key not in cfg:
                    cfg[key] = val
    if args.sprint_lin_vel_x is not None:
        cfg["policy"]["sprint_lin_vel_x"] = float(args.sprint_lin_vel_x)
    args.config_out.resolve().write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    print(f"[export] Wrote GNDM unified config: {args.config_out} (obs_dim={obs_dim}, act_dim={act_dim})")


if __name__ == "__main__":
    main()
