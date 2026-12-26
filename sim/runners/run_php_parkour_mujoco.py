#!/usr/bin/env python3
"""Headless MuJoCo + RealSense D435i depth runner for official `amazon-far/php_parkour` ONNX student.

Zero cheat forces (`qfrc_applied == 0`, `xfrc_applied == 0`).
Runs `datasets/php_parkour_student/depth_backbone.onnx` + `student.onnx` directly in MuJoCo at
50 Hz policy / 500 Hz physics with the exact Holosoma D435i depth camera pipeline:
  - Camera mounted on `torso_link` at pos=(0.01, 0.01, 0.44), pitched down 27 deg, hfov=89.5 deg
  - Render 106x60 metric depth -> crop [2:, 4:-4] -> clip [0.3, 3.0] -> bicubic antialias to 58x87
    -> normalize (depth - 0.3) / 2.7 - 0.5 -> `depth_backbone.onnx` -> 32-dim latent
  - 140-dim obs = [actions(29) | base_ang_vel(3) | dof_pos(29) | dof_vel(29) |
                   torso_projected_gravity(3) | vel_cmd_onehot(15) | depth_latent(32)]
  - Pure PD joint torques using exact ONNX metadata (`kp`, `kd`, `default_joint_pos`, `joint_names`).
"""

from __future__ import annotations

import argparse
import glob
import math
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import onnxruntime as ort
from PIL import Image
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
PHP_ROOT = REPO_ROOT / "thirdparty" / "php_parkour"
G1_XML = PHP_ROOT / "motion_matching" / "motion_matching" / "assets" / "robots" / "unitree_description" / "mjcf" / "g1.xml"


def _build_scene_xml(out_xml: Path, course: str, joint_names: list[str]) -> Path:
    tree = ET.parse(G1_XML)
    root = tree.getroot()

    mesh_dir = (G1_XML.parent.parent / "meshes" / "g1").resolve()
    comp = root.find("compiler")
    if comp is None:
        comp = ET.SubElement(root, "compiler")
    comp.set("meshdir", str(mesh_dir))

    opt = root.find("option")
    if opt is None:
        opt = ET.SubElement(root, "option")
    opt.set("timestep", "0.002")  # 500 Hz exact Holosoma sim2sim
    opt.set("gravity", "0 0 -9.81")

    vis = root.find("visual")
    if vis is None:
        vis = ET.SubElement(root, "visual")
    gl = vis.find("global")
    if gl is None:
        gl = ET.SubElement(vis, "global")
    gl.set("offwidth", "1920")
    gl.set("offheight", "1080")
    hl = vis.find("headlight")
    if hl is None:
        hl = ET.SubElement(vis, "headlight")
    hl.set("ambient", "0.45 0.48 0.52")
    hl.set("diffuse", "0.72 0.72 0.70")

    asset = root.find("asset")
    if asset is None:
        asset = ET.SubElement(root, "asset")
    ET.SubElement(asset, "texture", type="skybox", builtin="gradient", rgb1="0.46 0.66 0.86", rgb2="0.16 0.22 0.30", width="512", height="2048")
    ET.SubElement(asset, "texture", name="tex_gnd", type="2d", builtin="checker", rgb1="0.22 0.30 0.42", rgb2="0.18 0.25 0.36", width="512", height="512")
    ET.SubElement(asset, "material", name="mat_gnd", texture="tex_gnd", texrepeat="40 40", reflectance="0.06")
    ET.SubElement(asset, "material", name="mat_box1", rgba="0.82 0.42 0.16 1")
    ET.SubElement(asset, "material", name="mat_box2", rgba="0.22 0.58 0.76 1")
    ET.SubElement(asset, "material", name="mat_box3", rgba="0.34 0.68 0.40 1")

    # Mount RealSense D435i depth camera on torso_link:
    # Holosoma G1FlatRsD435iConfig: pos=(0.01, 0.01, 0.44), pitch down 27 deg, hfov=89.5 deg @ 106x60
    # MuJoCo camera looks along -Z, +X right, +Y up.
    # For robot facing +X, +Y left, +Z up, pitched down by theta=27 deg:
    #   forward = (cos(theta), 0, -sin(theta))  -> cam_z = -forward = (-cos(theta), 0, sin(theta))
    #   cam_x (right) = (0, -1, 0)
    #   cam_y (up) = cam_z x cam_x = (sin(theta), 0, cos(theta))
    theta = math.radians(27.0)
    fovy_deg = math.degrees(2.0 * math.atan(math.tan(math.radians(89.5) / 2.0) * (60.0 / 106.0)))
    xyaxes = f"0 -1 0 {math.sin(theta):.6f} 0 {math.cos(theta):.6f}"
    torso = None
    for b in root.iter("body"):
        if b.attrib.get("name") == "torso_link":
            torso = b
            break
    assert torso is not None, "torso_link not found in g1.xml"
    ET.SubElement(
        torso,
        "camera",
        name="d435i_depth",
        pos="0.01 0.01 0.44",
        xyaxes=xyaxes,
        fovy=f"{fovy_deg:.3f}",
    )

    wb = root.find("worldbody")
    assert wb is not None
    ET.SubElement(wb, "light", directional="true", castshadow="true", pos="12 8 18", dir="-0.4 -0.3 -0.86", diffuse="1.0 0.98 0.94")
    existing_floor = next((g for g in root.iter("geom") if g.attrib.get("name") == "floor"), None)
    if existing_floor is not None:
        existing_floor.set("material", "mat_gnd")
        existing_floor.set("size", "50 50 0.1")
        existing_floor.set("friction", "1.0 0.005 0.0001")
    else:
        ET.SubElement(wb, "geom", name="php_floor", type="plane", size="50 50 0.1", material="mat_gnd", friction="1.0 0.005 0.0001")

    if course == "steps":
        # Real PHP parkour course: 0.58m box -> 1.16m second tier -> 0.58m step down -> ground
        ET.SubElement(wb, "geom", name="box_58a", type="box", pos="3.2 0.0 0.29", size="1.2 3.5 0.29", material="mat_box1", friction="1.0 0.005 0.0001")
        ET.SubElement(wb, "geom", name="box_116", type="box", pos="5.8 0.0 0.58", size="1.4 3.5 0.58", material="mat_box2", friction="1.0 0.005 0.0001")
        ET.SubElement(wb, "geom", name="box_58b", type="box", pos="8.4 0.0 0.29", size="1.2 3.5 0.29", material="mat_box3", friction="1.0 0.005 0.0001")
    elif course == "high76":
        # Direct 0.76 m high box climb -> runway -> drop off
        ET.SubElement(wb, "geom", name="box_76", type="box", pos="3.4 0.0 0.38", size="1.6 3.5 0.38", material="mat_box2", friction="1.0 0.005 0.0001")

    if root.find("actuator") is None:
        # Exact Unitree G1 29-DOF motor effort limits [Nm]
        eff_map = {
            "hip_pitch": 88.0, "hip_roll": 139.0, "hip_yaw": 88.0,
            "knee": 139.0, "ankle_pitch": 50.0, "ankle_roll": 50.0,
            "waist_yaw": 88.0, "waist_roll": 50.0, "waist_pitch": 50.0,
            "shoulder": 25.0, "elbow": 25.0, "wrist_roll": 25.0,
            "wrist_pitch": 5.0, "wrist_yaw": 5.0,
        }
        act_el = ET.SubElement(root, "actuator")
        for jn in joint_names:
            lim = 25.0
            for k, v in eff_map.items():
                if k in jn:
                    lim = v
                    break
            ET.SubElement(act_el, "motor", name=f"m_{jn}", joint=jn, ctrlrange=f"{-lim:.1f} {lim:.1f}")

    out_xml.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(out_xml, encoding="utf-8", xml_declaration=True)
    return out_xml


def _parse_csv_floats(s: str) -> np.ndarray:
    return np.array([float(x.strip()) for x in s.split(",") if x.strip()], dtype=np.float32)


def _preprocess_depth(raw_depth: np.ndarray) -> np.ndarray:
    """Exact Holosoma DepthShmPlugin preprocessing: crop -> clip -> bicubic(58,87) -> norm."""
    near, far, empty_thresh = 0.3, 3.0, 0.05
    d = np.nan_to_num(raw_depth, nan=far, posinf=far, neginf=near).astype(np.float32)
    d = d[2:, 4:-4]  # (58, 98)
    d = np.clip(d, near, far)
    t = torch.from_numpy(np.ascontiguousarray(d))[None, None]
    t = F.interpolate(t, size=(58, 87), mode="bicubic", align_corners=False, antialias=True)
    d = t[0, 0].numpy()
    d = np.minimum(d, far)
    d = np.where(d < empty_thresh, far, d)
    return ((d - near) / (far - near) - 0.5).astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--student-dir", type=Path, default=REPO_ROOT / "datasets" / "php_parkour_student")
    ap.add_argument("--course", choices=["flat", "steps", "high76"], default="steps")
    ap.add_argument("--cmd-idx", type=int, default=6, help="Velocity command one-hot index (1=low fwd, 6=high fwd)")
    ap.add_argument("--duration", type=float, default=14.0)
    ap.add_argument("--out-mp4", type=Path, default=REPO_ROOT / ".agents" / "php_parkour_steps.mp4")
    ap.add_argument("--out-sb12", type=Path, default=REPO_ROOT / ".agents" / "php_parkour_steps_sb12.png")
    args = ap.parse_args()

    backbone_sess = ort.InferenceSession(str(args.student_dir / "depth_backbone.onnx"), providers=["CPUExecutionProvider"])
    student_sess = ort.InferenceSession(str(args.student_dir / "student.onnx"), providers=["CPUExecutionProvider"])

    meta = student_sess.get_modelmeta().custom_metadata_map
    joint_names = [x.strip() for x in meta["joint_names"].split(",") if x.strip()]
    kp = _parse_csv_floats(meta["kp"])
    kd = _parse_csv_floats(meta["kd"])
    default_q = _parse_csv_floats(meta["default_joint_pos"])
    act_scale = _parse_csv_floats(meta["action_scale"])
    assert len(joint_names) == 29

    scene_xml = _build_scene_xml(REPO_ROOT / ".agents" / f"php_g1_{args.course}.xml", args.course, joint_names)
    m = mujoco.MjModel.from_xml_path(str(scene_xml))
    d = mujoco.MjData(m)

    q_adr = np.array([m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in joint_names], dtype=np.int32)
    v_adr = np.array([m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in joint_names], dtype=np.int32)
    # Map actuators by joint target
    jnt_ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in joint_names]
    a_ids = np.zeros(29, dtype=np.int32)
    for ai in range(m.nu):
        jid = int(m.actuator_trnid[ai, 0])
        if jid in jnt_ids:
            a_ids[jnt_ids.index(jid)] = ai
    eff_lim = np.abs(m.actuator_ctrlrange[a_ids, 1]).astype(np.float32)

    pelvis_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    torso_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
    lf_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
    rf_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")
    d435i_cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "d435i_depth")

    # Initialize upright in default_q
    mujoco.mj_resetData(m, d)
    d.qpos[0:3] = np.array([0.0, 0.0, 0.793], dtype=np.float64)
    d.qpos[3:7] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    d.qpos[q_adr] = default_q
    mujoco.mj_forward(m, d)

    # Settle for 0.4s in stand mode
    for _ in range(200):
        tau = kp * (default_q - d.qpos[q_adr]) - kd * d.qvel[v_adr]
        d.ctrl[a_ids] = np.clip(tau, -eff_lim, eff_lim)
        mujoco.mj_step(m, d)

    depth_renderer = mujoco.Renderer(m, height=60, width=106)
    depth_renderer.enable_depth_rendering()
    rgb_renderer = mujoco.Renderer(m, height=720, width=1280)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE

    args.out_mp4.parent.mkdir(parents=True, exist_ok=True)
    ff = subprocess.Popen(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1280x720", "-r", "50",
            "-i", "-", "-c:v", "libx264", "-preset", "medium", "-pix_fmt", "yuv420p", "-crf", "19",
            str(args.out_mp4),
        ],
        stdin=subprocess.PIPE,
    )

    last_action = np.zeros(29, dtype=np.float32)
    vel_cmd = np.zeros(15, dtype=np.float32)
    time_step = np.zeros((1, 1), dtype=np.float32)

    n_ticks = int(args.duration * 50)
    max_x, max_pz, min_pz, max_fz = 0.0, 0.0, 9.9, 0.0
    fell = False
    down_ticks = 0
    max_cheat_qfrc, max_cheat_xfrc = 0.0, 0.0
    lookat = d.xpos[pelvis_bid].copy()

    for t in range(n_ticks):
        # Stand for first 0.5s, then steady forward (only steer gently when upright & >35 deg off-heading)
        vel_cmd[:] = 0.0
        if t < 25:
            vel_cmd[0] = 1.0
        else:
            pel_R = d.xmat[pelvis_bid].reshape(3, 3)
            torso_rzz_cur = float(d.xmat[torso_bid].reshape(3, 3)[2, 2])
            yaw = math.atan2(float(pel_R[1, 0]), float(pel_R[0, 0]))
            err_deg = math.degrees(math.atan2(math.sin(-yaw), math.cos(-yaw)))
            if args.cmd_idx == 6 and torso_rzz_cur > 0.85:
                if err_deg > 38.0:
                    c_idx = 7
                elif err_deg < -38.0:
                    c_idx = 9
                else:
                    c_idx = 6
            else:
                c_idx = args.cmd_idx
            vel_cmd[c_idx] = 1.0

        # Render D435i depth @ 50 Hz (or every tick)
        depth_renderer.update_scene(d, camera=d435i_cid)
        raw_depth = depth_renderer.render()
        proc_depth = _preprocess_depth(raw_depth)
        depth_latent = backbone_sess.run(["depth_latent"], {"depth_image": proc_depth[None]})[0][0]

        # Build exact 140-dim obs:
        # [actions(29) | base_ang_vel(3) | dof_pos(29) | dof_vel(29) | torso_proj_g(3) | vel_cmd(15) | depth_latent(32)]
        base_ang_vel = d.qvel[3:6].astype(np.float32)
        dof_pos = (d.qpos[q_adr] - default_q).astype(np.float32)
        dof_vel = d.qvel[v_adr].astype(np.float32)
        torso_R = d.xmat[torso_bid].reshape(3, 3)
        proj_g = (-torso_R[2, :]).astype(np.float32)

        obs = np.concatenate([last_action, base_ang_vel, dof_pos, dof_vel, proj_g, vel_cmd, depth_latent], axis=0)[None].astype(np.float32)
        act = np.clip(student_sess.run(["actions"], {"obs": obs, "time_step": time_step})[0][0], -100.0, 100.0)
        last_action = act.copy()
        q_des = default_q + act * act_scale

        # 10 physics substeps @ 500 Hz
        for _ in range(10):
            tau = kp * (q_des - d.qpos[q_adr]) - kd * d.qvel[v_adr]
            d.ctrl[a_ids] = np.clip(tau, -eff_lim, eff_lim)
            mujoco.mj_step(m, d)
            max_cheat_qfrc = max(max_cheat_qfrc, float(np.max(np.abs(d.qfrc_applied))))
            max_cheat_xfrc = max(max_cheat_xfrc, float(np.max(np.abs(d.xfrc_applied))))

        px, py, pz = float(d.xpos[pelvis_bid, 0]), float(d.xpos[pelvis_bid, 1]), float(d.xpos[pelvis_bid, 2])
        fz = min(float(d.xpos[lf_bid, 2]), float(d.xpos[rf_bid, 2]))
        torso_rzz = float(d.xmat[torso_bid].reshape(3, 3)[2, 2])
        max_x = max(max_x, px)
        max_pz = max(max_pz, pz)
        min_pz = min(min_pz, pz)
        max_fz = max(max_fz, fz)
        # Honest fall check: torso flat/inverted for > 1.2s (allows 0.8s hands-on-ledge climb crouch!)
        if torso_rzz < 0.30:
            down_ticks += 1
            if down_ticks > 60:
                fell = True
        else:
            down_ticks = 0

        # Clean rotating camera tracking ONLY the robot pelvis
        lookat = 0.88 * lookat + 0.12 * np.array([px, py, max(0.75, pz)])
        cam.lookat[:] = lookat
        cam.azimuth = (120.0 + t * 0.25) % 360.0
        cam.elevation = -18.0
        cam.distance = 3.6
        rgb_renderer.update_scene(d, cam)
        assert ff.stdin is not None
        ff.stdin.write(rgb_renderer.render().tobytes())

    assert ff.stdin is not None
    ff.stdin.close()
    ff.wait()

    # Extract 12-frame chronological storyboard
    tmp_pat = f"/tmp/php_{args.course}_%02d.png"
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(args.out_mp4), "-vf", f"fps=12/{args.duration:.2f},scale=640:360", tmp_pat],
        check=True,
    )
    fs = sorted(glob.glob(f"/tmp/php_{args.course}_*.png"))[:12]
    grid = Image.new("RGB", (640 * 4, 360 * 3))
    for i, f in enumerate(fs):
        grid.paste(Image.open(f), ((i % 4) * 640, (i // 4) * 360))
    grid.save(args.out_sb12)

    end_x, end_z = float(d.xpos[pelvis_bid, 0]), float(d.xpos[pelvis_bid, 2])
    print(
        f"[PHP-Parkour-MuJoCo] course={args.course} cmd={args.cmd_idx} ({args.duration:.1f}s) | "
        f"FELL={fell} | max_x={max_x:.2f}m end_x={end_x:.2f}m | "
        f"pel_z=[{min_pz:.2f},{max_pz:.2f}] end_z={end_z:.2f}m | max_both_feet_z={max_fz:.2f}m | "
        f"cheat_qfrc={max_cheat_qfrc} cheat_xfrc={max_cheat_xfrc} | sb12={args.out_sb12}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
