#!/usr/bin/env python3
"""Refilm Option A (31-DOF Unitree G1+ Camera-Aware AMP-WBC) WITHOUT aiming/laser — focused on Walking + Gimbaling Head.

Renders a synchronized 3-panel MP4 (`1440x480`):
  - Left:   Tight Head/Torso Close-Up (clearly showing `neck_yaw` & `neck_pitch` gimbaling in real time!)
  - Center: Full-Body 3rd-Person Walking View (inspecting the pure 31-DOF bipedal walking gait around Wall 1 -> Station 2)
  - Right:  Robot's Actual First-Person `head_rgbd` RGB Camera (no laser/shooting, pure active-vision tracking)

Outputs:
  - `.agents/option_a_g1_plus_head_and_walk.mp4`
  - `.agents/option_a_g1_plus_head_and_walk_sb12.png`
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess

os.environ.setdefault("MUJOCO_GL", "osmesa")

import mujoco
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation as R
import torch

from sim.tactical_evasion.run_motionbricks_sonic_physics import SONIC_CONSTS
from sim.unified_wbc.eval_g1_plus_camera_wbc import (
    CKPT_PATH,
    detect_target_in_head_rgbd,
    scan_lidar_and_hmap,
)
from sim.unified_wbc.train_g1_plus_camera_wbc import (
    N_DOF,
    PROPRIO_FRAME_DIM,
    PROPRIO_HIST_LEN,
    G1PlusCameraAMPActorCritic,
)
from sim.weapons.attach_dexgrasp_to_kimodo import ALL_24_FINGER_JOINTS
from sim.weapons.build_g1_inspire_magnum_xml import build_sonic_inspire_magnum_xml
from sim.weapons.dexgrasp_inspire_magnum import OUT_YAML as DEXGRASP_YAML
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


def run_head_walk_film() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(CKPT_PATH, map_location=device, weights_only=False)
    policy = G1PlusCameraAMPActorCritic().to(device).eval()
    policy.load_state_dict(ckpt["model"])
    joint_names = list(ckpt["joint_names"])
    default_q = np.asarray(ckpt["default_q"], dtype=np.float32)

    course_walls = [
        ("st1_tall_cover",  2.05,  0.35, 0.14, 0.75, 1.85, (0.28, 0.34, 0.42, 1.0)),
        ("st2_waist_cover", 4.55, -0.35, 0.14, 0.85, 0.95, (0.50, 0.37, 0.24, 1.0)),
        ("st3_corner_wall", 7.05,  0.65, 0.14, 0.80, 1.85, (0.26, 0.38, 0.44, 1.0)),
    ]
    stations = [
        ("S1: Tall Cover",  (1.26,  0.35), np.array([4.3, -0.70, 1.12], dtype=np.float32)),
        ("S2: Waist Cover", (3.76, -0.35), np.array([7.0, -0.25, 1.12], dtype=np.float32)),
        ("S3: Corner Edge", (6.26,  0.00), np.array([9.6, -0.60, 1.12], dtype=np.float32)),
    ]
    bunkers = [(n, cx, cy, hx, hy, fh / 2.0, rgba, True) for n, cx, cy, hx, hy, fh, rgba in course_walls]
    targets = [(f"red_tgt_{i}", float(tp[0]), float(tp[1]), 0.16, 0.16, 0.65, (0.94, 0.14, 0.12, 1.0), False) for i, (_, _, tp) in enumerate(stations)]
    walls = [(cx, cy, hx, hy, fh) for _, cx, cy, hx, hy, fh, _ in course_walls]

    xml_path, _ = build_sonic_inspire_magnum_xml(bunkers + targets, use_coacd=True, use_g1_plus=True)
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)

    consts = json.loads(SONIC_CONSTS.read_text())
    kp = np.concatenate([np.asarray(consts["kp"], dtype=np.float32), [45.0, 28.0]])
    kd = np.concatenate([np.asarray(consts["kd"], dtype=np.float32), [2.5, 1.8]])
    act_scale = np.concatenate([np.asarray(consts["action_scale"], dtype=np.float32), [0.35, 0.85]])

    qadr, vadr, act_ids, tlim = [], [], [], []
    for jn in joint_names:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
        qadr.append(int(model.jnt_qposadr[jid]))
        vadr.append(int(model.jnt_dofadr[jid]))
        aid = next(k for k in range(model.nu) if model.actuator_trnid[k, 0] == jid)
        act_ids.append(aid)
        tlim.append(float(model.actuator_ctrlrange[aid, 1]))
    qadr = np.array(qadr, dtype=np.int64)
    vadr = np.array(vadr, dtype=np.int64)
    act_ids = np.array(act_ids, dtype=np.int64)
    tlim = np.array(tlim, dtype=np.float32)

    head_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "head_link")
    dex_lib = yaml.safe_load(DEXGRASP_YAML.read_text())["grasps"]
    finger_aids = {jn: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{jn}") for jn in ALL_24_FINGER_JOINTS}
    finger_qadr = {jn: int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)]) for jn in ALL_24_FINGER_JOINTS}
    finger_vadr = {jn: int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)]) for jn in ALL_24_FINGER_JOINTS}
    eq_brace_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, "left_hand_brace")

    model.vis.global_.offwidth = 480
    model.vis.global_.offheight = 480
    r_rgb = mujoco.Renderer(model, height=480, width=480)
    r_dep = mujoco.Renderer(model, height=480, width=480)
    r_dep.enable_depth_rendering()
    cam_head = mujoco.MjvCamera(); cam_head.distance, cam_head.elevation, cam_head.azimuth = 0.85, -6.0, 142.0
    cam_walk = mujoco.MjvCamera(); cam_walk.distance, cam_walk.elevation, cam_walk.azimuth = 2.65, -14.0, -68.0  # crisp side-3/4 walking profile!

    mujoco.mj_resetData(model, data)
    data.qpos[0:3] = [0.0, 0.0, 0.79]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    data.qpos[qadr] = default_q
    for jn in ALL_24_FINGER_JOINTS:
        data.qpos[finger_qadr[jn]] = float(dex_lib["tuck_canted_2h"][jn])
    if eq_brace_id >= 0:
        data.eq_active[eq_brace_id] = 1
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    actor_ph = np.zeros((PROPRIO_HIST_LEN, PROPRIO_FRAME_DIM), dtype=np.float32)
    actor_ph[:, 3:6] = [0.0, 0.0, -1.0]
    prev_action = np.zeros(N_DOF, dtype=np.float32)

    out_mp4 = REPO_ROOT / ".agents" / "option_a_g1_plus_head_and_walk.mp4"
    out_sb = REPO_ROOT / ".agents" / "option_a_g1_plus_head_and_walk_sb12.png"
    ffmpeg = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", "1440x480", "-r", "50", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(out_mp4)],
        stdin=subprocess.PIPE,
    )

    st_idx, st_hold = 0, 0
    st_reached = False
    n_steps = 600  # 12.0 s
    sb_frames: list[np.ndarray] = []
    yaw_min, yaw_max = 999.0, -999.0
    pitch_min, pitch_max = 999.0, -999.0
    max_x, min_z, max_cheat = 0.0, 2.0, 0.0
    fell = False

    for step in range(n_steps):
        t = step * 0.02
        pos = data.qpos[0:3].copy()
        quat = data.qpos[3:7].copy()
        R_b = R.from_quat([quat[1], quat[2], quat[3], quat[0]]).as_matrix().astype(np.float32)
        yaw = math.atan2(float(R_b[1, 0]), float(R_b[0, 0]))
        max_x = max(max_x, float(pos[0]))
        min_z = min(min_z, float(pos[2]))
        if pos[2] < 0.32:
            fell = True

        st_lbl, (tgt_x, tgt_y), _ = stations[st_idx]
        if math.hypot(tgt_x - float(pos[0]), tgt_y - float(pos[1])) < 0.85:
            st_reached = True
        if st_reached:
            st_hold += 1
            if st_hold >= 120 and st_idx < len(stations) - 1:
                st_idx += 1; st_hold = 0; st_reached = False
        cmd_engage = 1.0 if (st_reached and st_hold >= 40) else 0.0

        r_rgb.update_scene(data, camera="head_rgbd")
        rgb_head = r_rgb.render().copy()
        r_dep.update_scene(data, camera="head_rgbd")
        dep_head = r_dep.render().copy()
        cam_vis, u_cam, v_cam, d_cam = detect_target_in_head_rgbd(rgb_head, dep_head)

        lidar_hmap, d_wall = scan_lidar_and_hmap(pos, yaw, walls)
        percep = np.concatenate([lidar_hmap, [cam_vis, u_cam, v_cam, d_cam]]).astype(np.float32)

        q_cur = data.qpos[qadr].astype(np.float32)
        dq_cur = data.qvel[vadr].astype(np.float32)
        angvel_b = data.qvel[3:6].astype(np.float32)
        grav_b = (R_b.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)).astype(np.float32)
        p_now = np.concatenate([angvel_b * 0.25, grav_b, q_cur - default_q, dq_cur * 0.05], axis=0)
        actor_ph = np.roll(actor_ph, -1, axis=0)
        actor_ph[-1] = p_now

        nav_x, nav_y = tgt_x, tgt_y
        if st_idx > 0:
            pw_cx, pw_cy, _, pw_hy, _ = walls[st_idx - 1]
            if float(pos[0]) < pw_cx + 0.30 and abs(float(pos[1]) - pw_cy) < pw_hy + 0.45:
                edge_s = 1.0 if tgt_y >= pw_cy else -1.0
                nav_x, nav_y = pw_cx + 0.10, pw_cy + edge_s * (pw_hy + 0.60)
        dx_t, dy_t = nav_x - float(pos[0]), nav_y - float(pos[1])
        dist_t = math.hypot(dx_t, dy_t)
        ang_t = math.atan2(dy_t, dx_t) - yaw
        mission = np.concatenate([
            [math.cos(ang_t), math.sin(ang_t), min(dist_t / 4.0, 1.0), cmd_engage],
            prev_action,
        ]).astype(np.float32)

        with torch.no_grad():
            mean, _, _ = policy.forward_actor(
                torch.tensor(actor_ph.reshape(1, -1), device=device),
                torch.tensor(percep[None, :], device=device),
                torch.tensor(mission[None, :], device=device),
            )
            act = np.clip(mean[0].cpu().numpy(), -2.5, 2.5)
        prev_action = act.copy()
        target_q = default_q + act * act_scale

        neck_pitch_deg = math.degrees(float(q_cur[29]))
        neck_yaw_deg = math.degrees(float(q_cur[30]))
        yaw_min, yaw_max = min(yaw_min, neck_yaw_deg), max(yaw_max, neck_yaw_deg)
        pitch_min, pitch_max = min(pitch_min, neck_pitch_deg), max(pitch_max, neck_pitch_deg)

        for _ in range(10):
            qc = data.qpos[qadr]
            dqc = data.qvel[vadr]
            tau = np.clip(kp * (target_q - qc) - kd * dqc, -tlim, tlim)
            data.ctrl[act_ids] = tau
            for jn in ALL_24_FINGER_JOINTS:
                aid = finger_aids[jn]
                err = float(dex_lib["tuck_canted_2h"][jn]) - data.qpos[finger_qadr[jn]]
                data.ctrl[aid] = float(np.clip(2.4 * err - 0.14 * data.qvel[finger_vadr[jn]], -1.6, 1.6))
            mujoco.mj_step(model, data)
            max_cheat = max(max_cheat, float(np.abs(data.qfrc_applied).max()) + float(np.abs(data.xfrc_applied).max()))

        # 3-panel render: Head Close-Up | Side-3/4 Walking Profile | First-Person head_rgbd (NO aiming laser!)
        p_head = data.xpos[head_bid]
        cam_head.lookat[:] = [float(p_head[0]), float(p_head[1]), float(p_head[2]) - 0.05]
        r_rgb.update_scene(data, camera=cam_head)
        im_l = Image.fromarray(r_rgb.render().copy())

        cam_walk.lookat[:] = [float(pos[0]) + 0.25, float(pos[1]), 0.85]
        r_rgb.update_scene(data, camera=cam_walk)
        im_c = Image.fromarray(r_rgb.render().copy())

        im_r = Image.fromarray(rgb_head)
        if cam_vis > 0.5:
            px, py = int((u_cam + 1.0) * 0.5 * 479), int((v_cam + 1.0) * 0.5 * 479)
            ImageDraw.Draw(im_r).ellipse((px - 12, py - 12, px + 12, py + 12), outline=(60, 255, 120), width=3)

        ImageDraw.Draw(im_l).text((10, 8), f"G1+ HEAD GIMBAL | yaw={neck_yaw_deg:+5.1f}deg pitch={neck_pitch_deg:+5.1f}deg", fill=(255, 225, 120))
        ImageDraw.Draw(im_c).text((10, 8), f"WALKING GAIT | {st_lbl} | t={t:.1f}s x={pos[0]:.2f}m z={pos[2]:.2f}m", fill=(245, 248, 250))
        ImageDraw.Draw(im_r).text((10, 8), f"FIRST-PERSON head_rgbd | vis={int(cam_vis)} u={u_cam:+.2f} v={v_cam:+.2f}", fill=(80, 255, 130) if cam_vis > 0.5 else (255, 175, 110))

        frame = Image.new("RGB", (1440, 480))
        frame.paste(im_l, (0, 0)); frame.paste(im_c, (480, 0)); frame.paste(im_r, (960, 0))
        arr = np.asarray(frame, dtype=np.uint8)
        ffmpeg.stdin.write(arr.tobytes())
        if step % max(1, n_steps // 12) == 0 and len(sb_frames) < 12:
            sb_frames.append(arr)

    ffmpeg.stdin.close()
    ffmpeg.wait()
    if sb_frames:
        tw, th = 720, 240
        grid = Image.new("RGB", (tw * 2, th * 6), (16, 18, 22))
        for idx, fr in enumerate(sb_frames[:12]):
            tile = Image.fromarray(fr).resize((tw, th), Image.Resampling.LANCZOS)
            grid.paste(tile, ((idx % 2) * tw, (idx // 2) * th))
        grid.save(out_sb)

    print(
        f"DONE: {out_mp4}\n"
        f"  fell={fell}, max_x={max_x:.2f}m, min_z={min_z:.2f}m, cheat={max_cheat:.1f}\n"
        f"  neck_yaw range=[{yaw_min:+.1f}deg, {yaw_max:+.1f}deg], neck_pitch range=[{pitch_min:+.1f}deg, {pitch_max:+.1f}deg]"
    )


if __name__ == "__main__":
    run_head_walk_film()
