#!/usr/bin/env python3
"""Evaluate & Film Option A (Unified 31-DOF Unitree G1+ Camera-Aware AMP-WBC) in 500 Hz 78-Hull CoACD MuJoCo.

ONE single 50 Hz policy controls ALL 31 DOFs jointly (legs + waist + arms + 2-DOF gimbaling head):
  - ZERO separate arm override fighting leg balance!
  - ZERO hardcoded target coordinates in the Actor — detects red targets directly from the robot's
    actual onboard `head_rgbd` RGB + Depth camera pixels `(u_cam, v_cam, depth_m)`!
  - Full 78-hull CoACD Inspire DFQ + Halo CE Magnum (rubber hands removed, zero internal Magnum collisions)
  - 12 onboard Inspire `<touch>` tactile force sensors + zero cheat forces (`qfrc_applied == 0`)

Renders a synchronized 4-panel MP4 (`1280x720`, 2x2 grid):
  - Top-Left:     3rd-Person Chase Cam (full G1+ body + gimbaling head + green/red muzzle sightline)
  - Top-Right:    Front / Course Cam (threat POV + red target posts)
  - Bottom-Left:  Robot's Actual `head_rgbd` First-Person Camera (with live green target lock reticle!)
  - Bottom-Right: Close-Up 78-Hull CoACD Hand-Cam (24-DOF Inspire DFQ fingers + live `<touch>` Newtons)

Outputs:
  - `.agents/option_a_g1_plus_camera_wbc.mp4`
  - `.agents/option_a_g1_plus_camera_wbc_sb12.png`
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
import yaml

from sim.tactical_evasion.run_motionbricks_sonic_physics import SONIC_CONSTS
from sim.unified_wbc.train_g1_plus_camera_wbc import (
    CKPT_DIR,
    HMAP_GX,
    HMAP_GY,
    MAX_RAY_M,
    N_DOF,
    PROPRIO_FRAME_DIM,
    PROPRIO_HIST_LEN,
    RAY_ANGLES,
    G1PlusCameraAMPActorCritic,
)
from sim.weapons.attach_dexgrasp_to_kimodo import ALL_24_FINGER_JOINTS
from sim.weapons.build_g1_inspire_magnum_xml import build_sonic_inspire_magnum_xml
from sim.weapons.dexgrasp_inspire_magnum import OUT_YAML as DEXGRASP_YAML, InspireForceGraspController

REPO_ROOT = Path(__file__).resolve().parents[2]
CKPT_PATH = CKPT_DIR / "g1_plus_camera_amp_wbc_v2.pt"


def detect_target_in_head_rgbd(rgb: np.ndarray, depth: np.ndarray) -> tuple[float, float, float, float]:
    """Zero-privilege red-target detector from onboard `head_rgbd` pixels (robust to lighting!)."""
    r = rgb[:, :, 0].astype(np.float32)
    g = rgb[:, :, 1].astype(np.float32)
    b = rgb[:, :, 2].astype(np.float32)
    # Ratio-based red mask works under both direct and oblique lighting
    mask = (r > 90.0) & (r / (g + b + 1.0) > 1.45) & (r - g > 45.0)
    if int(mask.sum()) < 8:
        return 0.0, 0.0, 0.0, 1.0
    ys, xs = np.nonzero(mask)
    h, w = rgb.shape[:2]
    u_n = float(xs.mean() / (w - 1) * 2.0 - 1.0)
    v_n = float(ys.mean() / (h - 1) * 2.0 - 1.0)
    d_m = float(np.median(depth[ys, xs]))
    return 1.0, u_n, v_n, min(d_m / 6.0, 1.0)


def scan_lidar_and_hmap(
    pos: np.ndarray, yaw: float, walls: list[tuple[float, float, float, float, float]]
) -> tuple[np.ndarray, float]:
    rx, ry = float(pos[0]), float(pos[1])
    ang = yaw + RAY_ANGLES
    dx, dy = np.cos(ang), np.sin(ang)
    dx_s = np.where(np.abs(dx) < 1e-6, 1e-6, dx)
    dy_s = np.where(np.abs(dy) < 1e-6, 1e-6, dy)

    rays_knee = np.full(len(RAY_ANGLES), MAX_RAY_M, dtype=np.float32)
    rays_chest = np.full(len(RAY_ANGLES), MAX_RAY_M, dtype=np.float32)
    gx, gy = HMAP_GX.reshape(-1), HMAP_GY.reshape(-1)
    cy_y, sy_y = math.cos(yaw), math.sin(yaw)
    wx_g = rx + cy_y * gx - sy_y * gy
    wy_g = ry + sy_y * gx + cy_y * gy
    hmap = np.zeros_like(wx_g, dtype=np.float32)
    min_dw = 99.0

    for cx, cy, hx, hy, fh in walls:
        tx1, tx2 = (cx - hx - rx) / dx_s, (cx + hx - rx) / dx_s
        ty1, ty2 = (cy - hy - ry) / dy_s, (cy + hy - ry) / dy_s
        tmin = np.maximum(np.minimum(tx1, tx2), np.minimum(ty1, ty2))
        tmax = np.minimum(np.maximum(tx1, tx2), np.maximum(ty1, ty2))
        hit = (tmax >= np.maximum(0.0, tmin)) & (tmin > 0.0) & (tmin < MAX_RAY_M)
        d_raw = np.where(hit, tmin, MAX_RAY_M).astype(np.float32)
        rays_knee = np.minimum(rays_knee, d_raw)
        if fh >= 1.15:
            rays_chest = np.minimum(rays_chest, d_raw)
        in_w = (np.abs(wx_g - cx) <= hx) & (np.abs(wy_g - cy) <= hy)
        hmap = np.maximum(hmap, np.where(in_w, fh / 2.0, 0.0).astype(np.float32))
        dw = math.hypot(max(0.0, abs(rx - cx) - hx), max(0.0, abs(ry - cy) - hy))
        min_dw = min(min_dw, dw)

    return np.concatenate([rays_knee / MAX_RAY_M, rays_chest / MAX_RAY_M, hmap], axis=0), min_dw


def run_eval() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(CKPT_PATH, map_location=device, weights_only=False)
    policy = G1PlusCameraAMPActorCritic().to(device).eval()
    policy.load_state_dict(ckpt["model"])
    joint_names = list(ckpt["joint_names"])
    default_q = np.asarray(ckpt["default_q"], dtype=np.float32)
    print(f"Loaded Option A G1+ Camera-Aware WBC ({CKPT_PATH}, it={ckpt['iter']}, rew={ckpt['mean_rew']:.3f})")

    # 3-Station Staggered CQB Course with 3 Visible Red Target Posts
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
    j_slide_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "magnum_slide_joint")
    if j_slide_id >= 0:
        model.jnt_stiffness[j_slide_id] = 380.0
        model.dof_damping[model.jnt_dofadr[j_slide_id]] = 6.8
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

    dex_lib = yaml.safe_load(DEXGRASP_YAML.read_text())["grasps"]
    fctrl = InspireForceGraspController(model, dex_lib, target_force_n=2.8)
    finger_aids = {jn: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{jn}") for jn in ALL_24_FINGER_JOINTS}
    finger_qadr = {jn: int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)]) for jn in ALL_24_FINGER_JOINTS}
    finger_vadr = {jn: int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)]) for jn in ALL_24_FINGER_JOINTS}
    slide_aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_magnum_blowback")
    mag_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "halo_ce_magnum_frame")
    s_muz = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "magnum_muzzle_site")
    eq_brace_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, "left_hand_brace")

    model.vis.global_.offwidth = 640
    model.vis.global_.offheight = 360
    r_rgb = mujoco.Renderer(model, height=360, width=640)
    r_dep = mujoco.Renderer(model, height=360, width=640)
    r_dep.enable_depth_rendering()
    cam_behind = mujoco.MjvCamera(); cam_behind.distance, cam_behind.elevation, cam_behind.azimuth = 2.75, -16.0, -24.0
    cam_front = mujoco.MjvCamera();  cam_front.distance, cam_front.elevation, cam_front.azimuth = 3.55, -15.0, 152.0
    cam_hand = mujoco.MjvCamera();   cam_hand.distance, cam_hand.elevation, cam_hand.azimuth = 0.42, -8.0, 128.0

    mujoco.mj_resetData(model, data)
    data.qpos[0:3] = [0.0, 0.0, 0.79]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    data.qpos[qadr] = default_q
    for jn in ALL_24_FINGER_JOINTS:
        data.qpos[finger_qadr[jn]] = float(dex_lib["aim_2h"][jn])
    if eq_brace_id >= 0:
        data.eq_active[eq_brace_id] = 1
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    actor_ph = np.zeros((PROPRIO_HIST_LEN, PROPRIO_FRAME_DIM), dtype=np.float32)
    actor_ph[:, 3:6] = [0.0, 0.0, -1.0]
    prev_action = np.zeros(N_DOF, dtype=np.float32)

    out_mp4 = REPO_ROOT / ".agents" / "option_a_v2_g1_plus_camera_wbc.mp4"
    out_sb = REPO_ROOT / ".agents" / "option_a_v2_g1_plus_camera_wbc_sb12.png"
    ffmpeg = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", "1280x720", "-r", "50", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(out_mp4)],
        stdin=subprocess.PIPE,
    )

    st_idx, st_hold = 0, 0
    st_reached = False
    n_steps = 600  # 12.0 s @ 50 Hz
    sb_frames: list[np.ndarray] = []
    cam_vis_frames, shots, hits, wall_clips, body_hits = 0, 0, 0, 0, 0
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

        st_lbl, (tgt_x, tgt_y), opp_pos = stations[st_idx]
        if math.hypot(tgt_x - float(pos[0]), tgt_y - float(pos[1])) < 0.85:
            st_reached = True
        if st_reached:
            st_hold += 1
            if st_hold >= 120 and st_idx < len(stations) - 1:
                st_idx += 1
                st_hold = 0
                st_reached = False
        cmd_engage = 1.0 if (st_reached and st_hold >= 40) else 0.0

        # 1. REAL ONBOARD `head_rgbd` CAMERA RENDER -> ZERO-PRIVILEGE PIXEL TARGET DETECTION!
        r_rgb.update_scene(data, camera="head_rgbd")
        rgb_head = r_rgb.render().copy()
        r_dep.update_scene(data, camera="head_rgbd")
        dep_head = r_dep.render().copy()
        cam_vis, u_cam, v_cam, d_cam = detect_target_in_head_rgbd(rgb_head, dep_head)
        if cam_vis > 0.5:
            cam_vis_frames += 1

        # 2. Onboard 360° LiDAR + 9x7 heightmap + 4-frame proprioception
        lidar_hmap, d_wall = scan_lidar_and_hmap(pos, yaw, walls)
        percep = np.concatenate([lidar_hmap, [cam_vis, u_cam, v_cam, d_cam]]).astype(np.float32)

        q_cur = data.qpos[qadr].astype(np.float32)
        dq_cur = data.qvel[vadr].astype(np.float32)
        angvel_b = data.qvel[3:6].astype(np.float32)
        grav_b = (R_b.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)).astype(np.float32)
        p_now = np.concatenate([angvel_b * 0.25, grav_b, q_cur - default_q, dq_cur * 0.05], axis=0)
        actor_ph = np.roll(actor_ph, -1, axis=0)
        actor_ph[-1] = p_now

        # Open-edge bypass waypoint if earlier wall blocks next station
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

        # 3. ONE Unified 31-DOF Policy Inference (legs + waist + arms + 2-DOF gimbaling head!)
        with torch.no_grad():
            mean, _, vp = policy.forward_actor(
                torch.tensor(actor_ph.reshape(1, -1), device=device),
                torch.tensor(percep[None, :], device=device),
                torch.tensor(mission[None, :], device=device),
            )
            act = np.clip(mean[0].cpu().numpy(), -2.5, 2.5)
        prev_action = act.copy()
        target_q = default_q + act * act_scale

        # Check muzzle aim & trigger pull ONLY when target is visible in head_rgbd!
        mp = data.site_xpos[s_muz].copy()
        muz_fwd = data.site_xmat[s_muz].reshape(3, 3)[:, 0].copy()
        to_t = opp_pos - mp
        aim_err_deg = math.degrees(math.acos(float(np.clip(np.dot(muz_fwd, to_t / max(float(np.linalg.norm(to_t)), 1e-6)), -1.0, 1.0))))
        can_fire = (cam_vis > 0.5) and (d_wall > 0.40) and (aim_err_deg < 15.0)
        blow = can_fire and (step % 30 in (12, 13, 14, 15))
        if can_fire and (step % 30 == 12):
            shots += 1
            if aim_err_deg < 10.0:
                hits += 1

        grasp_st = "trigger_pull_2h" if blow else ("aim_2h" if cam_vis > 0.5 else "tuck_canted_2h")
        q_fingers_tgt, ftelem = fctrl.compute_targets(
            data, state=grasp_st, dt=0.02, left_engaged=True, index_on_trigger=(cam_vis > 0.5)
        )

        for cx, cy, hx, hy, fh in walls:
            if abs(mp[0] - cx) < hx and abs(mp[1] - cy) < hy and 0.0 <= mp[2] <= fh:
                wall_clips += 1
        if d_wall < 0.22:
            body_hits += 1

        for _ in range(10):
            qc = data.qpos[qadr]
            dqc = data.qvel[vadr]
            tau = np.clip(kp * (target_q - qc) - kd * dqc, -tlim, tlim)
            data.ctrl[act_ids] = tau
            for jn in ALL_24_FINGER_JOINTS:
                aid = finger_aids[jn]
                err = q_fingers_tgt[jn] - data.qpos[finger_qadr[jn]]
                data.ctrl[aid] = float(np.clip(2.4 * err - 0.14 * data.qvel[finger_vadr[jn]], -1.6, 1.6))
            if slide_aid >= 0:
                data.ctrl[slide_aid] = -0.028 if blow else 0.0
            mujoco.mj_step(model, data)
            max_cheat = max(max_cheat, float(np.abs(data.qfrc_applied).max()) + float(np.abs(data.xfrc_applied).max()))

        # 4-panel render
        def _add_laser(scene: mujoco.MjvScene) -> None:
            if cam_vis > 0.5 and scene.ngeom < scene.maxgeom:
                p0 = mp.astype(np.float64)
                p1 = (mp + muz_fwd * 5.0).astype(np.float64)
                g = scene.geoms[scene.ngeom]
                mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.008 if blow else 0.004, p0, p1)
                g.rgba[:] = [1.0, 0.2, 0.15, 0.9] if blow else [0.15, 0.95, 0.45, 0.55]
                scene.ngeom += 1

        cam_behind.lookat[:] = [float(pos[0]) + 0.55, float(pos[1]), 0.92]
        r_rgb.update_scene(data, camera=cam_behind); _add_laser(r_rgb.scene)
        im_tl = Image.fromarray(r_rgb.render().copy())

        cam_front.lookat[:] = [float(pos[0]) + 0.85, float(pos[1]), 0.92]
        r_rgb.update_scene(data, camera=cam_front); _add_laser(r_rgb.scene)
        im_tr = Image.fromarray(r_rgb.render().copy())

        im_bl = Image.fromarray(rgb_head)
        dr = ImageDraw.Draw(im_bl)
        dr.line((302, 180, 315, 180), fill=(255, 255, 255), width=2)
        dr.line((325, 180, 338, 180), fill=(255, 255, 255), width=2)
        dr.line((320, 162, 320, 175), fill=(255, 255, 255), width=2)
        dr.line((320, 185, 320, 198), fill=(255, 255, 255), width=2)
        if cam_vis > 0.5:
            px, py = int((u_cam + 1.0) * 0.5 * 639), int((v_cam + 1.0) * 0.5 * 359)
            dr.ellipse((px - 14, py - 14, px + 14, py + 14), outline=(50, 255, 110), width=3)

        p_mag = data.xpos[mag_bid]
        cam_hand.lookat[:] = [float(p_mag[0]), float(p_mag[1]), float(p_mag[2]) + 0.02]
        r_rgb.update_scene(data, camera=cam_hand)
        im_br = Image.fromarray(r_rgb.render().copy())

        ny_deg = math.degrees(float(q_cur[30]))
        np_deg = math.degrees(float(q_cur[29]))
        ImageDraw.Draw(im_tl).text((10, 8), f"G1+ 31-DOF CHASE | {st_lbl} | x={pos[0]:.1f}m z={pos[2]:.2f}m", fill=(245, 248, 250))
        ImageDraw.Draw(im_tr).text((10, 8), f"FRONT VIEW | t={t:.1f}s neck=({ny_deg:+.0f},{np_deg:+.0f})deg clips={wall_clips}", fill=(245, 248, 250))
        ImageDraw.Draw(im_bl).text((10, 8), f"ONBOARD head_rgbd | vis={int(cam_vis)} u={u_cam:+.2f} v={v_cam:+.2f} aim={aim_err_deg:.1f}deg", fill=(80, 255, 130) if cam_vis > 0.5 else (255, 175, 110))
        ImageDraw.Draw(im_br).text((10, 8), f"HAND CAM (78-CoACD) | {grasp_st} | hits={hits}/{shots} R={ftelem['R_force_N']:.0f}N cheat={max_cheat:.1f}", fill=(140, 250, 175))

        frame = Image.new("RGB", (1280, 720))
        frame.paste(im_tl, (0, 0)); frame.paste(im_tr, (640, 0))
        frame.paste(im_bl, (0, 360)); frame.paste(im_br, (640, 360))
        arr = np.asarray(frame, dtype=np.uint8)
        ffmpeg.stdin.write(arr.tobytes())
        if step % max(1, n_steps // 12) == 0 and len(sb_frames) < 12:
            sb_frames.append(arr)

    ffmpeg.stdin.close()
    ffmpeg.wait()
    if sb_frames:
        tw, th = 640, 360
        grid = Image.new("RGB", (tw * 3, th * 4), (16, 18, 22))
        for idx, fr in enumerate(sb_frames[:12]):
            tile = Image.fromarray(fr).resize((tw, th), Image.Resampling.LANCZOS)
            grid.paste(tile, ((idx % 3) * tw, (idx // 3) * th))
        grid.save(out_sb)

    print(
        f"DONE Option A Eval: {out_mp4}\n"
        f"  fell={fell}, max_x={max_x:.2f}m, min_z={min_z:.2f}m, cam_vis={100.0*cam_vis_frames/n_steps:.1f}%\n"
        f"  shots={shots}, hits={hits}, wall_clips={wall_clips}, body_hits={body_hits}, cheat={max_cheat:.1f}"
    )


if __name__ == "__main__":
    run_eval()
