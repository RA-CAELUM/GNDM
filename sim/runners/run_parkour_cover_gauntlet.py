#!/usr/bin/env python3
"""Prototype Tactical Parkour + Multi-Dart 50 fps Nerf Mega Cover Gauntlet in MuJoCo.

Zero cheat forces (`qfrc_applied == 0`, `xfrc_applied == 0`).
Combines:
  - `amazon-far/php_parkour` (downward 27° D435i depth student) for autonomous box climbs,
    rooftop sprints, and drop leaps across a 4-zone parkour + tactical cover arena.
  - `GNDM-FastDodge-G1-v0` (`nerf_mega_20to50_v1`) for dodging multi-dart 50 fps (15.2 m/s)
    Nerf Mega dart volleys (19 mm x 95 mm red/orange foam darts with yellow tracers).
  - Real cover occlusion via MuJoCo raycasting: cover walls and parkour boxes physically
    intercept incoming darts!
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import glob
import math
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import onnxruntime as ort
from PIL import Image

from sim.runners.run_parkour_dodge_mujoco import (
    FASTDODGE_ONNX,
    G1_XML,
    PHP_DIR,
    FastDodgeController,
    _parse_csv_floats,
    _php_preprocess_depth,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class Dart:
    active: bool
    pos: np.ndarray
    prev_pos: np.ndarray
    vel: np.ndarray
    launch_t: float
    hit_robot: bool = False
    blocked_by_cover: bool = False
    impact_pos: np.ndarray | None = None
    impact_expire_t: float = -1.0


def _build_gauntlet_xml(out_xml: Path, joint_names: list[str]) -> Path:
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
    opt.set("timestep", "0.002")  # 500 Hz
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
    hl.set("ambient", "0.46 0.48 0.52")
    hl.set("diffuse", "0.74 0.74 0.72")

    asset = root.find("asset")
    if asset is None:
        asset = ET.SubElement(root, "asset")
    ET.SubElement(asset, "texture", type="skybox", builtin="gradient", rgb1="0.48 0.68 0.88", rgb2="0.18 0.24 0.32", width="512", height="2048")
    ET.SubElement(asset, "texture", name="tex_gnd", type="2d", builtin="checker", rgb1="0.24 0.28 0.34", rgb2="0.20 0.24 0.30", width="512", height="512")
    ET.SubElement(asset, "material", name="mat_gnd", texture="tex_gnd", texrepeat="45 45", reflectance="0.05")
    ET.SubElement(asset, "material", name="mat_tier1", rgba="0.78 0.50 0.20 1")
    ET.SubElement(asset, "material", name="mat_tier2", rgba="0.26 0.56 0.74 1")
    ET.SubElement(asset, "material", name="mat_tier3", rgba="0.34 0.64 0.42 1")
    ET.SubElement(asset, "material", name="mat_cover", rgba="0.26 0.29 0.34 1")
    ET.SubElement(asset, "material", name="mat_trim", rgba="0.92 0.42 0.10 1")
    ET.SubElement(asset, "material", name="mat_turret", rgba="0.75 0.16 0.14 1")

    torso = next((b for b in root.iter("body") if b.attrib.get("name") == "torso_link"), None)
    assert torso is not None

    theta = math.radians(27.0)
    fovy_php = math.degrees(2.0 * math.atan(math.tan(math.radians(89.5) / 2.0) * (60.0 / 106.0)))
    ET.SubElement(
        torso, "camera", name="d435i_depth",
        pos="0.01 0.01 0.44",
        xyaxes=f"0 -1 0 {math.sin(theta):.6f} 0 {math.cos(theta):.6f}",
        fovy=f"{fovy_php:.3f}",
    )

    wb = root.find("worldbody")
    assert wb is not None
    ET.SubElement(wb, "light", directional="true", castshadow="true", pos="12 10 20", dir="-0.38 -0.32 -0.86", diffuse="1.0 0.98 0.94")
    existing_floor = next((g for g in root.iter("geom") if g.attrib.get("name") == "floor"), None)
    if existing_floor is not None:
        existing_floor.set("material", "mat_gnd")
        existing_floor.set("size", "60 60 0.1")
        existing_floor.set("friction", "1.0 0.005 0.0001")
    else:
        ET.SubElement(wb, "geom", name="php_floor", type="plane", size="60 60 0.1", material="mat_gnd", friction="1.0 0.005 0.0001")

    # --- 4-Zone Tactical Parkour & Cover Course ---
    # Keep >= 1.5 m clear of every climb lip so D435i depth sees a crisp horizontal ledge!
    # Zone 1 (x in [0, 4.4]): open breach + flanking cover shields set back from the lip
    ET.SubElement(wb, "geom", name="cover_z1_L", type="box", pos="2.0 2.6 0.75", size="0.22 0.70 0.75", material="mat_cover")
    ET.SubElement(wb, "geom", name="cover_z1_L_trim", type="box", pos="2.0 2.6 1.52", size="0.24 0.72 0.04", material="mat_trim")
    ET.SubElement(wb, "geom", name="cover_z1_R", type="box", pos="2.2 -2.6 0.65", size="0.22 0.65 0.65", material="mat_cover")

    # Zone 2 (x in [4.4, 8.2]): 0.58 m parkour mantle box + mid-platform flank cover shields (1.8 m past lip!)
    ET.SubElement(wb, "geom", name="tier1_box58", type="box", pos="6.3 0.0 0.29", size="1.9 4.0 0.29", material="mat_tier1", friction="1.0 0.005 0.0001")
    ET.SubElement(wb, "geom", name="cover_z2_R", type="box", pos="6.4 -2.7 1.18", size="0.22 0.75 0.60", material="mat_cover")
    ET.SubElement(wb, "geom", name="cover_z2_R_trim", type="box", pos="6.4 -2.7 1.80", size="0.24 0.77 0.04", material="mat_trim")
    ET.SubElement(wb, "geom", name="cover_z2_L", type="box", pos="6.0 2.7 1.13", size="0.22 0.70 0.55", material="mat_cover")

    # Zone 3 (x in [8.2, 12.2]): 1.16 m high rooftop + mid-rooftop parapet cover blocks (2.0 m past lip!)
    ET.SubElement(wb, "geom", name="tier2_box116", type="box", pos="10.2 0.0 0.58", size="2.0 4.0 0.58", material="mat_tier2", friction="1.0 0.005 0.0001")
    ET.SubElement(wb, "geom", name="cover_z3_L", type="box", pos="10.4 2.7 1.72", size="0.24 0.75 0.56", material="mat_cover")
    ET.SubElement(wb, "geom", name="cover_z3_L_trim", type="box", pos="10.4 2.7 2.30", size="0.26 0.77 0.04", material="mat_trim")
    ET.SubElement(wb, "geom", name="cover_z3_R", type="box", pos="10.8 -2.7 1.70", size="0.24 0.75 0.54", material="mat_cover")

    # Zone 4 (x in [12.2, 15.4]): 0.58 m drop-down tier + tactical exit cover
    ET.SubElement(wb, "geom", name="tier3_drop58", type="box", pos="13.8 0.0 0.29", size="1.6 4.0 0.29", material="mat_tier3", friction="1.0 0.005 0.0001")
    ET.SubElement(wb, "geom", name="cover_z4_L", type="box", pos="14.0 2.7 1.15", size="0.22 0.75 0.57", material="mat_cover")

    # Visual opposing dart launcher turrets downrange (shows where fire comes from!)
    ET.SubElement(wb, "geom", name="turret_base_1", type="box", pos="18.5 -1.4 0.90", size="0.35 0.35 0.90", material="mat_cover")
    ET.SubElement(wb, "geom", name="turret_head_1", type="cylinder", pos="18.2 -1.4 1.90", euler="0 90 0", size="0.12 0.35", material="mat_turret")
    ET.SubElement(wb, "geom", name="turret_base_2", type="box", pos="19.5 1.4 1.10", size="0.35 0.35 1.10", material="mat_cover")
    ET.SubElement(wb, "geom", name="turret_head_2", type="cylinder", pos="19.2 1.4 2.30", euler="0 90 0", size="0.12 0.35", material="mat_turret")

    if root.find("actuator") is None:
        eff_map = {
            "hip_pitch": 88.0, "hip_roll": 139.0, "hip_yaw": 88.0,
            "knee": 139.0, "ankle_pitch": 50.0, "ankle_roll": 50.0,
            "waist_yaw": 88.0, "waist_roll": 50.0, "waist_pitch": 50.0,
            "shoulder": 25.0, "elbow": 25.0, "wrist_roll": 25.0,
            "wrist_pitch": 5.0, "wrist_yaw": 5.0,
        }
        act_el = ET.SubElement(root, "actuator")
        for jn in joint_names:
            lim = next((v for k, v in eff_map.items() if k in jn), 25.0)
            ET.SubElement(act_el, "motor", name=f"m_{jn}", joint=jn, ctrlrange=f"{-lim:.1f} {lim:.1f}")

    out_xml.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(out_xml, encoding="utf-8", xml_declaration=True)
    return out_xml


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--speed-fps", type=float, default=50.0)
    ap.add_argument("--duration", type=float, default=18.0)
    ap.add_argument("--out-mp4", type=Path, default=REPO_ROOT / ".agents" / "parkour_cover_gauntlet_50fps.mp4")
    ap.add_argument("--out-sb12", type=Path, default=REPO_ROOT / ".agents" / "parkour_cover_gauntlet_50fps_sb12.png")
    args = ap.parse_args()

    php_bb = ort.InferenceSession(str(PHP_DIR / "depth_backbone.onnx"), providers=["CPUExecutionProvider"])
    php_st = ort.InferenceSession(str(PHP_DIR / "student.onnx"), providers=["CPUExecutionProvider"])
    php_meta = php_st.get_modelmeta().custom_metadata_map
    joint_names = [x.strip() for x in php_meta["joint_names"].split(",") if x.strip()]
    php_kp = _parse_csv_floats(php_meta["kp"])
    php_kd = _parse_csv_floats(php_meta["kd"])
    php_default_q = _parse_csv_floats(php_meta["default_joint_pos"])
    php_act_scale = _parse_csv_floats(php_meta["action_scale"])

    scene_xml = _build_gauntlet_xml(REPO_ROOT / ".agents" / "g1_parkour_cover_gauntlet.xml", joint_names)
    m = mujoco.MjModel.from_xml_path(str(scene_xml))
    d = mujoco.MjData(m)

    q_adr = np.array([m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in joint_names], dtype=np.int32)
    v_adr = np.array([m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in joint_names], dtype=np.int32)
    jnt_ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in joint_names]
    a_ids = np.zeros(29, dtype=np.int32)
    for ai in range(m.nu):
        jid = int(m.actuator_trnid[ai, 0])
        if jid in jnt_ids:
            a_ids[jnt_ids.index(jid)] = ai
    php_eff_lim = np.abs(m.actuator_ctrlrange[a_ids, 1]).astype(np.float32)

    fastdodge = FastDodgeController(FASTDODGE_ONNX, joint_names, php_default_q, php_kp, php_kd, php_eff_lim)

    pelvis_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    torso_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
    ls_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "left_shoulder_roll_link")
    rs_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "right_shoulder_roll_link")
    hit_bids = [pelvis_bid, torso_bid, ls_bid, rs_bid]
    d435i_cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "d435i_depth")

    mujoco.mj_resetData(m, d)
    d.qpos[0:3] = [0.0, 0.0, 0.793]
    d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    d.qpos[q_adr] = php_default_q
    mujoco.mj_forward(m, d)
    for _ in range(200):
        tau = php_kp * (php_default_q - d.qpos[q_adr]) - php_kd * d.qvel[v_adr]
        d.ctrl[a_ids] = np.clip(tau, -php_eff_lim, php_eff_lim)
        mujoco.mj_step(m, d)

    php_depth_renderer = mujoco.Renderer(m, height=60, width=106)
    php_depth_renderer.enable_depth_rendering()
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

    speed_mps = args.speed_fps * 0.3048
    rng = np.random.default_rng(19)
    php_last_action = np.zeros(29, dtype=np.float32)
    vel_cmd = np.zeros(15, dtype=np.float32)
    time_step = np.zeros((1, 1), dtype=np.float32)

    # Multi-dart volley schedule: 4 volleys, 9 total 50 fps Nerf Mega darts!
    # Timed cleanly between climbs so robot hits every ledge squarely at full sprint!
    dart_schedule = [
        # Volley 1 (Zone 1 open breach: 2 rapid staggered darts, leaving 1.6s to square up for 0.58m climb!)
        (1.00, -0.04, 0.25, +1.0),
        (1.55, +0.05, 0.18, -1.0),
        # Volley 2 (Zone 2 on 0.58 m box: 2 rapid staggered darts)
        (6.00, +0.05, 0.26, -1.0),
        (6.58, -0.05, 0.18, +1.0),
        # Volley 3 (Zone 3 on 1.16 m rooftop: 3-dart burst once atop the rooftop!)
        (11.40, 0.00, 0.28, +1.0),
        (11.98, -0.06, 0.18, -1.0),
        (12.55, +0.05, 0.24, +1.0),
        # Volley 4 (Zone 4 drop-down / exit sprint: 2 rapid darts)
        (15.20, +0.04, 0.22, -1.0),
        (15.78, -0.05, 0.16, +1.0),
    ]
    next_dart_idx = 0
    darts: list[Dart] = []
    shots_fired = 0
    shots_dodged = 0
    shots_blocked = 0
    shots_hit = 0
    max_simultaneous_darts = 0

    blend_alpha = 0.0
    dodge_hold_until = -1.0
    n_ticks = int(args.duration * 50)
    dt = 0.02
    max_x, max_pz = 0.0, 0.0
    down_ticks = 0
    fell = False
    max_cheat_qfrc, max_cheat_xfrc = 0.0, 0.0
    lookat = d.xpos[pelvis_bid].copy()
    geomgroup_world = np.ones(6, dtype=np.uint8)
    ray_gid_out = np.zeros(1, dtype=np.int32)

    for t in range(n_ticks):
        sim_t = t * dt
        pel_pos = d.xpos[pelvis_bid].copy()
        torso_pos = d.xpos[torso_bid].copy()
        pel_R = d.xmat[pelvis_bid].reshape(3, 3).copy()
        torso_R = d.xmat[torso_bid].reshape(3, 3).copy()
        yaw = math.atan2(float(pel_R[1, 0]), float(pel_R[0, 0]))

        # Launch scheduled 50 fps Nerf Mega darts (when upright; defer slightly if mid-mantle)
        while next_dart_idx < len(dart_schedule) and sim_t >= dart_schedule[next_dart_idx][0]:
            sched_t, lat_off, z_off, side = dart_schedule[next_dart_idx]
            if float(torso_R[2, 2]) < 0.72 and (sim_t - sched_t) < 0.9:
                break  # wait briefly for mantle finish
            next_dart_idx += 1
            dist = float(rng.uniform(8.4, 9.6))
            fwd = np.array([math.cos(yaw), math.sin(yaw), 0.0])
            lat = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
            start = torso_pos + fwd * dist + lat * (side * float(rng.uniform(0.35, 0.95))) + np.array([0.0, 0.0, 0.25])
            target = pel_pos + lat * lat_off + np.array([0.0, 0.0, z_off])
            tof = dist / speed_mps
            vel = (target - start) / tof
            vel[2] += 0.5 * 9.81 * tof
            darts.append(Dart(active=True, pos=start.copy(), prev_pos=start.copy(), vel=vel, launch_t=sim_t))
            shots_fired += 1

        # Advance all active darts & check real cover wall occlusion + swept-segment robot hit!
        active_count = 0
        urgent_dart: Dart | None = None
        urgent_tti = 99.0

        for dart in darts:
            if not dart.active:
                continue
            active_count += 1
            dart.prev_pos = dart.pos.copy()
            dart.vel[2] -= 9.81 * dt
            dart.pos = dart.pos + dart.vel * dt

            seg = dart.pos - dart.prev_pos
            seg_len = float(np.linalg.norm(seg))
            if seg_len > 1e-6:
                # Real cover / obstacle occlusion check using mj_ray against world static geoms (body 0)
                hit_d = mujoco.mj_ray(m, d, dart.prev_pos, seg / seg_len, geomgroup_world, 1, -1, ray_gid_out)
                if 0.0 <= hit_d <= seg_len and ray_gid_out[0] >= 0 and m.geom_bodyid[ray_gid_out[0]] == 0:
                    dart.blocked_by_cover = True
                    dart.active = False
                    dart.impact_pos = dart.prev_pos + (seg / seg_len) * hit_d
                    dart.impact_expire_t = sim_t + 0.35
                    shots_blocked += 1
                    continue

            # Exact 3D swept-segment robot hit detection (r = 0.0095 + 0.21 = 0.2195 m)
            ab = dart.pos - dart.prev_pos
            ab2 = max(float(np.dot(ab, ab)), 1e-8)
            for bid in hit_bids:
                bp = d.xpos[bid]
                t_seg = float(np.clip(np.dot(bp - dart.prev_pos, ab) / ab2, 0.0, 1.0))
                closest = dart.prev_pos + t_seg * ab
                if float(np.linalg.norm(bp - closest)) < 0.2195:
                    dart.hit_robot = True
                    dart.active = False
                    dart.impact_pos = closest.copy()
                    dart.impact_expire_t = sim_t + 0.30
                    shots_hit += 1
                    break
            if not dart.active:
                continue

            # Check if dart passed safely behind robot
            rel_p_b = pel_R.T @ (dart.pos - pel_pos)
            rel_v_b = pel_R.T @ dart.vel
            if rel_p_b[0] < -0.40 or dart.pos[2] < 0.05 or (sim_t - dart.launch_t) > 1.05:
                dart.active = False
                shots_dodged += 1
                continue

            # Track most urgent incoming dart for reflex arbiter
            if rel_p_b[0] > -0.10 and rel_v_b[0] < -0.5:
                tti = float(rel_p_b[0] / max(-rel_v_b[0], 0.5))
                if tti < urgent_tti:
                    urgent_tti = tti
                    urgent_dart = dart

        max_simultaneous_darts = max(max_simultaneous_darts, active_count)

        # Reflex Arbiter: dodge when an unblocked dart is incoming (< 0.72 s), robot is upright,
        # AND not right on a climb lip (so we never interrupt a 0.58 m / 1.16 m mantle!)
        near_climb_lip = (3.7 <= float(pel_pos[0]) <= 5.0) or (7.5 <= float(pel_pos[0]) <= 8.9)
        if (not near_climb_lip) and urgent_dart is not None and urgent_tti < 0.72 and float(torso_R[2, 2]) > 0.74:
            dodge_hold_until = max(dodge_hold_until, sim_t + min(urgent_tti, 0.55) + 0.18)

        target_dodge = (not near_climb_lip) and (sim_t <= dodge_hold_until) and (float(torso_R[2, 2]) > 0.70)
        blend_alpha = min(1.0, blend_alpha + 0.34) if target_dodge else max(0.0, blend_alpha - 0.20)

        q_cur = d.qpos[q_adr].astype(np.float32)
        dq_cur = d.qvel[v_adr].astype(np.float32)

        # FastDodge (nerf_mega_20to50_v1) action for most urgent incoming dart
        if blend_alpha > 0.0:
            lin_b = (pel_R.T @ d.qvel[0:3]).astype(np.float32)
            ang_b = d.qvel[3:6].astype(np.float32)
            proj_g_pel = (-pel_R[2, :]).astype(np.float32)
            fd_act = fastdodge.act(
                lin_b, ang_b, proj_g_pel, q_cur, dq_cur,
                urgent_dart is not None,
                urgent_dart.pos if urgent_dart is not None else np.zeros(3),
                urgent_dart.vel if urgent_dart is not None else np.zeros(3),
                pel_pos, pel_R,
            )
            q_des_dodge = fastdodge.default_q + fastdodge.scale * fd_act
        else:
            fastdodge.prev_action = (q_cur - fastdodge.default_q) / np.maximum(fastdodge.scale, 1e-4)
            q_des_dodge = q_cur

        # PHP Parkour action (autonomous D435i depth terrain traversal + post-dodge heading recovery)
        if blend_alpha < 1.0:
            vel_cmd[:] = 0.0
            if t < 20:
                vel_cmd[0] = 1.0
            else:
                # Aim smoothly back toward course centerline y=0 while advancing +X
                des_yaw = math.atan2(-float(pel_pos[1]) * 0.75, 2.5)
                err_deg = math.degrees(math.atan2(math.sin(des_yaw - yaw), math.cos(des_yaw - yaw)))
                if float(torso_R[2, 2]) > 0.82:
                    if err_deg > 55.0:
                        c_idx = 8
                    elif err_deg > 26.0:
                        c_idx = 7
                    elif err_deg < -55.0:
                        c_idx = 10
                    elif err_deg < -26.0:
                        c_idx = 9
                    else:
                        c_idx = 6
                else:
                    c_idx = 6
                vel_cmd[c_idx] = 1.0
            php_depth_renderer.update_scene(d, camera=d435i_cid)
            proc_d = _php_preprocess_depth(php_depth_renderer.render())
            d_lat = php_bb.run(["depth_latent"], {"depth_image": proc_d[None]})[0][0]
            obs_php = np.concatenate([
                php_last_action, d.qvel[3:6].astype(np.float32), q_cur - php_default_q,
                dq_cur, (-torso_R[2, :]).astype(np.float32), vel_cmd, d_lat
            ], axis=0)[None].astype(np.float32)
            php_act = np.clip(php_st.run(["actions"], {"obs": obs_php, "time_step": time_step})[0][0], -100.0, 100.0)
            php_last_action = php_act.copy()
            q_des_php = php_default_q + php_act * php_act_scale
        else:
            php_last_action = (q_cur - php_default_q) / np.maximum(php_act_scale, 1e-4)
            q_des_php = q_cur

        a = blend_alpha
        q_des = (1.0 - a) * q_des_php + a * q_des_dodge
        kp_use = (1.0 - a) * php_kp + a * fastdodge.kp
        kd_use = (1.0 - a) * php_kd + a * fastdodge.kd
        lim_use = (1.0 - a) * php_eff_lim + a * fastdodge.eff_lim

        for _ in range(10):
            tau = kp_use * (q_des - d.qpos[q_adr]) - kd_use * d.qvel[v_adr]
            d.ctrl[a_ids] = np.clip(tau, -lim_use, lim_use)
            mujoco.mj_step(m, d)
            max_cheat_qfrc = max(max_cheat_qfrc, float(np.max(np.abs(d.qfrc_applied))))
            max_cheat_xfrc = max(max_cheat_xfrc, float(np.max(np.abs(d.xfrc_applied))))

        px, py, pz = float(d.xpos[pelvis_bid, 0]), float(d.xpos[pelvis_bid, 1]), float(d.xpos[pelvis_bid, 2])
        max_x = max(max_x, px)
        max_pz = max(max_pz, pz)
        if float(d.xmat[torso_bid].reshape(3, 3)[2, 2]) < 0.30:
            down_ticks += 1
            if down_ticks > 65:
                fell = True
        else:
            down_ticks = 0

        # Rotating chase camera tracking robot pelvis (wide enough to see cover + multi-dart volleys!)
        lookat = 0.88 * lookat + 0.12 * np.array([px, py, max(0.80, pz)])
        cam.lookat[:] = lookat
        cam.azimuth = (132.0 + t * 0.20) % 360.0
        cam.elevation = -20.0
        cam.distance = 4.3
        rgb_renderer.update_scene(d, cam)

        # Render all active 19mm x 95mm Nerf Mega darts + yellow tracers + cover impact sparks!
        scn = rgb_renderer.scene
        for dart in darts:
            if dart.active and scn.ngeom < scn.maxgeom - 3:
                v_norm = max(float(np.linalg.norm(dart.vel)), 1e-6)
                v_dir = dart.vel / v_norm
                p_back = dart.pos - v_dir * 0.075
                p_mid = dart.pos + v_dir * 0.005
                p_tip = dart.pos + v_dir * 0.020
                for p0, p1, rad, col in (
                    (p_back, p_mid, 0.0095, [0.96, 0.12, 0.10, 1.0]),
                    (p_mid, p_tip, 0.0098, [1.0, 0.45, 0.05, 1.0]),
                    (p_back - dart.vel * 0.045, p_back, 0.006, [1.0, 0.90, 0.12, 0.85]),
                ):
                    g = scn.geoms[scn.ngeom]
                    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).ravel(), np.array(col, dtype=np.float32))
                    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, rad, p0, p1)
                    scn.ngeom += 1
            elif dart.impact_pos is not None and sim_t <= dart.impact_expire_t and scn.ngeom < scn.maxgeom - 1:
                g = scn.geoms[scn.ngeom]
                col = [1.0, 0.65, 0.10, 0.9] if dart.blocked_by_cover else [1.0, 0.1, 0.1, 0.9]
                mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.045, 0.0, 0.0]), dart.impact_pos, np.eye(3).ravel(), np.array(col, dtype=np.float32))
                scn.ngeom += 1

        assert ff.stdin is not None
        ff.stdin.write(rgb_renderer.render().tobytes())

    for dart in darts:
        if dart.active:
            shots_dodged += 1

    assert ff.stdin is not None
    ff.stdin.close()
    ff.wait()

    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(args.out_mp4), "-vf", f"fps=12/{args.duration:.2f},scale=640:360", "/tmp/pcg_%02d.png"],
        check=True,
    )
    fs = sorted(glob.glob("/tmp/pcg_*.png"))[:12]
    grid = Image.new("RGB", (640 * 4, 360 * 3))
    for i, f in enumerate(fs):
        grid.paste(Image.open(f), ((i % 4) * 640, (i // 4) * 360))
    grid.save(args.out_sb12)

    print(
        f"[Parkour+Cover+MultiDart] speed={args.speed_fps:.0f}fps ({speed_mps:.1f}m/s) | "
        f"FIRED={shots_fired} (max_sim={max_simultaneous_darts}) | DODGED={shots_dodged} BLOCKED_BY_COVER={shots_blocked} HITS={shots_hit} | "
        f"FELL={fell} | max_x={max_x:.2f}m max_pz={max_pz:.2f}m | "
        f"cheat_qfrc={max_cheat_qfrc} cheat_xfrc={max_cheat_xfrc} | mp4={args.out_mp4}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
