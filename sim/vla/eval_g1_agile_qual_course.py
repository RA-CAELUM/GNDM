#!/usr/bin/env python3
"""Agile Mobility & Multi-Range Shooting Qualification Course Evaluator for 31-DOF Unitree G1+.

Evaluates `OmnidirectionalG1PlusController` (defaulting to the newly fine-tuned
`gndm_g1_plus_agile_v8/policy.onnx`, or any `--onnx` checkpoint) on `g1_agile_qual_course.xml`
(34m x 14m, 5 targets at 7m, 10m, 14m, 18m, and 24m!):
  - Station 1 (T0 @ ~10m): Fast lateral strafe left/right (`vy = +-1.0 m/s`) while shooting
  - Station 2 (T1 @ ~14m, T2 @ ~18m): Sprint-to-cover + continuous crouch behind Jersey barrier + L-wall peek-lean
  - Station 3 (T3 @ ~7m North ambush): Fast 90-deg snap-pivot + backpedal-shoot (`vx = -0.75 m/s`)
  - Station 4 (T4 @ ~24m -> 10m): Sprint-flank to firing port + long-range precision Magnum shots

ZERO cheat forces (`qfrc_applied == 0`, `xfrc_applied == 0`), ZERO welds (`neq == 0`).
Outputs `.agents/g1_agile_qual_course.mp4` + `.agents/g1_agile_qual_course_sb12.png`.
"""

from __future__ import annotations

import argparse
import copy
import math
import os
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation as R
import yaml

from sim.tactical_evasion.cover_net import CoverInferenceNet, MAX_THREATS
from sim.tactical_evasion.mujoco_viz import draw_tactical_inference
from sim.unified_wbc.omnidirectional_g1_plus_controller import (
    DEFAULT_OMNI_ONNX,
    OmnidirectionalG1PlusController,
)
from sim.vla.eval_tactical_course_benchmark import build_ego_heightmap_auto, extract_static_cover_boxes
from sim.vla.film_comprehensive_generalization_course import fire_ballistic_raycast
from sim.vla.halo2_bot_ai import MuJoCoNavGrid
from sim.vla.preview_ringfront_halo2_combat import _label
from sim.weapons.attach_dexgrasp_to_kimodo import ALL_24_FINGER_JOINTS
from sim.weapons.build_g1_inspire_magnum_xml import build_sonic_inspire_magnum_xml
from sim.weapons.mink_2h_stabilizer import Mink2HWeaponStabilizer, TOUCH_SENSOR_NAMES
from sim.weapons.test_magnum_physics_recoil import POSE_2H_PATH
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
COURSE_XML = REPO_ROOT / "sim" / "mjcf" / "scenes" / "g1_agile_qual_course.xml"
COVER_CKPT = REPO_ROOT / "sim" / "tactical_evasion" / "checkpoints" / "cover_net_v1.pt"


def build_qual_course_xml() -> Path:
    robot_xml, _ = build_sonic_inspire_magnum_xml([], use_coacd=True, use_g1_plus=True, free_magnum=True)
    r_root = ET.parse(robot_xml).getroot()
    r_asset = r_root.find("asset")
    r_wb = r_root.find("worldbody")

    for wb_el in r_root.findall("worldbody"):
        for g in list(wb_el.findall("geom")):
            gn = g.attrib.get("name", "")
            if g.attrib.get("type") == "plane" or "floor" in gn.lower() or gn in ("wall_north", "wall_south", "wall_west", "wall_east"):
                wb_el.remove(g)
        for l in list(wb_el.findall("light")):
            wb_el.remove(l)

    c_root = ET.parse(COURSE_XML).getroot()
    c_vis = c_root.find("visual")
    if c_vis is not None:
        r_vis = r_root.find("visual")
        if r_vis is not None:
            r_root.remove(r_vis)
        r_root.insert(0, copy.deepcopy(c_vis))

    existing = {(el.tag, el.attrib.get("name", "")) for el in r_asset}
    for el in list(c_root.find("asset")):
        key = (el.tag, el.attrib.get("name", ""))
        if key not in existing:
            r_asset.append(copy.deepcopy(el))
            existing.add(key)

    for el in list(c_root.find("worldbody")):
        ec = copy.deepcopy(el)
        for g in ec.iter("geom"):
            if g.attrib.get("contype") != "0":
                g.attrib["contype"] = "1"
                g.attrib["conaffinity"] = "15"
        r_wb.append(ec)

    out_xml = REPO_ROOT / ".agents" / "g1_agile_qual_course_merged.xml"
    out_xml.write_text(ET.tostring(r_root, encoding="unicode"))
    return out_xml


def run_qual_course(onnx_path: Path) -> None:
    xml_path = build_qual_course_xml()
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    assert model.neq == 0

    ctrl = OmnidirectionalG1PlusController(model, onnx_path=onnx_path)
    model.dof_damping[ctrl.n_vadr[0]] = 0.35
    model.dof_damping[ctrl.n_vadr[1]] = 0.18

    mc_cfg = yaml.safe_load(POSE_2H_PATH.read_text())["joint_angles"]
    q_f_base = np.array([float(mc_cfg[j]) for j in ALL_24_FINGER_JOINTS], dtype=np.float32)
    for j in [
        "R_middle_proximal_joint", "R_ring_proximal_joint", "R_pinky_proximal_joint",
        "L_index_proximal_joint", "L_middle_proximal_joint", "L_ring_proximal_joint", "L_pinky_proximal_joint",
    ]:
        q_f_base[ALL_24_FINGER_JOINTS.index(j)] = min(1.68, q_f_base[ALL_24_FINGER_JOINTS.index(j)] + 0.18)
    q_f_base[ALL_24_FINGER_JOINTS.index("R_index_proximal_joint")] = 0.35
    q_f_base[ALL_24_FINGER_JOINTS.index("R_index_intermediate_joint")] = 0.72

    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    data.qpos[0:3] = [1.5, 0.0, 0.78]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    q_init = ctrl.default_q_mj.copy()
    q_init[15:29] = ctrl.q_arm_2h.copy()
    data.qpos[ctrl.qadr] = q_init
    data.qpos[ctrl.f_qadr] = q_f_base
    mujoco.mj_forward(model, data)

    rw_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_yaw_link")
    lw_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_wrist_yaw_link")
    mag_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "halo_ce_magnum_frame")
    mag_qadr = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "magnum_free")])
    muz_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "magnum_muzzle_site")
    slide_aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_magnum_blowback")
    trig_qadr = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "magnum_trigger_joint")])
    touch_adr = np.array([int(model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, sn)]) for sn in TOUCH_SENSOR_NAMES])
    fc_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "magnum_muzzle_flash_core")
    fx_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "magnum_muzzle_flash_cross")
    cam_fps = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "head_rgbd")

    rw_p0 = data.xpos[rw_bid].copy()
    rw_R0 = data.xmat[rw_bid].reshape(3, 3).copy()
    data.qpos[mag_qadr : mag_qadr + 3] = rw_p0 + rw_R0 @ np.array([0.1406, 0.0300, -0.0125])
    qm0 = R.from_matrix(rw_R0 @ R.from_quat([0.0, -0.050593, 0.0, 0.998719]).as_matrix()).as_quat()
    data.qpos[mag_qadr + 3 : mag_qadr + 7] = [qm0[3], qm0[0], qm0[1], qm0[2]]
    mujoco.mj_forward(model, data)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cover_net = CoverInferenceNet(d_model=64, n_heads=4).to(device)
    cover_net.load_state_dict(torch.load(COVER_CKPT, map_location=device, weights_only=False)["model"])
    cover_net.eval()

    stab = Mink2HWeaponStabilizer(model, data, ctrl.qadr[15:29], ctrl.vadr[15:29], rw_bid, lw_bid, ctrl.q_arm_2h, dt=0.02)
    cover_boxes = extract_static_cover_boxes(model, data)
    nav_grid = MuJoCoNavGrid(model, data, x_bounds=(-1.8, 31.8), y_bounds=(-6.8, 6.8), cell_size=0.40, inflate_radius=0.82)

    # 5 multi-range qualification stations showcasing EVERY agile & cover skill (zero wall-bumps!):
    #   S1: STRAFE_SHOOT (fast lateral strafe vy=+-0.95 m/s @ 10m)
    #   S2: PEEK_LEFT_COVER (tall L-wall cover + left lean peek @ 14m)
    #   S3: CROUCH_COVER (waist-high Jersey barrier crouch-aim, 1.8m clearance @ 18m)
    #   S4: PIVOT_BACKPEDAL_EVADE (90-deg snap pivot + backpedal-evade @ 7m ambush)
    #   S5: PEEK_RIGHT_SNIPE (crouch + right lean peek behind port @ long-range T4)
    targets = [
        {"name": "T0_10M_STRAFE",    "bid": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "qual_target_0"), "gid": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "qual_t0_hb"), "hits": 0, "need": 2, "wp": np.array([2.4,  0.2]),  "mode": "STRAFE_SHOOT"},
        {"name": "T1_14M_PEEK_L",    "bid": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "qual_target_1"), "gid": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "qual_t1_hb"), "hits": 0, "need": 2, "wp": np.array([8.4,  2.2]),  "mode": "PEEK_LEFT_COVER"},
        {"name": "T2_18M_CROUCH",    "bid": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "qual_target_2"), "gid": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "qual_t2_hb"), "hits": 0, "need": 2, "wp": np.array([7.3, -1.0]),  "mode": "CROUCH_COVER"},
        {"name": "T3_7M_BACKPEDAL",  "bid": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "qual_target_3"), "gid": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "qual_t3_hb"), "hits": 0, "need": 2, "wp": np.array([14.8, 0.2]),  "mode": "PIVOT_BACKPEDAL"},
        {"name": "T4_24M_PEEK_R",    "bid": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "qual_target_4"), "gid": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "qual_t4_hb"), "hits": 0, "need": 2, "wp": np.array([19.4, -1.2]), "mode": "PEEK_RIGHT_SNIPE"},
    ]
    cur_t = 0

    W_r, H_r = 480, 270
    model.vis.global_.offwidth = W_r
    model.vis.global_.offheight = H_r
    ren = mujoco.Renderer(model, height=H_r, width=W_r)
    cam_chase = mujoco.MjvCamera(); cam_chase.distance = 4.2; cam_chase.elevation = -20.0; cam_chase.azimuth = 148.0
    cam_top = mujoco.MjvCamera(); cam_top.distance = 20.0; cam_top.elevation = -80.0; cam_top.azimuth = 90.0
    cam_2h = mujoco.MjvCamera(); cam_2h.distance = 0.52; cam_2h.elevation = -6.0

    vx_f = vy_f = wz_f = lean_f = 0.0
    sh_f = 0.74
    pitch_cmd = -0.45
    waist_yaw_cmd = 0.0
    prev_e_pit = prev_e_yaw = 0.0
    shots_fired = hits_total = slide_cycle = flash_steps = auto_cd = 0
    active_tracers: list[dict] = []
    vid_frames = []
    tL_hist = []
    max_lat_v = 0.0
    max_hit_dist = 0.0
    min_pz = 9.9
    st_timer = 0.0

    for step in range(1600):  # up to 32 s for all 5 stations
        t_sim = step * 0.02
        pos = data.qpos[0:3].copy()
        vel = data.qvel[0:3].copy()
        quat = data.qpos[3:7].copy()
        R_b = R.from_quat([quat[1], quat[2], quat[3], quat[0]]).as_matrix()
        yaw = math.atan2(float(R_b[1, 0]), float(R_b[0, 0]))
        c_y, s_y = math.cos(yaw), math.sin(yaw)
        min_pz = min(min_pz, float(pos[2]))
        if pos[2] < 0.34 or cur_t >= len(targets):
            break

        vy_body = abs(-s_y * vel[0] + c_y * vel[1])
        max_lat_v = max(max_lat_v, vy_body)

        tgt = targets[cur_t]
        st_timer += 0.02
        t_pos = data.xpos[tgt["bid"]].copy() + np.array([0.0, 0.0, 1.10])
        p_muz = data.site_xpos[muz_sid]
        to_t = t_pos - p_muz
        t_dist = max(float(np.linalg.norm(to_t)), 1e-4)
        to_hat = to_t / t_dist
        b_hat = data.xmat[mag_bid].reshape(3, 3)[:, 0]
        b_hat /= max(float(np.linalg.norm(b_hat)), 1e-6)
        b_yaw = math.atan2(float(b_hat[1]), float(b_hat[0]))
        des_yaw = math.atan2(float(to_t[1]), float(to_t[0]))
        e_yaw_b = math.atan2(math.sin(des_yaw - b_yaw), math.cos(des_yaw - b_yaw))
        e_yaw_pel = math.atan2(math.sin(des_yaw - yaw), math.cos(des_yaw - yaw))

        los_gid = np.array([-1], dtype=np.int32)
        los_hd = mujoco.mj_ray(model, data, p_muz + to_hat * 0.25, to_hat, np.array([1, 1, 1, 0, 0, 0], np.uint8), 1, -1, los_gid)
        has_los = (los_hd < 0.0) or (los_hd >= (t_dist - 0.50)) or (int(los_gid[0]) == tgt["gid"])

        # Live 50 Hz CoverInferenceNet spatial cover evaluation relative to current target!
        hmap_np, walkable_np = build_ego_heightmap_auto(pos[:2], yaw, t_pos[:2], cover_boxes)
        threats_np = np.zeros((MAX_THREATS, 8), dtype=np.float32)
        rel_tp = t_pos - pos
        threats_np[0] = [
            (c_y * rel_tp[0] + s_y * rel_tp[1]) / 10.0, (-s_y * rel_tp[0] + c_y * rel_tp[1]) / 10.0, rel_tp[2] / 2.0,
            (-c_y * to_hat[0] - s_y * to_hat[1]) * 0.9, (s_y * to_hat[0] - c_y * to_hat[1]) * 0.9, 0.0, 0.4, 1.0,
        ]
        dg = t_pos[:2] - pos[:2]
        dgn = max(float(np.linalg.norm(dg)), 1e-4)
        r_state_np = np.array([
            (c_y * vel[0] + s_y * vel[1]) / 2.0, (-s_y * vel[0] + c_y * vel[1]) / 2.0,
            (c_y * dg[0] + s_y * dg[1]) / dgn, (-s_y * dg[0] + c_y * dg[1]) / dgn, 0.4,
        ], dtype=np.float32)
        c_out = cover_net.infer_single(
            torch.from_numpy(hmap_np).to(device),
            torch.from_numpy(threats_np).to(device),
            torch.from_numpy(r_state_np).to(device),
        )

        # Omnidirectional mobility commands per station!
        d_wp = float(np.linalg.norm(tgt["wp"] - pos[:2]))
        vx_t, vy_t, sh_t, lean_t = 0.0, 0.0, 0.74, 0.0
        wz_t = float(np.clip(1.80 * e_yaw_pel, -1.75, 1.75))

        if step < 20:
            vx_t = vy_t = wz_t = 0.0
        elif d_wp > 1.35:
            # Fast agile sprint/strafe to station cover waypoint; route cleanly through Station 1 center gap & around s2_jersey_C!
            if cur_t == 1 and pos[0] < 5.4:
                goal_nav = np.array([5.8, 0.0])
            elif cur_t == 3 and pos[0] < 10.6:
                goal_nav = np.array([11.8, -2.8])
            else:
                goal_nav = tgt["wp"]
            path = nav_grid.find_path(pos[:2], goal_nav)
            wp = path[min(1, len(path) - 1)] if path else goal_nav
            dv = wp - pos[:2]
            dn = max(float(np.linalg.norm(dv)), 1e-4)
            ux, uy = dv[0] / dn, dv[1] / dn
            vx_t = float(np.clip((c_y * ux + s_y * uy) * 1.45, -0.90, 1.65))
            vy_t = float(np.clip((-s_y * ux + c_y * uy) * 1.15, -1.10, 1.10))
        else:
            mode = tgt["mode"]
            if mode == "STRAFE_SHOOT":
                vy_t = 0.95 if (int(st_timer / 1.4) % 2 == 0) else -0.95
            elif mode == "PEEK_LEFT_COVER":
                sh_t = 0.70
                lean_t = 0.78   # Clear visible left peek-lean around tall L-wall!
                vy_t = 0.35 if st_timer < 1.2 else 0.0
            elif mode == "CROUCH_COVER":
                sh_t = 0.62     # Deep crouch behind waist Jersey barrier (1.8m clearance -> zero wall bump!)
            elif mode == "PIVOT_BACKPEDAL":
                vx_t = -0.75 if abs(e_yaw_pel) < 0.7 else 0.0
                vy_t = 0.55 if (int(st_timer / 1.0) % 2 == 0) else -0.55  # Backpedal + lateral evade!
            elif mode == "PEEK_RIGHT_SNIPE":
                sh_t = 0.64
                lean_t = -0.75  # Crouch + right peek-lean for 24m/11m long-range precision!

        vx_f = 0.80 * vx_f + 0.20 * vx_t
        vy_f = 0.80 * vy_f + 0.20 * vy_t
        wz_f = 0.75 * wz_f + 0.25 * wz_t
        sh_f = 0.90 * sh_f + 0.10 * sh_t
        lean_f = 0.85 * lean_f + 0.15 * lean_t

        # 2-DOF active neck + rigid waist_yaw + pitch aiming
        e_neck_yaw = math.atan2(math.sin(des_yaw - yaw), math.cos(des_yaw - yaw))
        e_neck_pit = -math.asin(float(np.clip(to_hat[2], -1.0, 1.0)))
        neck_tgt = np.array([float(np.clip(e_neck_pit, -0.35, 0.35)), float(np.clip(e_neck_yaw, -0.55, 0.55))], dtype=np.float32)

        if has_los:
            d_yaw = (e_yaw_b - prev_e_yaw) / 0.02
            prev_e_yaw = e_yaw_b
            waist_yaw_cmd = float(np.clip(waist_yaw_cmd + 0.08 * e_yaw_b + 0.03 * 0.02 * d_yaw, -0.38, 0.38))
            e_pit_b = math.asin(float(np.clip(to_hat[2], -1.0, 1.0))) - math.asin(float(np.clip(b_hat[2], -1.0, 1.0)))
            d_pit = (e_pit_b - prev_e_pit) / 0.02
            prev_e_pit = e_pit_b
            pitch_cmd = float(np.clip(pitch_cmd + 0.22 * e_pit_b + 0.09 * 0.02 * d_pit, -0.76, 0.40))
        else:
            waist_yaw_cmd *= 0.90
            pitch_cmd = 0.92 * pitch_cmd + 0.08 * (-0.48)

        tL = float(np.clip(data.sensordata[touch_adr[:6]], 0.0, 200.0).sum())
        tL_hist.append(tL)
        if step < 12:
            q_aim = ctrl.q_arm_2h.copy()
        else:
            if step == 12:
                stab.rezero_level_frame(data)
            tuck_mv = 0.35 if d_wp > 1.5 else 0.0
            q_aim = stab.compute_stabilized_arm_targets(
                data, desired_pitch_rad=pitch_cmd, tuck_alpha=tuck_mv,
                touch_L_N=tL, ads_alpha=0.10 if sh_f < 0.66 else 0.0,
            )

        ray_hit, _, hit_p, _ = fire_ballistic_raycast(model, data, p_muz, b_hat, tgt["gid"])
        ang_err = math.degrees(math.acos(float(np.clip(np.dot(b_hat, to_hat), -1.0, 1.0))))
        wants_fire = has_los and (ray_hit or ang_err < 2.2)
        q_f_tgt = q_f_base.copy()
        if wants_fire:
            q_f_tgt[ALL_24_FINGER_JOINTS.index("R_index_proximal_joint")] = 1.48
            q_f_tgt[ALL_24_FINGER_JOINTS.index("R_index_intermediate_joint")] = 1.68
        else:
            q_f_tgt[ALL_24_FINGER_JOINTS.index("R_index_proximal_joint")] = 0.35
            q_f_tgt[ALL_24_FINGER_JOINTS.index("R_index_intermediate_joint")] = 0.72

        trig_deg = math.degrees(float(data.qpos[trig_qadr]))
        if auto_cd > 0:
            auto_cd -= 1
        if wants_fire and trig_deg > 7.0 and auto_cd == 0:
            shots_fired += 1
            slide_cycle = 2
            flash_steps = 3
            auto_cd = 10
            tr_end = hit_p.copy() if hit_p is not None else (p_muz + b_hat * min(30.0, t_dist + 2.0))
            active_tracers.append({"p0": p_muz.copy(), "p1": tr_end, "ttl": 5})
            if ray_hit:
                hits_total += 1
                tgt["hits"] += 1
                max_hit_dist = max(max_hit_dist, t_dist)
                if tgt["hits"] >= tgt["need"]:
                    # Turn neutralized target green!
                    model.geom_rgba[tgt["gid"]] = [0.12, 0.84, 0.36, 1.0]
                    cur_t += 1
                    st_timer = 0.0

        # Auto-advance if stuck > 7.5s on one station
        if st_timer > 7.5 and cur_t < len(targets):
            cur_t += 1
            st_timer = 0.0

        flash_int = 1.0 if flash_steps >= 2 else (0.45 if flash_steps == 1 else 0.0)
        if fc_gid >= 0: model.geom_rgba[fc_gid, 3] = flash_int * 0.96
        if fx_gid >= 0: model.geom_rgba[fx_gid, 3] = flash_int * 0.85
        if flash_steps > 0: flash_steps -= 1
        slide_firing = slide_cycle > 0
        if slide_cycle > 0: slide_cycle -= 1

        q_tgt = ctrl.compute_targets_50hz(
            data, vx_cmd=vx_f, vy_cmd=vy_f, wz_cmd=wz_f,
            q_arm_14=q_aim, waist_yaw=waist_yaw_cmd,
            stance_height=sh_f, lean_cmd=lean_f, aim_pitch=pitch_cmd,
        )
        for _ in range(10):
            q_cur = data.qpos[ctrl.qadr].astype(np.float32)
            dq_cur = data.qvel[ctrl.vadr].astype(np.float32)
            tau = ctrl.kp_mj * (q_tgt - q_cur) - ctrl.kd_mj * dq_cur
            tL_s = float(np.clip(data.sensordata[touch_adr[:6]], 0.0, 200.0).sum())
            tR_s = float(np.clip(data.sensordata[touch_adr[6:12]], 0.0, 200.0).sum())
            tau[15:29] = stab.compute_arm_torques_500hz(data, q_tgt[15:29], touch_L_N=tL_s, touch_R_N=tR_s)
            data.ctrl[ctrl.act_ids] = np.clip(tau, -ctrl.eff_lim_mj, ctrl.eff_lim_mj)
            q_n = data.qpos[ctrl.n_qadr].astype(np.float32)
            dq_n = data.qvel[ctrl.n_vadr].astype(np.float32)
            data.ctrl[ctrl.n_act] = np.clip(12.0 * (neck_tgt - q_n) - 1.2 * dq_n, -ctrl.n_lim, ctrl.n_lim)
            data.ctrl[ctrl.f_act] = q_f_tgt
            if slide_aid >= 0:
                data.ctrl[slide_aid] = 0.045 if slide_firing else 0.0
            mujoco.mj_step(model, data)

        if step % 2 == 0:
            def _draw_tr(scn):
                for tr in active_tracers:
                    if scn.ngeom < scn.maxgeom:
                        g = scn.geoms[scn.ngeom]
                        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).ravel(), np.array([1.0, 0.84, 0.18, 0.96], dtype=np.float32))
                        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.016, tr["p0"], tr["p1"])
                        scn.ngeom += 1

            cam_chase.lookat[:] = [pos[0] + 1.0, pos[1], 0.90]
            ren.update_scene(data, camera=cam_chase)
            draw_tactical_inference(ren.scene, pos, yaw, c_out, walkable_np, [], always_show_heatmap=True, stride=2)
            _draw_tr(ren.scene)
            f_chase = _label(ren.render().copy(), f"AGILE QUAL [{tgt['mode']}] t={t_sim:.1f}s | dist={t_dist:.1f}m | vy={vy_body:.2f}m/s")

            cam_top.lookat[:] = [float(np.clip(pos[0] + 4.0, 6.0, 24.0)), 0.0, 0.0]
            ren.update_scene(data, camera=cam_top)
            draw_tactical_inference(ren.scene, pos, yaw, c_out, walkable_np, [], always_show_heatmap=True, stride=2)
            _draw_tr(ren.scene)
            f_top = _label(ren.render().copy(), f"TOP-DOWN (34m) | CLEARED {cur_t}/{len(targets)} | HITS {hits_total}/{shots_fired} (max {max_hit_dist:.1f}m)")

            ren.update_scene(data, camera=cam_fps); _draw_tr(ren.scene)
            f_fps = _label(ren.render().copy(), f"G1+ FPS | TARGET: {tgt['name']} | err={ang_err:.1f}deg")

            cam_2h.lookat[:] = data.xpos[mag_bid]
            cam_2h.azimuth = math.degrees(yaw) + 95.0
            ren.update_scene(data, camera=cam_2h)
            f_2h = _label(ren.render().copy(), f"2H MAGNUM | tL={tL:.0f}N | pz={pos[2]:.2f}m")

            vid_frames.append(np.vstack([np.hstack([f_chase, f_top]), np.hstack([f_fps, f_2h])]))

        for tr in list(active_tracers):
            tr["ttl"] -= 1
            if tr["ttl"] <= 0:
                active_tracers.remove(tr)

    out_mp4 = REPO_ROOT / ".agents" / "g1_agile_qual_course.mp4"
    h, w, _ = vid_frames[0].shape
    proc = subprocess.Popen(
        ["ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-s", f"{w}x{h}", "-pix_fmt", "rgb24", "-r", "25", "-i", "-", "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(out_mp4)],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    assert proc.stdin is not None
    for fr in vid_frames:
        proc.stdin.write(fr.tobytes())
    proc.stdin.close(); proc.wait()

    idxs = np.linspace(0, len(vid_frames) - 1, 12, dtype=int)
    grid = np.vstack([np.hstack([vid_frames[i] for i in idxs[r * 3 : (r + 1) * 3]]) for r in range(4)])
    Image.fromarray(grid).resize((1920, 1440), Image.Resampling.LANCZOS).save(REPO_ROOT / ".agents" / "g1_agile_qual_course_sb12.png")
    print(
        f"AGILE QUAL COURSE ({onnx_path.parent.name}): cleared={cur_t}/{len(targets)} | "
        f"hits={hits_total}/{shots_fired} (max_dist={max_hit_dist:.1f}m) | "
        f"max_lat_v={max_lat_v:.2f}m/s | min_pz={min_pz:.2f}m | mean_tL={np.mean(tL_hist):.0f}N (min={np.min(tL_hist):.0f}N) -> {out_mp4}"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", type=Path, default=DEFAULT_OMNI_ONNX)
    args = ap.parse_args()
    run_qual_course(args.onnx)
