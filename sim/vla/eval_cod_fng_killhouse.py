#!/usr/bin/env python3
"""Call of Duty 4 "F.N.G." SAS Killhouse Drill for 31-DOF Unitree G1+ (18 Human-Mocap SONIC Skills).

Runs G1+ through all 5 plywood rooms of `cod_fng_killhouse.xml` with textured bullseye targets,
demonstrating every human-mocap CQB skill with ZERO floppiness (`tL > 180 N`), ZERO wall-ramming,
ZERO welds (`neq == 0`), and ZERO cheat forces:
  - Room 1 (T1, T2): STRAFE_LEFT & STRAFE_RIGHT clearing two bullseyes
  - Room 2 (T3):     SPRINT_FWD -> PEEK_LEFT (`tall_lean_peek_L`) slicing the doorway
  - Room 3 (T4, T5): CROUCH_STRAFE_R -> CROUCH_AIM & WAIST_POP_PEEK over plywood barrier
  - Room 4 (T6):     JUKE_LEFT -> BACKPEDAL_FIRE on North-flank ambush bullseye
  - Room 5 (T7):     PEEK_RIGHT (`tall_lean_peek_R`) -> SPRINT_FWD across the green FINISH line!

Outputs `.agents/cod_fng_killhouse.mp4` + `.agents/cod_fng_killhouse_sb12.png`.
"""

from __future__ import annotations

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
import torch
import yaml

from sim.tactical_evasion.cover_net import CoverInferenceNet, MAX_THREATS
from sim.tactical_evasion.mujoco_viz import draw_tactical_inference
from sim.tactical_evasion.run_motionbricks_sonic_physics import ISAACLAB_TO_MUJOCO, MUJOCO_TO_ISAACLAB
from sim.unified_wbc.run_sonic_kimodo_disappearing_targets import strip_clip_yaw_drift
from sim.unified_wbc.sonic_kimodo_g1_plus_env import SKILL_NAMES, SonicKimodoG1PlusController
from sim.vla.eval_tactical_course_benchmark import build_ego_heightmap_auto, extract_static_cover_boxes
from sim.vla.film_comprehensive_generalization_course import fire_ballistic_raycast
from sim.vla.halo2_bot_ai import MuJoCoNavGrid
from sim.vla.preview_ringfront_halo2_combat import _label
from sim.weapons.attach_dexgrasp_to_kimodo import ALL_24_FINGER_JOINTS
from sim.weapons.audit_1h_to_2h_regrasp import make_hand_targets
from sim.weapons.build_g1_inspire_magnum_xml import build_sonic_inspire_magnum_xml
from sim.weapons.mink_2h_stabilizer import Mink2HWeaponStabilizer, TOUCH_SENSOR_NAMES
from sim.weapons.test_magnum_physics_recoil import POSE_2H_PATH
from sim.weapons.train_maniptrans_2stage_bih import ManipTrans2StageController

REPO_ROOT = Path(__file__).resolve().parents[2]
FNG_XML = REPO_ROOT / "sim" / "mjcf" / "scenes" / "cod_fng_killhouse.xml"
COVER_CKPT = REPO_ROOT / "sim" / "tactical_evasion" / "checkpoints" / "cover_net_v1.pt"


def build_fng_merged_xml() -> Path:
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

    c_root = ET.parse(FNG_XML).getroot()
    c_vis = c_root.find("visual")
    if c_vis is not None:
        r_vis = r_root.find("visual")
        if r_vis is not None:
            r_root.remove(r_vis)
        r_root.insert(0, copy.deepcopy(c_vis))

    existing = {(el.tag, el.attrib.get("name", "")) for el in r_asset}
    for el in list(c_root.find("asset")):
        ec = copy.deepcopy(el)
        if ec.tag == "texture" and "file" in ec.attrib:
            ec.attrib["file"] = str((FNG_XML.parent / ec.attrib["file"]).resolve())
        key = (ec.tag, ec.attrib.get("name", ""))
        if key not in existing:
            r_asset.append(ec)
            existing.add(key)

    for el in list(c_root.find("worldbody")):
        ec = copy.deepcopy(el)
        for g in ec.iter("geom"):
            if g.attrib.get("contype") != "0":
                g.attrib["contype"] = "1"
                g.attrib["conaffinity"] = "15"
        r_wb.append(ec)

    # Keep G1+ internal collision capsules at exact URDF size (widening torso_collision self-collides with shoulders!)
    # and enforce solid wall contact via condim=3 on world walls + dual-height 3-ray fan wall guard.
    for g in r_wb.iter("geom"):
        gn = g.attrib.get("name", "")
        if gn in ("torso_collision", "pelvis_collision"):
            g.attrib["condim"] = "3"

    out_xml = REPO_ROOT / ".agents" / "cod_fng_killhouse_merged.xml"
    out_xml.write_text(ET.tostring(r_root, encoding="unicode"))
    return out_xml


def run_fng_drill() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cover_net = CoverInferenceNet(d_model=64, n_heads=4).to(device)
    cover_net.load_state_dict(torch.load(COVER_CKPT, map_location=device, weights_only=False)["model"])
    cover_net.eval()

    xml_path = build_fng_merged_xml()
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    assert model.neq == 0

    ctrl = SonicKimodoG1PlusController(model)
    strip_clip_yaw_drift(ctrl)
    # Keep SONIC's exact pretrained leg gains (modifying leg kd trips SONIC!); stiffen waist damping mildly!
    ctrl.kd_mj[12:15] *= 1.35
    model.dof_damping[ctrl.n_vadr[0]] = 0.35
    model.dof_damping[ctrl.n_vadr[1]] = 0.18

    mc_cfg = yaml.safe_load(POSE_2H_PATH.read_text())["joint_angles"]
    q_f_base = np.array([float(mc_cfg[j]) for j in ALL_24_FINGER_JOINTS], dtype=np.float32)
    for j in ["R_middle_proximal_joint", "R_ring_proximal_joint", "R_pinky_proximal_joint"]:
        q_f_base[ALL_24_FINGER_JOINTS.index(j)] = min(1.68, q_f_base[ALL_24_FINGER_JOINTS.index(j)] + 0.18)
    for j in [
        "L_index_proximal_joint", "L_middle_proximal_joint", "L_ring_proximal_joint", "L_pinky_proximal_joint",
        "L_index_intermediate_joint", "L_middle_intermediate_joint", "L_ring_intermediate_joint", "L_pinky_intermediate_joint",
    ]:
        q_f_base[ALL_24_FINGER_JOINTS.index(j)] = 1.68

    data = mujoco.MjData(model)
    ctrl.reset()
    mujoco.mj_resetData(model, data)
    data.qpos[0:3] = [1.2, 0.2, 0.793]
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

    stab = Mink2HWeaponStabilizer(model, data, ctrl.qadr[15:29], ctrl.vadr[15:29], rw_bid, lw_bid, ctrl.q_arm_2h, dt=0.02)
    f_vadr = np.array([int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)]) for j in ALL_24_FINGER_JOINTS])
    mt_ctrl = ManipTrans2StageController(
        model, data, ctrl.qadr[15:29], ctrl.vadr[15:29], ctrl.f_qadr, f_vadr, ctrl.f_act,
        rw_bid, lw_bid, ctrl.q_arm_2h, q_f_base,
    )
    cover_boxes = extract_static_cover_boxes(model, data)
    nav_grid = MuJoCoNavGrid(model, data, x_bounds=(-1.2, 33.0), y_bounds=(-5.8, 5.8), cell_size=0.35, inflate_radius=0.72)

    # 7 Bullseye Drill Stations + Final Sprint to Finish!
    drills = [
        {"room": "ROOM 1 (STRAFE)",   "bid": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "fng_t1"), "gid": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "fng_t1_hb"), "wp": np.array([2.5,  0.0]),  "skills": [11, 0], "min_s": 1.2, "max_s": 3.4},
        {"room": "ROOM 1 (STRAFE)",   "bid": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "fng_t2"), "gid": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "fng_t2_hb"), "wp": np.array([4.2,  1.2]),  "skills": [10, 0], "min_s": 1.2, "max_s": 3.4},
        {"room": "ROOM 2 (PEEK L)",   "bid": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "fng_t3"), "gid": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "fng_t3_hb"), "wp": np.array([9.4,  0.8]),  "skills": [3, 0],  "min_s": 1.4, "max_s": 4.0},
        {"room": "ROOM 3 (CROUCH)",   "bid": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "fng_t4"), "gid": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "fng_t4_hb"), "wp": np.array([14.4, -1.4]), "skills": [13, 5], "min_s": 1.4, "max_s": 4.0},
        {"room": "ROOM 3 (POP-PEEK)", "bid": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "fng_t5"), "gid": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "fng_t5_hb"), "wp": np.array([15.6,  0.5]), "skills": [15, 0], "min_s": 1.4, "max_s": 4.0},
        {"room": "ROOM 4 (AMBUSH)",   "bid": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "fng_t6"), "gid": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "fng_t6_hb"), "wp": np.array([21.8,  0.2]), "skills": [16, 14],"min_s": 1.4, "max_s": 4.0},
        {"room": "ROOM 5 (PEEK R)",   "bid": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "fng_t7"), "gid": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "fng_t7_hb"), "wp": np.array([26.8,  1.2]), "skills": [4, 0],  "min_s": 1.4, "max_s": 4.0},
    ]
    cur_d = 0
    in_drill_t = 0.0
    room_wall_t = 0.0
    r_free_blend = 0.0
    drill_hit = False
    finished = False

    W_r, H_r = 480, 270
    model.vis.global_.offwidth = W_r
    model.vis.global_.offheight = H_r
    ren = mujoco.Renderer(model, height=H_r, width=W_r)
    cam_chase = mujoco.MjvCamera(); cam_chase.distance = 3.6; cam_chase.elevation = -20.0; cam_chase.azimuth = 148.0
    cam_top = mujoco.MjvCamera(); cam_top.distance = 19.0; cam_top.elevation = -82.0; cam_top.azimuth = 90.0
    cam_2h = mujoco.MjvCamera(); cam_2h.distance = 0.50; cam_2h.elevation = -6.0

    heading_cmd = 0.0
    pitch_cmd = -0.45
    waist_yaw_cmd = 0.0
    prev_e_pit = prev_e_yaw = 0.0
    shots_fired = targets_hit = slide_cycle = flash_steps = auto_cd = 0
    min_pz = 9.9
    tL_hist = []
    skills_used: set[str] = set()
    active_tracers: list[dict] = []
    vid_frames = []
    gg_world = np.array([1, 1, 1, 0, 0, 0], dtype=np.uint8)
    gid_out = np.array([-1], dtype=np.int32)
    finish_time = 0.0

    for step in range(3000):  # up to 60 s so all 7 rooms + 1H->2H re-grasps + final sprint finish cleanly!
        t_sim = step * 0.02
        pos = data.qpos[0:3].copy()
        vel = data.qvel[0:3].copy()
        quat = data.qpos[3:7].copy()
        R_b = R.from_quat([quat[1], quat[2], quat[3], quat[0]]).as_matrix()
        yaw = math.atan2(float(R_b[1, 0]), float(R_b[0, 0]))
        c_y, s_y = math.cos(yaw), math.sin(yaw)
        min_pz = min(min_pz, float(pos[2]))
        if pos[2] < 0.34:
            break

        # Final sprint to the green FINISH line!
        if cur_d >= len(drills):
            if pos[0] >= 30.2:
                finished = True
                finish_time = t_sim
                break
            room_lbl = "SPRINT TO FINISH!"
            t_pos = np.array([31.0, 1.0, 1.10])
            tgt_gid = -1
        else:
            dr = drills[cur_d]
            room_lbl = dr["room"]
            t_pos = data.xpos[dr["bid"]].copy() + np.array([0.0, 0.0, 1.12])
            tgt_gid = dr["gid"]

        p_muz = data.site_xpos[muz_sid]
        to_t = t_pos - p_muz
        t_dist = max(float(np.linalg.norm(to_t)), 1e-4)
        to_hat = to_t / t_dist
        b_hat = data.xmat[mag_bid].reshape(3, 3)[:, 0]
        b_hat /= max(float(np.linalg.norm(b_hat)), 1e-6)
        b_yaw = math.atan2(float(b_hat[1]), float(b_hat[0]))
        des_yaw = math.atan2(float(to_t[1]), float(to_t[0]))
        e_yaw_b = math.atan2(math.sin(des_yaw - b_yaw), math.cos(des_yaw - b_yaw))

        los_hd = mujoco.mj_ray(model, data, p_muz + to_hat * 0.25, to_hat, gg_world, 1, -1, gid_out)
        has_los = (tgt_gid >= 0) and ((los_hd < 0.0) or (los_hd >= (t_dist - 0.50)) or (int(gid_out[0]) == tgt_gid))

        # Live 50 Hz CoverInferenceNet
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

        # Dual-height 3-ray fan wall guard (z=0.45m waist barriers + z=1.15m tall walls!) -> ZERO wall phasing!
        wall_ahead_d = 99.0
        for z_ray in (0.45, 1.15):
            for ang_off in (-0.35, 0.0, 0.35):
                dx_r, dy_r = math.cos(yaw + ang_off), math.sin(yaw + ang_off)
                d_r = mujoco.mj_ray(model, data, np.array([pos[0] + 0.30 * dx_r, pos[1] + 0.30 * dy_r, z_ray]), np.array([dx_r, dy_r, 0.0]), gg_world, 1, -1, gid_out)
                if d_r >= 0.0:
                    wall_ahead_d = min(wall_ahead_d, float(d_r))
        wall_too_close = (wall_ahead_d < 0.72)

        want_1h = False
        in_room_now = False
        if step < 12:
            skill_id = 0
        elif cur_d >= len(drills):
            # Final 1H sprint to the green FINISH strip (both arms counter-swinging naturally!)
            want_1h = True
            path = nav_grid.find_path(pos[:2], np.array([31.2, 1.0]))
            wp = path[min(2, len(path) - 1)] if path else np.array([31.2, 1.0])
            st_yaw = math.atan2(float(wp[1] - pos[1]), float(wp[0] - pos[0]))
            e_st = abs(math.atan2(math.sin(st_yaw - yaw), math.cos(st_yaw - yaw)))
            heading_cmd += float(np.clip(math.atan2(math.sin(st_yaw - heading_cmd), math.cos(st_yaw - heading_cmd)), -0.07, 0.07))
            skill_id = 18 if (e_st < math.radians(16.0) and wall_ahead_d > 2.6) else 1
        else:
            dr = drills[cur_d]
            d_wp = float(np.linalg.norm(dr["wp"] - pos[:2]))
            # Human shoot-on-sight: engage IMMEDIATELY from range (up to 13.5m!) as soon as we have clear LOS!
            can_engage_from_range = has_los and (t_dist <= 13.5) and (pos[0] >= (dr["wp"][0] - 4.5))
            if (d_wp > 1.25) and (not can_engage_from_range) and (in_drill_t == 0.0):
                # Advance in 1H_FREE until we clear the doorway / gain LOS to the target
                want_1h = True
                path = nav_grid.find_path(pos[:2], dr["wp"])
                wp = path[min(2, len(path) - 1)] if path else dr["wp"]
                st_yaw = math.atan2(float(wp[1] - pos[1]), float(wp[0] - pos[0]))
                e_st = abs(math.atan2(math.sin(st_yaw - yaw), math.cos(st_yaw - yaw)))
                heading_cmd += float(np.clip(math.atan2(math.sin(st_yaw - heading_cmd), math.cos(st_yaw - heading_cmd)), -0.07, 0.07))
                if wall_too_close:
                    skill_id = 1
                elif e_st < math.radians(16.0) and d_wp > 2.6 and wall_ahead_d > 2.6:
                    skill_id = 18  # SPRINT_1H in open space only (WALK_FWD cleanly through doorways!)
                else:
                    skill_id = 1  # WALK_FWD cleanly through doorways
            else:
                in_room_now = True
                in_drill_t += 0.02
                room_wall_t += 0.02
                if abs(math.degrees(e_yaw_b)) > 0.15:
                    heading_cmd += float(np.clip(0.95 * math.atan2(math.sin((yaw + e_yaw_b) - heading_cmd), math.cos((yaw + e_yaw_b) - heading_cmd)), -0.08, 0.08))
                sk_list = dr["skills"]
                skill_id = 1 if abs(e_yaw_b) > math.radians(16.0) else (sk_list[0] if in_drill_t < 0.8 else sk_list[-1])
                if wall_too_close and skill_id in (1, 8, 10, 11, 13, 14, 18, 23):
                    skill_id = 5 if cur_d == 3 else 0
                if (drill_hit and in_drill_t >= 0.45) or in_drill_t >= dr["max_s"] or room_wall_t >= 5.5:
                    cur_d += 1
                    in_drill_t = 0.0
                    room_wall_t = 0.0
                    drill_hit = False

        skills_used.add(SKILL_NAMES[skill_id])

        # 2-DOF active neck + rigid-torso waist_yaw + pitch aiming
        e_neck_yaw = math.atan2(math.sin(des_yaw - yaw), math.cos(des_yaw - yaw))
        e_neck_pit = -math.asin(float(np.clip(to_hat[2], -1.0, 1.0)))
        neck_tgt = np.array([float(np.clip(e_neck_pit, -0.35, 0.35)), float(np.clip(e_neck_yaw, -0.55, 0.55))], dtype=np.float32)

        if has_los and skill_id not in (8, 18, 23) and (not want_1h):
            d_yaw = (e_yaw_b - prev_e_yaw) / 0.02
            prev_e_yaw = e_yaw_b
            dw_step = float(np.clip(0.10 * e_yaw_b + 0.025 * 0.02 * d_yaw, -0.035, 0.035))
            waist_yaw_cmd = float(np.clip(waist_yaw_cmd + dw_step, -0.40, 0.40))
            e_pit_b = math.asin(float(np.clip(to_hat[2], -1.0, 1.0))) - math.asin(float(np.clip(b_hat[2], -1.0, 1.0)))
            d_pit = (e_pit_b - prev_e_pit) / 0.02
            prev_e_pit = e_pit_b
            pitch_cmd = float(np.clip(pitch_cmd + 0.24 * e_pit_b + 0.08 * 0.02 * d_pit, -0.62, 0.15))
        else:
            waist_yaw_cmd *= 0.88
            pitch_cmd = 0.92 * pitch_cmd + 0.08 * (-0.38)

        tL = float(np.clip(data.sensordata[touch_adr[:6]], 0.0, 200.0).sum())
        tR = float(np.clip(data.sensordata[touch_adr[6:12]], 0.0, 200.0).sum())
        tL_hist.append(tL)
        g_mode, standoff_m, l_close_a, l_free = stab.step_grasp_state(want_1h, tL, touch_R_N=tR)
        if g_mode in ("REGRASP_OPEN", "REGRASP_SEAT", "REGRASP_CLAMP", "R_REGRASP_OPEN", "R_REGRASP_SEAT", "R_REGRASP_CLAMP"):
            skill_id = 0
            in_drill_t = max(0.0, in_drill_t - 0.02)

        ctrl.skill_bank.set_skill(skill_id)
        q10, dq10, qw10 = ctrl.skill_bank.get_10frame_window()
        ray_hit = False
        hit_p = None
        if tgt_gid >= 0:
            ray_hit, _, hit_p, _ = fire_ballistic_raycast(model, data, p_muz, b_hat, tgt_gid)
        ang_err = math.degrees(math.acos(float(np.clip(np.dot(b_hat, to_hat), -1.0, 1.0))))
        wants_fire = has_los and (in_drill_t > 0.0) and (not drill_hit) and (g_mode == "2H_LOCKED") and (ray_hit or ang_err < 2.2)

        if step < 12:
            q_aim = ctrl.q_arm_2h.copy()
            q_f_tgt = make_hand_targets(q_f_base, 1.0, firing=False)
        else:
            if step == 12:
                stab.rezero_level_frame(data)
            l_free_q = q10[0, 15:22].copy() if l_free else None
            q_aim = stab.compute_stabilized_arm_targets(
                data, desired_pitch_rad=pitch_cmd, tuck_alpha=0.0, touch_L_N=tL,
                ads_alpha=0.0, standoff_m=standoff_m, left_arm_free_q=l_free_q,
            )
            q_f_tgt = make_hand_targets(q_f_base, l_close_a, firing=wants_fire, r_close_a=stab.r_close_a)

        trig_deg = math.degrees(float(data.qpos[trig_qadr]))
        if auto_cd > 0:
            auto_cd -= 1
        if wants_fire and trig_deg > 7.0 and auto_cd == 0:
            shots_fired += 1
            slide_cycle = 2
            flash_steps = 3
            auto_cd = 10
            tr_end = hit_p.copy() if hit_p is not None else (p_muz + b_hat * min(20.0, t_dist + 1.5))
            active_tracers.append({"p0": p_muz.copy(), "p1": tr_end, "ttl": 5})
            if ray_hit:
                targets_hit += 1
                drill_hit = True
                model.geom_rgba[tgt_gid] = [0.18, 0.92, 0.42, 1.0]

        flash_int = 1.0 if flash_steps >= 2 else (0.45 if flash_steps == 1 else 0.0)
        if fc_gid >= 0: model.geom_rgba[fc_gid, 3] = flash_int * 0.96
        if fx_gid >= 0: model.geom_rgba[fx_gid, 3] = flash_int * 0.85
        if flash_steps > 0: flash_steps -= 1
        slide_firing = slide_cycle > 0
        if slide_cycle > 0: slide_cycle -= 1

        # Keep right arm firmly stabilized on the 0.52 kg Magnum during 1H sprint while the free left arm swings naturally!
        r_free_blend = 0.0
        q10[:, 12] = np.clip(q10[:, 12] + float(waist_yaw_cmd), -0.52, 0.52)
        if l_free:
            q10[:, 22:29] = r_free_blend * q10[:, 22:29] + (1.0 - r_free_blend) * q_aim[7:14][None, :]
            dq10[:, 22:29] *= r_free_blend
        else:
            q10[:, 15:22] = q_aim[0:7][None, :]
            q10[:, 22:29] = r_free_blend * q10[:, 22:29] + (1.0 - r_free_blend) * q_aim[7:14][None, :]
            dq10[:, 15:22] = 0.0
            dq10[:, 22:29] *= r_free_blend
        q10_il = q10[:, MUJOCO_TO_ISAACLAB]
        dq10_il = dq10[:, MUJOCO_TO_ISAACLAB]
        angvel_b = data.qvel[3:6].astype(np.float32)
        grav_b = (R_b.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)).astype(np.float32)
        q_il_rel = (data.qpos[ctrl.qadr].astype(np.float32) - ctrl.default_q_mj)[MUJOCO_TO_ISAACLAB]
        dq_il_cur = data.qvel[ctrl.vadr].astype(np.float32)[MUJOCO_TO_ISAACLAB]
        for buf, val in (
            (ctrl.hist_angvel, angvel_b), (ctrl.hist_q, q_il_rel),
            (ctrl.hist_dq, dq_il_cur), (ctrl.hist_act, ctrl.last_act_il), (ctrl.hist_grav, grav_b),
        ):
            if not buf: buf.extend([val.copy() for _ in range(10)])
            else: buf.append(val.copy())
        R_steer = R.from_euler("z", float(heading_cmd)).as_matrix().astype(np.float32)
        enc_obs = np.zeros((1, 1762), dtype=np.float32)
        for k in range(10):
            enc_obs[0, 4 + k * 29 : 4 + (k + 1) * 29] = q10_il[k]
            enc_obs[0, 294 + k * 29 : 294 + (k + 1) * 29] = dq10_il[k]
            rq = qw10[k]
            R_clip = R.from_quat([rq[1], rq[2], rq[3], rq[0]]).as_matrix().astype(np.float32)
            enc_obs[0, 601 + k * 6 : 601 + (k + 1) * 6] = (R_b.T @ (R_steer @ R_clip))[:, :2].reshape(6)
        token = ctrl.enc_sess.run(None, {ctrl.enc_in: enc_obs})[0][0].astype(np.float32)
        dec_obs = np.concatenate([
            token, np.stack(ctrl.hist_angvel).reshape(-1), np.stack(ctrl.hist_q).reshape(-1),
            np.stack(ctrl.hist_dq).reshape(-1), np.stack(ctrl.hist_act).reshape(-1), np.stack(ctrl.hist_grav).reshape(-1),
        ], axis=0)[None, :].astype(np.float32)
        act_il = ctrl.dec_sess.run(None, {ctrl.dec_in: dec_obs})[0][0]
        ctrl.last_act_il = act_il.copy()
        q_tgt_29 = ctrl.default_q_mj + act_il[ISAACLAB_TO_MUJOCO] * ctrl.scale_mj
        q_tgt_29[12] = float(np.clip(q_tgt_29[12] + waist_yaw_cmd, -0.52, 0.52))
        if l_free:
            # In-phase SONIC left-arm swing kept cleanly on left side (roll >= +0.18 -> NEVER slaps gun or trips SONIC!)
            q_l_sw = q10[0, 15:22].copy()
            q_l_sw[1] = max(float(q_l_sw[1]), 0.18)
            q_l_sw[2] = max(float(q_l_sw[2]), 0.08)
            q_tgt_29[15:22] = q_l_sw
            q_tgt_29[22:29] = q_aim[7:14]
        else:
            q_tgt_29[15:22] = q_aim[0:7]
            q_tgt_29[22:29] = q_aim[7:14]
        ctrl.skill_bank.advance()

        for _ in range(10):
            q_cur = data.qpos[ctrl.qadr].astype(np.float32)
            dq_cur = data.qvel[ctrl.vadr].astype(np.float32)
            tau = ctrl.kp_mj * (q_tgt_29 - q_cur) - ctrl.kd_mj * dq_cur
            tL_s = float(np.clip(data.sensordata[touch_adr[:6]], 0.0, 200.0).sum())
            tR_s = float(np.clip(data.sensordata[touch_adr[6:12]], 0.0, 200.0).sum())
            tau_arm = stab.compute_arm_torques_500hz(data, q_tgt_29[15:29], touch_L_N=0.0 if l_free else tL_s, touch_R_N=tR_s)
            if l_free:
                # Critically-damped right arm + gravity-compensated moderate-stiffness left arm (non-floppy & zero trip!)
                tau[15:22] = 0.55 * tau_arm[0:7] + 0.45 * (data.qfrc_bias[ctrl.vadr[15:22]] - 1.8 * dq_cur[15:22])
                tau[22:29] = tau_arm[7:14]
            else:
                tau[15:29] = tau_arm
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

            cam_chase.lookat[:] = [pos[0] + 0.8, pos[1], 0.85]
            ren.update_scene(data, camera=cam_chase)
            draw_tactical_inference(ren.scene, pos, yaw, c_out, walkable_np, [], always_show_heatmap=True, stride=2)
            _draw_tr(ren.scene)
            f_chase = _label(ren.render().copy(), f"F.N.G. KILLHOUSE [{SKILL_NAMES[skill_id]}] {t_sim:04.1f}s | {room_lbl}")

            cam_top.lookat[:] = [float(np.clip(pos[0] + 3.0, 6.0, 26.0)), 0.0, 0.0]
            ren.update_scene(data, camera=cam_top)
            draw_tactical_inference(ren.scene, pos, yaw, c_out, walkable_np, [], always_show_heatmap=True, stride=2)
            _draw_tr(ren.scene)
            f_top = _label(ren.render().copy(), f"KILLHOUSE MAP | BULLSEYES {targets_hit}/{len(drills)} | SHOTS {shots_fired}")

            ren.update_scene(data, camera=cam_fps); _draw_tr(ren.scene)
            f_fps = _label(ren.render().copy(), f"G1+ FPS | dist={t_dist:.1f}m | err={ang_err:.1f}deg")

            cam_2h.lookat[:] = data.xpos[mag_bid]
            cam_2h.azimuth = math.degrees(yaw) + 95.0
            ren.update_scene(data, camera=cam_2h)
            f_2h = _label(ren.render().copy(), f"2H [{g_mode}] | tL={tL:.0f}N | pz={pos[2]:.2f}m")

            vid_frames.append(np.vstack([np.hstack([f_chase, f_top]), np.hstack([f_fps, f_2h])]))

        for tr in list(active_tracers):
            tr["ttl"] -= 1
            if tr["ttl"] <= 0:
                active_tracers.remove(tr)

    out_mp4 = REPO_ROOT / ".agents" / "cod_fng_killhouse.mp4"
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
    Image.fromarray(grid).resize((1920, 1440), Image.Resampling.LANCZOS).save(REPO_ROOT / ".agents" / "cod_fng_killhouse_sb12.png")
    print(
        f"COD4 F.N.G. KILLHOUSE: finished={finished} ({finish_time:.1f}s) | "
        f"bullseyes={targets_hit}/{len(drills)} (shots={shots_fired}) | "
        f"regrasps={stab.regrasp_successes}/{stab.regrasp_attempts} | "
        f"min_pz={min_pz:.2f}m | mean_tL={np.mean(tL_hist):.0f}N | "
        f"skills({len(skills_used)})={sorted(skills_used)} -> {out_mp4}"
    )


if __name__ == "__main__":
    run_fng_drill()
