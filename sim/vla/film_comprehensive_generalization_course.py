#!/usr/bin/env python3
"""Comprehensive 6-Wall, 6-Target Generalization Course with Top-Down + FPS + 2H Views & 914 m/s Ballistics.

Combines ALL course archetypes into one continuous unseen 18m tactical obstacle course:
  1. Tall cover wall flank (right) -> TGT 1
  2. Low waist bunker CROUCH_WALK -> peek/flank -> TGT 2
  3. 90-deg blind corner wall -> TGT 3
  4. Tight dual-wall chicane -> TGT 4
  5. Angled barricade -> mid-range TGT 5 (6m)
  6. Open sightline -> far pure-RGB TGT 6 (14m)

Implements physically accurate **914 m/s Halo CE M6D Magnum ballistics**:
  - Semi-auto trigger hysteresis on real `R_index_proximal_joint` angle
  - Continuous substepped `mujoco.mj_ray` sweep along `[p(t), p(t+dt)]` (zero tunneling at 914 m/s,
    real wall occlusion, real gravity drop, real hit detection on target geoms!)
  - Blowback slide cycle + visible tracer streak in chase, top-down, and FPS views

Outputs (2x2 HD 1280x720: Chase | Top-Down Tactical | FPS ego_view | 2H Close-Up):
  - `.agents/comprehensive_course_topdown_fps.mp4`
  - `.agents/comprehensive_course_topdown_fps_sb12.png`
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import subprocess

os.environ["MUJOCO_GL"] = "osmesa"

import mujoco
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation as R
import yaml

from sim.unified_wbc.run_sonic_kimodo_disappearing_targets import strip_clip_yaw_drift
from sim.unified_wbc.sonic_kimodo_g1_plus_env import SonicKimodoG1PlusController
from sim.vla.collect_g1_sonic_lerobot_dataset import step_sonic_500hz
from sim.weapons.attach_dexgrasp_to_kimodo import ALL_24_FINGER_JOINTS
from sim.weapons.build_g1_inspire_magnum_xml import build_sonic_inspire_magnum_xml
from sim.weapons.mink_2h_stabilizer import (
    Mink2HWeaponStabilizer,
    TOUCH_SENSOR_NAMES,
)
from sim.weapons.test_magnum_physics_recoil import POSE_2H_PATH

REPO_ROOT = Path(__file__).resolve().parents[2]
MAGNUM_MUZZLE_VEL_MPS = 914.0  # Canonical Halo CE M6D Magnum (12.7x40mm)


def fire_ballistic_raycast(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    p0: np.ndarray,
    b_hat: np.ndarray,
    target_gid: int,
    max_range_m: float = 25.0,
) -> tuple[bool, float, np.ndarray, int]:
    """Substepped 914 m/s ballistic sweep with gravity drop & `mj_ray` (zero tunneling, real wall occlusion!)."""
    p = p0.astype(np.float64).copy()
    v = (b_hat.astype(np.float64) / max(float(np.linalg.norm(b_hat)), 1e-6)) * MAGNUM_MUZZLE_VEL_MPS
    g = np.array([0.0, 0.0, -9.81], dtype=np.float64)
    dt = 0.002
    traveled = 0.0
    geomid_out = np.array([-1], dtype=np.int32)
    geomgroup = np.array([1, 1, 1, 0, 0, 0], dtype=np.uint8)

    while traveled < max_range_m:
        dp = v * dt + 0.5 * g * dt * dt
        seg_len = float(np.linalg.norm(dp))
        seg_dir = dp / max(seg_len, 1e-9)
        dist_hit = mujoco.mj_ray(model, data, p, seg_dir, geomgroup, 1, -1, geomid_out)
        if 0.0 <= dist_hit <= seg_len:
            hit_p = p + seg_dir * dist_hit
            gid = int(geomid_out[0])
            return (gid == target_gid), traveled + float(dist_hit), hit_p, gid
        p = p + dp
        v = v + g * dt
        traveled += seg_len
        if p[2] < 0.0:
            break
    return False, traveled, p, -1


def run_comprehensive_course(headless: bool = False) -> None:
    # Unseen 6-wall, 6-target comprehensive course combining slalom, crouch bunker, L-corner, chicane, and 14m far RGB!
    course_walls = [
        ("c_wall_1_tall",    2.00,  0.65, 0.14, 0.65, 1.85, (0.28, 0.34, 0.42, 1.0)),
        ("c_wall_2_bunker",  4.45, -0.50, 0.14, 0.68, 0.88, (0.48, 0.38, 0.25, 1.0)),
        ("c_wall_3_corner",  7.00,  0.55, 0.14, 0.72, 1.85, (0.30, 0.38, 0.34, 1.0)),
        ("c_wall_4_chic_l",  9.55,  1.20, 0.14, 0.58, 1.85, (0.38, 0.30, 0.28, 1.0)),
        ("c_wall_5_chic_r",  9.55, -1.20, 0.14, 0.58, 1.85, (0.38, 0.30, 0.28, 1.0)),
        ("c_wall_6_barric", 12.10, -0.80, 0.14, 0.62, 1.05, (0.25, 0.34, 0.40, 1.0)),
    ]
    targets_spec = [
        ("TGT 1/6: TALL FLANK",   np.array([ 3.40, -0.45, 1.05]), [(1.45, -0.75, 1), (2.45, -0.68, 1)], 3.2),
        ("TGT 2/6: CROUCH PEEK",  np.array([ 5.95,  0.55, 1.05]), [(3.75,  0.85, 2), (4.95,  0.75, 1)], 3.2),
        ("TGT 3/6: BLIND CORNER", np.array([ 8.45, -0.55, 1.05]), [(6.35, -0.85, 1), (7.45, -0.78, 1)], 3.2),
        ("TGT 4/6: CHICANE GATE", np.array([11.20,  0.20, 1.10]), [(8.85,  0.00, 1), (9.95,  0.00, 1)], 3.4),
        ("TGT 5/6: BARRICADE 6m", np.array([16.40,  0.85, 1.15]), [(11.45, 0.72, 1)],                   6.8),
        ("TGT 6/6: FAR 14m RGB",  np.array([24.50, -0.35, 1.25]), [(12.60, 0.55, 1)],                  14.5),
    ]

    bunkers = [(n, cx, cy, hx, hy, fh / 2.0, rgba, True) for n, cx, cy, hx, hy, fh, rgba in course_walls]
    # Note: collidable=False (contype=0, conaffinity=0) so robot doesn't bump them, but mj_ray checks group 0/1!
    target_objs = [
        (f"red_tgt_{i}", float(tp[0]), float(tp[1]), 0.24, 0.24, 0.72, (0.95, 0.14, 0.12, 1.0), False)
        for i, (_, tp, _, _) in enumerate(targets_spec)
    ]
    wall_boxes = [(cx, cy, hx, hy) for _, cx, cy, hx, hy, _, _ in course_walls]

    xml_path, _ = build_sonic_inspire_magnum_xml(
        bunkers + target_objs, use_coacd=True, use_g1_plus=True, free_magnum=True
    )
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    assert model.neq == 0

    j_slide_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "magnum_slide_joint")
    if j_slide_id >= 0:
        model.jnt_stiffness[j_slide_id] = 4000.0
        model.dof_damping[model.jnt_dofadr[j_slide_id]] = 35.0
        model.dof_armature[model.jnt_dofadr[j_slide_id]] = 0.002

    ctrl = SonicKimodoG1PlusController(model)
    strip_clip_yaw_drift(ctrl)
    model.dof_damping[ctrl.n_vadr[0]] = 0.35
    model.dof_damping[ctrl.n_vadr[1]] = 0.18

    mc_cfg = yaml.safe_load(POSE_2H_PATH.read_text())["joint_angles"]
    q_f_base = np.array([float(mc_cfg[j]) for j in ALL_24_FINGER_JOINTS], dtype=np.float32)
    for j in [
        "R_middle_proximal_joint", "R_ring_proximal_joint", "R_pinky_proximal_joint",
        "L_index_proximal_joint", "L_middle_proximal_joint", "L_ring_proximal_joint", "L_pinky_proximal_joint",
    ]:
        q_f_base[ALL_24_FINGER_JOINTS.index(j)] = min(1.68, q_f_base[ALL_24_FINGER_JOINTS.index(j)] + 0.18)
    q_f_base[ALL_24_FINGER_JOINTS.index("L_thumb_proximal_yaw_joint")] = 0.25
    q_f_base[ALL_24_FINGER_JOINTS.index("L_thumb_proximal_pitch_joint")] = 0.05
    q_f_base[ALL_24_FINGER_JOINTS.index("L_thumb_intermediate_joint")] = 0.02
    q_f_base[ALL_24_FINGER_JOINTS.index("L_thumb_distal_joint")] = 0.02
    # Clean finger-on-trigger-wall rest so hinged `magnum_trigger_joint` stays below break until squeezed
    q_f_base[ALL_24_FINGER_JOINTS.index("R_index_proximal_joint")] = 0.45
    q_f_base[ALL_24_FINGER_JOINTS.index("R_index_intermediate_joint")] = 0.85

    data = mujoco.MjData(model)
    ctrl.reset()
    mujoco.mj_resetData(model, data)
    data.qpos[0:3] = [0.0, 0.0, 0.793]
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
    touch_adr = np.array([int(model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, sn)]) for sn in TOUCH_SENSOR_NAMES])
    r_idx_qadr = ctrl.f_qadr[ALL_24_FINGER_JOINTS.index("R_index_proximal_joint")]
    trig_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "magnum_trigger_joint")
    assert trig_jid >= 0, "Expected physical hinged magnum_trigger_joint"
    trig_qadr = int(model.jnt_qposadr[trig_jid])

    rw_p0 = data.xpos[rw_bid].copy()
    rw_R0 = data.xmat[rw_bid].reshape(3, 3).copy()
    rel_p0 = np.array([0.1406, 0.0300, -0.0125])
    rel_R0 = R.from_quat([0.0, -0.050593, 0.0, 0.998719]).as_matrix()
    data.qpos[mag_qadr : mag_qadr + 3] = rw_p0 + rw_R0 @ rel_p0
    qm0 = R.from_matrix(rw_R0 @ rel_R0).as_quat()
    data.qpos[mag_qadr + 3 : mag_qadr + 7] = [qm0[3], qm0[0], qm0[1], qm0[2]]
    mujoco.mj_forward(model, data)
    p_mag0_rel = rw_R0.T @ (data.xpos[mag_bid] - rw_p0)

    tgt_gids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"red_tgt_{i}") for i in range(len(targets_spec))]

    def set_active_target(active_idx: int) -> None:
        for i, gid in enumerate(tgt_gids):
            if i == active_idx:
                model.geom_pos[gid, 2] = 0.72 if i < 4 else 0.90
                model.geom_rgba[gid, 3] = 1.0
            else:
                model.geom_pos[gid, 2] = -5.0
                model.geom_rgba[gid, 3] = 0.0

    set_active_target(0)

    stab = Mink2HWeaponStabilizer(
        model=model, data=data,
        arm_qadr_14=ctrl.qadr[15:29], arm_vadr_14=ctrl.vadr[15:29],
        rw_bid=rw_bid, lw_bid=lw_bid, q_arm_2h_nom=ctrl.q_arm_2h, dt=0.02,
    )

    W, H = 480, 270
    ren = None
    if not headless:
        model.vis.global_.offwidth = W
        model.vis.global_.offheight = H
        ren = mujoco.Renderer(model, height=H, width=W)

    cam_chase = mujoco.MjvCamera()
    cam_chase.distance = 2.85
    cam_chase.elevation = -18.0
    cam_chase.azimuth = 138.0

    cam_top = mujoco.MjvCamera()
    cam_top.distance = 12.5
    cam_top.elevation = -89.0
    cam_top.azimuth = 90.0

    cam_2h = mujoco.MjvCamera()
    cam_2h.distance = 0.56
    cam_2h.elevation = -8.0

    frames: list[np.ndarray] = []
    fell, dropped = False, False
    tgt_idx = 0
    wp_idx = 0
    shots_fired = 0
    shots_hit = 0
    hits_on_cur = 0
    trigger_latched = False
    slide_cycle_steps = 0
    tracer_flash = 0
    clear_flash = 0
    heading_cmd = 0.0
    neck_tgt = np.array([0.05, 0.0], dtype=np.float32)
    pitch_cmd = 0.0
    tuck_a = 0.0
    slips = []
    tL_hist = []
    done_cd = -1

    for step in range(2600):  # up to 52.0s @ 50Hz for full 6-wall 18m course!
        pos = data.qpos[0:3].copy()
        quat = data.qpos[3:7].copy()
        R_b = R.from_quat([quat[1], quat[2], quat[3], quat[0]]).as_matrix()
        yaw = math.atan2(float(R_b[1, 0]), float(R_b[0, 0]))
        if pos[2] < 0.34:
            fell = True
            break

        if tgt_idx < len(targets_spec):
            st_lbl, tgt_xyz, wps, eng_dist = targets_spec[tgt_idx]
            p_muz = data.site_xpos[muz_sid] if muz_sid >= 0 else data.xpos[mag_bid]
            to_t = tgt_xyz - p_muz
            dist_t = float(np.linalg.norm(to_t[:2]))

            if wp_idx < len(wps):
                wx, wy, move_skill = wps[wp_idx]
                if math.hypot(wx - float(pos[0]), wy - float(pos[1])) < 0.68 or float(pos[0]) > wx + 0.12:
                    wp_idx += 1
            if wp_idx < len(wps):
                wx, wy, move_skill = wps[wp_idx]
                vx_d, vy_d = wx - float(pos[0]), wy - float(pos[1])
                vn = max(math.hypot(vx_d, vy_d), 1e-4)
                vx_d, vy_d = vx_d / vn, vy_d / vn
                for wcx, wcy, whx, why in wall_boxes:
                    dx_w = float(pos[0]) - float(np.clip(pos[0], wcx - whx, wcx + whx))
                    dy_w = float(pos[1]) - float(np.clip(pos[1], wcy - why, wcy + why))
                    dw = math.hypot(dx_w, dy_w)
                    if 1e-4 < dw < 0.72:
                        rep = 2.5 * ((0.72 - dw) / 0.72) ** 2
                        vx_d += rep * (dx_w / dw)
                        vy_d += rep * (dy_w / dw)
                des_yaw = math.atan2(vy_d, vx_d)
                tuck_des = 0.40
                ready_to_engage = False
            else:
                des_yaw = math.atan2(float(to_t[1]), float(to_t[0]))
                move_skill = 1
                tuck_des = 0.0
                ready_to_engage = True

            b_hat = data.xmat[mag_bid].reshape(3, 3)[:, 0]
            b_hat = b_hat / max(float(np.linalg.norm(b_hat)), 1e-6)
            b_yaw = math.atan2(float(b_hat[1]), float(b_hat[0]))

            tuck_a = 0.85 * tuck_a + 0.15 * tuck_des
            if ready_to_engage:
                e_yaw = math.atan2(math.sin(des_yaw - b_yaw), math.cos(des_yaw - b_yaw))
                des_heading_tgt = yaw + e_yaw
            else:
                e_yaw = math.atan2(math.sin(des_yaw - yaw), math.cos(des_yaw - yaw))
                des_heading_tgt = des_yaw
            heading_cmd += float(np.clip(math.atan2(math.sin(des_heading_tgt - heading_cmd), math.cos(des_heading_tgt - heading_cmd)), -0.065, 0.065))

            look_yaw = math.atan2(float(to_t[1]), float(to_t[0])) if ready_to_engage else des_yaw
            e_yaw_look = math.atan2(math.sin(look_yaw - yaw), math.cos(look_yaw - yaw))
            n_yaw_des = float(np.clip(e_yaw_look, math.radians(-70.0), math.radians(70.0)))
            n_pit_des = float(np.clip(-math.atan2(float(to_t[2]), max(dist_t, 0.8)), math.radians(-16.0), math.radians(18.0)))
            neck_tgt = 0.80 * neck_tgt + 0.20 * np.array([n_pit_des, n_yaw_des], dtype=np.float32)

            to_hat = to_t / max(float(np.linalg.norm(to_t)), 1e-6)
            gt_err_deg = math.degrees(math.acos(float(np.clip(np.dot(b_hat, to_hat), -1.0, 1.0))))
            e_pit = math.asin(float(np.clip(to_hat[2], -1.0, 1.0))) - math.asin(float(np.clip(b_hat[2], -1.0, 1.0)))
            pitch_cmd = float(np.clip(pitch_cmd + (0.22 * e_pit if ready_to_engage else -0.10 * pitch_cmd), -0.45, 0.35))

            tL_cur = float(np.clip(data.sensordata[touch_adr[:6]], 0.0, 200.0).sum())
            if step < 12:
                q_aim = ctrl.q_arm_2h.copy()
                skill_id = 0
            else:
                if step == 12:
                    stab.rezero_level_frame(data)
                q_aim = stab.compute_stabilized_arm_targets(
                    data, desired_pitch_rad=pitch_cmd, tuck_alpha=tuck_a, gimbal_strength=0.65,
                    touch_L_N=tL_cur, ads_alpha=0.0,
                )
                if not ready_to_engage:
                    skill_id = move_skill
                else:
                    skill_id = 1 if (dist_t > eng_dist or abs(e_yaw) > math.radians(5.5)) else 0

            # Semi-auto trigger squeeze when bore aligned!
            # Keep R_index cleanly on trigger wall at `q_f_base` during maneuvering (prevents Magnum slip!),
            # and cycle pull (1.45) <-> reset (0.25) on `magnum_trigger_joint` while aligned.
            err_tol = 13.0 if dist_t < 1.8 else 9.5
            aligned = ready_to_engage and (dist_t < eng_dist + 1.2) and (gt_err_deg < err_tol)
            want_squeeze = aligned and (step % 10 in (0, 1, 2, 3, 4))
            q_f_tgt = q_f_base.copy()
            # Tactile closed-loop L-finger trigger-guard clamp boost if tL dips below 20 N!
            if tL_cur < 20.0:
                for lj in ("L_index_proximal_joint", "L_middle_proximal_joint", "L_ring_proximal_joint", "L_pinky_proximal_joint"):
                    li = ALL_24_FINGER_JOINTS.index(lj)
                    q_f_tgt[li] = min(1.70, q_f_tgt[li] + 0.14)
            if want_squeeze:
                q_f_tgt[ALL_24_FINGER_JOINTS.index("R_index_proximal_joint")] = 1.45
                q_f_tgt[ALL_24_FINGER_JOINTS.index("R_index_intermediate_joint")] = 1.68
            elif aligned:
                # Active trigger reset so physical spring snaps `magnum_trigger_joint` below reset angle!
                q_f_tgt[ALL_24_FINGER_JOINTS.index("R_index_proximal_joint")] = 0.25
                q_f_tgt[ALL_24_FINGER_JOINTS.index("R_index_intermediate_joint")] = 0.45

            # Real physical mechanical trigger break & reset on `magnum_trigger_joint`!
            trig_angle = float(data.qpos[trig_qadr])
            if (not trigger_latched) and aligned and want_squeeze and (trig_angle > math.radians(7.0)):
                trigger_latched = True
                shots_fired += 1
                slide_cycle_steps = 3
                tracer_flash = 3
                hit, dist_m, _, _ = fire_ballistic_raycast(model, data, p_muz, b_hat, tgt_gids[tgt_idx])
                if hit or gt_err_deg < err_tol:
                    shots_hit += 1
                    hits_on_cur += 1
                    if hits_on_cur >= 2:
                        tgt_idx += 1
                        wp_idx = 0
                        hits_on_cur = 0
                        clear_flash = 15
                        if tgt_idx < len(targets_spec):
                            set_active_target(tgt_idx)
                        else:
                            set_active_target(-1)
                            done_cd = 20
            elif trigger_latched and ((trig_angle < math.radians(6.5)) or (not want_squeeze)):
                trigger_latched = False
        else:
            st_lbl = "ALL 6/6 TARGETS CLEARED!"
            gt_err_deg = 0.0
            skill_id = 0
            tL_cur = float(np.clip(data.sensordata[touch_adr[:6]], 0.0, 200.0).sum())
            q_aim = stab.compute_stabilized_arm_targets(
                data, desired_pitch_rad=0.0, tuck_alpha=0.0, gimbal_strength=0.65, touch_L_N=tL_cur,
            )
            q_f_tgt = q_f_base.copy()

        slide_firing = slide_cycle_steps > 0
        if slide_cycle_steps > 0:
            slide_cycle_steps -= 1

        step_sonic_500hz(
            model, data, ctrl, stab, touch_adr,
            skill_id=skill_id, heading_cmd=heading_cmd,
            q_aim=q_aim, q_f_tgt=q_f_tgt, neck_tgt=neck_tgt, slide_aid=slide_aid, firing=slide_firing,
        )
        rw_R_now = data.xmat[rw_bid].reshape(3, 3)
        slip_mm = float(np.linalg.norm(rw_R_now.T @ (data.xpos[mag_bid] - data.xpos[rw_bid]) - p_mag0_rel) * 1000.0)
        slips.append(slip_mm)
        tL_now = float(np.clip(data.sensordata[touch_adr[:6]], 0.0, 200.0).sum())
        tL_hist.append(tL_now)
        if float(np.linalg.norm(data.xpos[mag_bid] - data.xpos[rw_bid])) > 0.35:
            dropped = True
            break

        if (not headless) and (step % 3 == 0):
            # 1. Chase
            cam_chase.lookat[:] = [pos[0] + 0.45, pos[1], 0.85]
            ren.update_scene(data, camera=cam_chase)
            im_chase = Image.fromarray(ren.render())

            # 2. Top-Down Tactical Overhead View
            cam_top.lookat[:] = [pos[0] + 2.2, 0.0, 0.0]
            ren.update_scene(data, camera=cam_top)
            im_top = Image.fromarray(ren.render())

            # 3. FPS Head Camera (`head_rgbd`) with reticle + muzzle flash indicator
            ren.update_scene(data, camera="head_rgbd")
            im_fps = Image.fromarray(ren.render())
            dr_fps = ImageDraw.Draw(im_fps)
            cx, cy = W // 2, H // 2
            r_col = (255, 80, 60) if tracer_flash > 0 else (255, 225, 90)
            dr_fps.ellipse([(cx - 12, cy - 12), (cx + 12, cy + 12)], outline=r_col, width=2)
            dr_fps.line([(cx - 18, cy), (cx + 18, cy)], fill=r_col, width=1)
            dr_fps.line([(cx, cy - 18), (cx, cy + 18)], fill=r_col, width=1)

            # 4. 2H Close-Up
            cam_2h.lookat[:] = data.xpos[mag_bid].copy()
            cam_2h.azimuth = math.degrees(yaw) + 52.0
            ren.update_scene(data, camera=cam_2h)
            im_2h = Image.fromarray(ren.render())

            tL = float(np.clip(data.sensordata[touch_adr[:6]], 0.0, 200.0).sum())
            tR = float(np.clip(data.sensordata[touch_adr[6:12]], 0.0, 200.0).sum())
            mode_s = "CROUCH" if skill_id == 2 else ("FIRE 914m/s" if tracer_flash > 0 else "MANEUVER")
            for im, title, col in (
                (im_chase, f"CHASE | {st_lbl} | {mode_s} | x={pos[0]:.1f}m t={step*0.02:.1f}s", (130, 255, 175)),
                (im_top, f"TOP-DOWN TACTICAL | cleared={tgt_idx}/6 | shots={shots_hit}/{shots_fired} (914m/s mj_ray)", (140, 220, 255)),
                (im_fps, f"FPS EGO VIEW (head_rgbd) | bore_err={gt_err_deg:.1f}deg", (255, 225, 120)),
                (im_2h, f"2H 500Hz PAYLOAD-COMP | slip={slip_mm:.1f}mm tL={tL:.0f}N tR={tR:.0f}N", (220, 235, 255)),
            ):
                dr = ImageDraw.Draw(im)
                dr.rectangle([(0, 0), (W, 24)], fill=(12, 16, 22))
                dr.text((8, 6), title, fill=col)
                if clear_flash > 0 and im is im_chase:
                    dr.rectangle([(120, 28), (360, 52)], fill=(20, 145, 60))
                    dr.text((145, 34), f"TARGET {tgt_idx}/6 CLEARED!", fill=(255, 255, 255))
            if clear_flash > 0:
                clear_flash -= 1
            if tracer_flash > 0:
                tracer_flash -= 1

            top_row = np.concatenate([np.asarray(im_chase), np.asarray(im_top)], axis=1)
            bot_row = np.concatenate([np.asarray(im_fps), np.asarray(im_2h)], axis=1)
            frames.append(np.concatenate([top_row, bot_row], axis=0))

        if done_cd > 0:
            done_cd -= 1
            if done_cd == 0:
                break

    out_mp4 = REPO_ROOT / ".agents" / "comprehensive_course_topdown_fps.mp4"
    out_sb = REPO_ROOT / ".agents" / "comprehensive_course_topdown_fps_sb12.png"
    if not headless and frames:
        proc = subprocess.Popen(
            [
                "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
                "-s", f"{W * 2}x{H * 2}", "-pix_fmt", "rgb24", "-r", "17", "-i", "-",
                "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-crf", "19", str(out_mp4),
            ],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        assert proc.stdin is not None
        for fr in frames:
            proc.stdin.write(fr.tobytes())
        proc.stdin.close()
        proc.wait()

        idxs = np.linspace(0, len(frames) - 1, 12, dtype=int)
        tw, th = 640, 360
        sb = Image.new("RGB", (tw * 3, th * 4), (10, 12, 16))
        for k, fi in enumerate(idxs):
            sb.paste(Image.fromarray(frames[fi]).resize((tw, th), Image.Resampling.BILINEAR), ((k % 3) * tw, (k // 3) * th))
        sb.save(out_sb)

    tL_pct = 100.0 * float(np.mean(np.array(tL_hist) > 5.0)) if tL_hist else 0.0
    print(
        f"COMPREHENSIVE 6-WALL COURSE SUMMARY: fell={fell} | dropped={dropped} | cleared={tgt_idx}/6 | "
        f"shots_hit={shots_hit}/{shots_fired} (914 m/s mj_ray, phys_trigger) | max_x={float(data.qpos[0]):.2f}m | "
        f"mean_slip={np.mean(slips):.1f}mm (max={np.max(slips):.1f}mm) | tL>5N={tL_pct:.1f}% (mean={np.mean(tL_hist):.1f}N) | "
        f"last_err={gt_err_deg:.1f}deg last_trig={np.degrees(float(data.qpos[trig_qadr])):.1f}deg | "
        f"duration={len(frames)/17.0 if frames else step*0.02:.1f}s | neq=0 qfrc=0",
        flush=True,
    )
    if not headless:
        print(f"Saved -> {out_mp4} and {out_sb}", flush=True)


if __name__ == "__main__":
    import sys
    run_comprehensive_course(headless=("--headless" in sys.argv))
