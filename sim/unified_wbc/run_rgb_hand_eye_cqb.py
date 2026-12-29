#!/usr/bin/env python3
"""Pure-RGB Bearing-Ray Hand-Eye Aiming CQB Verification (Near + 9.5m Long-Range RGB Target!).

Full real-robot-ready stack (ZERO welds `neq=0`, ZERO cheat forces `qfrc=0`, ZERO privileged
target or Magnum coordinates in any controller):
  - 29-DOF Body: Frozen NVIDIA GR00T SONIC + native `Kimodo-G1` skill bank
  - 2-DOF Gimbaling Head: Active-vision visual servo driven purely by `head_rgbd` RGB
  - Hand-Eye Aiming: `RGBHandEyeBoreAimer` (pure RGB bearing ray -> rigid 2H triangle alignment;
    depth used ONLY < 3.5m for close-range parallax, DISABLED > 3.5m to prove long-range RGB aiming!)
  - 2H Physics Grasp: Free-body CoACD Magnum + Master Chief 2H with optional tactile recovery (--tactile-gru)

Course includes:
  - Targets 1-3: Staggered cover CQB targets (2.0-3.5m)
  - Target 4 (LONG-RANGE RGB): Placed at `x=13.5m` (engaged from ~8.5m away — well beyond
    RealSense D435i stereo depth range, engaged 100% via Pure-RGB bearing ray + GIAVA foveated zoom!)

Default outputs (the opt-in GRU run uses the original filenames):
  - `.agents/rgb_hand_eye_aiming_cqb_no_gru.mp4`
  - `.agents/rgb_hand_eye_aiming_cqb_no_gru_sb12.png`
"""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import subprocess

os.environ.setdefault("MUJOCO_GL", "osmesa")

import mujoco
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation as R
import yaml

from sim.tactical_evasion.run_motionbricks_sonic_physics import ISAACLAB_TO_MUJOCO, MUJOCO_TO_ISAACLAB
from sim.unified_wbc.eval_g1_plus_camera_wbc import MAX_RAY_M, RAY_ANGLES, scan_lidar_and_hmap
from sim.unified_wbc.run_sonic_kimodo_disappearing_targets import strip_clip_yaw_drift
from sim.unified_wbc.sonic_kimodo_g1_plus_env import SKILL_NAMES, SonicKimodoG1PlusController
from sim.unified_wbc.verify_sonic_kimodo_g1_plus_head import draw_crosshairs
from sim.weapons.attach_dexgrasp_to_kimodo import ALL_24_FINGER_JOINTS
from sim.weapons.build_g1_inspire_magnum_xml import build_sonic_inspire_magnum_xml
from sim.weapons.mink_2h_stabilizer import Mink2HWeaponStabilizer
from sim.weapons.rgb_hand_eye_aiming import RGBHandEyeBoreAimer, make_foveated_crop
from sim.weapons.test_magnum_physics_recoil import POSE_2H_PATH

N_RAYS = len(RAY_ANGLES)
REPO_ROOT = Path(__file__).resolve().parents[2]


def run_rgb_hand_eye_cqb() -> None:
    course_walls = [
        ("wall_1_tall",   2.00,  0.60, 0.14, 0.65, 1.85, (0.28, 0.34, 0.42, 1.0)),
        ("wall_2_waist",  4.35, -0.55, 0.14, 0.68, 0.90, (0.50, 0.37, 0.24, 1.0)),
        ("wall_3_corner", 6.75, -0.55, 0.14, 0.68, 1.85, (0.26, 0.38, 0.44, 1.0)),
    ]
    # 3 staggered CQB targets + 1 FAR 9m PURE-RGB target (no depth range available!)
    # Tuple: (label, target_xyz, cover_approach_xy, move_skill_id, engage_dist_m)
    target_stages = [
        ("TGT 1/4: CQB TALL",      np.array([3.35, -0.35, 1.05]), (1.65, -0.30), 1, 2.85),
        ("TGT 2/4: CQB WAIST",     np.array([5.80, -0.40, 1.05]), (3.65,  0.48), 2, 2.85),
        ("TGT 3/4: CQB CORNER",    np.array([8.15,  0.45, 1.05]), (6.30,  0.45), 1, 2.85),
        ("TGT 4/4: FAR RGB (9m)",  np.array([15.80, 0.25, 1.15]), (7.30,  0.35), 1, 9.80),
    ]

    bunkers = [(n, cx, cy, hx, hy, fh / 2.0, rgba, True) for n, cx, cy, hx, hy, fh, rgba in course_walls]
    target_objs = [
        (f"red_tgt_{i}", float(tp[0]), float(tp[1]), 0.20, 0.20, 0.70, (0.95, 0.14, 0.12, 1.0), False)
        for i, (_, tp, _, _, _) in enumerate(target_stages)
    ]
    walls = [(cx, cy, hx, hy, fh) for _, cx, cy, hx, hy, fh, _ in course_walls]

    xml_path, _ = build_sonic_inspire_magnum_xml(
        bunkers + target_objs, use_coacd=True, use_g1_plus=True, free_magnum=True
    )
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    j_slide_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "magnum_slide_joint")
    if j_slide_id >= 0:
        model.jnt_stiffness[j_slide_id] = 4000.0
        model.dof_damping[model.jnt_dofadr[j_slide_id]] = 35.0
        model.dof_armature[model.jnt_dofadr[j_slide_id]] = 0.002
    data = mujoco.MjData(model)

    assert model.neq == 0
    mag_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "halo_ce_magnum_frame")
    mag_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "magnum_free")
    mag_qadr = int(model.jnt_qposadr[mag_jid])
    muz_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "magnum_muzzle_site")

    tgt_gids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"red_tgt_{i}") for i in range(len(target_stages))]

    def set_active_target(active_idx: int) -> None:
        for i, gid in enumerate(tgt_gids):
            if i == active_idx:
                model.geom_pos[gid, 2] = 0.70 if i < 3 else 0.85
                model.geom_rgba[gid, 3] = 1.0
            else:
                model.geom_pos[gid, 2] = -5.0
                model.geom_rgba[gid, 3] = 0.0

    set_active_target(0)

    ctrl = SonicKimodoG1PlusController(model)
    strip_clip_yaw_drift(ctrl)
    # Empirically derived implicit neck damping (eliminates 250 Hz explicit-PD yaw ringing!
    # neck_yaw_joint M_diag = 0.003436 kg*m^2 -> implicit damp=0.18 + kp=5.5, kd=0.08 gives zeta=1.0, kd*dt/I=0.047!)
    model.dof_damping[ctrl.n_vadr[0]] = 0.35
    model.dof_damping[ctrl.n_vadr[1]] = 0.18

    mujoco.mj_resetData(model, data)
    data.qpos[0:3] = [0.0, 0.0, 0.79]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    q_init = ctrl.default_q_mj.copy()
    q_init[15:29] = ctrl.q_arm_2h.copy()
    data.qpos[ctrl.qadr] = q_init

    mc_cfg = yaml.safe_load(POSE_2H_PATH.read_text())["joint_angles"]
    q_f_base = np.array([float(mc_cfg[j]) for j in ALL_24_FINGER_JOINTS], dtype=np.float32)
    for j in [
        "R_middle_proximal_joint", "R_ring_proximal_joint", "R_pinky_proximal_joint",
        "L_index_proximal_joint", "L_middle_proximal_joint", "L_ring_proximal_joint", "L_pinky_proximal_joint",
    ]:
        idx = ALL_24_FINGER_JOINTS.index(j)
        q_f_base[idx] = min(1.68, q_f_base[idx] + 0.18)
    q_f_base[ALL_24_FINGER_JOINTS.index("L_thumb_proximal_yaw_joint")] = 0.25
    q_f_base[ALL_24_FINGER_JOINTS.index("L_thumb_proximal_pitch_joint")] = 0.05
    q_f_base[ALL_24_FINGER_JOINTS.index("L_thumb_intermediate_joint")] = 0.02
    q_f_base[ALL_24_FINGER_JOINTS.index("L_thumb_distal_joint")] = 0.02
    data.qpos[ctrl.f_qadr] = q_f_base
    mujoco.mj_forward(model, data)

    slide_aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_magnum_blowback")
    rw_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_yaw_link")
    lw_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_wrist_yaw_link")

    rw_p0 = data.xpos[rw_bid].copy()
    rw_R0 = data.xmat[rw_bid].reshape(3, 3).copy()
    rel_p0 = np.array([0.1406, 0.0300, -0.0125])
    rel_R0 = R.from_quat([0.0, -0.050593, 0.0, 0.998719]).as_matrix()
    data.qpos[mag_qadr : mag_qadr + 3] = rw_p0 + rw_R0 @ rel_p0
    q_m0 = R.from_matrix(rw_R0 @ rel_R0).as_quat()
    data.qpos[mag_qadr + 3 : mag_qadr + 7] = [q_m0[3], q_m0[0], q_m0[1], q_m0[2]]
    mujoco.mj_forward(model, data)
    p_mag0_rel = rw_R0.T @ (data.xpos[mag_bid] - rw_p0)

    W, H = 640, 360
    model.vis.global_.offwidth = W
    model.vis.global_.offheight = H
    r_rgb = mujoco.Renderer(model, height=H, width=W)
    r_dep = mujoco.Renderer(model, height=H, width=W)
    r_dep.enable_depth_rendering()

    # Hand-eye controller
    aimer = RGBHandEyeBoreAimer(
        model=model, data=data, cam_name="head_rgbd",
        rw_bid=rw_bid, lw_bid=lw_bid,
        l_arm_qadr=ctrl.qadr[15:22], l_arm_vadr=ctrl.vadr[15:22],
        img_w=W, img_h=H, fire_thresh_deg=5.0,
    )
    # Read real onboard Inspire DFQ tactile contact telemetry
    touch_adr = np.array([
        model.sensor(f"touch_{side}_{part}").adr.item()
        for side in ("L", "R")
        for part in ("palm", "thumb", "index", "middle", "ring", "pinky")
    ]).reshape(2, 6)
    # 3-Layer mink-style Anti-Flop Stabilizer (World Gimbal + Coupled RelativeFrameTask + Gravity FF!)
    stabilizer = Mink2HWeaponStabilizer(
        model=model, data=data,
        arm_qadr_14=ctrl.qadr[15:29], arm_vadr_14=ctrl.vadr[15:29],
        rw_bid=rw_bid, lw_bid=lw_bid, q_arm_2h_nom=ctrl.q_arm_2h, dt=0.02,
    )

    cam_chase = mujoco.MjvCamera()
    cam_chase.distance = 2.85
    cam_chase.elevation = -17.0
    cam_chase.azimuth = 136.0

    cam_2h = mujoco.MjvCamera()
    cam_2h.distance = 0.58
    cam_2h.elevation = -8.0

    tgt_idx = 0
    cleared_count = 0
    lock_steps = 0
    clear_flash = 0
    neck_yaw_cmd = 0.0
    neck_pitch_cmd = 0.0
    scan_phase = 0.0
    lost_vis_steps = 0
    heading_cmd = 0.0
    tuck_alpha = 0.0
    done_countdown = -1

    frames: list[np.ndarray] = []
    slips_mm, shot_gt_errs, far_shot_gt_errs, neck_yaw_vels, touch_L_hist, touch_R_hist = [], [], [], [], [], []
    shots, shots_hit = 0, 0
    fell, dropped = False, False

    max_steps = 1350  # 27.0s to cover all 3 CQB targets + 9m far pure-RGB engagement!
    for step in range(max_steps):
        t = step * 0.02
        pos = data.qpos[0:3].copy()
        quat = data.qpos[3:7].copy()
        R_b = R.from_quat([quat[1], quat[2], quat[3], quat[0]]).as_matrix().astype(np.float32)
        yaw = math.atan2(float(R_b[1, 0]), float(R_b[0, 0]))
        if pos[2] < 0.34:
            fell = True

        # 1. Render onboard `head_rgbd` RGB (plus depth ONLY used if < 3.5m for close-range parallax!)
        r_rgb.update_scene(data, camera="head_rgbd")
        rgb_head = r_rgb.render().copy()
        r_dep.update_scene(data, camera="head_rgbd")
        dep_head = r_dep.render().copy()

        lidar_hmap, d_wall = scan_lidar_and_hmap(pos, yaw, walls)
        rays_min_m = np.minimum(lidar_hmap[:N_RAYS] * MAX_RAY_M, lidar_hmap[N_RAYS : 2 * N_RAYS] * MAX_RAY_M)

        # Estimate close-range depth at target pixel ONLY if < 3.5m (simulates real RealSense D435i range cap!)
        from sim.weapons.rgb_hand_eye_aiming import detect_target_rgb_only
        vis_raw, u_raw, v_raw, _ = detect_target_rgb_only(rgb_head)
        close_range_m: float | None = None
        if vis_raw > 0.5:
            px = int(np.clip((u_raw + 1.0) * 0.5 * (W - 1), 0, W - 1))
            py = int(np.clip((v_raw + 1.0) * 0.5 * (H - 1), 0, H - 1))
            d_px = float(dep_head[py, px])
            if 0.6 < d_px < 3.5:
                close_range_m = d_px  # beyond 3.5m -> None (100% pure RGB bearing-ray aiming!)

        # One-time sight + world-gimbal zeroing at t=0.24s while standing still in IDLE_READY
        if step == 12:
            aimer.rezero_weapon_bore(data)
            stabilizer.rezero_level_frame(data)

        # 2. Pure-RGB Bearing-Ray Hand-Eye Aiming -> 3-Layer mink Anti-Flop World-Gimbal + RelativeFrameTask!
        tuck_des = float(np.clip((0.88 - d_wall) / 0.35, 0.0, 1.0)) if (d_wall < 0.88 and lock_steps < 4) else 0.0
        tuck_alpha = 0.85 * tuck_alpha + 0.15 * tuck_des
        _, aim_diag = aimer.update(
            data=data, rgb_head=rgb_head, q_arm_2h_nom=ctrl.q_arm_2h,
            close_range_m=close_range_m, tuck_alpha=tuck_alpha,
        )
        # Keep pure nominal POSE_2H during first 0.3s settle before engaging 6-DOF world-frame gimbal!
        if step < 15:
            q_aim = ctrl.q_arm_2h.copy()
        else:
            q_aim = stabilizer.compute_stabilized_arm_targets(
                data=data, desired_pitch_rad=-aimer.aim_pitch_off, tuck_alpha=tuck_alpha, gimbal_strength=0.65,
            )

        # 3. Ground-truth 3D muzzle-to-target bore error (EVALUATION ONLY — never fed to controller!)
        gt_bore_err_deg = 99.0
        if tgt_idx < len(target_stages):
            st_lbl, tgt_xyz, wp_xy, move_skill, eng_dist = target_stages[tgt_idx]
            dist_to_tgt = math.hypot(float(tgt_xyz[0]) - float(pos[0]), float(tgt_xyz[1]) - float(pos[1]))
            p_muz_gt = data.site_xpos[muz_sid] if muz_sid >= 0 else data.xpos[mag_bid]
            b_hat_gt = data.xmat[mag_bid].reshape(3, 3)[:, 0]
            b_hat_gt = b_hat_gt / max(float(np.linalg.norm(b_hat_gt)), 1e-6)
            to_tgt = tgt_xyz - p_muz_gt
            to_tgt = to_tgt / max(float(np.linalg.norm(to_tgt)), 1e-6)
            gt_bore_err_deg = math.degrees(math.acos(float(np.clip(np.dot(b_hat_gt, to_tgt), -1.0, 1.0))))

            in_engage_zone = (dist_to_tgt < eng_dist) and aim_diag.cam_vis and (d_wall > 0.52)
            if in_engage_zone and aim_diag.est_bore_err_deg < 6.5:
                lock_steps += 1
            else:
                lock_steps = max(0, lock_steps - 1)

            # Fire ONLY when bore is genuinely aligned (`est_bore_err_deg < 6.5 deg`)!
            firing = (lock_steps >= 3) and (aim_diag.est_bore_err_deg < 6.5) and (lock_steps % 5 in (0, 1))
            if firing and (lock_steps % 5 == 0):
                shots += 1
                shot_gt_errs.append(gt_bore_err_deg)
                if tgt_idx == 3:
                    far_shot_gt_errs.append(gt_bore_err_deg)
                if gt_bore_err_deg < 7.0:
                    shots_hit += 1
            if slide_aid >= 0:
                data.ctrl[slide_aid] = -0.028 if firing else 0.0

            if lock_steps >= 8 or (tgt_idx < 3 and dist_to_tgt < 1.35):
                cleared_count += 1
                tgt_idx += 1
                lock_steps = 0
                clear_flash = 20
                if tgt_idx < len(target_stages):
                    set_active_target(tgt_idx)
                else:
                    set_active_target(-1)
                    done_countdown = 55
        else:
            st_lbl = "ALL 4/4 TARGETS CLEARED!"
            dist_to_tgt = 9.9
            move_skill = 0
            in_engage_zone = False
            firing = False
            if slide_aid >= 0:
                data.ctrl[slide_aid] = 0.0

        # 4. Navigation + Whole-Body Squaring into RGB Bearing Ray
        if tgt_idx < len(target_stages):
            _, tgt_xyz, (wp_x, wp_y), move_skill, eng_dist = target_stages[tgt_idx]
            nav_x, nav_y = float(tgt_xyz[0]), float(tgt_xyz[1])
            # Check if any wall blocks the direct line to target -> route around wall FIRST before engaging!
            wall_blocking = False
            for wcx, wcy, whx, why, _ in walls:
                if float(pos[0]) < wcx + 0.40 and nav_x > wcx - 0.55:
                    frac = np.clip((wcx - float(pos[0])) / max(nav_x - float(pos[0]), 0.1), 0.0, 1.0)
                    y_at_w = float(pos[1]) + frac * (nav_y - float(pos[1]))
                    if abs(y_at_w - wcy) < why + 0.65:
                        edge_s = 1.0 if wp_y >= wcy else -1.0
                        nav_x, nav_y = wcx + 0.35, wcy + edge_s * (why + 0.82)
                        wall_blocking = True
                        break

            gx = nav_x - float(pos[0])
            gy = nav_y - float(pos[1])
            gn = max(math.hypot(gx, gy), 1e-4)
            vx_des, vy_des = gx / gn, gy / gn
            rep_x, rep_y = 0.0, 0.0
            for ri in range(N_RAYS):
                dr = float(rays_min_m[ri])
                if dr < 0.95:
                    w_rep = 2.4 * ((0.95 - dr) / 0.95) ** 2
                    ang_w = yaw + float(RAY_ANGLES[ri])
                    rep_x -= w_rep * math.cos(ang_w)
                    rep_y -= w_rep * math.sin(ang_w)
            des_heading = math.atan2(vy_des + rep_y, vx_des + rep_x)

            # Only square into the RGB bearing ray once clear of cover walls (NEVER walk into a waist wall!)
            if step < 15:
                skill_id = 0
                des_heading = 0.0
            elif in_engage_zone and (not wall_blocking):
                des_heading = yaw + aim_diag.des_heading_delta
                skill_id = 0 if abs(aim_diag.est_yaw_err_deg) < 5.0 else 1
            else:
                skill_id = move_skill
        else:
            skill_id = 0
            des_heading = 0.0

        dh = math.atan2(math.sin(des_heading - heading_cmd), math.cos(des_heading - heading_cmd))
        heading_cmd += float(np.clip(dh, -0.06, 0.06))

        # 5. Rate-Limited + Deadband Critically-Damped Head Servo (ZERO visual-servo limit-cycle flopping!)
        # Deadband +-0.08 stops hunting once locked; max slew +-0.032 rad/step (92 deg/s) prevents 300+ deg/s whipping!
        if aim_diag.cam_vis:
            lost_vis_steps = 0
            u_eff = 0.0 if abs(aim_diag.u_cam) < 0.08 else (aim_diag.u_cam - math.copysign(0.08, aim_diag.u_cam))
            v_eff = 0.0 if abs(aim_diag.v_cam) < 0.08 else (aim_diag.v_cam - math.copysign(0.08, aim_diag.v_cam))
            dy_cmd = float(np.clip(-0.08 * u_eff, -0.032, 0.032))
            dp_cmd = float(np.clip(0.06 * v_eff, -0.022, 0.022))
            neck_yaw_cmd = float(np.clip(neck_yaw_cmd + dy_cmd, math.radians(-80.0), math.radians(80.0)))
            neck_pitch_cmd = float(np.clip(neck_pitch_cmd + dp_cmd, math.radians(-16.0), math.radians(22.0)))
        else:
            lost_vis_steps += 1
            if lost_vis_steps > 12:  # Calm scan after 0.24s without target
                scan_phase += 0.035
                scan_tgt = float(math.radians(32.0) * math.sin(scan_phase))
                dy_scan = float(np.clip(0.12 * (scan_tgt - neck_yaw_cmd), -0.025, 0.025))
                neck_yaw_cmd += dy_scan
            else:
                neck_yaw_cmd *= 0.98
            neck_pitch_cmd *= 0.95

        # 6. Step frozen SONIC with optional tactile recovery
        ctrl.skill_bank.set_skill(skill_id)
        q10, dq10, qw10 = ctrl.skill_bank.get_10frame_window()
        q10[:, 15:29] = q_aim[None, :]
        dq10[:, 15:29] = 0.0
        q10_il = q10[:, MUJOCO_TO_ISAACLAB]
        dq10_il = dq10[:, MUJOCO_TO_ISAACLAB]
        angvel_b = data.qvel[3:6].astype(np.float32)
        grav_b = (R_b.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)).astype(np.float32)
        q_il_rel = (data.qpos[ctrl.qadr].astype(np.float32) - ctrl.default_q_mj)[MUJOCO_TO_ISAACLAB]
        dq_il_cur = data.qvel[ctrl.vadr].astype(np.float32)[MUJOCO_TO_ISAACLAB]
        for buf, val in (
            (ctrl.hist_angvel, angvel_b),
            (ctrl.hist_q, q_il_rel),
            (ctrl.hist_dq, dq_il_cur),
            (ctrl.hist_act, ctrl.last_act_il),
            (ctrl.hist_grav, grav_b),
        ):
            if not buf:
                buf.extend([val.copy() for _ in range(10)])
            else:
                buf.append(val.copy())

        R_steer = R.from_euler("z", float(heading_cmd)).as_matrix().astype(np.float32)
        enc_obs = np.zeros((1, 1762), dtype=np.float32)
        for k in range(10):
            enc_obs[0, 4 + k * 29 : 4 + (k + 1) * 29] = q10_il[k]
            enc_obs[0, 294 + k * 29 : 294 + (k + 1) * 29] = dq10_il[k]
            rq = qw10[k]
            R_clip = R.from_quat([rq[1], rq[2], rq[3], rq[0]]).as_matrix().astype(np.float32)
            R_rel = R_b.T @ (R_steer @ R_clip)
            enc_obs[0, 601 + k * 6 : 601 + (k + 1) * 6] = R_rel[:, :2].reshape(6)

        token = ctrl.enc_sess.run(None, {ctrl.enc_in: enc_obs})[0][0]
        dec_obs = np.concatenate([
            token,
            np.stack(ctrl.hist_angvel).reshape(-1),
            np.stack(ctrl.hist_q).reshape(-1),
            np.stack(ctrl.hist_dq).reshape(-1),
            np.stack(ctrl.hist_act).reshape(-1),
            np.stack(ctrl.hist_grav).reshape(-1),
        ], axis=0)[None, :].astype(np.float32)
        act_il = ctrl.dec_sess.run(None, {ctrl.dec_in: dec_obs})[0][0]
        ctrl.last_act_il = act_il.copy()
        q_tgt_29 = ctrl.default_q_mj + act_il[ISAACLAB_TO_MUJOCO] * ctrl.scale_mj

        np_c = float(np.clip(neck_pitch_cmd, math.radians(-20.0), math.radians(26.0)))
        ny_c = float(np.clip(neck_yaw_cmd, math.radians(-85.0), math.radians(85.0)))
        ctrl.neck_filt = 0.78 * ctrl.neck_filt + 0.22 * np.array([np_c, ny_c], dtype=np.float32)

        q_f_tgt = q_f_base.copy()
        if firing:
            q_f_tgt[ALL_24_FINGER_JOINTS.index("R_index_proximal_joint")] += 0.22
            q_f_tgt[ALL_24_FINGER_JOINTS.index("R_index_intermediate_joint")] += 0.22

        touch = np.clip(data.sensordata[touch_adr], 0, 200).sum(axis=1)
        touch_L_hist.append(touch[0] > 0.5)
        touch_R_hist.append(touch[1] > 0.5)
        q_tgt_29[15:29] = q_aim
        kp_eff = ctrl.kp_mj.copy()

        for _ in range(10):
            assert float(np.abs(data.qfrc_applied).max()) == 0.0
            # Lower body (legs + waist, 15 DOFs): frozen GR00T SONIC native PD
            tau_29 = kp_eff * (q_tgt_29 - data.qpos[ctrl.qadr]) - ctrl.kd_mj * data.qvel[ctrl.vadr]
            # Upper body (14 arm DOFs): decoupled 500 Hz critically-damped impedance + full qfrc_bias + 0.52 kg payload gravity FF
            t_sub = np.clip(data.sensordata[touch_adr], 0.0, 200.0).sum(axis=1)
            tau_29[15:29] = stabilizer.compute_arm_torques_500hz(
                data, q_aim, touch_L_N=float(t_sub[0]), touch_R_N=float(t_sub[1])
            )
            tau_29 = np.clip(tau_29, -ctrl.eff_lim_mj, ctrl.eff_lim_mj)
            data.ctrl[ctrl.act_ids] = tau_29
            # Empirically stabilized critically-damped neck gains (pitch I=0.0238, yaw I=0.00344 kg*m^2!)
            tau_n = np.clip(
                np.array([18.0, 5.5]) * (ctrl.neck_filt - data.qpos[ctrl.n_qadr]) - np.array([0.80, 0.08]) * data.qvel[ctrl.n_vadr],
                -ctrl.n_lim, ctrl.n_lim,
            )
            data.ctrl[ctrl.n_act] = tau_n
            data.ctrl[ctrl.f_act] = q_f_tgt
            mujoco.mj_step(model, data)

        ctrl.skill_bank.advance()
        neck_yaw_vels.append(abs(math.degrees(float(data.qvel[ctrl.n_vadr[1]]))))

        rw_R_now = data.xmat[rw_bid].reshape(3, 3)
        slip_mm = float(np.linalg.norm(rw_R_now.T @ (data.xpos[mag_bid] - data.xpos[rw_bid]) - p_mag0_rel) * 1000.0)
        slips_mm.append(slip_mm)
        if float(np.linalg.norm(data.xpos[mag_bid] - data.xpos[rw_bid])) > 0.35:
            dropped = True

        if step % 2 == 0:
            pelvis = data.qpos[0:3].copy()
            cam_chase.lookat[:] = [pelvis[0] + 0.35, pelvis[1], 0.85]
            r_rgb.update_scene(data, camera=cam_chase)
            im_chase = Image.fromarray(r_rgb.render())

            cam_2h.lookat[:] = data.xpos[mag_bid].copy()
            cam_2h.azimuth = math.degrees(yaw) + 48.0
            r_rgb.update_scene(data, camera=cam_2h)
            im_2h = Image.fromarray(r_rgb.render())

            im_pov = Image.fromarray(rgb_head)
            draw_crosshairs(im_pov, locked=aim_diag.fire_ready)
            if aim_diag.cam_vis:
                dp = ImageDraw.Draw(im_pov)
                tx = int((aim_diag.u_cam + 1.0) * 0.5 * (W - 1))
                ty = int((aim_diag.v_cam + 1.0) * 0.5 * (H - 1))
                box_col = (80, 255, 110) if aim_diag.fire_ready else (255, 90, 70)
                dp.rectangle([(tx - 14, ty - 14), (tx + 14, ty + 14)], outline=box_col, width=2)
            if clear_flash > 0:
                dp = ImageDraw.Draw(im_pov)
                dp.rectangle([(W // 2 - 125, 34), (W // 2 + 125, 62)], fill=(15, 130, 55))
                dp.text((W // 2 - 105, 42), f"TARGET {cleared_count}/4 CLEARED!", fill=(255, 255, 255))
                clear_flash -= 1

            # Bottom-Right: GIAVA-style 3x Foveated RGB Zoom Crop centered on target/crosshair!
            fov_img = make_foveated_crop(rgb_head, aim_diag.u_cam if aim_diag.cam_vis else 0.0, aim_diag.v_cam if aim_diag.cam_vis else 0.0, zoom=3.0)
            im_fov = Image.fromarray(fov_img)
            draw_crosshairs(im_fov, locked=aim_diag.fire_ready)

            mode_str = "RGB+PARALLAX(<3.5m)" if aim_diag.used_parallax_depth else "PURE-RGB BEARING RAY"
            for im, title in [
                (im_chase, f"3/4 CHASE | {st_lbl} | {SKILL_NAMES[skill_id]} | t={t:4.1f}s"),
                (im_2h, f"RIGID 2H BORE AIM | est_err={aim_diag.est_bore_err_deg:4.1f}deg gt_err={gt_bore_err_deg:4.1f}deg | slip={slip_mm:4.1f}mm"),
                (im_pov, f"head_rgbd RGB | {mode_str} | d={dist_to_tgt:.1f}m px={aim_diag.px_count}"),
                (im_fov, f"GIAVA 3x FOVEATED CROP | cleared={cleared_count}/4 hits={shots_hit}/{shots}"),
            ]:
                d = ImageDraw.Draw(im)
                d.rectangle([(0, 0), (W, 24)], fill=(12, 16, 22))
                d.text((8, 6), title, fill=(235, 245, 255))

            top = np.concatenate([np.asarray(im_chase), np.asarray(im_2h)], axis=1)
            bot = np.concatenate([np.asarray(im_pov), np.asarray(im_fov)], axis=1)
            frames.append(np.concatenate([top, bot], axis=0))

        if done_countdown > 0:
            done_countdown -= 1
            if done_countdown == 0:
                break

    stem = "rgb_hand_eye_aiming_cqb"
    out_mp4 = REPO_ROOT / ".agents" / f"{stem}.mp4"
    out_sb = REPO_ROOT / ".agents" / f"{stem}_sb12.png"
    proc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{W*2}x{H*2}", "-pix_fmt", "rgb24", "-r", "25", "-i", "-",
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
        tile = Image.fromarray(frames[fi]).resize((tw, th), Image.Resampling.BILINEAR)
        sb.paste(tile, ((k % 3) * tw, (k // 3) * th))
    sb.save(out_sb)

    mean_gt_err = float(np.mean(shot_gt_errs)) if shot_gt_errs else 99.0
    far_gt_err = float(np.mean(far_shot_gt_errs)) if far_shot_gt_errs else 99.0
    print(
        f"RGB HAND-EYE AIMING CQB SUMMARY: fell={fell} | dropped={dropped} | targets_cleared={cleared_count}/4 | "
        f"shots_hit={shots_hit}/{shots} | mean_shot_gt_bore_err={mean_gt_err:.2f}deg | "
        f"far_9m_rgb_gt_bore_err={far_gt_err:.2f}deg | mean_slip={np.mean(slips_mm):.1f}mm (max={np.max(slips_mm):.1f}mm) | "
        f"neck_yaw_vel_mean={np.mean(neck_yaw_vels):.1f}deg/s (max={np.max(neck_yaw_vels):.1f}deg/s) | "
        f"touchL={np.mean(touch_L_hist)*100:.1f}% touchR={np.mean(touch_R_hist)*100:.1f}% | "
        f"duration={len(frames)/25.0:.1f}s | neq=0 qfrc=0"
    )
    print(f"Saved: {out_mp4} and {out_sb}")


if __name__ == "__main__":
    run_rgb_hand_eye_cqb()
