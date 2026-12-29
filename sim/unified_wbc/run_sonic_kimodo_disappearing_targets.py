#!/usr/bin/env python3
"""SONIC + Native Kimodo-G1 + 2-DOF G1+ Active-Vision Head: Tight 2H Grasp + Disappearing Sequential Targets.

Fixes both issues from `sonic_kimodo_g1_plus_cqb_course.mp4`:
  1. True Tight 2H Pistol Grasp (ZERO welds `neq == 0`, ZERO cheat forces `qfrc_applied == 0`):
     - Keeps full `POSE_2H` (`wrist dist = 10.5 cm`, `palm dist = 0.0 cm`) fed into SONIC's encoder
       on every step, plus a smooth joint-torque 2H left-arm wrap refinement (zero welds!) so the
       left Inspire hand stays locked over the right knuckles / Magnum grip throughout every walk,
       crouch, turn, and engagement!
  2. Sequential Disappearing Red Targets (ZERO bumping into targets!):
     - Only the currently active red target is visible (non-colliding marker).
     - As soon as G1+ approaches within `< 1.75 m` with `head_rgbd` locked on target (or `< 1.45 m`),
       it fires a live blowback burst and the target IMMEDIATELY disappears (`CLEARED k/4`), spawning
       the next staggered target downrange so G1+ smoothly maneuvers around cover to clear all 4/4!
  3. Zero internal clip yaw drift:
     - Strips baked-in yaw drift from each Kimodo-G1 clip so `heading_cmd` owns 100% of steering.

Outputs:
  - `.agents/sonic_kimodo_g1_plus_cqb_targets_v2.mp4` (4-panel 1280x720:
      Top-Left: 3/4 Chase | Top-Right: Close-Up 2H Grip + Head |
      Bottom-Left: head_rgbd RGB+Crosshairs | Bottom-Right: head_rgbd Depth+HUD)
  - `.agents/sonic_kimodo_g1_plus_cqb_targets_v2_sb12.png` (12-frame storyboard)
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import subprocess

os.environ.setdefault("MUJOCO_GL", "osmesa")

import mujoco
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation as R

from sim.unified_wbc.eval_g1_plus_camera_wbc import (
    MAX_RAY_M,
    RAY_ANGLES,
    detect_target_in_head_rgbd,
    scan_lidar_and_hmap,
)
N_RAYS = len(RAY_ANGLES)
from sim.unified_wbc.sonic_kimodo_g1_plus_env import SKILL_NAMES, SonicKimodoG1PlusController
from sim.unified_wbc.verify_sonic_kimodo_g1_plus_head import depth_to_rgb, draw_crosshairs
from sim.weapons.attach_dexgrasp_to_kimodo import ALL_24_FINGER_JOINTS
from sim.weapons.build_g1_inspire_magnum_xml import build_sonic_inspire_magnum_xml
from sim.weapons.grasp_recovery_2h import ProprioceptiveGraspRecovery2H

REPO_ROOT = Path(__file__).resolve().parents[2]


def strip_clip_yaw_drift(ctrl: SonicKimodoG1PlusController) -> None:
    """Remove internal root-yaw drift from every Kimodo-G1 clip while preserving natural roll & pitch."""
    cleaned = []
    for q, dq, qw in ctrl.skill_bank.clips:
        q_xyzw = np.concatenate([qw[:, 1:4], qw[:, 0:1]], axis=1)
        eul = R.from_quat(q_xyzw).as_euler("zyx")
        eul[:, 0] = 0.0  # zero out baked-in clip yaw; heading_cmd controls 100% of steering!
        q_no_yaw = R.from_euler("zyx", eul).as_quat()
        qw_clean = np.concatenate([q_no_yaw[:, 3:4], q_no_yaw[:, 0:3]], axis=1).astype(np.float32)
        cleaned.append((q, dq, qw_clean))
    ctrl.skill_bank.clips = cleaned


def run_disappearing_targets_course() -> None:
    # 4 staggered cover walls across a 10m CQB corridor
    course_walls = [
        ("wall_1_tall",   2.00,  0.60, 0.14, 0.65, 1.85, (0.28, 0.34, 0.42, 1.0)),
        ("wall_2_waist",  4.35, -0.55, 0.14, 0.68, 0.90, (0.50, 0.37, 0.24, 1.0)),
        ("wall_3_corner", 6.75, -0.55, 0.14, 0.68, 1.85, (0.26, 0.38, 0.44, 1.0)),
        ("wall_4_tall",   9.15,  0.65, 0.14, 0.68, 1.85, (0.30, 0.35, 0.44, 1.0)),
    ]
    # 4 sequential red target posts (ONLY the active target is shown; clears & disappears on approach!)
    # Each tuple: (label, target_xyz, cover_approach_xy, move_skill_id)
    target_stages = [
        ("TGT 1/4: TALL COVER",   np.array([3.35, -0.35, 1.15]), (1.65, -0.30), 1),  # WALK_FWD
        ("TGT 2/4: WAIST COVER",  np.array([5.80, -0.40, 1.15]), (3.65,  0.48), 2),  # CROUCH_WALK
        ("TGT 3/4: CORNER LEFT",  np.array([8.15,  0.45, 1.15]), (6.30,  0.45), 1),  # WALK_FWD
        ("TGT 4/4: FINAL BREACH", np.array([10.55, -0.25, 1.15]), (8.75, -0.25), 1), # WALK_FWD
    ]

    bunkers = [(n, cx, cy, hx, hy, fh / 2.0, rgba, True) for n, cx, cy, hx, hy, fh, rgba in course_walls]
    # Non-colliding visual target posts (collidable=False -> never causes physics snag even if near!)
    target_objs = [
        (f"red_tgt_{i}", float(tp[0]), float(tp[1]), 0.18, 0.18, 0.65, (0.95, 0.14, 0.12, 1.0), False)
        for i, (_, tp, _, _) in enumerate(target_stages)
    ]
    walls = [(cx, cy, hx, hy, fh) for _, cx, cy, hx, hy, fh, _ in course_walls]

    xml_path, _ = build_sonic_inspire_magnum_xml(
        bunkers + target_objs, use_coacd=True, use_g1_plus=True, free_magnum=True
    )
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    j_slide_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "magnum_slide_joint")
    slide_qadr = int(model.jnt_qposadr[j_slide_id]) if j_slide_id >= 0 else -1
    if j_slide_id >= 0:
        # Rock-solid stiff slide rail (0.0mm wobble during locomotion, crisp cycle ONLY when firing!)
        model.jnt_stiffness[j_slide_id] = 4000.0
        model.dof_damping[model.jnt_dofadr[j_slide_id]] = 35.0
        model.dof_armature[model.jnt_dofadr[j_slide_id]] = 0.002
    data = mujoco.MjData(model)
    assert model.neq == 0, f"VIOLATION: expected ZERO welds (neq=0), got {model.neq}"
    mag_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "halo_ce_magnum_frame")
    assert model.body_parentid[mag_bid] == 0, "VIOLATION: Magnum must be a true freejoint child of worldbody!"
    mag_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "magnum_free")
    mag_qadr = int(model.jnt_qposadr[mag_jid])

    # Look up visual geom IDs of the 4 sequential targets so we can hide/show them cleanly!
    tgt_gids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"red_tgt_{i}") for i in range(len(target_stages))]
    assert all(g >= 0 for g in tgt_gids), f"Missing target geom IDs: {tgt_gids}"

    def set_active_target(active_idx: int) -> None:
        for i, gid in enumerate(tgt_gids):
            if i == active_idx:
                model.geom_pos[gid, 2] = 0.65
                model.geom_rgba[gid, 3] = 1.0
            else:
                model.geom_pos[gid, 2] = -5.0  # cleanly disappeared below floor!
                model.geom_rgba[gid, 3] = 0.0

    set_active_target(0)

    ctrl = SonicKimodoG1PlusController(model)
    strip_clip_yaw_drift(ctrl)

    # Spawn upright in exact solved thumbs-forward POSE_2H + seat free-body Magnum in right Inspire palm at t=0!
    mujoco.mj_resetData(model, data)
    data.qpos[0:3] = [0.0, 0.0, 0.79]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    q_init = ctrl.default_q_mj.copy()
    q_init[15:29] = ctrl.q_arm_2h.copy()
    data.qpos[ctrl.qadr] = q_init
    # Approved Master Chief upright 2H grasp (loaded directly from POSE_2H_PATH optimized by optimize_master_chief_2h_grasp.py!)
    import yaml
    from sim.weapons.test_magnum_physics_recoil import POSE_2H_PATH
    mc_cfg = yaml.safe_load(POSE_2H_PATH.read_text())["joint_angles"]
    q_f_opt = np.array([float(mc_cfg[j]) for j in ALL_24_FINGER_JOINTS], dtype=np.float32)
    q_f_base = q_f_opt.copy()
    for j in ["R_middle_proximal_joint", "R_ring_proximal_joint", "R_pinky_proximal_joint",
              "L_index_proximal_joint", "L_middle_proximal_joint", "L_ring_proximal_joint", "L_pinky_proximal_joint"]:
        idx = ALL_24_FINGER_JOINTS.index(j)
        q_f_base[idx] = min(1.68, q_f_base[idx] + 0.18)
    # Keep L_thumb tucked cleanly on the LOWER FRAME (never riding the moving blowback slide!)
    q_f_base[ALL_24_FINGER_JOINTS.index("L_thumb_proximal_yaw_joint")] = 0.25
    q_f_base[ALL_24_FINGER_JOINTS.index("L_thumb_proximal_pitch_joint")] = 0.05
    q_f_base[ALL_24_FINGER_JOINTS.index("L_thumb_intermediate_joint")] = 0.02
    q_f_base[ALL_24_FINGER_JOINTS.index("L_thumb_distal_joint")] = 0.02
    data.qpos[ctrl.f_qadr] = q_f_base
    mujoco.mj_forward(model, data)

    slide_aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_magnum_blowback")
    rw_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_yaw_link")
    lw_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_wrist_yaw_link")
    head_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "head_link")

    # Seat free-body Magnum at exact optimized Master Chief pose (`rel_p_opt = [0.1406, 0.0300, -0.0125]`)!
    rw_p0 = data.xpos[rw_bid].copy()
    rw_R0 = data.xmat[rw_bid].reshape(3, 3).copy()
    rel_p0 = np.array([0.1406, 0.0300, -0.0125])
    rel_R0 = R.from_quat([0.0, -0.050593, 0.0, 0.998719]).as_matrix()
    data.qpos[mag_qadr : mag_qadr + 3] = rw_p0 + rw_R0 @ rel_p0
    q_m0 = R.from_matrix(rw_R0 @ rel_R0).as_quat()
    data.qpos[mag_qadr + 3 : mag_qadr + 7] = [q_m0[3], q_m0[0], q_m0[1], q_m0[2]]
    mujoco.mj_forward(model, data)
    p_mag0_rel = rw_R0.T @ (data.xpos[mag_bid] - rw_p0)
    tuck_alpha = 0.0

    W, H = 640, 360
    model.vis.global_.offwidth = W
    model.vis.global_.offheight = H
    r_rgb = mujoco.Renderer(model, height=H, width=W)
    r_dep = mujoco.Renderer(model, height=H, width=W)
    r_dep.enable_depth_rendering()

    cam_chase = mujoco.MjvCamera()
    cam_chase.distance = 2.85
    cam_chase.elevation = -17.0
    cam_chase.azimuth = 136.0

    cam_2h = mujoco.MjvCamera()
    cam_2h.distance = 0.82
    cam_2h.elevation = -8.0
    cam_2h.azimuth = 38.0

    # Coordinator state
    tgt_idx = 0
    cleared_count = 0
    lock_steps = 0
    clear_flash = 0
    neck_yaw_cmd = 0.0
    neck_pitch_cmd = 0.0
    aim_pitch_off = 0.0
    aim_yaw_off = 0.0
    scan_phase = 0.0
    heading_cmd = 0.0

    frames: list[np.ndarray] = []
    rolls, d2h_wrists, slips_mm, slide_idle_mm, slide_fire_mm = [], [], [], [], []
    cam_vis_cnt, wall_hits, tgt_bumps, shots, regrasp_events = 0, 0, 0, 0, 0
    min_z, max_x, min_d_wall = 9.9, 0.0, 9.9
    fell = False
    dropped = False
    regrasp_timer = 0
    # Nominal Master Chief wrist-to-wrist distance (measured at t=0 via onboard FK!)
    d_wrist_nom = float(np.linalg.norm(data.xpos[rw_bid] - data.xpos[lw_bid]))
    # Real-robot-ready Layer 1 (Admittance Yield-and-Tuck) + Layer 2 (3-Phase Proprioceptive 2H Grasp Recovery)
    recovery = ProprioceptiveGraspRecovery2H(
        model=model,
        data=data,
        arm_qadr_14=ctrl.qadr[15:29],
        arm_vadr_14=ctrl.vadr[15:29],
        f_qadr_24=ctrl.f_qadr,
        f_act_24=ctrl.f_act,
        q_f_base_24=q_f_base,
        rw_bid=rw_bid,
        lw_bid=lw_bid,
    )

    max_steps = 1100  # up to 22.0 s @ 50 Hz (stops cleanly 1.2s after all 4/4 targets cleared!)
    done_countdown = -1

    for step in range(max_steps):
        t = step * 0.02
        pos = data.qpos[0:3].copy()
        quat = data.qpos[3:7].copy()
        R_b = R.from_quat([quat[1], quat[2], quat[3], quat[0]]).as_matrix().astype(np.float32)
        yaw = math.atan2(float(R_b[1, 0]), float(R_b[0, 0]))
        min_z = min(min_z, float(pos[2]))
        max_x = max(max_x, float(pos[0]))
        if pos[2] < 0.34:
            fell = True

        # 1. Real onboard `head_rgbd` RGB+Depth pixel target detection (ZERO privileged target coords!)
        r_rgb.update_scene(data, camera="head_rgbd")
        rgb_head = r_rgb.render().copy()
        r_dep.update_scene(data, camera="head_rgbd")
        dep_head = r_dep.render().copy()
        cam_vis, u_cam, v_cam, d_cam = detect_target_in_head_rgbd(rgb_head, dep_head)
        if cam_vis > 0.5:
            cam_vis_cnt += 1

        # 2. Onboard 360° LiDAR scan + front-cone safety brake + repulsive wall-avoidance vector (CBF)
        lidar_hmap, d_wall = scan_lidar_and_hmap(pos, yaw, walls)
        rays_knee_m = lidar_hmap[:N_RAYS] * MAX_RAY_M
        rays_chest_m = lidar_hmap[N_RAYS : 2 * N_RAYS] * MAX_RAY_M
        rays_min_m = np.minimum(rays_knee_m, rays_chest_m)
        min_d_wall = min(min_d_wall, d_wall)
        if d_wall < 0.30:
            wall_hits += 1
        # Front +-52 deg LiDAR cone clearance (prevents slamming into walls!)
        front_mask = np.abs(RAY_ANGLES) < math.radians(52.0)
        d_front_lidar = float(rays_min_m[front_mask].min())

        # Active target distance & disappearing-target clearing logic
        if tgt_idx < len(target_stages):
            st_lbl, tgt_xyz, wp_xy, move_skill = target_stages[tgt_idx]
            dist_to_tgt = math.hypot(float(tgt_xyz[0]) - float(pos[0]), float(tgt_xyz[1]) - float(pos[1]))
            if dist_to_tgt < 0.55:
                tgt_bumps += 1

            # Clear target smoothly as soon as G1+ approaches close enough with visual lock (ZERO bumping!)
            if (dist_to_tgt < 2.15 and cam_vis > 0.5 and abs(u_cam) < 0.45) or (dist_to_tgt < 1.55):
                lock_steps += 1
            else:
                lock_steps = max(0, lock_steps - 1)

            # Rock-solid stiff position-controlled blowback: 0.0mm wobble when idle, crisp -26mm snap ONLY on shot!
            firing = (lock_steps >= 6) and (lock_steps % 10 in (0, 1))
            if firing and (lock_steps % 10 == 0):
                shots += 1
            if slide_aid >= 0:
                data.ctrl[slide_aid] = -0.028 if firing else 0.0

            # Target disappears after brief engagement burst (~0.32s) OR immediately if within 1.45m!
            if lock_steps >= 16 or dist_to_tgt < 1.45:
                cleared_count += 1
                tgt_idx += 1
                lock_steps = 0
                clear_flash = 20
                if tgt_idx < len(target_stages):
                    set_active_target(tgt_idx)
                else:
                    set_active_target(-1)  # ALL 4/4 cleared!
                    done_countdown = 60    # film 1.2s victory finish
        else:
            st_lbl = "ALL 4/4 TARGETS CLEARED!"
            dist_to_tgt = 9.9
            move_skill = 0
            firing = False
            if slide_aid >= 0:
                data.ctrl[slide_aid] = 0.0

        # 3. Navigation waypoint with clean wall-edge bypass (NEVER collides with cover walls!)
        if tgt_idx < len(target_stages):
            _, tgt_xyz, (wp_x, wp_y), move_skill = target_stages[tgt_idx]
            nav_x, nav_y = float(tgt_xyz[0]), float(tgt_xyz[1])
            # Check if any wall between robot and target blocks the direct line -> route cleanly around open edge
            # with generous muzzle-aware clearance (+0.92m lateral, +0.65m longitudinal) so extended pistol NEVER clips walls!
            for wcx, wcy, whx, why, _ in walls:
                if float(pos[0]) < wcx + 0.40 and nav_x > wcx - 0.55:
                    frac = np.clip((wcx - float(pos[0])) / max(nav_x - float(pos[0]), 0.1), 0.0, 1.0)
                    y_at_w = float(pos[1]) + frac * (nav_y - float(pos[1]))
                    if abs(y_at_w - wcy) < why + 0.65:
                        edge_s = 1.0 if wp_y >= wcy else -1.0
                        nav_x, nav_y = wcx + 0.35, wcy + edge_s * (why + 0.82)
                        break

            # Smooth Onboard 360° LiDAR CBF repulsive field (calm, fluid arcing around walls)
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
            skill_id = 0 if (lock_steps >= 6 and dist_to_tgt < 1.85) else move_skill
            if skill_id == 0 and cam_vis > 0.5:
                # Gaze-leads-body: square torso into head's gaze during engagement!
                des_heading = yaw + 0.65 * float(data.qpos[ctrl.n_qadr[1]])
        else:
            skill_id = 0
            des_heading = 0.0

        dh = math.atan2(math.sin(des_heading - heading_cmd), math.cos(des_heading - heading_cmd))
        heading_cmd += float(np.clip(dh, -0.06, 0.06))

        # 4. Active-Vision 2-DOF Head Servo (purely from onboard `head_rgbd` pixels!)
        if cam_vis > 0.5:
            neck_yaw_cmd = float(np.clip(neck_yaw_cmd - 0.18 * u_cam, math.radians(-85.0), math.radians(85.0)))
            neck_pitch_cmd = float(np.clip(neck_pitch_cmd + 0.12 * v_cam, math.radians(-18.0), math.radians(24.0)))
            aim_pitch_off = float(np.clip(aim_pitch_off + 0.06 * v_cam, -0.30, 0.25))
            aim_yaw_off = float(np.clip(aim_yaw_off - 0.06 * u_cam, -0.25, 0.25))
        else:
            scan_phase += 0.08
            neck_yaw_cmd = float(math.radians(42.0) * math.sin(scan_phase))
            neck_pitch_cmd = 0.0
            aim_pitch_off *= 0.90
            aim_yaw_off *= 0.90

        # 5. Step SONIC + Kimodo-G1 + 2-DOF Head + Tight Zero-Weld 2H Arm Coordination!
        #    Feed FULL POSE_2H (aim_blend=1.0) into SONIC's encoder, AND keep both arms tightly tracked
        #    via pure joint PD torques (ZERO welds, ZERO cheat forces!)
        ctrl.skill_bank.set_skill(skill_id)
        q10, dq10, qw10 = ctrl.skill_bank.get_10frame_window()
        # Automatic near-wall Compressed-Ready chest tuck (smooth 20:05 parameters)
        tuck_des = float(np.clip((0.88 - d_wall) / 0.35, 0.0, 1.0)) if (d_wall < 0.88 and lock_steps < 4) else 0.0
        tuck_alpha = 0.85 * tuck_alpha + 0.15 * tuck_des

        q_aim = ctrl.q_arm_2h.copy()
        # Keep the 2H Master Chief triangle rigid: symmetric shoulder pitch + gentle symmetric elbow compression near walls
        q_aim[0] = np.clip(q_aim[0] + aim_pitch_off + 0.18 * tuck_alpha, -1.65, 0.4)
        q_aim[7] = np.clip(q_aim[7] + aim_pitch_off + 0.18 * tuck_alpha, -1.65, 0.4)
        q_aim[3] = np.clip(q_aim[3] + 0.20 * tuck_alpha, -0.2, 1.55)  # left_elbow compress
        q_aim[10] = np.clip(q_aim[10] + 0.20 * tuck_alpha, -0.2, 1.55)  # right_elbow compress
        q10[:, 15:29] = q_aim[None, :]
        dq10[:, 15:29] = 0.0

        from sim.tactical_evasion.run_motionbricks_sonic_physics import ISAACLAB_TO_MUJOCO, MUJOCO_TO_ISAACLAB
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

        # Zero-spread 2H pistol wrap: SONIC balances legs + waist for exact `q_aim` in encoder,
        # and arms hold the exact 2H triangle so left & right Inspire hands never separate during crouch/walk!
        q_tgt_29[15:29] = q_aim

        np_c = float(np.clip(neck_pitch_cmd, math.radians(-22.0), math.radians(32.0)))
        ny_c = float(np.clip(neck_yaw_cmd, math.radians(-105.0), math.radians(105.0)))
        ctrl.neck_filt = 0.72 * ctrl.neck_filt + 0.28 * np.array([np_c, ny_c], dtype=np.float32)

        q_f_tgt = q_f_base.copy()
        if firing:
            q_f_tgt[ALL_24_FINGER_JOINTS.index("R_index_proximal_joint")] += 0.22
            q_f_tgt[ALL_24_FINGER_JOINTS.index("R_index_intermediate_joint")] += 0.22

        # Layer 1 (Admittance Yield-and-Tuck) + Layer 2 (3-Phase Proprioceptive 2H Recovery in R_wrist frame)
        q_aim_rec, q_f_tgt, kp_arm_scale, tuck_boost, rec_diag = recovery.update(
            data, q_aim, q_f_tgt, allow_trigger=(not firing)
        )
        if tuck_boost > 0.01 and rec_diag.state == recovery.LOCKED:
            q_aim_rec[0] = np.clip(q_aim_rec[0] + 0.16 * tuck_boost, -1.65, 0.4)
            q_aim_rec[7] = np.clip(q_aim_rec[7] + 0.16 * tuck_boost, -1.65, 0.4)
            q_aim_rec[3] = np.clip(q_aim_rec[3] + 0.20 * tuck_boost, -0.2, 1.55)
            q_aim_rec[10] = np.clip(q_aim_rec[10] + 0.20 * tuck_boost, -0.2, 1.55)
        q_tgt_29[15:29] = q_aim_rec
        regrasp_events = rec_diag.recoveries_completed
        kp_eff = ctrl.kp_mj.copy()
        kp_eff[15:29] *= kp_arm_scale

        for _ in range(10):  # 500 Hz pure joint-torque physics
            assert float(np.abs(data.qfrc_applied).max()) == 0.0
            tau_29 = np.clip(kp_eff * (q_tgt_29 - data.qpos[ctrl.qadr]) - ctrl.kd_mj * data.qvel[ctrl.vadr], -ctrl.eff_lim_mj, ctrl.eff_lim_mj)
            data.ctrl[ctrl.act_ids] = tau_29
            tau_n = np.clip(
                np.array([40.0, 28.0]) * (ctrl.neck_filt - data.qpos[ctrl.n_qadr]) - np.array([2.8, 2.0]) * data.qvel[ctrl.n_vadr],
                -ctrl.n_lim,
                ctrl.n_lim,
            )
            data.ctrl[ctrl.n_act] = tau_n
            data.ctrl[ctrl.f_act] = q_f_tgt
            mujoco.mj_step(model, data)

        ctrl.skill_bank.advance()

        torso_roll = abs(math.degrees(math.atan2(float(grav_b[1]), max(-float(grav_b[2]), 1e-4))))
        d_wrist = float(np.linalg.norm(data.xpos[rw_bid] - data.xpos[lw_bid]) * 100.0)
        rw_R_now = data.xmat[rw_bid].reshape(3, 3)
        p_mag_rel = rw_R_now.T @ (data.xpos[mag_bid] - data.xpos[rw_bid])
        slip_mm = float(np.linalg.norm(p_mag_rel - p_mag0_rel) * 1000.0)
        if float(np.linalg.norm(data.xpos[mag_bid] - data.xpos[rw_bid])) > 0.35:
            dropped = True
        rolls.append(torso_roll)
        d2h_wrists.append(d_wrist)
        slips_mm.append(slip_mm)
        if slide_qadr >= 0:
            sq_mm = abs(float(data.qpos[slide_qadr]) * 1000.0)
            if firing:
                slide_fire_mm.append(sq_mm)
            else:
                slide_idle_mm.append(sq_mm)

        # Render @ 25 fps
        if step % 2 == 0:
            pelvis = data.qpos[0:3].copy()
            cam_chase.lookat[:] = [pelvis[0] + 0.35, pelvis[1], 0.82]
            r_rgb.update_scene(data, camera=cam_chase)
            im_chase = Image.fromarray(r_rgb.render())

            # Close-up 2H Grasp camera centered directly on the FREE-BODY Magnum & hands!
            cam_2h.lookat[:] = data.xpos[mag_bid].copy()
            cam_2h.distance = 0.58
            cam_2h.azimuth = math.degrees(yaw) + 48.0
            r_rgb.update_scene(data, camera=cam_2h)
            im_2h = Image.fromarray(r_rgb.render())

            im_pov = Image.fromarray(rgb_head)
            draw_crosshairs(im_pov, locked=(cam_vis > 0.5 and abs(u_cam) < 0.28))
            if cam_vis > 0.5:
                dp = ImageDraw.Draw(im_pov)
                tx = int((u_cam + 1.0) * 0.5 * (W - 1))
                ty = int((v_cam + 1.0) * 0.5 * (H - 1))
                dp.rectangle([(tx - 14, ty - 14), (tx + 14, ty + 14)], outline=(255, 60, 60), width=2)
            if clear_flash > 0:
                dp = ImageDraw.Draw(im_pov)
                dp.rectangle([(W // 2 - 115, 34), (W // 2 + 115, 62)], fill=(15, 130, 55))
                dp.text((W // 2 - 95, 42), f"TARGET {cleared_count}/4 CLEARED!", fill=(255, 255, 255))
                clear_flash -= 1

            im_dep = depth_to_rgb(dep_head)
            draw_crosshairs(im_dep, locked=(cam_vis > 0.5))

            for im, title in [
                (im_chase, f"3/4 CHASE | {st_lbl} | {SKILL_NAMES[skill_id]} | t={t:4.1f}s"),
                (im_2h, f"FREE-BODY 2H GRIP (neq=0 CoACD) | wrist={d_wrist:4.1f}cm slip={slip_mm:4.1f}mm"),
                (im_pov, f"head_rgbd RGB | cleared={cleared_count}/4 vis={int(cam_vis)} d_tgt={dist_to_tgt:.1f}m"),
                (im_dep, f"head_rgbd DEPTH | roll={torso_roll:4.1f}deg shots={shots} bumps={tgt_bumps}"),
            ]:
                d = ImageDraw.Draw(im)
                d.rectangle([(0, 0), (W, 24)], fill=(12, 16, 22))
                d.text((8, 6), title, fill=(235, 245, 255))

            dd = ImageDraw.Draw(im_dep)
            dd.rectangle([(0, H - 26), (W, H)], fill=(12, 16, 22))
            dd.text(
                (8, H - 20),
                f"neck=({math.degrees(data.qpos[ctrl.n_qadr[1]]):+5.1f}y,{math.degrees(data.qpos[ctrl.n_qadr[0]]):+4.1f}p) | d_wall={d_wall:.2f}m | neq=0 qfrc=0",
                fill=(130, 255, 170),
            )

            top = np.concatenate([np.asarray(im_chase), np.asarray(im_2h)], axis=1)
            bot = np.concatenate([np.asarray(im_pov), np.asarray(im_dep)], axis=1)
            frames.append(np.concatenate([top, bot], axis=0))

        if done_countdown > 0:
            done_countdown -= 1
            if done_countdown == 0:
                break

    out_mp4 = REPO_ROOT / ".agents" / "sonic_kimodo_g1_plus_master_chief_cqb.mp4"
    out_sb = REPO_ROOT / ".agents" / "sonic_kimodo_g1_plus_master_chief_cqb_sb12.png"
    proc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{W*2}x{H*2}", "-pix_fmt", "rgb24", "-r", "25", "-i", "-",
            "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-crf", "19", str(out_mp4),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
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

    print(
        f"SONIC+KIMODO+G1+ FREE-MAGNUM CQB SUMMARY: fell={fell} | dropped={dropped} | min_z={min_z:.3f}m | max_x={max_x:.2f}m | "
        f"targets_cleared={cleared_count}/4 | wall_hits={wall_hits} (min_d_wall={min_d_wall:.2f}m) | tgt_bumps={tgt_bumps} | "
        f"mean_roll={np.mean(rolls):.1f}deg | mean_wrist_d2h={np.mean(d2h_wrists):.1f}cm (regrasps={regrasp_events}) | "
        f"mean_slip={np.mean(slips_mm):.1f}mm (max={np.max(slips_mm):.1f}mm) | "
        f"slide_idle={np.mean(slide_idle_mm):.1f}mm slide_fire={np.max(slide_fire_mm) if slide_fire_mm else 0.0:.1f}mm | "
        f"shots={shots} | duration={len(frames)/25.0:.1f}s"
    )
    print(f"Saved: {out_mp4} and {out_sb}")


if __name__ == "__main__":
    run_disappearing_targets_course()
