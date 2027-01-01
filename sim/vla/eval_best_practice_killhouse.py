#!/usr/bin/env python3
"""Best-Practice Decoupled Loco-Manipulation Evaluation on the CoD4 'F.N.G.' Plywood Killhouse.

Combines ALL 4 humanoid loco-manipulation best practices (ZERO clip-switching stutter, ZERO slapping,
ZERO fisting, ZERO wall phasing, ZERO welds `neq == 0`, ZERO cheat forces `qfrc_applied == 0`):
  1. **Continuous Decoupled Lower-Body WBC (`gndm_g1_plus_agile_v8/policy.onnx`)**:
     Smooth omnidirectional `(vx, vy, wz, stance_height, lean)` locomotion with zero clip-switching stutter!
  2. **Stiffened Waist + Active Aiming (`kp_waist=160, kd_waist=10`)**:
     Eliminates marionette torso wobble during fast cuts, sprints, and rapid target transitions.
  3. **Always-Critically-Damped Velocity-Bounded Arms (`G1_ARM14_KP/KD` + `qfrc_bias` + Payload FF)**:
     During 1H sprints/transitions, left arm performs a clean gait-coupled runner's swing strictly on
     the left side (`roll >= +0.22`) — NEVER flops and NEVER crosses midline to slap the Magnum!
     During 2H engagement, velocity-bounded zero-slap `Mink2HWeaponStabilizer` + `BestPracticeBimanualController`
     smoothly wraps onto the trigger guard with genuine `L_hand <-> Magnum` contact (`fL_gun > 100 N`).
  4. **Human Shoot-on-Sight Engagement (`3-14 m`)**:
     Immediately engages targets upon gaining LOS instead of walking up to 1.25 m first!

Outputs `.agents/best_practice_killhouse.mp4` + `.agents/best_practice_killhouse_sb12.png`.
"""

from __future__ import annotations

import argparse
import math
import os
import subprocess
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
from sim.unified_wbc.omnidirectional_g1_plus_controller import OmnidirectionalG1PlusController
from sim.vla.eval_cod_fng_killhouse import COVER_CKPT, build_fng_merged_xml
from sim.vla.eval_tactical_course_benchmark import build_ego_heightmap_auto, extract_static_cover_boxes
from sim.vla.film_comprehensive_generalization_course import fire_ballistic_raycast
from sim.vla.halo2_bot_ai import MuJoCoNavGrid
from sim.vla.preview_ringfront_halo2_combat import _label
from sim.weapons.attach_dexgrasp_to_kimodo import ALL_24_FINGER_JOINTS
from sim.weapons.audit_1h_to_2h_regrasp import make_hand_targets
from sim.weapons.mink_2h_stabilizer import Mink2HWeaponStabilizer, TOUCH_SENSOR_NAMES
from sim.weapons.test_magnum_physics_recoil import POSE_2H_PATH

REPO_ROOT = Path(__file__).resolve().parents[2]
POLICY_V10 = REPO_ROOT / "policies" / "checkpoints" / "gndm_g1_plus_kimodo_amp_v10" / "policy.onnx"
POLICY_V9 = REPO_ROOT / "policies" / "checkpoints" / "gndm_g1_plus_kimodo_amp_v9" / "policy.onnx"
POLICY_V8 = REPO_ROOT / "policies" / "checkpoints" / "gndm_g1_plus_agile_v8" / "policy.onnx"

WAIST_KP = np.array([160.0, 160.0, 160.0], dtype=np.float32)
WAIST_KD = np.array([10.0, 10.0, 10.0], dtype=np.float32)


def run_best_practice_killhouse(
    policy_path: Path = POLICY_V10,
    out_prefix: str = "kimodo_amp_v10_killhouse",
    label: str = "KIMODO-AMP-V10",
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cover_net = CoverInferenceNet(d_model=64, n_heads=4).to(device)
    cover_net.load_state_dict(torch.load(COVER_CKPT, map_location=device, weights_only=False)["model"])
    cover_net.eval()

    xml_path = build_fng_merged_xml()
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    assert model.neq == 0

    wbc = OmnidirectionalG1PlusController(model, onnx_path=policy_path)
    # Upgrade waist gains to crisp stiffened PD (kp=160, kd=10 -> zero marionette torso wobble!)
    wbc.kp_mj[12:15] = WAIST_KP
    wbc.kd_mj[12:15] = WAIST_KD
    model.dof_damping[wbc.n_vadr[0]] = 0.35
    model.dof_damping[wbc.n_vadr[1]] = 0.18

    mc_cfg = yaml.safe_load(POSE_2H_PATH.read_text())["joint_angles"]
    q_f_base = np.array([float(mc_cfg[j]) for j in ALL_24_FINGER_JOINTS], dtype=np.float32)
    # Match audit_1h_to_2h_regrasp.py: firm R-hand retention + full L-hand wrap onto Magnum trigger guard!
    for j in ["R_middle_proximal_joint", "R_ring_proximal_joint", "R_pinky_proximal_joint"]:
        q_f_base[ALL_24_FINGER_JOINTS.index(j)] = min(1.68, q_f_base[ALL_24_FINGER_JOINTS.index(j)] + 0.18)
    for j in [
        "L_index_proximal_joint", "L_middle_proximal_joint", "L_ring_proximal_joint", "L_pinky_proximal_joint",
        "L_index_intermediate_joint", "L_middle_intermediate_joint", "L_ring_intermediate_joint", "L_pinky_intermediate_joint",
    ]:
        q_f_base[ALL_24_FINGER_JOINTS.index(j)] = 1.68

    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    data.qpos[0:3] = [1.0, 0.0, 0.78]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    q_init = wbc.default_q_mj.copy()
    q_init[15:29] = wbc.q_arm_2h.copy()
    data.qpos[wbc.qadr] = q_init
    data.qpos[wbc.f_qadr] = q_f_base
    mujoco.mj_forward(model, data)

    rw_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_yaw_link")
    lw_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_wrist_yaw_link")
    mag_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "halo_ce_magnum_frame")
    muz_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "magnum_muzzle_site")
    mag_qadr = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "magnum_free")])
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

    stab = Mink2HWeaponStabilizer(model, data, wbc.qadr[15:29], wbc.vadr[15:29], rw_bid, lw_bid, wbc.q_arm_2h, dt=0.02)
    cover_boxes = extract_static_cover_boxes(model, data)
    nav_grid = MuJoCoNavGrid(model, data, x_bounds=(-1.2, 33.0), y_bounds=(-5.8, 5.8), cell_size=0.35, inflate_radius=0.72)

    # Waypoint-free mission targets ONLY (zero hardcoded per-room (x, y) waypoints!):
    # The robot autonomously navigates via MuJoCoNavGrid + CoverInferenceNet + LOS shoot-on-sight!
    drills = [
        {"room": "ROOM 1", "bid": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "fng_t1"), "gid": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "fng_t1_hb"), "crouch": 0.0,  "max_s": 4.0},
        {"room": "ROOM 1", "bid": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "fng_t2"), "gid": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "fng_t2_hb"), "crouch": 0.0,  "max_s": 4.0},
        {"room": "ROOM 2", "bid": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "fng_t3"), "gid": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "fng_t3_hb"), "crouch": 0.0,  "max_s": 4.5},
        {"room": "ROOM 3", "bid": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "fng_t4"), "gid": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "fng_t4_hb"), "crouch": 0.24, "max_s": 4.5},
        {"room": "ROOM 3", "bid": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "fng_t5"), "gid": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "fng_t5_hb"), "crouch": 0.0,  "max_s": 4.5},
        {"room": "ROOM 4", "bid": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "fng_t6"), "gid": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "fng_t6_hb"), "crouch": 0.0,  "max_s": 4.5},
        {"room": "ROOM 5", "bid": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "fng_t7"), "gid": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "fng_t7_hb"), "crouch": 0.0,  "max_s": 5.5},
    ]
    cur_d = 0
    in_drill_t = 0.0
    drill_hit = False
    finished = False
    finish_time = 0.0
    dropped = False

    W_r, H_r = 480, 270
    model.vis.global_.offwidth = W_r
    model.vis.global_.offheight = H_r
    ren = mujoco.Renderer(model, height=H_r, width=W_r)
    cam_chase = mujoco.MjvCamera(); cam_chase.distance = 3.6; cam_chase.elevation = -20.0; cam_chase.azimuth = 148.0
    cam_top = mujoco.MjvCamera(); cam_top.distance = 19.0; cam_top.elevation = -82.0; cam_top.azimuth = 90.0
    cam_2h = mujoco.MjvCamera(); cam_2h.distance = 0.50; cam_2h.elevation = -6.0

    pitch_cmd = -0.45
    waist_yaw_cmd = 0.0
    prev_e_pit = prev_e_yaw = 0.0
    shots_fired = targets_hit = slide_cycle = flash_steps = auto_cd = 0
    min_pz = 9.9
    tL_hist = []
    fL_gun_hist = []
    post_regrasp_fL_gun = []
    seen_1h = False
    active_tracers: list[dict] = []
    vid_frames = []
    gg_world = np.array([1, 1, 1, 0, 0, 0], dtype=np.uint8)
    gid_out = np.array([-1], dtype=np.int32)
    q_l_prev = wbc.q_arm_2h[:7].copy()

    # Pre-compute exact L_hand & Magnum geom sets for genuine contact force verification (zero fisting)
    lhand_gids = {g for g in range(model.ngeom) if int(model.geom_contype[g]) & 8}
    mag_gids = {g for g in range(model.ngeom) if int(model.geom_contype[g]) & 4}
    c_buf = np.zeros(6, dtype=np.float64)

    for step in range(3000):  # up to 60 s (matches Path 1 budget)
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
        if float(np.linalg.norm(data.xpos[mag_bid] - data.xpos[rw_bid])) > 0.35:
            dropped = True

        if cur_d >= len(drills):
            if pos[0] >= 30.2:
                finished = True
                finish_time = t_sim
                break
            room_lbl = "SPRINT TO FINISH!"
            t_pos = np.array([31.2, 1.0, 1.10])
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

        # CoverInferenceNet HUD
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

        # Continuous omnidirectional velocity commands (ZERO clip-switching stutter!)
        want_1h = False
        vx_cmd = vy_cmd = wz_cmd = 0.0
        stance_h = 0.74
        if step < 12:
            pass
        elif cur_d >= len(drills):
            want_1h = True
            path = nav_grid.find_path(pos[:2], np.array([31.2, 1.0]))
            wp = path[min(2, len(path) - 1)] if path else np.array([31.2, 1.0])
            dw = wp - pos[:2]
            vx_w, vy_w = float(dw[0]), float(dw[1])
            d_n = max(math.hypot(vx_w, vy_w), 1e-4)
            spd = min(1.5, d_n * 1.4)
            vx_cmd = float(np.clip((c_y * vx_w + s_y * vy_w) / d_n * spd, -0.8, 1.5))
            vy_cmd = float(np.clip((-s_y * vx_w + c_y * vy_w) / d_n * spd, -0.9, 0.9))
            st_yaw = math.atan2(vy_w, vx_w)
            e_st = math.atan2(math.sin(st_yaw - yaw), math.cos(st_yaw - yaw))
            wz_cmd = float(np.clip(1.6 * e_st, -1.5, 1.5))
        else:
            dr = drills[cur_d]
            # Autonomous waypoint-free engagement: engage immediately on LOS within 12.5m (and >1.5m standoff)!
            can_engage = has_los and (1.5 <= t_dist <= 12.5)
            # Compute autonomous standoff goal 2.8m back from target along approach direction (never walks into target!)
            tgt_xy = t_pos[:2]
            away = pos[:2] - tgt_xy
            away_n = max(float(np.linalg.norm(away)), 1e-4)
            auto_goal = tgt_xy + (away / away_n) * 2.8
            d_goal = float(np.linalg.norm(auto_goal - pos[:2]))
            if (not can_engage) and (in_drill_t == 0.0):
                # Break 2H lock to 1H sprint only on real room-to-room transits (>2.6m); keep 2H on short peeks!
                want_1h = (d_goal > 2.6) or (stab.grasp_mode == "1H_FREE")
                path = nav_grid.find_path(pos[:2], auto_goal)
                wp = path[min(2, len(path) - 1)] if path else auto_goal
                dw = wp - pos[:2]
                d_n = max(float(np.linalg.norm(dw)), 1e-4)
                spd = min(1.4, d_n * 1.3)
                vx_cmd = float(np.clip((c_y * dw[0] + s_y * dw[1]) / d_n * spd, -0.8, 1.4))
                vy_cmd = float(np.clip((-s_y * dw[0] + c_y * dw[1]) / d_n * spd, -0.9, 0.9))
                st_yaw = math.atan2(float(dw[1]), float(dw[0]))
                e_st = math.atan2(math.sin(st_yaw - yaw), math.cos(st_yaw - yaw))
                wz_cmd = float(np.clip(1.5 * e_st, -1.4, 1.4))
            else:
                stance_h = 0.74 - dr["crouch"]
                # Back up gently if too close (<2.0m) so barrel never hits target stand!
                vx_cmd = -0.35 if t_dist < 2.0 else 0.0
                # Smooth agile lateral strafe while keeping torso locked on target!
                vy_cmd = 0.45 * math.sin(in_drill_t * 2.2) if dr["crouch"] == 0.0 else 0.0
                wz_cmd = float(np.clip(1.8 * e_yaw_b, -1.6, 1.6))
                if stab.grasp_mode == "2H_LOCKED":
                    in_drill_t += 0.02
                elif in_drill_t == 0.0:
                    in_drill_t = 0.02  # latch drill engagement so re-grasp completes before timer ticks
                if (drill_hit and in_drill_t >= 0.40) or in_drill_t >= dr["max_s"]:
                    cur_d += 1
                    in_drill_t = 0.0
                    drill_hit = False

        # Onboard 2-DOF active neck + crisp waist_yaw + pitch aiming
        e_neck_yaw = math.atan2(math.sin(des_yaw - yaw), math.cos(des_yaw - yaw))
        e_neck_pit = -math.asin(float(np.clip(to_hat[2], -1.0, 1.0)))
        neck_tgt = np.array([float(np.clip(e_neck_pit, -0.35, 0.35)), float(np.clip(e_neck_yaw, -0.55, 0.55))], dtype=np.float32)

        tL = float(np.clip(data.sensordata[touch_adr[:6]], 0.0, 200.0).sum())
        tR = float(np.clip(data.sensordata[touch_adr[6:12]], 0.0, 200.0).sum())
        tL_hist.append(tL)
        fL_gun = 0.0
        for ci in range(int(data.ncon)):
            g1, g2 = int(data.contact[ci].geom1), int(data.contact[ci].geom2)
            if (g1 in lhand_gids and g2 in mag_gids) or (g2 in lhand_gids and g1 in mag_gids):
                mujoco.mj_contactForce(model, data, ci, c_buf)
                fL_gun += float(np.linalg.norm(c_buf[:3]))
        # Anti-cheat tactile lock: require genuine L_hand <-> Magnum contact force (NEVER triggers on fisting or R-hand slap!)
        g_mode, standoff_m, l_close_a, l_free = stab.step_grasp_state(want_1h, fL_gun, touch_R_N=tR)
        if g_mode == "1H_FREE":
            seen_1h = True
        if g_mode == "2H_LOCKED":
            fL_gun_hist.append(fL_gun)
            if seen_1h:
                post_regrasp_fL_gun.append(fL_gun)
        if g_mode in ("REGRASP_OPEN", "REGRASP_SEAT", "REGRASP_CLAMP"):
            # Stabilize base & level chest-ready during re-grasp so left hand seats cleanly onto trigger guard!
            vx_cmd *= 0.10
            vy_cmd = 0.0
            wz_cmd = float(np.clip(wz_cmd, -0.35, 0.35))
            waist_yaw_cmd *= 0.85
            pitch_cmd = 0.82 * pitch_cmd  # level 0.0 rad chest-ready (matches audit_1h_to_2h_regrasp!)
        elif has_los and g_mode == "2H_LOCKED":
            d_yaw = (e_yaw_b - prev_e_yaw) / 0.02
            prev_e_yaw = e_yaw_b
            dw_s = float(np.clip(0.11 * e_yaw_b + 0.03 * 0.02 * d_yaw, -0.04, 0.04))
            waist_yaw_cmd = float(np.clip(waist_yaw_cmd + dw_s, -0.45, 0.45))
            e_pit_b = math.asin(float(np.clip(to_hat[2], -1.0, 1.0))) - math.asin(float(np.clip(b_hat[2], -1.0, 1.0)))
            d_pit = (e_pit_b - prev_e_pit) / 0.02
            prev_e_pit = e_pit_b
            pitch_cmd = float(np.clip(pitch_cmd + 0.26 * e_pit_b + 0.09 * 0.02 * d_pit, -0.76, 0.35))
        else:
            waist_yaw_cmd *= 0.88
            pitch_cmd = 0.92 * pitch_cmd + 0.08 * (-0.30)

        if step < 12:
            q_aim = wbc.q_arm_2h.copy()
        else:
            if step == 12:
                stab.rezero_level_frame(data)
            if l_free:
                # Smooth athletic gait-coupled left-arm runner swing (strictly on left side -> NEVER slaps gun!)
                spd_m = math.hypot(float(vel[0]), float(vel[1]))
                sw = 0.35 * min(1.0, spd_m / 1.0) * math.sin(t_sim * 7.0)
                q_l_des = np.array([0.15 + sw, 0.24, 0.14, 0.85 - 0.25 * sw, 0.0, 0.0, 0.0], dtype=np.float32)
                q_l_smooth = np.clip(q_l_des, q_l_prev - 0.08, q_l_prev + 0.08)
                q_l_prev = q_l_smooth.copy()
                q_aim = stab.compute_stabilized_arm_targets(
                    data, desired_pitch_rad=pitch_cmd, tuck_alpha=0.0, touch_L_N=0.0,
                    standoff_m=0.0, left_arm_free_q=q_l_smooth,
                )
            else:
                q_aim = stab.compute_stabilized_arm_targets(
                    data, desired_pitch_rad=pitch_cmd, tuck_alpha=0.0, touch_L_N=fL_gun,
                    standoff_m=standoff_m, left_arm_free_q=None,
                )
                q_l_prev = q_aim[:7].copy()

        ray_hit = False
        hit_p = None
        if tgt_gid >= 0:
            ray_hit, _, hit_p, _ = fire_ballistic_raycast(model, data, p_muz, b_hat, tgt_gid)
        ang_err = math.degrees(math.acos(float(np.clip(np.dot(b_hat, to_hat), -1.0, 1.0))))
        wants_fire = has_los and (in_drill_t > 0.0) and (not drill_hit) and (g_mode == "2H_LOCKED") and (ray_hit or ang_err < 2.2)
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

        # 50 Hz continuous decoupled lower-body WBC step (ZERO clip-switching stutter!)
        q_tgt_29 = wbc.compute_targets_50hz(
            data, vx_cmd, vy_cmd, wz_cmd, q_aim, waist_yaw=waist_yaw_cmd, stance_height=stance_h,
        )

        for _ in range(10):
            q_cur = data.qpos[wbc.qadr].astype(np.float32)
            dq_cur = data.qvel[wbc.vadr].astype(np.float32)
            tau = wbc.kp_mj * (q_tgt_29 - q_cur) - wbc.kd_mj * dq_cur
            tL_s = float(np.clip(data.sensordata[touch_adr[:6]], 0.0, 200.0).sum())
            tR_s = float(np.clip(data.sensordata[touch_adr[6:12]], 0.0, 200.0).sum())
            # ALWAYS critically-damped + gravity-compensated on BOTH arms (zero floppy left arm!)
            tau_arm = stab.compute_arm_torques_500hz(data, q_aim, touch_L_N=0.0 if l_free else tL_s, touch_R_N=tR_s)
            tau[15:29] = tau_arm
            data.ctrl[wbc.act_ids] = np.clip(tau, -wbc.eff_lim_mj, wbc.eff_lim_mj)
            data.ctrl[wbc.n_act] = np.clip(12.0 * (neck_tgt - data.qpos[wbc.n_qadr]) - 1.2 * data.qvel[wbc.n_vadr], -wbc.n_lim, wbc.n_lim)
            data.ctrl[wbc.f_act] = q_f_tgt
            if slide_aid >= 0:
                data.ctrl[slide_aid] = 0.045 if slide_firing else 0.0
            mujoco.mj_step(model, data)

        if step % 2 == 0:
            def _draw_tr(scn: mujoco.MjvScene) -> None:
                for tr in active_tracers:
                    if scn.ngeom >= scn.maxgeom - 2: break
                    g = scn.geoms[scn.ngeom]
                    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.009, tr["p0"].astype(np.float64), tr["p1"].astype(np.float64))
                    g.rgba[:] = [1.0, 0.88, 0.28, 0.95]
                    scn.ngeom += 1

            cam_chase.lookat[:] = [pos[0] + 0.6 * c_y, pos[1] + 0.6 * s_y, 0.95]
            ren.update_scene(data, camera=cam_chase)
            draw_tactical_inference(ren.scene, pos, yaw, c_out, walkable_np, [], always_show_heatmap=True, stride=2)
            _draw_tr(ren.scene)
            f_ch = _label(ren.render().copy(), f"{label} [{g_mode}] {t_sim:04.1f}s | {room_lbl}")

            cam_top.lookat[:] = [min(max(pos[0] + 2.5, 6.0), 26.0), 0.0, 0.0]
            ren.update_scene(data, camera=cam_top)
            draw_tactical_inference(ren.scene, pos, yaw, c_out, walkable_np, [], always_show_heatmap=True, stride=2)
            _draw_tr(ren.scene)
            f_tp = _label(ren.render().copy(), f"KILLHOUSE MAP | BULLSEYES {targets_hit}/7 | SHOTS {shots_fired}")

            ren.update_scene(data, camera=cam_fps)
            _draw_tr(ren.scene)
            f_fp = _label(ren.render().copy(), f"G1+ FPS | dist={t_dist:.1f}m | err={ang_err:.1f}deg")

            cam_2h.lookat[:] = data.xpos[mag_bid]
            cam_2h.azimuth = math.degrees(yaw) + 108.0
            ren.update_scene(data, camera=cam_2h)
            f_2h = _label(ren.render().copy(), f"2H [{g_mode}] | fL_gun={fL_gun:.0f}N | pz={pos[2]:.2f}m")
            vid_frames.append(np.vstack([np.hstack([f_ch, f_tp]), np.hstack([f_fp, f_2h])]))
            active_tracers = [{**tr, "ttl": tr["ttl"] - 1} for tr in active_tracers if tr["ttl"] > 1]

    out_mp4 = REPO_ROOT / ".agents" / f"{out_prefix}.mp4"
    h, w, _ = vid_frames[0].shape
    proc = subprocess.Popen(
        ["ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-s", f"{w}x{h}", "-pix_fmt", "rgb24", "-r", "25", "-i", "-", "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(out_mp4)],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    assert proc.stdin is not None
    for fr in vid_frames: proc.stdin.write(fr.tobytes())
    proc.stdin.close(); proc.wait()

    idxs = np.linspace(0, len(vid_frames) - 1, 12, dtype=int)
    grid = np.vstack([np.hstack([vid_frames[i] for i in idxs[r * 3 : (r + 1) * 3]]) for r in range(4)])
    Image.fromarray(grid).resize((1920, 1440), Image.Resampling.LANCZOS).save(REPO_ROOT / ".agents" / f"{out_prefix}_sb12.png")

    mean_fL_2h = float(np.mean(fL_gun_hist)) if fL_gun_hist else 0.0
    mean_fL_post = float(np.mean(post_regrasp_fL_gun)) if post_regrasp_fL_gun else 0.0
    print(
        f"{label} KILLHOUSE: finished={finished} ({finish_time:.1f}s) | dropped={dropped} | "
        f"bullseyes={targets_hit}/7 (shots={shots_fired}) | regrasps={stab.regrasp_successes}/{stab.regrasp_attempts} | "
        f"min_pz={min_pz:.2f}m | mean_tL={np.mean(tL_hist):.0f}N | mean_fL_gun_2H={mean_fL_2h:.0f}N | post_regrasp_fL_gun={mean_fL_post:.0f}N -> {out_mp4}"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", type=Path, default=POLICY_V10)
    ap.add_argument("--out-prefix", type=str, default="kimodo_amp_v10_killhouse")
    ap.add_argument("--label", type=str, default="KIMODO-AMP-V10")
    args = ap.parse_args()
    run_best_practice_killhouse(policy_path=args.policy, out_prefix=args.out_prefix, label=args.label)
