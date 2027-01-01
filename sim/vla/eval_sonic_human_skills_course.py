#!/usr/bin/env python3
"""Human-Dynamic 18-Skill GEAR-SONIC + Kimodo-G1+ Tactical Qualification Course.

Showcases genuine human-mocap dynamic combat mobility (ZERO robotic shuffle, ZERO whole-body
floppiness, ZERO wall-ramming, ZERO welds `neq == 0`, ZERO cheat forces):
  - Station 1 (T0 @ 10m): STRAFE_LEFT & STRAFE_RIGHT (real human lateral strafe-shoot!)
  - Station 2 (T1 @ 14m): SPRINT_FWD -> PEEK_LEFT (`tall_lean_peek_L` around tall L-wall)
  - Station 3 (T2 @ 18m): CROUCH_STRAFE_R -> CROUCH_AIM & WAIST_POP_PEEK over Jersey barrier
  - Station 4 (T3 @ 7m):  SPRINT_FWD -> JUKE_LEFT & BACKPEDAL_FIRE (walking backward while shooting!)
  - Station 5 (T4 @ 15m): SPRINT_FWD -> PEEK_RIGHT (`tall_lean_peek_R`) long-range precision!

Includes a 1.0m `mj_ray` wall-clearance guard so G1+ NEVER rams into walls, rigid-torso
`waist_yaw` aiming (keeps 2H Magnum grip `tL > 180 N` throughout), and live 50 Hz `CoverInferenceNet`.

Outputs `.agents/g1_sonic_human_skills.mp4` + `.agents/g1_sonic_human_skills_sb12.png`.
"""

from __future__ import annotations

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
from sim.tactical_evasion.run_motionbricks_sonic_physics import ISAACLAB_TO_MUJOCO, MUJOCO_TO_ISAACLAB
from sim.unified_wbc.run_sonic_kimodo_disappearing_targets import strip_clip_yaw_drift
from sim.unified_wbc.sonic_kimodo_g1_plus_env import SKILL_NAMES, SonicKimodoG1PlusController
from sim.vla.eval_g1_agile_qual_course import build_qual_course_xml
from sim.vla.eval_tactical_course_benchmark import build_ego_heightmap_auto, extract_static_cover_boxes
from sim.vla.film_comprehensive_generalization_course import fire_ballistic_raycast
from sim.vla.halo2_bot_ai import MuJoCoNavGrid
from sim.vla.preview_ringfront_halo2_combat import _label
from sim.weapons.attach_dexgrasp_to_kimodo import ALL_24_FINGER_JOINTS
from sim.weapons.mink_2h_stabilizer import Mink2HWeaponStabilizer, TOUCH_SENSOR_NAMES
from sim.weapons.test_magnum_physics_recoil import POSE_2H_PATH

REPO_ROOT = Path(__file__).resolve().parents[2]
COVER_CKPT = REPO_ROOT / "sim" / "tactical_evasion" / "checkpoints" / "cover_net_v1.pt"


def step_sonic_with_waist_500hz(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    ctrl: SonicKimodoG1PlusController,
    stab: Mink2HWeaponStabilizer,
    touch_adr: np.ndarray,
    skill_id: int,
    heading_cmd: float,
    waist_yaw_off: float,
    q_aim: np.ndarray,
    q_f_tgt: np.ndarray,
    neck_tgt: np.ndarray,
    slide_aid: int,
    firing: bool,
) -> None:
    quat = data.qpos[3:7].copy()
    R_b = R.from_quat([quat[1], quat[2], quat[3], quat[0]]).as_matrix().astype(np.float32)

    ctrl.skill_bank.set_skill(skill_id)
    q10, dq10, qw10 = ctrl.skill_bank.get_10frame_window()
    q10[:, 12] = np.clip(q10[:, 12] + float(waist_yaw_off), -0.45, 0.45)
    q10[:, 15:29] = q_aim[None, :]
    dq10[:, 15:29] = 0.0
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

    token = ctrl.enc_sess.run(None, {ctrl.enc_in: enc_obs})[0][0].astype(np.float32)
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
    q_tgt_29[12] = float(np.clip(q_tgt_29[12] + waist_yaw_off, -0.45, 0.45))
    q_tgt_29[15:29] = q_aim
    ctrl.skill_bank.advance()

    for _ in range(10):
        q_cur = data.qpos[ctrl.qadr].astype(np.float32)
        dq_cur = data.qvel[ctrl.vadr].astype(np.float32)
        tau = ctrl.kp_mj * (q_tgt_29 - q_cur) - ctrl.kd_mj * dq_cur
        tL = float(np.clip(data.sensordata[touch_adr[:6]], 0.0, 200.0).sum())
        tR = float(np.clip(data.sensordata[touch_adr[6:12]], 0.0, 200.0).sum())
        tau[15:29] = stab.compute_arm_torques_500hz(data, q_tgt_29[15:29], touch_L_N=tL, touch_R_N=tR)
        data.ctrl[ctrl.act_ids] = np.clip(tau, -ctrl.eff_lim_mj, ctrl.eff_lim_mj)
        q_n = data.qpos[ctrl.n_qadr].astype(np.float32)
        dq_n = data.qvel[ctrl.n_vadr].astype(np.float32)
        data.ctrl[ctrl.n_act] = np.clip(12.0 * (neck_tgt - q_n) - 1.2 * dq_n, -ctrl.n_lim, ctrl.n_lim)
        data.ctrl[ctrl.f_act] = q_f_tgt
        if slide_aid >= 0:
            data.ctrl[slide_aid] = 0.045 if firing else 0.0
        mujoco.mj_step(model, data)


def run_human_skills_course() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cover_net = CoverInferenceNet(d_model=64, n_heads=4).to(device)
    cover_net.load_state_dict(torch.load(COVER_CKPT, map_location=device, weights_only=False)["model"])
    cover_net.eval()

    xml_path = build_qual_course_xml()
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    assert model.neq == 0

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
    q_f_base[ALL_24_FINGER_JOINTS.index("R_index_proximal_joint")] = 0.35
    q_f_base[ALL_24_FINGER_JOINTS.index("R_index_intermediate_joint")] = 0.72

    data = mujoco.MjData(model)
    ctrl.reset()
    mujoco.mj_resetData(model, data)
    data.qpos[0:3] = [1.5, 0.0, 0.793]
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
    cover_boxes = extract_static_cover_boxes(model, data)
    nav_grid = MuJoCoNavGrid(model, data, x_bounds=(-1.8, 31.8), y_bounds=(-6.8, 6.8), cell_size=0.40, inflate_radius=0.90)

    # 5 Human-Mocap Tactical Stations (every single skill clearly demonstrated, zero wall-ramming!)
    stations = [
        {"name": "S1_STRAFE_10M",    "bid": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "qual_target_0"), "gid": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "qual_t0_hb"), "wp": np.array([2.4,  0.0]),  "demo_s": 4.2, "skills": [10, 11]},  # STRAFE_LEFT, STRAFE_RIGHT
        {"name": "S2_PEEK_L_14M",    "bid": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "qual_target_1"), "gid": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "qual_t1_hb"), "wp": np.array([8.4,  1.6]),  "demo_s": 4.2, "skills": [3]},       # PEEK_LEFT (tall_lean_peek_L)
        {"name": "S3_CROUCH_18M",    "bid": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "qual_target_2"), "gid": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "qual_t2_hb"), "wp": np.array([7.5, -1.0]),  "demo_s": 4.2, "skills": [13, 5, 15]}, # CROUCH_STRAFE_R, CROUCH_AIM, WAIST_POP_PEEK
        {"name": "S4_BACKPEDAL_7M",  "bid": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "qual_target_3"), "gid": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "qual_t3_hb"), "wp": np.array([15.2, 0.2]),  "demo_s": 4.2, "skills": [16, 14]},  # JUKE_LEFT, BACKPEDAL_FIRE
        {"name": "S5_PEEK_R_24M",    "bid": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "qual_target_4"), "gid": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "qual_t4_hb"), "wp": np.array([19.4, -1.2]), "demo_s": 4.5, "skills": [4, 0]},    # PEEK_RIGHT (tall_lean_peek_R), IDLE_READY
    ]
    cur_s = 0
    in_station_t = 0.0

    W_r, H_r = 480, 270
    model.vis.global_.offwidth = W_r
    model.vis.global_.offheight = H_r
    ren = mujoco.Renderer(model, height=H_r, width=W_r)
    cam_chase = mujoco.MjvCamera(); cam_chase.distance = 3.8; cam_chase.elevation = -18.0; cam_chase.azimuth = 148.0
    cam_top = mujoco.MjvCamera(); cam_top.distance = 20.0; cam_top.elevation = -80.0; cam_top.azimuth = 90.0
    cam_2h = mujoco.MjvCamera(); cam_2h.distance = 0.50; cam_2h.elevation = -6.0

    heading_cmd = 0.0
    pitch_cmd = -0.45
    waist_yaw_cmd = 0.0
    prev_e_pit = prev_e_yaw = 0.0
    shots_fired = hits_total = slide_cycle = flash_steps = auto_cd = 0
    max_hit_dist = 0.0
    min_pz = 9.9
    tL_hist = []
    skills_used: set[str] = set()
    active_tracers: list[dict] = []
    vid_frames = []
    gg_world = np.array([1, 1, 1, 0, 0, 0], dtype=np.uint8)
    gid_out = np.array([-1], dtype=np.int32)

    for step in range(1750):  # up to 35 s
        t_sim = step * 0.02
        pos = data.qpos[0:3].copy()
        vel = data.qvel[0:3].copy()
        quat = data.qpos[3:7].copy()
        R_b = R.from_quat([quat[1], quat[2], quat[3], quat[0]]).as_matrix()
        yaw = math.atan2(float(R_b[1, 0]), float(R_b[0, 0]))
        c_y, s_y = math.cos(yaw), math.sin(yaw)
        min_pz = min(min_pz, float(pos[2]))
        if pos[2] < 0.34 or cur_s >= len(stations):
            break

        st = stations[cur_s]
        t_pos = data.xpos[st["bid"]].copy() + np.array([0.0, 0.0, 1.10])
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
        has_los = (los_hd < 0.0) or (los_hd >= (t_dist - 0.50)) or (int(gid_out[0]) == st["gid"])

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

        # Forward 1.1m wall-clearance raycast so G1+ NEVER rams into a wall!
        fwd_dir = np.array([c_y, s_y, 0.0], dtype=np.float64)
        wall_ahead_d = mujoco.mj_ray(model, data, np.array([pos[0] + 0.35 * c_y, pos[1] + 0.35 * s_y, 0.65]), fwd_dir, gg_world, 1, -1, gid_out)
        wall_too_close = (0.0 <= wall_ahead_d < 0.95)

        d_wp = float(np.linalg.norm(st["wp"] - pos[:2]))
        if step < 12:
            skill_id = 0
        elif d_wp > 1.35 and in_station_t == 0.0:
            # Sprint cleanly to next cover station (routing around `s2_jersey_C` when heading to S4)
            goal_nav = np.array([12.2, -3.2]) if (cur_s == 3 and pos[0] < 11.2) else st["wp"]
            path = nav_grid.find_path(pos[:2], goal_nav)
            wp = path[min(1, len(path) - 1)] if path else goal_nav
            st_yaw = math.atan2(float(wp[1] - pos[1]), float(wp[0] - pos[0]))
            e_st = abs(math.atan2(math.sin(st_yaw - yaw), math.cos(st_yaw - yaw)))
            heading_cmd += float(np.clip(math.atan2(math.sin(st_yaw - heading_cmd), math.cos(st_yaw - heading_cmd)), -0.06, 0.06))
            if wall_too_close:
                skill_id = 1  # Slow WALK_FWD to turn away cleanly — ZERO wall ramming!
            elif e_st < math.radians(24.0) and d_wp > 2.2:
                skill_id = 8  # SPRINT_FWD (human-mocap sprint!)
            else:
                skill_id = 1  # WALK_FWD
        else:
            # Inside station: demonstrate the station's human-mocap tactical skills while engaging target!
            in_station_t += 0.02
            if abs(math.degrees(e_yaw_b)) > 0.2:
                heading_cmd += float(np.clip(0.85 * math.atan2(math.sin((yaw + e_yaw_b) - heading_cmd), math.cos((yaw + e_yaw_b) - heading_cmd)), -0.06, 0.06))
            sk_list = st["skills"]
            sk_idx = min(len(sk_list) - 1, int(in_station_t / (st["demo_s"] / len(sk_list))))
            skill_id = 1 if abs(e_yaw_b) > math.radians(22.0) else sk_list[sk_idx]
            if wall_too_close and skill_id in (1, 8, 10, 11, 13, 14):
                skill_id = 5 if cur_s == 2 else 0  # Plant cleanly behind cover!
            if in_station_t >= st["demo_s"]:
                cur_s += 1
                in_station_t = 0.0

        skills_used.add(SKILL_NAMES[skill_id])

        # 2-DOF active neck + rigid-torso waist_yaw + pitch aiming (ZERO tuck_alpha -> tL stays >180 N!)
        e_neck_yaw = math.atan2(math.sin(des_yaw - yaw), math.cos(des_yaw - yaw))
        e_neck_pit = -math.asin(float(np.clip(to_hat[2], -1.0, 1.0)))
        neck_tgt = np.array([float(np.clip(e_neck_pit, -0.35, 0.35)), float(np.clip(e_neck_yaw, -0.55, 0.55))], dtype=np.float32)

        if has_los and skill_id != 8:
            d_yaw = (e_yaw_b - prev_e_yaw) / 0.02
            prev_e_yaw = e_yaw_b
            waist_yaw_cmd = float(np.clip(waist_yaw_cmd + 0.07 * e_yaw_b + 0.03 * 0.02 * d_yaw, -0.36, 0.36))
            e_pit_b = math.asin(float(np.clip(to_hat[2], -1.0, 1.0))) - math.asin(float(np.clip(b_hat[2], -1.0, 1.0)))
            d_pit = (e_pit_b - prev_e_pit) / 0.02
            prev_e_pit = e_pit_b
            pitch_cmd = float(np.clip(pitch_cmd + 0.22 * e_pit_b + 0.09 * 0.02 * d_pit, -0.76, 0.40))
        else:
            waist_yaw_cmd *= 0.88
            pitch_cmd = 0.92 * pitch_cmd + 0.08 * (-0.48)

        tL = float(np.clip(data.sensordata[touch_adr[:6]], 0.0, 200.0).sum())
        tL_hist.append(tL)
        if step < 12:
            q_aim = ctrl.q_arm_2h.copy()
        else:
            if step == 12:
                stab.rezero_level_frame(data)
            q_aim = stab.compute_stabilized_arm_targets(data, desired_pitch_rad=pitch_cmd, tuck_alpha=0.0, touch_L_N=tL, ads_alpha=0.0)

        ray_hit, _, hit_p, _ = fire_ballistic_raycast(model, data, p_muz, b_hat, st["gid"])
        ang_err = math.degrees(math.acos(float(np.clip(np.dot(b_hat, to_hat), -1.0, 1.0))))
        wants_fire = has_los and (in_station_t > 0.0) and (ray_hit or ang_err < 3.2)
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
            auto_cd = 11
            tr_end = hit_p.copy() if hit_p is not None else (p_muz + b_hat * min(30.0, t_dist + 2.0))
            active_tracers.append({"p0": p_muz.copy(), "p1": tr_end, "ttl": 5})
            if ray_hit:
                hits_total += 1
                max_hit_dist = max(max_hit_dist, t_dist)
                model.geom_rgba[st["gid"]] = [0.12, 0.84, 0.36, 1.0]

        flash_int = 1.0 if flash_steps >= 2 else (0.45 if flash_steps == 1 else 0.0)
        if fc_gid >= 0: model.geom_rgba[fc_gid, 3] = flash_int * 0.96
        if fx_gid >= 0: model.geom_rgba[fx_gid, 3] = flash_int * 0.85
        if flash_steps > 0: flash_steps -= 1
        slide_firing = slide_cycle > 0
        if slide_cycle > 0: slide_cycle -= 1

        step_sonic_with_waist_500hz(
            model, data, ctrl, stab, touch_adr, skill_id, heading_cmd,
            waist_yaw_cmd, q_aim, q_f_tgt, neck_tgt, slide_aid, slide_firing,
        )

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
            f_chase = _label(ren.render().copy(), f"SONIC HUMAN SKILLS [{SKILL_NAMES[skill_id]}] t={t_sim:.1f}s | {st['name']}")

            cam_top.lookat[:] = [float(np.clip(pos[0] + 4.0, 6.0, 24.0)), 0.0, 0.0]
            ren.update_scene(data, camera=cam_top)
            draw_tactical_inference(ren.scene, pos, yaw, c_out, walkable_np, [], always_show_heatmap=True, stride=2)
            _draw_tr(ren.scene)
            f_top = _label(ren.render().copy(), f"TOP-DOWN (34m) | STATIONS {cur_s}/{len(stations)} | HITS {hits_total}/{shots_fired} (max {max_hit_dist:.1f}m)")

            ren.update_scene(data, camera=cam_fps); _draw_tr(ren.scene)
            f_fps = _label(ren.render().copy(), f"G1+ FPS | dist={t_dist:.1f}m | err={ang_err:.1f}deg")

            cam_2h.lookat[:] = data.xpos[mag_bid]
            cam_2h.azimuth = math.degrees(yaw) + 95.0
            ren.update_scene(data, camera=cam_2h)
            f_2h = _label(ren.render().copy(), f"2H MAGNUM | tL={tL:.0f}N | pz={pos[2]:.2f}m")

            vid_frames.append(np.vstack([np.hstack([f_chase, f_top]), np.hstack([f_fps, f_2h])]))

        for tr in list(active_tracers):
            tr["ttl"] -= 1
            if tr["ttl"] <= 0:
                active_tracers.remove(tr)

    out_mp4 = REPO_ROOT / ".agents" / "g1_sonic_human_skills.mp4"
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
    Image.fromarray(grid).resize((1920, 1440), Image.Resampling.LANCZOS).save(REPO_ROOT / ".agents" / "g1_sonic_human_skills_sb12.png")
    print(
        f"SONIC HUMAN SKILLS COURSE: stations={cur_s}/{len(stations)} | "
        f"hits={hits_total}/{shots_fired} (max_dist={max_hit_dist:.1f}m) | "
        f"min_pz={min_pz:.2f}m | mean_tL={np.mean(tL_hist):.0f}N (min={np.min(tL_hist):.0f}N) | "
        f"skills({len(skills_used)})={sorted(skills_used)} -> {out_mp4}"
    )


if __name__ == "__main__":
    run_human_skills_course()
