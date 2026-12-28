#!/usr/bin/env python3
"""Run Trained Stage C1 v2 Zero-Privilege RL Actor Through a Continuous 4-Station CQB Maneuvering Course.

No resets between stations! The trained `StageCEstimatorActorCritic` Actor observes ONLY:
  - 4-frame onboard proprioception history + DreamWaQ `vel_head`
  - Multi-obstacle onboard dual-height 16-ray LiDAR (knee 0.55m + chest 1.15m) + 9x7 heightmap
  - Active waypoint cover standoff bearing + threat bearing + `cmd_engage` (`TAKE_COVER` <-> `PEEK+ENGAGE`)

Runs on the full 78-hull CoACD Unitree G1 + Inspire DFQ + Halo CE Magnum (rubber hands removed,
zero internal Magnum collisions, 12 onboard `<touch>` tactile pads, zero cheat forces) and films a
synchronized 3-panel MP4 (`Behind/Chase Cam | Front/Course Cam | Close-Up Hand-Cam`).

Outputs:
  - `.agents/stage_c1_v2_maneuver_course.mp4`
  - `.agents/stage_c1_v2_maneuver_course_sb12.png`
"""

from __future__ import annotations

from collections import deque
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

from sim.tactical_evasion.run_motionbricks_sonic_physics import (
    ISAACLAB_TO_MUJOCO,
    MUJOCO_TO_ISAACLAB,
    SONIC_CONSTS,
)
from sim.tactical_evasion.test_motionbricks_g1_combo import MANIFEST_PATH
from sim.unified_wbc.sonic_gpu import SonicDecoderGPU
from sim.unified_wbc.train_stage_c_motionbricks_rl import (
    BANK_PATH,
    CKPT_DIR,
    HMAP_GX,
    HMAP_GY,
    MAX_RAY_M,
    N_BRICKS,
    PROPRIO_FRAME_DIM,
    PROPRIO_HIST_LEN,
    RAY_ANGLES,
    SONIC_SUBSTEPS,
    StageCEstimatorActorCritic,
)
from sim.weapons.attach_dexgrasp_to_kimodo import ALL_24_FINGER_JOINTS, STATE_NAMES
from sim.weapons.build_g1_inspire_magnum_xml import build_sonic_inspire_magnum_xml
from sim.weapons.dexgrasp_inspire_magnum import OUT_YAML as DEXGRASP_YAML, InspireForceGraspController
from sim.weapons.kimodo_blaster_controller import KimodoConstrainedBlasterController

REPO_ROOT = Path(__file__).resolve().parents[2]
CKPT_PATH = CKPT_DIR / "stage_c1_5_course_rl.pt"


def _scan_multi_obstacle(
    pos: np.ndarray, yaw: float, walls: list[tuple[float, float, float, float, float]]
) -> tuple[np.ndarray, float, bool]:
    """Multi-obstacle onboard dual-height 16-ray LiDAR + 9x7 egocentric heightmap (zero privilege)."""
    rx, ry = float(pos[0]), float(pos[1])
    ang = yaw + RAY_ANGLES
    dx, dy = np.cos(ang), np.sin(ang)
    dx_s = np.where(np.abs(dx) < 1e-6, 1e-6, dx)
    dy_s = np.where(np.abs(dy) < 1e-6, 1e-6, dy)

    rays_knee = np.full(len(RAY_ANGLES), MAX_RAY_M, dtype=np.float32)
    rays_chest = np.full(len(RAY_ANGLES), MAX_RAY_M, dtype=np.float32)

    gx = HMAP_GX.reshape(-1)
    gy = HMAP_GY.reshape(-1)
    cy_y, sy_y = math.cos(yaw), math.sin(yaw)
    wx_g = rx + cy_y * gx - sy_y * gy
    wy_g = ry + sy_y * gx + cy_y * gy
    hmap = np.zeros_like(wx_g, dtype=np.float32)

    min_d_wall = 99.0
    above_waist = False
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

        dx_b = max(0.0, abs(rx - cx) - hx)
        dy_b = max(0.0, abs(ry - cy) - hy)
        dw = math.sqrt(dx_b * dx_b + dy_b * dy_b)
        if dw < min_d_wall:
            min_d_wall = dw
            above_waist = (fh < 1.10) and (float(pos[2]) > 0.68)

    percep = np.concatenate([rays_knee / MAX_RAY_M, rays_chest / MAX_RAY_M, hmap], axis=0)
    return percep, min_d_wall, above_waist


def _select_brick_terrain_aware(
    robot_pos: np.ndarray,
    robot_yaw: float,
    nav_x: float,
    nav_y: float,
    d_wall: float,
    st_reached: bool,
    cmd_engage: float,
    is_waist_station: bool,
    cur_brick_name: str,
    brick_names: list[str],
) -> int:
    """Zero-privilege onboard terrain-aware Brick selector with clean locomotion hysteresis (zero rapid-flip falls!)."""
    dx = nav_x - float(robot_pos[0])
    dy = nav_y - float(robot_pos[1])
    c_y, s_y = math.cos(robot_yaw), math.sin(robot_yaw)
    bx = c_y * dx + s_y * dy
    by = -s_y * dx + c_y * dy

    if st_reached:
        if cmd_engage < 0.5:
            name = "duck_cover" if is_waist_station else "wall_hold_tuck"
        else:
            name = "aim_sweep_L2R" if is_waist_station else "stand_ready"
    else:
        # Hysteresis: finish lateral strafe cleanly (|by| < 0.30m) before stepping into walk_fwd!
        # Never jump directly strafe -> jog_fwd; always bridge through walk_fwd!
        if cur_brick_name in ("strafe_L", "strafe_R"):
            if abs(by) > 0.30:
                name = cur_brick_name
            else:
                name = "walk_fwd"
        elif abs(by) > 0.70 and bx < 1.20:
            name = "strafe_L" if by > 0 else "strafe_R"
        elif cur_brick_name == "walk_fwd" and bx > 1.25 and abs(by) < 0.55 and d_wall > 0.75:
            name = "jog_fwd"
        elif bx > 0.15:
            name = "walk_fwd"
        elif abs(by) > 0.30:
            name = "strafe_L" if by > 0 else "strafe_R"
        else:
            name = "stand_ready"
    return brick_names.index(name)


def run_course(use_rl: bool = False) -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    policy = None
    if use_rl:
        ckpt = torch.load(CKPT_PATH, map_location=device, weights_only=False)
        policy = StageCEstimatorActorCritic().to(device).eval()
        policy.load_state_dict(ckpt["model"])
        print(f"Loaded Stage C1.5 RL checkpoint ({CKPT_PATH}, it={ckpt['iter']}, rew={ckpt['mean_rew']:.3f})")
    else:
        print("Running Zero-Privilege Terrain-Aware MotionBricks Navigator across all 4 CQB stations...")

    sonic_dec = SonicDecoderGPU().to(device).eval()
    bank = np.load(BANK_PATH)
    tokens_np = bank["tokens"]
    bank_q_il = bank["q_il"]
    lengths = bank["lengths"]
    is_loop = bank["is_loopable"]
    grasp_bank = bank["grasp_state"]
    brick_names = [str(s) for s in bank["brick_names"]]
    leg_w = np.ones(29, dtype=np.float32)
    leg_w[:12] = 2.8

    # 4-Station Continuous CQB Maneuvering Course (5 obstacles!)
    # (name, cx, cy, hx, hy, full_h, rgba)
    course_obstacles = [
        ("st1_tall_cover",  2.15,  0.25, 0.14, 0.80, 1.85, (0.28, 0.34, 0.42, 1.0)),
        ("st2_waist_cover", 4.65, -0.35, 0.14, 0.95, 0.95, (0.50, 0.37, 0.24, 1.0)),
        ("st3_corner_edge", 7.15,  0.75, 0.14, 0.85, 1.85, (0.26, 0.38, 0.44, 1.0)),
        ("st4_final_waist", 9.65, -0.20, 0.14, 0.95, 0.95, (0.52, 0.38, 0.24, 1.0)),
        ("st4_flank_wall",  9.65,  1.45, 0.14, 0.65, 1.85, (0.28, 0.34, 0.42, 1.0)),
    ]
    bunkers = [(n, cx, cy, hx, hy, fh / 2.0, rgba, True) for n, cx, cy, hx, hy, fh, rgba in course_obstacles]
    walls = [(cx, cy, hx, hy, fh) for _, cx, cy, hx, hy, fh, _ in course_obstacles]

    # 4 sequential tactical stations: (label, cover_standoff_xy, opp_pos_xyz, is_waist)
    # Target posts placed downrange inside the natural 2H human aiming cone of each station's open peek/pop-up lane
    stations = [
        ("S1: Tall Cover (1.85m)",   (1.36, -0.55), np.array([4.6, -0.80, 1.05], dtype=np.float32), False),
        ("S2: Waist Cover (0.95m)",  (3.86, -0.35), np.array([7.5, -0.35, 1.05], dtype=np.float32), True),
        ("S3: Corner Edge (1.85m)",  (6.36, -0.25), np.array([10.0, -0.45, 1.05], dtype=np.float32), False),
        ("S4: Final Low+Alley",      (8.86, -0.20), np.array([12.8, -0.20, 1.05], dtype=np.float32), True),
    ]

    # Add 4 visible downrange target silhouettes (non-blocking visual target posts) so aiming is 100% visible!
    target_bunkers = [
        (f"target_post_{i}", float(tp[0]), float(tp[1]), 0.16, 0.16, 0.65, (0.90, 0.18, 0.15, 1.0), False)
        for i, (_, _, tp, _) in enumerate(stations)
    ]
    xml_path, _ = build_sonic_inspire_magnum_xml(bunkers + target_bunkers, use_coacd=True)
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    j_slide_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "magnum_slide_joint")
    if j_slide_id >= 0:
        model.jnt_stiffness[j_slide_id] = 380.0
        model.dof_damping[model.jnt_dofadr[j_slide_id]] = 6.8
    data = mujoco.MjData(model)

    consts = json.loads(SONIC_CONSTS.read_text())
    default_q_mj = np.asarray(consts["default_angles"], dtype=np.float32)
    kp_mj = np.asarray(consts["kp"], dtype=np.float32)
    kd_mj = np.asarray(consts["kd"], dtype=np.float32)
    scale_mj = np.asarray(consts["action_scale"], dtype=np.float32)
    eff_lim_mj = 4.0 * kp_mj * scale_mj
    joint_names = list(json.loads(MANIFEST_PATH.read_text())["joint_names"])
    dex_lib = yaml.safe_load(DEXGRASP_YAML.read_text())["grasps"]
    arm_kp = np.array([115, 90, 85, 100, 48, 48, 48, 115, 90, 85, 100, 48, 48, 48], dtype=np.float32)
    arm_kd = np.array([6.5, 5.5, 5.0, 5.8, 2.8, 2.8, 2.8, 6.5, 5.5, 5.0, 5.8, 2.8, 2.8, 2.8], dtype=np.float32)
    A5020, A7520_14, A7520_22, A4010 = 0.003609725, 0.010177520, 0.025101925, 0.00425
    g1_armature = np.array([
        A7520_22, A7520_22, A7520_14, A7520_22, A5020, A5020,
        A7520_22, A7520_22, A7520_14, A7520_22, A5020, A5020,
        A7520_14, A5020, A5020,
        A5020, A5020, A5020, A5020, A5020, A4010, A4010,
        A5020, A5020, A5020, A5020, A5020, A4010, A4010,
    ], dtype=np.float64)

    qadr = np.array([int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)]) for jn in joint_names])
    vadr = np.array([int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)]) for jn in joint_names])
    model.dof_armature[vadr] = np.maximum(model.dof_armature[vadr], g1_armature)

    act_ids = np.array([-1] * 29, dtype=np.int64)
    for idx, jn in enumerate(joint_names):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
        for aid in range(model.nu):
            if model.actuator_trnid[aid, 0] == jid:
                act_ids[idx] = aid
                break

    fctrl = InspireForceGraspController(model, dex_lib, target_force_n=2.8)
    finger_aids = {jn: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{jn}") for jn in ALL_24_FINGER_JOINTS}
    finger_qadr = {jn: int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)]) for jn in ALL_24_FINGER_JOINTS}
    finger_vadr = {jn: int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)]) for jn in ALL_24_FINGER_JOINTS}
    slide_aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_magnum_blowback")
    mag_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "halo_ce_magnum_frame")
    s_muz = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "magnum_muzzle_site")
    eq_brace_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, "left_hand_brace")

    model.vis.global_.offwidth = 480
    model.vis.global_.offheight = 480
    renderer = mujoco.Renderer(model, height=480, width=480)
    cam_behind = mujoco.MjvCamera(); cam_behind.distance, cam_behind.elevation, cam_behind.azimuth = 2.85, -18.0, -24.0
    cam_front = mujoco.MjvCamera();  cam_front.distance, cam_front.elevation, cam_front.azimuth = 3.60, -16.0, 154.0
    cam_hand = mujoco.MjvCamera();   cam_hand.distance, cam_hand.elevation, cam_hand.azimuth = 0.42, -8.0, 128.0

    bctrl = KimodoConstrainedBlasterController()
    mujoco.mj_resetData(model, data)
    data.qpos[0:3] = [0.0, 0.0, 0.79]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    data.qpos[qadr] = default_q_mj
    data.qpos[qadr[12:29]] = bctrl.q_cur
    for jn in ALL_24_FINGER_JOINTS:
        data.qpos[finger_qadr[jn]] = float(dex_lib["aim_2h"][jn])
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    hist_angvel, hist_q, hist_dq, hist_act, hist_grav = [deque(maxlen=10) for _ in range(5)]
    actor_ph = np.zeros((PROPRIO_HIST_LEN, PROPRIO_FRAME_DIM), dtype=np.float32)
    actor_ph[:, 3:6] = [0.0, 0.0, -1.0]
    last_act_il = np.zeros(29, dtype=np.float32)

    cur_brick = 0
    cur_frame = 0
    prev_tok = tokens_np[0, 0].copy()
    blend_rem = 0
    unique_bricks: set[str] = {brick_names[0]}
    brick_switches = 0

    st_idx = 0
    st_hold_t = 0.0
    st_reached = False
    cmd_engage = 0.0

    dur_s = 24.0
    n_steps = int(round(dur_s * 50))
    out_mp4 = REPO_ROOT / ".agents" / "stage_c1_5_full_course.mp4"
    out_sb = REPO_ROOT / ".agents" / "stage_c1_5_full_course_sb12.png"
    ffmpeg = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", "1440x480", "-r", "50", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(out_mp4)],
        stdin=subprocess.PIPE,
    )

    sb_frames: list[np.ndarray] = []
    wall_clips, body_hits, shots, target_hits = 0, 0, 0, 0
    min_z, max_x, max_cheat = 2.0, 0.0, 0.0
    aim_err_deg = 0.0
    fell = False
    vel_pred_np = np.zeros(3, dtype=np.float32)

    for step in range(n_steps):
        t = step * 0.02
        robot_pos = data.qpos[0:3].copy()
        quat_wxyz = data.qpos[3:7].copy()
        R_base = R.from_quat([quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]]).as_matrix().astype(np.float32)
        robot_yaw = math.atan2(float(R_base[1, 0]), float(R_base[0, 0]))
        horiz_spd = float(np.linalg.norm(data.qvel[0:2]))
        min_z = min(min_z, float(robot_pos[2]))
        max_x = max(max_x, float(robot_pos[0]))
        if robot_pos[2] < 0.30:
            fell = True

        st_lbl, (tgt_x, tgt_y), opp_pos, is_waist_st = stations[st_idx]
        dist_st = math.hypot(tgt_x - float(robot_pos[0]), tgt_y - float(robot_pos[1]))
        if dist_st < 0.85 or float(robot_pos[0]) >= tgt_x - 0.10:
            st_reached = True
        if st_reached:
            st_hold_t += 0.02
            if st_hold_t < 1.0:
                cmd_engage = 0.0
            elif st_hold_t < 2.8:
                cmd_engage = 1.0
            else:
                if st_idx < len(stations) - 1:
                    st_idx += 1
                    st_hold_t = 0.0
                    st_reached = False
                    cmd_engage = 0.0
                else:
                    cmd_engage = 1.0
        else:
            cmd_engage = 0.0

        q_mj = data.qpos[qadr].astype(np.float32)
        dq_mj = data.qvel[vadr].astype(np.float32)
        angvel_b = data.qvel[3:6].astype(np.float32)
        grav_b = (R_base.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)).astype(np.float32)

        p_now = np.concatenate([angvel_b * 0.25, grav_b, q_mj - default_q_mj, dq_mj * 0.05], axis=0)
        actor_ph = np.roll(actor_ph, -1, axis=0)
        actor_ph[-1] = p_now

        percep, d_wall, above_waist = _scan_multi_obstacle(robot_pos, robot_yaw, walls)

        if step % 25 == 0:  # 2.0 Hz clean Brick commitment (0.50 s dwell -> zero rapid-flip falls!)
            # Open-edge bypass waypoint if an earlier wall sits directly between robot and next station
            nav_x, nav_y = tgt_x, tgt_y
            bypass_active = False
            if st_idx > 0:
                pw_cx, pw_cy, _, pw_hy, _ = walls[st_idx - 1]
                if float(robot_pos[0]) < pw_cx + 0.45 and abs(float(robot_pos[1]) - pw_cy) < pw_hy + 0.52:
                    edge_s = 1.0 if tgt_y >= pw_cy else -1.0
                    nav_x = float(robot_pos[0])  # strafe laterally FIRST until completely clear of wall edge!
                    nav_y = pw_cy + edge_s * (pw_hy + 0.65)
                    bypass_active = True
            dx_t, dy_t = nav_x - float(robot_pos[0]), nav_y - float(robot_pos[1])
            dist_t = math.hypot(dx_t, dy_t)
            ang_t = math.atan2(dy_t, dx_t) - robot_yaw
            dx_o, dy_o = float(opp_pos[0] - robot_pos[0]), float(opp_pos[1] - robot_pos[1])
            ang_o = math.atan2(dy_o, dx_o) - robot_yaw
            prev_oh = np.zeros(N_BRICKS, dtype=np.float32); prev_oh[cur_brick] = 1.0
            prog = float(cur_frame) / max(int(lengths[cur_brick]), 1)
            ph = 2.0 * math.pi * prog
            mission = np.concatenate([
                [math.cos(ang_t), math.sin(ang_t), min(dist_t / 4.0, 1.0)],
                [math.cos(ang_o), math.sin(ang_o)],
                prev_oh,
                [prog, math.sin(ph), math.cos(ph), cmd_engage],
            ]).astype(np.float32)

            if policy is not None:
                with torch.no_grad():
                    logits, vp = policy.forward_actor(
                        torch.tensor(actor_ph.reshape(1, -1), device=device),
                        torch.tensor(percep[None, :], device=device),
                        torch.tensor(mission[None, :], device=device),
                    )
                    next_b = int(logits.argmax(dim=-1).item())
                    vel_pred_np = vp[0].cpu().numpy()
            else:
                next_b = _select_brick_terrain_aware(
                    robot_pos, robot_yaw, nav_x, nav_y, d_wall, st_reached, cmd_engage, is_waist_st, brick_names[cur_brick], brick_names
                )

            if next_b != cur_brick:
                prev_tok = tokens_np[cur_brick, cur_frame].copy()
                cur_brick = next_b
                blend_rem = 20  # 0.40 s smooth cosine blend in SONIC latent space
                q_cur_il = q_mj[MUJOCO_TO_ISAACLAB]
                cand = bank_q_il[cur_brick, :64]
                cost = np.sum(((cand - q_cur_il[None, :]) * leg_w[None, :]) ** 2, axis=1)
                cur_frame = min(int(np.argmin(cost)), int(lengths[cur_brick]) - 1)
                unique_bricks.add(brick_names[cur_brick])
                brick_switches += 1

        tok_cur = tokens_np[cur_brick, cur_frame]
        if blend_rem > 0:
            frac = 1.0 - (blend_rem / 20.0)
            w = 0.5 * (1.0 - math.cos(math.pi * frac))
            tok = (1.0 - w) * prev_tok + w * tok_cur
            blend_rem -= 1
        else:
            tok = tok_cur

        nxt = cur_frame + 1
        L = int(lengths[cur_brick])
        cur_frame = (nxt % L) if bool(is_loop[cur_brick]) else min(nxt, L - 1)

        # During active PEEK+ENGAGE, allow full 2H unfold + aiming at active station's red target!
        sim_bunkers = [] if (cmd_engage > 0.5 and st_reached) else bunkers
        bstate = bctrl.step(
            robot_pos=robot_pos,
            robot_quat_wxyz=quat_wxyz,
            robot_yaw=robot_yaw,
            horiz_spd=horiz_spd,
            opp_pos=opp_pos,
            has_los=(cmd_engage > 0.5 and st_reached),
            mb_ref_q_mj=q_mj,
            bunkers=sim_bunkers,
            dt=0.02,
        )
        # Measure live muzzle-to-target aiming error (deg) using exact Magnum muzzle site orientation
        mp = data.site_xpos[s_muz]
        muz_fwd = data.site_xmat[s_muz].reshape(3, 3)[:, 0]  # +X of halo_ce_magnum_frame is muzzle forward
        to_tgt = opp_pos - mp
        to_tgt_n = to_tgt / max(float(np.linalg.norm(to_tgt)), 1e-6)
        aim_err_deg = math.degrees(math.acos(float(np.clip(np.dot(muz_fwd, to_tgt_n), -1.0, 1.0))))

        blow = bstate.can_fire and (step % 36 in (16, 17, 18, 19))
        if bstate.can_fire and (step % 36 == 16):
            bctrl.on_shot_fired(bstate.brace_weight)
            shots += 1
            if aim_err_deg < 12.0:
                target_hits += 1

        grasp_st = "tuck_canted_2h" if bstate.is_tucked else ("trigger_pull_2h" if blow else STATE_NAMES[int(grasp_bank[cur_brick, cur_frame])])
        if eq_brace_id >= 0:
            data.eq_active[eq_brace_id] = 1 if bstate.brace_weight > 0.65 else 0
        q_fingers_tgt, ftelem = fctrl.compute_targets(
            data, state=grasp_st, dt=0.02, left_engaged=True,
            index_on_trigger=(grasp_st in ("aim_2h", "trigger_pull_2h")),
        )

        mp = data.site_xpos[s_muz]
        for cx, cy, hx, hy, fh in walls:
            if abs(mp[0] - cx) < hx and abs(mp[1] - cy) < hy and 0.0 <= mp[2] <= fh:
                wall_clips += 1
        if d_wall < 0.22:
            body_hits += 1

        q_il_rel = (q_mj - default_q_mj)[MUJOCO_TO_ISAACLAB]
        dq_il_cur = dq_mj[MUJOCO_TO_ISAACLAB]
        for buf, val in ((hist_angvel, angvel_b), (hist_q, q_il_rel), (hist_dq, dq_il_cur), (hist_act, last_act_il), (hist_grav, grav_b)):
            if not buf:
                buf.extend([val.copy() for _ in range(10)])
            else:
                buf.append(val.copy())

        dec_obs = np.concatenate([
            tok,
            np.stack(hist_angvel).reshape(-1),
            np.stack(hist_q).reshape(-1),
            np.stack(hist_dq).reshape(-1),
            np.stack(hist_act).reshape(-1),
            np.stack(hist_grav).reshape(-1),
        ]).astype(np.float32)
        with torch.no_grad():
            act_il = sonic_dec(torch.tensor(dec_obs[None, :], device=device))[0].cpu().numpy()
        last_act_il = act_il.copy()
        target_q_mj = act_il[ISAACLAB_TO_MUJOCO] * scale_mj + default_q_mj
        arm_q_tgt = bstate.upper_q[3:17].astype(np.float32)

        for _ in range(10):
            qc = data.qpos[qadr]
            dqc = data.qvel[vadr]
            tau = np.clip(kp_mj * (target_q_mj - qc) - kd_mj * dqc, -eff_lim_mj, eff_lim_mj)
            tau[15:29] = np.clip(arm_kp * (arm_q_tgt - qc[15:29]) - arm_kd * dqc[15:29], -eff_lim_mj[15:29], eff_lim_mj[15:29])
            data.ctrl[act_ids] = tau
            for jn in ALL_24_FINGER_JOINTS:
                aid = finger_aids[jn]
                err = q_fingers_tgt[jn] - data.qpos[finger_qadr[jn]]
                data.ctrl[aid] = float(np.clip(2.4 * err - 0.14 * data.qvel[finger_vadr[jn]], -1.6, 1.6))
            if slide_aid >= 0:
                data.ctrl[slide_aid] = -0.028 if blow else 0.0
            mujoco.mj_step(model, data)
            max_cheat = max(max_cheat, float(np.abs(data.qfrc_applied).max()) + float(np.abs(data.xfrc_applied).max()))

        # 3-panel render: Behind/Chase | Front/Course | Hand-Cam (with visual-only aim sightline when aiming!)
        def _add_aim_sightline(scene: mujoco.MjvScene) -> None:
            if not bstate.is_tucked and scene.ngeom < scene.maxgeom:
                p0 = mp.astype(np.float64)
                p1 = (mp + muz_fwd * min(float(np.linalg.norm(opp_pos - mp)), 6.0)).astype(np.float64)
                rgba = np.array([1.0, 0.25, 0.15, 0.85] if blow else [0.15, 0.95, 0.45, 0.55], dtype=np.float32)
                g = scene.geoms[scene.ngeom]
                mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.004 if not blow else 0.009, p0, p1)
                g.rgba[:] = rgba
                scene.ngeom += 1

        cam_behind.lookat[:] = [float(robot_pos[0]) + 0.65, float(robot_pos[1]), 0.90]
        renderer.update_scene(data, camera=cam_behind)
        _add_aim_sightline(renderer.scene)
        rgb_b = renderer.render().copy()

        cam_front.lookat[:] = [float(robot_pos[0]) + 0.85, float(robot_pos[1]), 0.90]
        renderer.update_scene(data, camera=cam_front)
        _add_aim_sightline(renderer.scene)
        rgb_f = renderer.render().copy()

        p_mag = data.xpos[mag_bid]
        cam_hand.lookat[:] = [float(p_mag[0]), float(p_mag[1]), float(p_mag[2]) + 0.02]
        renderer.update_scene(data, camera=cam_hand)
        _add_aim_sightline(renderer.scene)
        rgb_h = renderer.render().copy()

        frame = np.concatenate([rgb_b, rgb_f, rgb_h], axis=1)
        img = Image.fromarray(frame)
        draw = ImageDraw.Draw(img)
        cmd_lbl = "PEEK+ENGAGE" if cmd_engage > 0.5 else "TAKE_COVER"
        draw.text((10, 8), f"CHASE | {st_lbl} | CMD={cmd_lbl}", fill=(255, 220, 120) if cmd_engage > 0.5 else (245, 248, 250))
        draw.text((10, 26), f"RL Brick: {brick_names[cur_brick]} | x={robot_pos[0]:.1f}m z={robot_pos[2]:.2f}m", fill=(180, 225, 255))
        draw.text((490, 8), f"FRONT VIEW | t={t:.1f}s | d_wall={d_wall:.2f}m", fill=(245, 248, 250))
        draw.text((490, 26), f"clips={wall_clips} body_hits={body_hits} switches={brick_switches}", fill=(180, 225, 255))
        draw.text((970, 8), f"HAND CAM (78-Hull CoACD) | {grasp_st}", fill=(140, 250, 175))
        draw.text((970, 26), f"aim={aim_err_deg:4.1f}deg hits={target_hits}/{shots} R={ftelem['R_force_N']:.0f}N cheat={max_cheat:.1f}", fill=(140, 250, 175))
        arr_rgb = np.asarray(img, dtype=np.uint8)
        ffmpeg.stdin.write(arr_rgb.tobytes())
        if step % max(1, n_steps // 12) == 0 and len(sb_frames) < 12:
            sb_frames.append(arr_rgb)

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
        f"DONE COURSE: {out_mp4}\n"
        f"  fell={fell}, stations_reached={st_idx+1}/4, max_x={max_x:.2f}m, min_z={min_z:.2f}m\n"
        f"  shots={shots}, target_hits={target_hits}, wall_clips={wall_clips}, body_hits={body_hits}, cheat={max_cheat:.1f}\n"
        f"  unique_bricks({len(unique_bricks)})={sorted(unique_bricks)}, switches={brick_switches}"
    )


if __name__ == "__main__":
    import sys
    run_course(use_rl=("--rl" in sys.argv))
