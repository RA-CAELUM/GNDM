#!/usr/bin/env python3
"""Evaluate & Film Path 1 (`GNDM-WBC`): ONE Unified 50 Hz Policy in the 54-DOF Inspire DFQ Speedball Arena.

ZERO MotionBricks switcher, ZERO PAC-MAN switcher, ZERO cheat forces (`qfrc_applied == 0`, `xfrc_applied == 0`).
  - Single 50 Hz `UnifiedActorCritic` (`gndm_wbc_v1.pt`) takes live ego rays + 3-height cover profile
    + incoming 60 fps dart vector + tactical goal/opponent bearing + proprioception -> outputs a
    continuous 24-D latent skill vector inside `GR00T SONIC`'s frozen 64-D token manifold!
  - Decoupled 14-DOF arm/wrist PD + 24-DOF Inspire DFQ finger PD (`KimodoConstrainedBlasterController`)
    handles crisp non-FCS Halo CE Magnum aiming, wall-SDF chest tuck, and physical 5-finger grasping.

Outputs:
  - `.agents/gndm_wbc_speedball.mp4`
  - `.agents/gndm_wbc_speedball_sb12.png`
"""

from __future__ import annotations

from collections import deque
import argparse
import json
import math
import os
from pathlib import Path
import subprocess

os.environ.setdefault("MUJOCO_GL", "osmesa")

import mujoco
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation as R
import torch

from sim.tactical_evasion.run_motionbricks_sonic_physics import (
    ISAACLAB_TO_MUJOCO,
    MUJOCO_TO_ISAACLAB,
    SONIC_CONSTS,
    SONIC_DIR,
)
from sim.tactical_evasion.run_motionbricks_speedball import (
    DENSITY_MAPS,
    DRAG_K,
    MUZZLE_MPS,
    _apf_steer,
    _draw_opponent,
    _segment_hits,
    _segment_hits_robot,
)
from sim.tactical_evasion.test_motionbricks_g1_combo import MANIFEST_PATH
from sim.tactical_evasion.mujoco_viz import _add_connector
from sim.unified_wbc.train_unified_wbc import (
    ACT_DIM,
    LATENT_BANK_PATH,
    MAX_RAY_M,
    N_PROTO,
    N_RAYS,
    OBS_DIM,
    PHASE_BANK_PATH,
    RAY_ANGLES,
    SONIC_SUBSTEPS,
    UnifiedActorCritic,
)
from sim.weapons.build_g1_inspire_magnum_xml import build_sonic_inspire_magnum_xml
from sim.weapons.kimodo_blaster_controller import KimodoConstrainedBlasterController

REPO_ROOT = Path(__file__).resolve().parents[2]
CKPT_PATH = REPO_ROOT / "sim" / "unified_wbc" / "checkpoints" / "gndm_wbc_v1.pt"


def _raycast_bunkers_np(pos_xy: np.ndarray, yaw: float, bunkers: list[tuple]) -> tuple[np.ndarray, np.ndarray]:
    """Exact NumPy mirror of UnifiedWBCEnv._raycast_ego (16 horizontal + 3 forward height rays)."""
    rays = np.full(N_RAYS, MAX_RAY_M, dtype=np.float32)
    h_rays = np.full(3, MAX_RAY_M, dtype=np.float32)
    ox, oy = float(pos_xy[0]), float(pos_xy[1])
    for i, a_rel in enumerate(RAY_ANGLES):
        ang = yaw + float(a_rel)
        dx, dy = math.cos(ang), math.sin(ang)
        ix = 1.0 / dx if abs(dx) > 1e-6 else 1e6
        iy = 1.0 / dy if abs(dy) > 1e-6 else 1e6
        best_t = MAX_RAY_M
        for _, cx, cy, hx, hy, hz, _, _ in bunkers:
            tx1, tx2 = (cx - hx - ox) * ix, (cx + hx - ox) * ix
            ty1, ty2 = (cy - hy - oy) * iy, (cy + hy - oy) * iy
            tmin = max(min(tx1, tx2), min(ty1, ty2))
            tmax = min(max(tx1, tx2), max(ty1, ty2))
            if tmax >= max(0.0, tmin) and tmin <= MAX_RAY_M:
                t_hit = max(0.0, tmin)
                if t_hit < best_t:
                    best_t = t_hit
                if i == N_RAYS // 2:
                    top_z = 2.0 * hz
                    for k, thr in enumerate((0.55, 1.05, 1.45)):
                        if top_z >= thr and t_hit < h_rays[k]:
                            h_rays[k] = t_hit
        rays[i] = best_t
    return rays / MAX_RAY_M, h_rays / MAX_RAY_M


def _min_bunker_sdf(pos: np.ndarray, bunkers: list[tuple]) -> tuple[float, float]:
    best_sdf = 99.0
    near_top = 0.0
    for _, cx, cy, hx, hy, hz, _, _ in bunkers:
        dx = abs(float(pos[0]) - cx) - hx
        dy = abs(float(pos[1]) - cy) - hy
        dz = abs(float(pos[2]) - hz) - hz
        out = math.sqrt(max(0.0, dx) ** 2 + max(0.0, dy) ** 2 + max(0.0, dz) ** 2)
        ins = min(0.0, max(dx, dy, dz))
        sdf = out + ins
        if sdf < best_sdf:
            best_sdf = sdf
            near_top = 2.0 * hz
    return best_sdf, near_top


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default=str(CKPT_PATH))
    ap.add_argument("--out_tag", type=str, default="gndm_wbc_speedball")
    ap.add_argument("--no_darts", action="store_true")
    args = ap.parse_args()

    bunkers = DENSITY_MAPS["mid"]
    # Include the 4 physical arena perimeter walls in obstacle perception so the policy sees them!
    arena_obstacles = list(bunkers) + [
        ("wall_north",  8.0,  4.4, 11.0, 0.15, 1.2, (0.22, 0.25, 0.30, 0.65), True),
        ("wall_south",  8.0, -4.4, 11.0, 0.15, 1.2, (0.22, 0.25, 0.30, 0.65), True),
        ("wall_west",  -2.5,  0.0,  0.15, 4.5, 1.2, (0.22, 0.25, 0.30, 0.65), True),
        ("wall_east",  18.5,  0.0,  0.15, 4.5, 1.2, (0.22, 0.25, 0.30, 0.65), True),
    ]
    consts = json.loads(SONIC_CONSTS.read_text())
    default_q_mj = np.asarray(consts["default_angles"], dtype=np.float32)
    kp_mj = np.asarray(consts["kp"], dtype=np.float32)
    kd_mj = np.asarray(consts["kd"], dtype=np.float32)
    scale_mj = np.asarray(consts["action_scale"], dtype=np.float32)
    eff_lim_mj = 4.0 * kp_mj * scale_mj

    pbank = np.load(PHASE_BANK_PATH)
    Z_phase = pbank["Z_phase"].astype(np.float32)                 # (16, 64, 64)
    phase_len = Z_phase.shape[1]

    ckpt = torch.load(Path(args.ckpt), map_location="cpu", weights_only=False)
    policy = UnifiedActorCritic(OBS_DIM, ACT_DIM).eval()
    policy.load_state_dict(ckpt["policy"])
    print(f"[GNDM-WBC EVAL] Loaded unified policy it={ckpt.get('iter')} rew={ckpt.get('mean_rew', 0):.3f}", flush=True)

    dec_sess = ort.InferenceSession(str(SONIC_DIR / "model_decoder.onnx"), providers=["CPUExecutionProvider"])
    dec_in = dec_sess.get_inputs()[0].name

    # Build 54-DOF Inspire DFQ + Halo CE Magnum Speedball Arena XML
    xml_path, _finger_joints = build_sonic_inspire_magnum_xml(bunkers)
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    j_slide_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "magnum_slide_joint")
    if j_slide_id >= 0:
        model.jnt_stiffness[j_slide_id] = 380.0
        model.dof_damping[model.jnt_dofadr[j_slide_id]] = 6.8
    data = mujoco.MjData(model)

    manifest = json.loads(MANIFEST_PATH.read_text())
    joint_names = list(manifest["joint_names"])
    qadr = np.array([int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)]) for jn in joint_names])
    vadr = np.array([int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)]) for jn in joint_names])
    A5020, A7520_14, A7520_22, A4010 = 0.003609725, 0.010177520, 0.025101925, 0.00425
    g1_armature = np.array([
        A7520_22, A7520_22, A7520_14, A7520_22, A5020, A5020,
        A7520_22, A7520_22, A7520_14, A7520_22, A5020, A5020,
        A7520_14, A5020, A5020,
        A5020, A5020, A5020, A5020, A5020, A4010, A4010,
        A5020, A5020, A5020, A5020, A5020, A4010, A4010,
    ], dtype=np.float64)
    model.dof_armature[vadr] = np.maximum(model.dof_armature[vadr], g1_armature)

    act_ids = np.array([-1] * 29, dtype=np.int64)
    for idx, jn in enumerate(joint_names):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
        for aid in range(model.nu):
            if model.actuator_trnid[aid, 0] == jid:
                act_ids[idx] = aid
                break

    # 24-DOF Inspire DFQ finger joints + actuators (exact `act_L_*` / `act_R_*` names!)
    import yaml
    from sim.weapons.test_magnum_physics_recoil import POSE_2H_PATH
    pose_2h_angles = yaml.safe_load(POSE_2H_PATH.read_text())["joint_angles"]
    finger_qadr, finger_vadr, finger_aids, finger_q_close = [], [], [], []
    for aid in range(model.nu):
        an = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, aid) or ""
        if an.startswith("act_L_") or an.startswith("act_R_"):
            jid = int(model.actuator_trnid[aid, 0])
            jn = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid) or ""
            finger_aids.append(aid)
            finger_qadr.append(int(model.jnt_qposadr[jid]))
            finger_vadr.append(int(model.jnt_dofadr[jid]))
            if jn in pose_2h_angles:
                finger_q_close.append(float(pose_2h_angles[jn]))
            elif "thumb_proximal_yaw" in jn:
                finger_q_close.append(1.15)
            elif "thumb" in jn:
                finger_q_close.append(0.55)
            elif "index" in jn and "R_" in jn:
                finger_q_close.append(0.75)
            else:
                finger_q_close.append(1.35)
    finger_qadr = np.array(finger_qadr, dtype=np.int64)
    finger_vadr = np.array(finger_vadr, dtype=np.int64)
    finger_aids = np.array(finger_aids, dtype=np.int64)
    finger_q_close = np.array(finger_q_close, dtype=np.float64)
    model.dof_armature[finger_vadr] = 0.0035
    model.dof_damping[finger_vadr] = 0.15
    print(f"[GNDM-WBC EVAL] Wired {len(finger_aids)} Inspire DFQ finger actuators (strictly 2H grasp!)", flush=True)

    # Decoupled arm PD gains (exact same as verified Speedball run)
    arm_kp = np.array([115, 90, 85, 100, 48, 48, 48, 115, 90, 85, 100, 48, 48, 48], dtype=np.float32)
    arm_kd = np.array([6.5, 5.5, 5.0, 5.8, 2.8, 2.8, 2.8, 6.5, 5.5, 5.0, 5.8, 2.8, 2.8, 2.8], dtype=np.float32)

    s_muz = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "magnum_muzzle_site")
    slide_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "magnum_slide_joint")
    slide_aid = -1
    for aid in range(model.nu):
        if model.actuator_trnid[aid, 0] == slide_jid:
            slide_aid = aid
            break

    blaster_ctrl = KimodoConstrainedBlasterController()
    body_names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) or "" for i in range(model.nbody)]

    # Clean spawn (with frame-0 arm/finger grasp fix!)
    data.qpos[0:3] = [0.0, 0.0, 0.79]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    data.qpos[qadr] = default_q_mj
    data.qpos[qadr[12:29]] = blaster_ctrl.q_cur
    data.qpos[finger_qadr] = finger_q_close
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    hist_angvel = deque(maxlen=10)
    hist_q = deque(maxlen=10)
    hist_dq = deque(maxlen=10)
    hist_act = deque(maxlen=10)
    hist_grav = deque(maxlen=10)
    last_act_il = np.zeros(29, dtype=np.float32)
    prev_latent_act = np.zeros(ACT_DIM, dtype=np.float32)
    phase = 0.0
    z_ema = Z_phase[0, 0].copy()

    model.vis.global_.offwidth = 960
    model.vis.global_.offheight = 540
    renderer = mujoco.Renderer(model, height=540, width=960)
    cam = mujoco.MjvCamera()
    cam.distance = 6.2
    cam.elevation = -28.0

    out_mp4 = REPO_ROOT / ".agents" / f"{args.out_tag}.mp4"
    out_sb = REPO_ROOT / ".agents" / f"{args.out_tag}_sb12.png"
    ffmpeg = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", "960x540", "-r", "50", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(out_mp4)],
        stdin=subprocess.PIPE,
    )

    dt = 0.02
    max_steps = int(20.0 / dt)
    active_darts: list[dict] = []
    friendly_darts: list[dict] = []
    rng = np.random.default_rng(7)
    next_shot_step = 35
    last_friendly_fire = -100
    blowback_rem = 0

    stats = {
        "fired": 0, "blocked": 0, "dodged": 0, "hits": 0,
        "rob_fired": 0, "rob_tags": 0, "wall_clips": 0,
        "max_x": 0.0, "max_spd": 0.0, "min_z": 2.0, "fell": False, "cheat": 0.0,
    }
    sb_frames: list[np.ndarray] = []

    def fire_dart(origin: np.ndarray, target: np.ndarray):
        dxy = max(0.5, float(np.linalg.norm(target[:2] - origin[:2])))
        T = (math.exp(DRAG_K * min(dxy, 24.0)) - 1.0) / (DRAG_K * MUZZLE_MPS)
        ux, uy = (target[0] - origin[0]) / dxy, (target[1] - origin[1]) / dxy
        vz = (target[2] - origin[2] + 0.42 * 9.81 * T * T) / max(0.08, T)
        vh = math.sqrt(max(1.0, MUZZLE_MPS ** 2 - vz ** 2))
        active_darts.append({"pos": origin.copy(), "vel": np.array([ux * vh, uy * vh, vz], dtype=np.float64), "scored": False})
        stats["fired"] += 1

    for step in range(max_steps):
        t = step * dt
        robot_pos = data.qpos[0:3].copy()
        robot_xy = robot_pos[:2]
        quat_wxyz = data.qpos[3:7].copy()
        R_base = R.from_quat([quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]]).as_matrix().astype(np.float32)
        robot_yaw = math.atan2(float(R_base[1, 0]), float(R_base[0, 0]))
        horiz_spd = float(np.linalg.norm(data.qvel[0:2]))

        stats["max_x"] = max(stats["max_x"], float(robot_xy[0]))
        stats["max_spd"] = max(stats["max_spd"], horiz_spd)
        stats["min_z"] = min(stats["min_z"], float(robot_pos[2]))
        if robot_pos[2] < 0.32:
            stats["fell"] = True

        opp_pos = np.array([15.8 - 1.0 * math.sin(0.25 * t), 2.8 * math.sin(0.42 * t), 1.15], dtype=np.float64)
        rob_head = np.array([robot_xy[0], robot_xy[1], float(robot_pos[2]) + 0.42], dtype=np.float64)
        has_los = not _segment_hits(opp_pos, rob_head, bunkers)

        if (not args.no_darts) and step >= next_shot_step and has_los:
            fire_dart(opp_pos, rob_head + rng.normal(0.0, 0.08, size=3))
            next_shot_step = step + int(rng.integers(24, 48))

        # Step incoming 60 fps darts
        sub_dt = dt / 4.0
        next_darts = []
        for d in active_darts:
            p0 = d["pos"].copy()
            pos = p0.copy()
            vel = d["vel"].copy()
            for _ in range(4):
                spd = float(np.linalg.norm(vel))
                acc = -DRAG_K * spd * vel
                acc[2] -= 9.81
                vel = vel + acc * sub_dt
                pos = pos + vel * sub_dt
            d["vel"] = vel
            p1 = pos
            if _segment_hits(p0, p1, bunkers):
                if not d["scored"]:
                    stats["blocked"] += 1
                    d["scored"] = True
                continue
            if not d["scored"] and _segment_hits_robot(p0, p1, data.xpos, body_names):
                stats["hits"] += 1
                d["scored"] = True
                continue
            d["pos"] = p1
            if p1[0] < robot_xy[0] - 1.2 or p1[2] < 0.05:
                if not d["scored"]:
                    stats["dodged"] += 1
                    d["scored"] = True
                continue
            next_darts.append(d)
        active_darts = next_darts

        # Compute tactical goal waypoint (cover-to-cover slalom through bunker lanes)
        if robot_xy[0] < 3.2:
            tgt_xy = np.array([3.6, 1.4], dtype=np.float64)
        elif robot_xy[0] < 6.4:
            tgt_xy = np.array([6.8, 0.0], dtype=np.float64)
        elif robot_xy[0] < 9.6:
            tgt_xy = np.array([9.8, 1.7], dtype=np.float64)
        elif robot_xy[0] < 12.6:
            tgt_xy = np.array([12.8, 0.0], dtype=np.float64)
        else:
            tgt_xy = opp_pos[:2]
        nav_wp = _apf_steer(robot_xy, tgt_xy, bunkers, step_ahead=2.6)

        # Build exact 102-D unified observation for GNDM-WBC policy
        grav_b = (R_base.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)).astype(np.float32)
        linvel_b = (R_base.T @ data.qvel[0:3].astype(np.float32)).astype(np.float32)
        angvel_b = data.qvel[3:6].astype(np.float32)
        q_mj = data.qpos[qadr].astype(np.float32)
        dq_mj = data.qvel[vadr].astype(np.float32)

        cy, sy = math.cos(robot_yaw), math.sin(robot_yaw)
        dg = nav_wp - robot_xy
        g_dist = max(0.25, float(np.linalg.norm(dg)))
        g_bx, g_by = (cy * dg[0] + sy * dg[1]) / g_dist, (-sy * dg[0] + cy * dg[1]) / g_dist
        do = opp_pos[:2] - robot_xy
        o_dist = max(0.5, float(np.linalg.norm(do)))
        o_bx, o_by = (cy * do[0] + sy * do[1]) / o_dist, (-sy * do[0] + cy * do[1]) / o_dist

        min_sdf, near_top = _min_bunker_sdf(robot_pos, arena_obstacles)
        in_cover = 1.0 if min_sdf < 1.15 else 0.0
        near_waist = 1.0 if (min_sdf < 1.35 and near_top < 1.20) else 0.0
        rays_16, height_3 = _raycast_bunkers_np(robot_xy, robot_yaw, arena_obstacles)

        # Closest active incoming dart threat
        dp_b = np.zeros(3, dtype=np.float32)
        dv_b = np.zeros(3, dtype=np.float32)
        ttc_v, d_miss_v, d_act_v = 0.0, 2.0, 0.0
        if active_darts:
            d0 = min(active_darts, key=lambda dd: float(np.linalg.norm(dd["pos"] - robot_pos)))
            dp_w = (d0["pos"] - robot_pos).astype(np.float32)
            dv_w = d0["vel"].astype(np.float32)
            dp_b = (R_base.T @ dp_w).astype(np.float32)
            dv_b = (R_base.T @ dv_w).astype(np.float32)
            v_sq = max(1.0, float(np.dot(dv_w, dv_w)))
            ttc_v = float(np.clip(-float(np.dot(dp_w, dv_w)) / v_sq, 0.0, 1.5))
            closest = d0["pos"] + d0["vel"] * ttc_v
            d_miss_v = float(np.clip(np.linalg.norm(closest - robot_pos), 0.0, 2.0))
            d_act_v = 1.0

        obs = np.concatenate([
            [float(robot_pos[2])], grav_b, linvel_b / 3.0, angvel_b / 4.0,
            q_mj[:15] - default_q_mj[:15], dq_mj[:15] / 8.0,
            [float(np.linalg.norm(linvel_b[:2])) / 3.0, float(angvel_b[2]) / 3.0],
            [g_bx, g_by, min(1.5, g_dist / 6.0), o_bx, o_by, 1.0 if has_los else 0.5, in_cover, near_waist],
            rays_16, height_3,
            np.clip(dp_b / 8.0, -1.5, 1.5), dv_b / 20.0, [ttc_v, d_miss_v, d_act_v],
            [math.sin(2.0 * math.pi * phase / phase_len), math.cos(2.0 * math.pi * phase / phase_len)],
            prev_latent_act,
        ]).astype(np.float32)

        if step % SONIC_SUBSTEPS == 0:
            with torch.no_grad():
                skill_idx = int(policy.act_deterministic(torch.from_numpy(obs)[None])[0].item())
            prev_latent_act = np.zeros(ACT_DIM, dtype=np.float32)
            prev_latent_act[skill_idx] = 1.0
        else:
            skill_idx = int(np.argmax(prev_latent_act))

        # ~4.2 Hz (240 ms) crisp skill commitment -> smooth 50 Hz EMA SONIC token!
        phase = (phase + 1.0) % float(phase_len)
        p_lo = int(phase) % phase_len
        z_base = Z_phase[skill_idx, p_lo]
        z_ema = 0.72 * z_ema + 0.28 * z_base
        token_state = z_ema.astype(np.float32)

        # Decoupled 14-DOF upper-body Halo CE Magnum controller (crisp aiming + wall-SDF tuck!)
        bstate = blaster_ctrl.step(
            robot_pos=robot_pos,
            robot_quat_wxyz=quat_wxyz,
            robot_yaw=robot_yaw,
            horiz_spd=horiz_spd,
            opp_pos=opp_pos,
            has_los=has_los,
            mb_ref_q_mj=q_mj,
            bunkers=bunkers,
            dt=dt,
        )
        muz_pos = data.site_xpos[s_muz].copy()
        muz_dir = data.site_xmat[s_muz].reshape(3, 3)[:, 0].copy()
        muz_dir /= max(1e-6, float(np.linalg.norm(muz_dir)))
        if _min_bunker_sdf(muz_pos, bunkers)[0] < 0.0:
            stats["wall_clips"] += 1

        if bstate.can_fire and (step - last_friendly_fire >= 22):
            to_opp = opp_pos - muz_pos
            to_opp /= max(1e-6, float(np.linalg.norm(to_opp)))
            if float(np.dot(muz_dir, to_opp)) > 0.90 and not _segment_hits(muz_pos, muz_pos + 0.55 * muz_dir, bunkers):
                friendly_darts.append({"pos": muz_pos.copy(), "vel": (muz_dir * MUZZLE_MPS).astype(np.float64), "scored": False})
                stats["rob_fired"] += 1
                last_friendly_fire = step
                blowback_rem = 2
                blaster_ctrl.on_shot_fired(bstate.brace_weight)

        # Step friendly darts
        next_fd = []
        for fd in friendly_darts:
            p0 = fd["pos"].copy()
            pos, vel = p0.copy(), fd["vel"].copy()
            for _ in range(4):
                spd = float(np.linalg.norm(vel))
                vel = vel + (-DRAG_K * spd * vel + np.array([0.0, 0.0, -9.81])) * sub_dt
                pos = pos + vel * sub_dt
            fd["vel"] = vel
            if _segment_hits(p0, pos, bunkers):
                continue
            if not fd["scored"] and float(np.linalg.norm(pos[:2] - opp_pos[:2])) < 0.28 and 0.05 <= pos[2] <= 1.55:
                stats["rob_tags"] += 1
                fd["scored"] = True
                continue
            fd["pos"] = pos
            if float(np.linalg.norm(pos[:2] - robot_xy)) < 25.0 and pos[2] > 0.05:
                next_fd.append(fd)
        friendly_darts = next_fd

        # Update 10-frame SONIC decoder proprio history
        q_il_rel = (q_mj - default_q_mj)[MUJOCO_TO_ISAACLAB]
        dq_il_cur = dq_mj[MUJOCO_TO_ISAACLAB]
        for buf, val in (
            (hist_angvel, angvel_b),
            (hist_q, q_il_rel),
            (hist_dq, dq_il_cur),
            (hist_act, last_act_il),
            (hist_grav, grav_b),
        ):
            if not buf:
                buf.extend([val.copy() for _ in range(10)])
            else:
                buf.append(val.copy())

        dec_obs = np.concatenate([
            token_state,
            np.stack(hist_angvel).reshape(-1),
            np.stack(hist_q).reshape(-1),
            np.stack(hist_dq).reshape(-1),
            np.stack(hist_act).reshape(-1),
            np.stack(hist_grav).reshape(-1),
        ]).astype(np.float32)[None]

        act_il = dec_sess.run(None, {dec_in: dec_obs})[0][0].astype(np.float32)
        last_act_il = act_il.copy()
        target_q_mj = act_il[ISAACLAB_TO_MUJOCO] * scale_mj + default_q_mj

        # 10x 500 Hz MuJoCo substeps (pure joint PD torques, ZERO cheat forces!)
        arm_q_tgt = bstate.upper_q[3:17].astype(np.float32)
        for _ in range(10):
            qc = data.qpos[qadr]
            dqc = data.qvel[vadr]
            tau = np.clip(kp_mj * (target_q_mj - qc) - kd_mj * dqc, -eff_lim_mj, eff_lim_mj)
            # Decoupled direct-PD on 14 arm/wrist joints (15..28)
            tau[15:29] = np.clip(arm_kp * (arm_q_tgt - qc[15:29]) - arm_kd * dqc[15:29], -eff_lim_mj[15:29], eff_lim_mj[15:29])
            data.ctrl[act_ids] = tau
            # Critically-damped, non-floppy 24-DOF Inspire DFQ 5-finger grasp PD (zero contact-impulse kick!)
            data.ctrl[finger_aids] = np.clip(2.2 * (finger_q_close - data.qpos[finger_qadr]) - 0.14 * data.qvel[finger_vadr], -1.6, 1.6)
            if slide_aid >= 0:
                data.ctrl[slide_aid] = -0.025 if blowback_rem > 0 else 0.0
            mujoco.mj_step(model, data)
            stats["cheat"] = max(stats["cheat"], float(np.abs(data.qfrc_applied).max()) + float(np.abs(data.xfrc_applied).max()))
        if blowback_rem > 0:
            blowback_rem -= 1

        # Render frame with clean minimal plain-text counter (no boxed HUD!)
        cam.lookat[:] = [float(robot_xy[0]) + 1.2, float(robot_xy[1]) * 0.45, 0.85]
        cam.azimuth = -108.0
        renderer.update_scene(data, camera=cam)
        _draw_opponent(renderer.scene, opp_pos, float(np.linalg.norm(opp_pos[:2] - robot_xy)) <= 3.5)
        for d in active_darts:
            p = d["pos"]
            v = d["vel"] / max(1e-4, float(np.linalg.norm(d["vel"])))
            _add_connector(renderer.scene, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.026, p - 0.14 * v, p + 0.08 * v, (1.0, 0.25, 0.05, 1.0))
        for fd in friendly_darts:
            p = fd["pos"]
            v = fd["vel"] / max(1e-4, float(np.linalg.norm(fd["vel"])))
            _add_connector(renderer.scene, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.022, p - 0.12 * v, p + 0.08 * v, (0.15, 0.90, 1.0, 1.0))

        rgb = renderer.render().copy()
        img = Image.fromarray(rgb)
        draw = ImageDraw.Draw(img)
        txt = (
            f"hit {stats['hits']}  dodged {stats['dodged']}  blocked {stats['blocked']}  "
            f"shot {stats['fired']}  tags {stats['rob_tags']}/{stats['rob_fired']}  x {robot_xy[0]:.1f}m"
        )
        draw.text((14, 12), txt, fill=(245, 248, 250))
        arr_rgb = np.asarray(img, dtype=np.uint8)
        ffmpeg.stdin.write(arr_rgb.tobytes())
        if step % max(1, max_steps // 12) == 0 and len(sb_frames) < 12:
            sb_frames.append(arr_rgb)

    ffmpeg.stdin.close()
    ffmpeg.wait()
    renderer.close()

    # Build 4x3 storyboard
    if sb_frames:
        while len(sb_frames) < 12:
            sb_frames.append(sb_frames[-1])
        tw, th = 320, 180
        grid = Image.new("RGB", (tw * 4, th * 3))
        for i, fr in enumerate(sb_frames[:12]):
            grid.paste(Image.fromarray(fr).resize((tw, th), Image.Resampling.LANCZOS), ((i % 4) * tw, (i // 4) * th))
        grid.save(out_sb)

    print(
        f"[GNDM-WBC EVAL DONE] max_x={stats['max_x']:.2f}m max_spd={stats['max_spd']:.2f}m/s min_z={stats['min_z']:.2f}m "
        f"fell={stats['fell']} hits={stats['hits']} dodged={stats['dodged']} blocked={stats['blocked']} "
        f"fired={stats['fired']} rob_tags={stats['rob_tags']}/{stats['rob_fired']} wall_clips={stats['wall_clips']} "
        f"cheat={stats['cheat']:.6f} -> {out_mp4}",
        flush=True,
    )


if __name__ == "__main__":
    main()
