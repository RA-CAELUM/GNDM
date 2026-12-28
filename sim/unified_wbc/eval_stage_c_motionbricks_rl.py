#!/usr/bin/env python3
"""Evaluate & Film the Trained Stage C1 Zero-Privilege Terrain-Aware MotionBricks RL Policy in 500 Hz MuJoCo.

ZERO hardcoded Brick sequencer! ZERO privileged inputs in the Actor!
The trained `StageCEstimatorActorCritic` Actor observes ONLY:
  - 4-frame onboard proprioception history (IMU angvel + gravity + joint q/dq)
  - Detached DreamWaQ velocity prediction (`vel_head`)
  - Onboard dual-height 16-ray LiDAR (knee 0.55m + chest 1.15m) + 9x7 egocentric heightmap
  - Cover standoff bearing + threat bearing + previous Brick onehot

Runs on the full 78-hull CoACD Unitree G1 + Inspire DFQ + Halo CE Magnum (rubber hands removed,
zero internal Magnum collisions, 12 onboard `<touch>` tactile pads, zero cheat forces) across 3
unseen CQB cover drills and renders a synchronized 3-panel MP4 (`Behind Cover | In Front | Hand-Cam`).

Outputs:
  - `.agents/stage_c1_rl_motionbricks_cqb.mp4`
  - `.agents/stage_c1_rl_motionbricks_cqb_sb12.png`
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
import torch.nn.functional as F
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
CKPT_PATH = CKPT_DIR / "stage_c1_v2_motionbricks_rl.pt"


def _compute_onboard_percep_np(
    pos: np.ndarray, yaw: float, wall: tuple[float, float, float, float, float]
) -> tuple[np.ndarray, float, bool]:
    """Compute zero-privilege onboard 32 dual-height rays + 63 heightmap + eval metrics (d_wall, has_los)."""
    rx, ry = float(pos[0]), float(pos[1])
    cx, cy, hx, hy, fh = wall
    ang = yaw + RAY_ANGLES
    dx, dy = np.cos(ang), np.sin(ang)
    dx_s = np.where(np.abs(dx) < 1e-6, 1e-6, dx)
    dy_s = np.where(np.abs(dy) < 1e-6, 1e-6, dy)

    tx1, tx2 = (cx - hx - rx) / dx_s, (cx + hx - rx) / dx_s
    ty1, ty2 = (cy - hy - ry) / dy_s, (cy + hy - ry) / dy_s
    tmin = np.maximum(np.minimum(tx1, tx2), np.minimum(ty1, ty2))
    tmax = np.minimum(np.maximum(tx1, tx2), np.maximum(ty1, ty2))
    hit = (tmax >= np.maximum(0.0, tmin)) & (tmin > 0.0) & (tmin < MAX_RAY_M)
    d_raw = np.where(hit, tmin, MAX_RAY_M).astype(np.float32)

    rays_knee = d_raw
    rays_chest = d_raw if fh >= 1.15 else np.full_like(d_raw, MAX_RAY_M)

    gx = HMAP_GX.reshape(-1)
    gy = HMAP_GY.reshape(-1)
    cy_y, sy_y = math.cos(yaw), math.sin(yaw)
    wx_g = rx + cy_y * gx - sy_y * gy
    wy_g = ry + sy_y * gx + cy_y * gy
    in_w = (np.abs(wx_g - cx) <= hx) & (np.abs(wy_g - cy) <= hy)
    hmap = np.where(in_w, fh / 2.0, 0.0).astype(np.float32)

    percep = np.concatenate([rays_knee / MAX_RAY_M, rays_chest / MAX_RAY_M, hmap], axis=0)
    dx_b = max(0.0, abs(rx - cx) - hx)
    dy_b = max(0.0, abs(ry - cy) - hy)
    d_wall = math.sqrt(dx_b * dx_b + dy_b * dy_b)
    return percep, d_wall, (fh < 1.10 and float(pos[2]) > 0.68)


def run_eval() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(CKPT_PATH, map_location=device, weights_only=False)
    policy = StageCEstimatorActorCritic().to(device).eval()
    policy.load_state_dict(ckpt["model"])
    print(f"Loaded Stage C1 RL checkpoint ({CKPT_PATH}, it={ckpt['iter']}, rew={ckpt['mean_rew']:.3f})")

    sonic_dec = SonicDecoderGPU().to(device).eval()
    bank = np.load(BANK_PATH)
    tokens_np = bank["tokens"]       # (24, Tmax, 64)
    bank_q_il = bank["q_il"]         # (24, Tmax, 29)
    lengths = bank["lengths"]
    is_loop = bank["is_loopable"]
    grasp_bank = bank["grasp_state"]
    brick_names = [str(s) for s in bank["brick_names"]]
    leg_w = np.ones(29, dtype=np.float32)
    leg_w[:12] = 2.8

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

    # 3 Unseen Test Cover Scenarios (zero hardcoded brick script — pure RL Actor!)
    drills = [
        ("RL Test 1: Tall Wall (1.85m)",   (2.10,  0.15, 0.14, 0.85, 1.85), (0.28, 0.34, 0.42, 1.0), 6.0),
        ("RL Test 2: Waist Cover (0.95m)", (2.05,  0.00, 0.14, 1.00, 0.95), (0.50, 0.37, 0.24, 1.0), 6.0),
        ("RL Test 3: Corner Edge (1.85m)", (1.95,  0.70, 0.14, 0.90, 1.85), (0.26, 0.38, 0.44, 1.0), 6.0),
    ]

    out_mp4 = REPO_ROOT / ".agents" / "stage_c1_v2_rl_motionbricks_cqb.mp4"
    out_sb = REPO_ROOT / ".agents" / "stage_c1_v2_rl_motionbricks_cqb_sb12.png"
    ffmpeg = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", "1440x480", "-r", "50", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(out_mp4)],
        stdin=subprocess.PIPE,
    )

    sb_frames: list[np.ndarray] = []

    for title, wall, rgba, dur_s in drills:
        cx, cy, hx, hy, fh = wall
        bunkers = [("cover_wall", cx, cy, hx, hy, fh / 2.0, rgba, True)]
        opp_pos = np.array([cx + 3.2, -0.4 * cy, 1.15], dtype=np.float32)

        xml_path, _ = build_sonic_inspire_magnum_xml(bunkers, use_coacd=True)
        model = mujoco.MjModel.from_xml_path(str(xml_path))
        j_slide_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "magnum_slide_joint")
        if j_slide_id >= 0:
            model.jnt_stiffness[j_slide_id] = 380.0
            model.dof_damping[model.jnt_dofadr[j_slide_id]] = 6.8
        data = mujoco.MjData(model)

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
        cam_behind = mujoco.MjvCamera(); cam_behind.distance, cam_behind.elevation, cam_behind.azimuth = 2.65, -16.0, -28.0
        cam_front = mujoco.MjvCamera();  cam_front.distance, cam_front.elevation, cam_front.azimuth = 2.95, -14.0, 152.0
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
        brick_hist = [brick_names[0]]

        n_steps = int(round(dur_s * 50))
        wall_clips, body_hits, shots = 0, 0, 0
        min_z, max_cheat = 2.0, 0.0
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
            if robot_pos[2] < 0.30:
                fell = True

            q_mj = data.qpos[qadr].astype(np.float32)
            dq_mj = data.qvel[vadr].astype(np.float32)
            angvel_b = data.qvel[3:6].astype(np.float32)
            grav_b = (R_base.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)).astype(np.float32)

            # Update 4-frame onboard Actor proprio history
            p_now = np.concatenate([angvel_b * 0.25, grav_b, q_mj - default_q_mj, dq_mj * 0.05], axis=0)
            actor_ph = np.roll(actor_ph, -1, axis=0)
            actor_ph[-1] = p_now

            percep, d_wall, above_waist = _compute_onboard_percep_np(robot_pos, robot_yaw, wall)

            # Query trained Zero-Privilege RL Actor every 12 steps (4.17 Hz Brick Commander)
            # Command cycle: 0=TAKE_COVER until 1.2s in cover -> 1=PEEK_AND_FIRE for 2.8s -> 0=RETRACT
            cmd_engage = 1.0 if (2.6 <= t <= 5.2) else 0.0
            if step % SONIC_SUBSTEPS == 0:
                tgt_x, tgt_y = cx - hx - 0.65, cy
                dx_t, dy_t = tgt_x - float(robot_pos[0]), tgt_y - float(robot_pos[1])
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

                with torch.no_grad():
                    logits, vp = policy.forward_actor(
                        torch.tensor(actor_ph.reshape(1, -1), device=device),
                        torch.tensor(percep[None, :], device=device),
                        torch.tensor(mission[None, :], device=device),
                    )
                    next_b = int(logits.argmax(dim=-1).item())
                    vel_pred_np = vp[0].cpu().numpy()

                if next_b != cur_brick:
                    prev_tok = tokens_np[cur_brick, cur_frame].copy()
                    cur_brick = next_b
                    blend_rem = SONIC_SUBSTEPS
                    q_cur_il = q_mj[MUJOCO_TO_ISAACLAB]
                    cand = bank_q_il[cur_brick, :64]
                    cost = np.sum(((cand - q_cur_il[None, :]) * leg_w[None, :]) ** 2, axis=1)
                    cur_frame = min(int(np.argmin(cost)), int(lengths[cur_brick]) - 1)
                    brick_hist.append(brick_names[cur_brick])

            # Smooth cosine token interpolation into frozen SONIC
            tok_cur = tokens_np[cur_brick, cur_frame]
            if blend_rem > 0:
                frac = 1.0 - (blend_rem / float(SONIC_SUBSTEPS))
                w = 0.5 * (1.0 - math.cos(math.pi * frac))
                tok = (1.0 - w) * prev_tok + w * tok_cur
                blend_rem -= 1
            else:
                tok = tok_cur

            nxt = cur_frame + 1
            L = int(lengths[cur_brick])
            cur_frame = (nxt % L) if bool(is_loop[cur_brick]) else min(nxt, L - 1)

            # Blaster & 24-DOF DexGraspNet tactile servo
            bstate = bctrl.step(
                robot_pos=robot_pos,
                robot_quat_wxyz=quat_wxyz,
                robot_yaw=robot_yaw,
                horiz_spd=horiz_spd,
                opp_pos=opp_pos,
                has_los=(d_wall > 0.55 or above_waist),
                mb_ref_q_mj=q_mj,
                bunkers=bunkers,
                dt=0.02,
            )
            blow = bstate.can_fire and (step % 40 in (18, 19, 20, 21))
            if bstate.can_fire and (step % 40 == 18):
                bctrl.on_shot_fired(bstate.brace_weight)
                shots += 1

            grasp_st = "tuck_canted_2h" if bstate.is_tucked else ("trigger_pull_2h" if blow else STATE_NAMES[int(grasp_bank[cur_brick, cur_frame])])
            if eq_brace_id >= 0:
                data.eq_active[eq_brace_id] = 1 if bstate.brace_weight > 0.65 else 0
            q_fingers_tgt, ftelem = fctrl.compute_targets(
                data, state=grasp_st, dt=0.02, left_engaged=True,
                index_on_trigger=(grasp_st in ("aim_2h", "trigger_pull_2h")),
            )

            mp = data.site_xpos[s_muz]
            if abs(mp[0] - cx) < hx and abs(mp[1] - cy) < hy and 0.0 <= mp[2] <= fh:
                wall_clips += 1
            if d_wall < 0.22:
                body_hits += 1

            # SONIC GPU decoder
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

            # 3-panel render: Behind Cover | In Front of Cover | Hand-Cam
            cam_behind.lookat[:] = [float(robot_pos[0]) + 0.55, float(robot_pos[1]) + 0.05, 0.90]
            renderer.update_scene(data, camera=cam_behind)
            rgb_b = renderer.render().copy()

            cam_front.lookat[:] = [cx - 0.15, cy - 0.10, 0.90]
            renderer.update_scene(data, camera=cam_front)
            rgb_f = renderer.render().copy()

            p_mag = data.xpos[mag_bid]
            cam_hand.lookat[:] = [float(p_mag[0]), float(p_mag[1]), float(p_mag[2]) + 0.02]
            renderer.update_scene(data, camera=cam_hand)
            rgb_h = renderer.render().copy()

            frame = np.concatenate([rgb_b, rgb_f, rgb_h], axis=1)
            img = Image.fromarray(frame)
            draw = ImageDraw.Draw(img)
            cmd_lbl = "PEEK+ENGAGE" if cmd_engage > 0.5 else "TAKE_COVER"
            draw.text((10, 8), f"BEHIND COVER | {title} | CMD={cmd_lbl}", fill=(255, 220, 120) if cmd_engage > 0.5 else (245, 248, 250))
            draw.text((10, 26), f"RL Brick: {brick_names[cur_brick]} | v_est=({vel_pred_np[0]:.2f},{vel_pred_np[1]:.2f})", fill=(180, 225, 255))
            draw.text((490, 8), f"IN FRONT OF COVER | t={t:.1f}s z={robot_pos[2]:.2f}m", fill=(245, 248, 250))
            draw.text((490, 26), f"d_wall={d_wall:.2f}m clips={wall_clips} body_hits={body_hits}", fill=(180, 225, 255))
            draw.text((970, 8), f"HAND CAM (78-Hull CoACD) | {grasp_st}", fill=(140, 250, 175))
            draw.text((970, 26), f"R={ftelem['R_force_N']:.0f}N L={ftelem['L_force_N']:.0f}N | shots={shots} cheat={max_cheat:.1f}", fill=(140, 250, 175))
            arr_rgb = np.asarray(img, dtype=np.uint8)
            ffmpeg.stdin.write(arr_rgb.tobytes())
            if step % max(1, n_steps // 4) == 0 and len(sb_frames) < 12:
                sb_frames.append(arr_rgb)

        print(
            f"{title:32s} | fell={fell} min_z={min_z:.2f}m shots={shots} "
            f"wall_clips={wall_clips} body_hits={body_hits} cheat={max_cheat:.1f} "
            f"| RL_chain={' -> '.join(brick_hist[:10])}"
        )

    ffmpeg.stdin.close()
    ffmpeg.wait()
    if sb_frames:
        tw, th = 720, 240
        grid = Image.new("RGB", (tw * 2, th * 6), (16, 18, 22))
        for idx, fr in enumerate(sb_frames[:12]):
            tile = Image.fromarray(fr).resize((tw, th), Image.Resampling.LANCZOS)
            grid.paste(tile, ((idx % 2) * tw, (idx // 2) * th))
        grid.save(out_sb)
    print(f"\nSAVED MP4: {out_mp4}\nSAVED SB12: {out_sb}")


if __name__ == "__main__":
    run_eval()
