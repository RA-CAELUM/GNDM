#!/usr/bin/env python3
"""Film 31-DOF Unitree G1+ Behind-Cover Head-Peeking Showcase (NO walking, NO aiming/shooting).

Shows pure cover peeking + active 2-DOF gimbaling head (`neck_yaw` + `neck_pitch`) across 3 cover drills:
  - Drill 1: Tall Wall (1.85m) — tucked behind cover -> lean out + gimbal head around wall edge -> retract
  - Drill 2: Waist Cover (0.95m) — crouched behind brown cover -> pop up + gimbal head scan L/R over cover -> duck
  - Drill 3: Corner Edge (1.85m) — posted at corner -> wide +-45 deg gimbaling head sector scan past cover edge

3 synchronized panels (1440x480):
  - Left:   BEHIND COVER (operator POV showing the G1+ gimbaling head turning & peeking)
  - Center: IN FRONT OF COVER (threat POV watching the head peek around/over cover & retract)
  - Right:  WHAT THE ROBOT SEES (`head_rgbd` D435i first-person RGB + live target detection reticle)

Zero cheat forces (`qfrc_applied == 0`, `xfrc_applied == 0`), 78-hull CoACD G1+ + Inspire DFQ.
Outputs:
  - `.agents/g1_plus_cover_head_peek_showcase.mp4`
  - `.agents/g1_plus_cover_head_peek_showcase_sb12.png`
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
from sim.unified_wbc.eval_g1_plus_camera_wbc import detect_target_in_head_rgbd
from sim.unified_wbc.sonic_gpu import SonicDecoderGPU
from sim.unified_wbc.train_stage_c_motionbricks_rl import BANK_PATH
from sim.weapons.attach_dexgrasp_to_kimodo import ALL_24_FINGER_JOINTS
from sim.weapons.build_g1_inspire_magnum_xml import build_sonic_inspire_magnum_xml
from sim.weapons.dexgrasp_inspire_magnum import OUT_YAML as DEXGRASP_YAML
from sim.weapons.kimodo_blaster_controller import KimodoConstrainedBlasterController

REPO_ROOT = Path(__file__).resolve().parents[2]


def run_showcase() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    sonic_dec = SonicDecoderGPU().to(device).eval()
    bank = np.load(BANK_PATH)
    tokens_np = bank["tokens"]
    lengths = bank["lengths"]
    is_loop = bank["is_loopable"]
    brick_names = [str(s) for s in bank["brick_names"]]

    consts = json.loads(SONIC_CONSTS.read_text())
    default_q_29 = np.asarray(consts["default_angles"], dtype=np.float32)
    kp_29 = np.asarray(consts["kp"], dtype=np.float32)
    kd_29 = np.asarray(consts["kd"], dtype=np.float32)
    scale_29 = np.asarray(consts["action_scale"], dtype=np.float32)
    eff_29 = 4.0 * kp_29 * scale_29
    j29_names = list(json.loads(MANIFEST_PATH.read_text())["joint_names"])
    dex_lib = yaml.safe_load(DEXGRASP_YAML.read_text())["grasps"]

    arm_kp = np.array([115, 90, 85, 100, 48, 48, 48, 115, 90, 85, 100, 48, 48, 48], dtype=np.float32)
    arm_kd = np.array([6.5, 5.5, 5.0, 5.8, 2.8, 2.8, 2.8, 6.5, 5.5, 5.0, 5.8, 2.8, 2.8, 2.8], dtype=np.float32)

    # 3 pure behind-cover head-peeking drills (NO walking, NO aiming/shooting!)
    drills = [
        (
            "Drill 1: Tall Wall Head Peek (1.85m)",
            [
                ("tall_cover", 0.72, 0.72, 0.14, 0.72, 0.925, (0.28, 0.34, 0.42, 1.0), True),
                ("red_tgt",    3.35, -0.75, 0.16, 0.16, 0.65, (0.94, 0.14, 0.12, 1.0), False),
            ],
            "tall_peek",
            5.0,
        ),
        (
            "Drill 2: Waist Cover Pop-Up Head Scan (0.95m)",
            [
                ("waist_cover", 0.78, 0.00, 0.14, 0.95, 0.475, (0.50, 0.37, 0.24, 1.0), True),
                ("red_tgt_L",   3.50,  0.85, 0.16, 0.16, 0.65, (0.94, 0.14, 0.12, 1.0), False),
                ("red_tgt_R",   3.50, -0.85, 0.16, 0.16, 0.65, (0.94, 0.14, 0.12, 1.0), False),
            ],
            "waist_peek",
            5.0,
        ),
        (
            "Drill 3: Corner Edge Gimbal Scan (1.85m)",
            [
                ("corner_wall", 0.72, 0.75, 0.14, 0.78, 0.925, (0.26, 0.38, 0.44, 1.0), True),
                ("red_tgt_1",   3.20, -0.95, 0.16, 0.16, 0.65, (0.94, 0.14, 0.12, 1.0), False),
                ("red_tgt_2",   3.60,  0.20, 0.16, 0.16, 0.65, (0.94, 0.14, 0.12, 1.0), False),
            ],
            "corner_scan",
            5.0,
        ),
    ]

    out_mp4 = REPO_ROOT / ".agents" / "g1_plus_cover_head_peek_4panel.mp4"
    out_sb = REPO_ROOT / ".agents" / "g1_plus_cover_head_peek_4panel_sb12.png"
    ffmpeg = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", "1280x720", "-r", "50", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(out_mp4)],
        stdin=subprocess.PIPE,
    )

    sb_frames: list[np.ndarray] = []

    for title, bunkers, mode, dur_s in drills:
        xml_path, _ = build_sonic_inspire_magnum_xml(bunkers, use_coacd=True, use_g1_plus=True)
        model = mujoco.MjModel.from_xml_path(str(xml_path))
        data = mujoco.MjData(model)

        qadr = np.array([int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)]) for jn in j29_names])
        vadr = np.array([int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)]) for jn in j29_names])
        act_ids = np.array([next(k for k in range(model.nu) if model.actuator_trnid[k, 0] == mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)) for jn in j29_names])

        j_np = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "neck_pitch_joint")
        j_ny = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "neck_yaw_joint")
        np_qadr, np_vadr = int(model.jnt_qposadr[j_np]), int(model.jnt_dofadr[j_np])
        ny_qadr, ny_vadr = int(model.jnt_qposadr[j_ny]), int(model.jnt_dofadr[j_ny])
        np_aid = next(k for k in range(model.nu) if model.actuator_trnid[k, 0] == j_np)
        ny_aid = next(k for k in range(model.nu) if model.actuator_trnid[k, 0] == j_ny)

        finger_aids = {jn: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{jn}") for jn in ALL_24_FINGER_JOINTS}
        finger_qadr = {jn: int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)]) for jn in ALL_24_FINGER_JOINTS}
        finger_vadr = {jn: int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)]) for jn in ALL_24_FINGER_JOINTS}
        eq_brace_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, "left_hand_brace")

        model.vis.global_.offwidth = 640
        model.vis.global_.offheight = 360
        r_rgb = mujoco.Renderer(model, height=360, width=640)
        r_dep = mujoco.Renderer(model, height=360, width=640)
        r_dep.enable_depth_rendering()
        cam_behind = mujoco.MjvCamera(); cam_behind.distance, cam_behind.elevation, cam_behind.azimuth = 1.95, -14.0, -30.0
        cam_front = mujoco.MjvCamera();  cam_front.distance, cam_front.elevation, cam_front.azimuth = 2.35, -12.0, 148.0

        bctrl = KimodoConstrainedBlasterController()
        mujoco.mj_resetData(model, data)
        data.qpos[0:3] = [0.0, 0.0, 0.79]
        data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        data.qpos[qadr] = default_q_29
        data.qpos[qadr[12:29]] = bctrl.q_cur
        for jn in ALL_24_FINGER_JOINTS:
            data.qpos[finger_qadr[jn]] = float(dex_lib["tuck_canted_2h"][jn])
        if eq_brace_id >= 0:
            data.eq_active[eq_brace_id] = 1
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)

        hist_angvel, hist_q, hist_dq, hist_act, hist_grav = [deque(maxlen=10) for _ in range(5)]
        last_act_il = np.zeros(29, dtype=np.float32)

        # Brick schedule per drill (pure stationary cover-peeking, ZERO walking!)
        b_hold = brick_names.index("wall_hold_tuck")
        b_lean_r = brick_names.index("lean_peek_R")
        b_duck = brick_names.index("duck_cover")
        b_stand = brick_names.index("stand_ready")

        cur_b = b_duck if mode == "waist_peek" else b_hold
        cur_f = 0
        prev_tok = tokens_np[cur_b, 0].copy()
        blend_rem = 0

        n_steps = int(round(dur_s * 50))
        max_cheat, vis_cnt = 0.0, 0
        fell = False
        ymin, ymax, pmin, pmax = 999.0, -999.0, 999.0, -999.0

        for step in range(n_steps):
            t = step * 0.02
            pos = data.qpos[0:3].copy()
            quat = data.qpos[3:7].copy()
            Rb = R.from_quat([quat[1], quat[2], quat[3], quat[0]]).as_matrix().astype(np.float32)
            yaw = math.atan2(float(Rb[1, 0]), float(Rb[0, 0]))
            if pos[2] < 0.30:
                fell = True

            # Determine cover-peek body Brick + 2-DOF gimbaling head trajectory
            if mode == "tall_peek":
                if t < 1.2:
                    want_b, head_yaw_cmd, head_pitch_cmd, phase_lbl = b_hold, 0.15, 0.05, "CONCEALED BEHIND WALL"
                elif t < 3.6:
                    want_b = b_lean_r
                    # Pan head cleanly around the right cover edge (-35° .. -15°) to look at target!
                    head_yaw_cmd = -0.52 + 0.18 * math.sin(2.5 * (t - 1.2))
                    head_pitch_cmd = 0.08
                    phase_lbl = "LEAN + HEAD GIMBAL PEEK RIGHT"
                else:
                    want_b, head_yaw_cmd, head_pitch_cmd, phase_lbl = b_hold, 0.10, 0.06, "RETRACT BEHIND COVER"
            elif mode == "waist_peek":
                if t < 1.4:
                    want_b, head_yaw_cmd, head_pitch_cmd, phase_lbl = b_duck, 0.0, 0.12, "CROUCHED BEHIND WAIST COVER"
                elif t < 3.8:
                    want_b = b_stand
                    # Pop head up over waist cover and scan left -> right (+35° -> -35°) across targets!
                    head_yaw_cmd = 0.60 * math.cos(2.4 * (t - 1.4))
                    head_pitch_cmd = 0.10
                    phase_lbl = "POP-UP + HEAD GIMBAL SCAN L/R"
                else:
                    want_b, head_yaw_cmd, head_pitch_cmd, phase_lbl = b_duck, 0.0, 0.14, "DUCK BACK BEHIND COVER"
            else:  # corner_scan
                want_b = b_hold
                head_yaw_cmd = -0.75 * math.sin(1.8 * t)
                head_pitch_cmd = 0.10 * math.sin(3.6 * t) + 0.06
                phase_lbl = "CORNER EDGE HEAD SECTOR SCAN"

            if want_b != cur_b:
                prev_tok = tokens_np[cur_b, cur_f].copy()
                cur_b = want_b
                cur_f = 0
                blend_rem = 15

            tok_cur = tokens_np[cur_b, cur_f]
            if blend_rem > 0:
                w = 0.5 * (1.0 - math.cos(math.pi * (1.0 - blend_rem / 15.0)))
                tok = (1.0 - w) * prev_tok + w * tok_cur
                blend_rem -= 1
            else:
                tok = tok_cur
            L = int(lengths[cur_b])
            cur_f = ((cur_f + 1) % L) if bool(is_loop[cur_b]) else min(cur_f + 1, L - 1)

            # Keep pistol cleanly tucked at sternum (NO aiming!)
            q_mj = data.qpos[qadr].astype(np.float32)
            dq_mj = data.qvel[vadr].astype(np.float32)
            tuck_bunkers = [("tuck_ref", float(pos[0]) + 0.38, float(pos[1]), 0.10, 0.9, 1.0, (0, 0, 0, 0), True)]
            bstate = bctrl.step(
                robot_pos=pos, robot_quat_wxyz=quat, robot_yaw=yaw, horiz_spd=0.0,
                opp_pos=np.array([4.0, 0.0, 1.1], dtype=np.float32), has_los=False,
                mb_ref_q_mj=q_mj, bunkers=tuck_bunkers, dt=0.02,
            )

            # SONIC 29-DOF balance tracking
            angvel_b = data.qvel[3:6].astype(np.float32)
            grav_b = (Rb.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)).astype(np.float32)
            q_il_rel = (q_mj - default_q_29)[MUJOCO_TO_ISAACLAB]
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
            target_q_29 = act_il[ISAACLAB_TO_MUJOCO] * scale_29 + default_q_29
            arm_q_tgt = bstate.upper_q[3:17].astype(np.float32)

            for _ in range(10):
                qc = data.qpos[qadr]
                dqc = data.qvel[vadr]
                tau = np.clip(kp_29 * (target_q_29 - qc) - kd_29 * dqc, -eff_29, eff_29)
                tau[15:29] = np.clip(arm_kp * (arm_q_tgt - qc[15:29]) - arm_kd * dqc[15:29], -eff_29[15:29], eff_29[15:29])
                data.ctrl[act_ids] = tau
                # Drive G1+ 2-DOF gimbaling head smoothly via PD torques!
                data.ctrl[np_aid] = float(np.clip(35.0 * (head_pitch_cmd - data.qpos[np_qadr]) - 2.2 * data.qvel[np_vadr], -41.0, 41.0))
                data.ctrl[ny_aid] = float(np.clip(22.0 * (head_yaw_cmd - data.qpos[ny_qadr]) - 1.6 * data.qvel[ny_vadr], -13.4, 13.4))
                for jn in ALL_24_FINGER_JOINTS:
                    data.ctrl[finger_aids[jn]] = float(np.clip(2.4 * (float(dex_lib["tuck_canted_2h"][jn]) - data.qpos[finger_qadr[jn]]) - 0.14 * data.qvel[finger_vadr[jn]], -1.6, 1.6))
                mujoco.mj_step(model, data)
                max_cheat = max(max_cheat, float(np.abs(data.qfrc_applied).max()) + float(np.abs(data.xfrc_applied).max()))

            ny_deg = math.degrees(float(data.qpos[ny_qadr]))
            np_deg = math.degrees(float(data.qpos[np_qadr]))
            ymin, ymax = min(ymin, ny_deg), max(ymax, ny_deg)
            pmin, pmax = min(pmin, np_deg), max(pmax, np_deg)

            # Render 4 panels (2x2): Behind Cover | In Front of Cover | head_rgbd RGB+Crosshairs | head_rgbd Depth+Crosshairs
            cam_behind.lookat[:] = [float(pos[0]) + 0.35, float(pos[1]) + 0.05, 0.95]
            r_rgb.update_scene(data, camera=cam_behind)
            im_tl = Image.fromarray(r_rgb.render().copy())

            cam_front.lookat[:] = [bunkers[0][1] - 0.10, bunkers[0][2] - 0.15, 0.92]
            r_rgb.update_scene(data, camera=cam_front)
            im_tr = Image.fromarray(r_rgb.render().copy())

            r_rgb.update_scene(data, camera="head_rgbd")
            rgb_h = r_rgb.render().copy()
            r_dep.update_scene(data, camera="head_rgbd")
            dep_h = r_dep.render().copy()
            cvis, uc, vc, dc = detect_target_in_head_rgbd(rgb_h, dep_h)
            if cvis > 0.5:
                vis_cnt += 1

            # Center optical depth reading at crosshair (320, 180)
            center_d = float(dep_h[180, 320])
            im_bl = Image.fromarray(rgb_h)
            d_vis = np.clip((dep_h - 0.3) / 4.7, 0.0, 1.0)
            d_u8 = (255.0 * (1.0 - d_vis)).astype(np.uint8)
            im_br = Image.fromarray(np.stack([d_u8 // 2, d_u8, np.minimum(255, d_u8 + 40)], axis=-1))

            # Draw crisp center optical crosshairs + detected target lock reticle on BOTH RGB and Depth!
            for im_cam in (im_bl, im_br):
                dr = ImageDraw.Draw(im_cam)
                cx_p, cy_p = 320, 180
                dr.line((cx_p - 18, cy_p, cx_p - 5, cy_p), fill=(255, 255, 255), width=2)
                dr.line((cx_p + 5, cy_p, cx_p + 18, cy_p), fill=(255, 255, 255), width=2)
                dr.line((cx_p, cy_p - 18, cx_p, cy_p - 5), fill=(255, 255, 255), width=2)
                dr.line((cx_p, cy_p + 5, cx_p, cy_p + 18), fill=(255, 255, 255), width=2)
                if cvis > 0.5:
                    px, py = int((uc + 1.0) * 0.5 * 639), int((vc + 1.0) * 0.5 * 359)
                    dr.ellipse((px - 14, py - 14, px + 14, py + 14), outline=(60, 255, 120), width=3)
                    dr.line((px - 22, py, px + 22, py), fill=(60, 255, 120), width=2)
                    dr.line((px, py - 22, px, py + 22), fill=(60, 255, 120), width=2)

            ImageDraw.Draw(im_tl).text((10, 8), f"BEHIND COVER | {title}", fill=(245, 248, 250))
            ImageDraw.Draw(im_tl).text((10, 26), f"{phase_lbl} | head_yaw={ny_deg:+4.0f}deg pitch={np_deg:+4.0f}deg", fill=(255, 225, 120))
            ImageDraw.Draw(im_tr).text((10, 8), f"IN FRONT OF COVER | t={t:.1f}s z={pos[2]:.2f}m", fill=(245, 248, 250))
            ImageDraw.Draw(im_tr).text((10, 26), f"G1+ 31-DOF (no walking/aiming) | cheat={max_cheat:.1f}", fill=(180, 225, 255))
            vis_txt = f"TARGET LOCKED: u={uc:+.2f} v={vc:+.2f} d={dc*6.0:.2f}m" if cvis > 0.5 else "OCCLUDED / SCANNING"
            ImageDraw.Draw(im_bl).text((10, 8), f"HEAD CAMERA RGB | {vis_txt}", fill=(80, 255, 130) if cvis > 0.5 else (255, 175, 110))
            ImageDraw.Draw(im_br).text((10, 8), f"HEAD CAMERA DEPTH (D435i 87x58) | crosshair_d={center_d:.2f}m", fill=(230, 245, 255))

            frame = Image.new("RGB", (1280, 720))
            frame.paste(im_tl, (0, 0)); frame.paste(im_tr, (640, 0))
            frame.paste(im_bl, (0, 360)); frame.paste(im_br, (640, 360))
            arr = np.asarray(frame, dtype=np.uint8)
            ffmpeg.stdin.write(arr.tobytes())
            if step % max(1, n_steps // 4) == 0 and len(sb_frames) < 12:
                sb_frames.append(arr)

        print(f"{title:46s} | fell={fell} vis={100.0*vis_cnt/n_steps:4.1f}% yaw=[{ymin:+5.1f},{ymax:+5.1f}]deg pitch=[{pmin:+4.1f},{pmax:+4.1f}]deg cheat={max_cheat:.1f}")

    ffmpeg.stdin.close()
    ffmpeg.wait()
    if sb_frames:
        tw, th = 640, 360
        grid = Image.new("RGB", (tw * 3, th * 4), (16, 18, 22))
        for idx, fr in enumerate(sb_frames[:12]):
            grid.paste(Image.fromarray(fr).resize((tw, th), Image.Resampling.LANCZOS), ((idx % 3) * tw, (idx // 3) * th))
        grid.save(out_sb)
    print(f"\nSAVED MP4: {out_mp4}\nSAVED SB12: {out_sb}")


if __name__ == "__main__":
    run_showcase()
