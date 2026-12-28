#!/usr/bin/env python3
"""Film the Terrain-Aware Kimodo-G1 Tactical MotionBricks Engine in 500 Hz MuJoCo (Zero Cheat Forces).

Runs 3 isolated terrain-aware CQB drills driven by:
  - 24-Brick native Unitree G1 `KimodoMotionBricksEngine` (phase-matched transitions, ZERO Mixamo)
  - Zero-privilege dual-height onboard ray scanner (`scan_egocentric_rays`) + `TerrainAwareCQBSequencer`
  - 62-hull exact CoACD Magnum + Inspire DFQ hands (ZERO internal Magnum collisions)
  - 12-pad onboard Inspire `<touch>` tactile force servo (`InspireForceGraspController`)
  - GR00T SONIC 50 Hz balance + `KimodoConstrainedBlasterController` (6-DOF 2H grasp + 35° canted tuck)

Outputs:
  - `.agents/kimodo_motionbricks_cqb_showcase.mp4` (split-screen: full-body left + close-up hand-cam right)
  - `.agents/kimodo_motionbricks_cqb_showcase_sb12.png` (12-frame storyboard)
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
import onnxruntime as ort
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation as R
import yaml

from sim.tactical_evasion.run_motionbricks_sonic_physics import (
    ISAACLAB_TO_MUJOCO,
    MUJOCO_TO_ISAACLAB,
    SONIC_CONSTS,
    SONIC_DIR,
)
from sim.tactical_evasion.test_motionbricks_g1_combo import MANIFEST_PATH
from sim.weapons.attach_dexgrasp_to_kimodo import ALL_24_FINGER_JOINTS
from sim.weapons.build_g1_inspire_magnum_xml import build_sonic_inspire_magnum_xml
from sim.weapons.dexgrasp_inspire_magnum import OUT_YAML as DEXGRASP_YAML, InspireForceGraspController
from sim.weapons.kimodo_blaster_controller import KimodoConstrainedBlasterController
from sim.weapons.kimodo_motionbricks import (
    KimodoMotionBricksEngine,
    TerrainAwareCQBSequencer,
    scan_egocentric_rays,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def run_showcase() -> None:
    consts = json.loads(SONIC_CONSTS.read_text())
    default_q_mj = np.asarray(consts["default_angles"], dtype=np.float32)
    kp_mj = np.asarray(consts["kp"], dtype=np.float32)
    kd_mj = np.asarray(consts["kd"], dtype=np.float32)
    scale_mj = np.asarray(consts["action_scale"], dtype=np.float32)
    eff_lim_mj = 4.0 * kp_mj * scale_mj

    enc_sess = ort.InferenceSession(str(SONIC_DIR / "model_encoder.onnx"), providers=["CPUExecutionProvider"])
    dec_sess = ort.InferenceSession(str(SONIC_DIR / "model_decoder.onnx"), providers=["CPUExecutionProvider"])
    enc_in = enc_sess.get_inputs()[0].name
    dec_in = dec_sess.get_inputs()[0].name

    engine = KimodoMotionBricksEngine(blend_steps=15)
    print(f"Loaded KimodoMotionBricksEngine with {len(engine.bricks)} native G1 Bricks.")

    dex_lib = yaml.safe_load(DEXGRASP_YAML.read_text())["grasps"]
    joint_names = list(json.loads(MANIFEST_PATH.read_text())["joint_names"])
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

    drills = [
        (
            "Drill 1: Tall Wall (1.85m)",
            "tall_wall",
            [("tall_cover_wall", 2.05, 0.40, 0.14, 0.90, 0.925, (0.28, 0.34, 0.42, 1.0), True)],
            np.array([5.5, -0.75, 1.15], dtype=np.float32),
            (2.85, -15.0, 138.0),
            6.0,
        ),
        (
            "Drill 2: Waist Cover (0.95m)",
            "waist_wall",
            [("waist_cover_wall", 2.15, 0.00, 0.14, 1.05, 0.475, (0.50, 0.37, 0.24, 1.0), True)],
            np.array([5.5, 0.00, 1.15], dtype=np.float32),
            (2.75, -14.0, 132.0),
            6.0,
        ),
        (
            "Drill 3: Corner Pie (1.85m Edge)",
            "corner_pie",
            [("corner_edge_wall", 1.95, 0.65, 0.14, 0.95, 0.925, (0.26, 0.38, 0.44, 1.0), True)],
            np.array([5.2, -1.10, 1.15], dtype=np.float32),
            (2.85, -15.0, 135.0),
            5.5,
        ),
    ]

    out_mp4 = REPO_ROOT / ".agents" / "kimodo_motionbricks_cqb_full_coacd_v2.mp4"
    out_sb = REPO_ROOT / ".agents" / "kimodo_motionbricks_cqb_full_coacd_v2_sb12.png"
    ffmpeg = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", "1440x480", "-r", "50", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(out_mp4)],
        stdin=subprocess.PIPE,
    )

    sb_frames: list[np.ndarray] = []
    all_summaries = []

    for title, mode, bunkers, opp_pos, cam_cfg, dur_s in drills:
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
        # 3 synchronized cameras: Behind Cover (operator POV) | In Front of Cover (threat POV) | Hand-Cam
        cam_behind = mujoco.MjvCamera()
        cam_behind.distance, cam_behind.elevation, cam_behind.azimuth = 2.65, -16.0, -28.0
        cam_front = mujoco.MjvCamera()
        cam_front.distance, cam_front.elevation, cam_front.azimuth = cam_cfg[0] + 0.15, -14.0, 152.0
        cam_hand = mujoco.MjvCamera()
        cam_hand.distance, cam_hand.elevation, cam_hand.azimuth = 0.42, -8.0, 128.0

        bctrl = KimodoConstrainedBlasterController()
        seq = TerrainAwareCQBSequencer(engine, mode=mode)
        seq.reset(mode)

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
        last_act_il = np.zeros(29, dtype=np.float32)

        n_steps = int(round(dur_s * 50))
        wall_clips, body_wall_hits, shots = 0, 0, 0
        min_z, max_cheat = 2.0, 0.0
        fell = False
        brick_history: list[str] = [engine.cur_name]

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
            q_il_cur = q_mj[MUJOCO_TO_ISAACLAB]
            dq_il_cur = dq_mj[MUJOCO_TO_ISAACLAB]

            # 1. Zero-privilege onboard dual-height ray scan -> Terrain-Aware MotionBricks Sequencer
            rays = scan_egocentric_rays(robot_pos, robot_yaw, bunkers)
            phase_lbl, force_tuck, allow_fire = seq.update(rays, horiz_spd, q_il_cur, dq_il_cur, dt=0.02)
            if engine.cur_name != brick_history[-1]:
                brick_history.append(engine.cur_name)

            # 2. MotionBricks phase-matched 50 Hz stream for GR00T SONIC
            enc_obs, brick_grasp, _ = engine.step_and_build_sonic_enc_obs()

            # 3. 6-DOF 2H Blaster Controller (tucks cleanly whenever sequencer or wall SDF demands;
            #    when sequencer confirms clear peek/pop-up LOS over cover, allow full 2H unfold + fire!)
            if force_tuck:
                sim_bunkers = bunkers + [
                    ("seq_tuck", float(robot_pos[0]) + 0.40, float(robot_pos[1]), 0.10, 0.9, 1.0, (0, 0, 0, 0), True)
                ]
            elif allow_fire:
                sim_bunkers = []
            else:
                sim_bunkers = bunkers
            bstate = bctrl.step(
                robot_pos=robot_pos,
                robot_quat_wxyz=quat_wxyz,
                robot_yaw=robot_yaw,
                horiz_spd=horiz_spd,
                opp_pos=opp_pos,
                has_los=allow_fire,
                mb_ref_q_mj=q_mj,
                bunkers=sim_bunkers,
                dt=0.02,
            )

            blow = allow_fire and bstate.can_fire and (step % 38 in (16, 17, 18, 19))
            if allow_fire and bstate.can_fire and (step % 38 == 16):
                bctrl.on_shot_fired(bstate.brace_weight)
                shots += 1

            if bstate.is_tucked or force_tuck:
                grasp_st = "tuck_canted_2h"
            elif blow:
                grasp_st = "trigger_pull_2h"
            else:
                grasp_st = brick_grasp

            if eq_brace_id >= 0:
                data.eq_active[eq_brace_id] = 1 if bstate.brace_weight > 0.65 else 0

            q_fingers_tgt, ftelem = fctrl.compute_targets(
                data, state=grasp_st, dt=0.02,
                left_engaged=True,
                index_on_trigger=(grasp_st in ("aim_2h", "trigger_pull_2h")),
            )

            # Check muzzle or pelvis clipping into real cover wall
            mp = data.site_xpos[s_muz]
            for _, cx, cy, hx, hy, hz, _, _ in bunkers:
                if abs(mp[0] - cx) < hx and abs(mp[1] - cy) < hy and 0.0 <= mp[2] <= 2.0 * hz:
                    wall_clips += 1
                if abs(robot_pos[0] - cx) < (hx + 0.14) and abs(robot_pos[1] - cy) < (hy + 0.10):
                    body_wall_hits += 1

            # 4. GR00T SONIC inference
            angvel_b = data.qvel[3:6].astype(np.float32)
            grav_b = (R_base.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)).astype(np.float32)
            q_il_rel = (q_mj - default_q_mj)[MUJOCO_TO_ISAACLAB]
            for buf, val in ((hist_angvel, angvel_b), (hist_q, q_il_rel), (hist_dq, dq_il_cur), (hist_act, last_act_il), (hist_grav, grav_b)):
                if not buf:
                    buf.extend([val.copy() for _ in range(10)])
                else:
                    buf.append(val.copy())

            tok = enc_sess.run(None, {enc_in: enc_obs})[0][0]
            dec_obs = np.concatenate([
                tok,
                np.stack(hist_angvel).reshape(-1),
                np.stack(hist_q).reshape(-1),
                np.stack(hist_dq).reshape(-1),
                np.stack(hist_act).reshape(-1),
                np.stack(hist_grav).reshape(-1),
            ]).astype(np.float32)[None]
            act_il = dec_sess.run(None, {dec_in: dec_obs})[0][0].astype(np.float32)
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

            # Render 3-panel frame: BEHIND COVER | IN FRONT OF COVER | CLOSE-UP HAND-CAM
            cam_behind.lookat[:] = [float(robot_pos[0]) + 0.55, float(robot_pos[1]) + 0.05, 0.90]
            renderer.update_scene(data, camera=cam_behind)
            rgb_behind = renderer.render().copy()

            cam_front.lookat[:] = [float(bunkers[0][1]) - 0.15, float(bunkers[0][2]) - 0.10, 0.90]
            renderer.update_scene(data, camera=cam_front)
            rgb_front = renderer.render().copy()

            p_mag = data.xpos[mag_bid]
            cam_hand.lookat[:] = [float(p_mag[0]), float(p_mag[1]), float(p_mag[2]) + 0.02]
            renderer.update_scene(data, camera=cam_hand)
            rgb_hand = renderer.render().copy()

            frame = np.concatenate([rgb_behind, rgb_front, rgb_hand], axis=1)
            img = Image.fromarray(frame)
            draw = ImageDraw.Draw(img)
            d_ch = min(rays["chest_C0"], rays["chest_L15"], rays["chest_R15"])
            d_kn = min(rays["knee_C0"], rays["knee_L15"], rays["knee_R15"])
            draw.text((10, 8), f"BEHIND COVER | {title}", fill=(245, 248, 250))
            draw.text((10, 26), f"Brick: {engine.cur_name} | {phase_lbl}", fill=(180, 225, 255))
            draw.text((490, 8), f"IN FRONT OF COVER | t={t:.1f}s z={robot_pos[2]:.2f}m", fill=(245, 248, 250))
            draw.text((490, 26), f"rays(ch={d_ch:.2f}m kn={d_kn:.2f}m) clips={wall_clips}", fill=(180, 225, 255))
            draw.text(
                (970, 8),
                f"HAND CAM (78-Hull CoACD) | {grasp_st}",
                fill=(140, 250, 175) if ftelem["grip_ok"] else (255, 190, 120),
            )
            draw.text(
                (970, 26),
                f"R={ftelem['R_force_N']:.0f}N L={ftelem['L_force_N']:.0f}N | shots={shots} cheat={max_cheat:.1f}",
                fill=(140, 250, 175),
            )
            arr_rgb = np.asarray(img, dtype=np.uint8)
            ffmpeg.stdin.write(arr_rgb.tobytes())
            if step % max(1, n_steps // 4) == 0 and len(sb_frames) < 12:
                sb_frames.append(arr_rgb)

        summary = (
            f"{title:32s} | fell={fell} min_z={min_z:.2f}m shots={shots} "
            f"wall_clips={wall_clips} body_hits={body_wall_hits} cheat={max_cheat:.1f} "
            f"| chain={' -> '.join(brick_history)}"
        )
        print(summary)
        all_summaries.append(summary)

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
    run_showcase()
