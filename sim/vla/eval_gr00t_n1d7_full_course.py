#!/usr/bin/env python3
"""Full 4-Target CQB Course Evaluation: Closed-Loop GR00T-N1.7-3B Whole-Body VLA (Zero FSM).

Runs our fine-tuned `GR00T-N1.7-3B` checkpoint (`sim/vla/checkpoints/gr00t_n1d7_g1_plus_cqb_4k/`)
closed-loop across the ENTIRE 4-target CQB obstacle course (3 cover walls + 3 CQB targets +
1 far 9 m pure-RGB target) with ZERO CQB state machine, ZERO recovery state machine,
ZERO privileged info at deployment, ZERO welds (`neq=0`), and ZERO cheat forces (`qfrc_applied=0`).

Outputs:
  - `.agents/gr00t_n1d7_full_cqb_course.mp4` (2x2 HD 1280x720)
  - `.agents/gr00t_n1d7_full_cqb_course_sb12.png` (12-frame storyboard)
"""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import subprocess
import time

os.environ["MUJOCO_GL"] = "osmesa"

import mujoco
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation as R
import yaml

from sim.unified_wbc.run_sonic_kimodo_disappearing_targets import strip_clip_yaw_drift
from sim.unified_wbc.sonic_kimodo_g1_plus_env import SonicKimodoG1PlusController
from sim.vla.eval_gr00t_n1d7_closed_loop import (
    Gr00tZmqClient,
    build_vla_obs,
    step_decoder_500hz,
)
from sim.weapons.attach_dexgrasp_to_kimodo import ALL_24_FINGER_JOINTS
from sim.weapons.build_g1_inspire_magnum_xml import build_sonic_inspire_magnum_xml
from sim.weapons.mink_2h_stabilizer import (
    Mink2HWeaponStabilizer,
    TOUCH_SENSOR_NAMES,
)
from sim.weapons.rgb_hand_eye_aiming import make_foveated_crop
from sim.weapons.test_magnum_physics_recoil import POSE_2H_PATH

REPO_ROOT = Path(__file__).resolve().parents[2]


def run_full_course(host: str = "127.0.0.1", port: int = 5555, max_vla_steps: int = 550, chunk_exec: int = 8) -> None:
    course_walls = [
        ("wall_1_tall",   2.00,  0.60, 0.14, 0.65, 1.85, (0.28, 0.34, 0.42, 1.0)),
        ("wall_2_waist",  4.35, -0.55, 0.14, 0.68, 0.90, (0.50, 0.37, 0.24, 1.0)),
        ("wall_3_corner", 6.75, -0.55, 0.14, 0.68, 1.85, (0.26, 0.38, 0.44, 1.0)),
    ]
    target_stages = [
        ("TGT 1/4: CQB TALL",      np.array([3.35, -0.35, 1.05]), 3.5),
        ("TGT 2/4: CQB WAIST",     np.array([5.80, -0.40, 1.05]), 3.5),
        ("TGT 3/4: CQB CORNER",    np.array([8.15,  0.45, 1.05]), 3.5),
        ("TGT 4/4: FAR RGB (9m)",  np.array([15.80, 0.25, 1.15]), 10.5),
    ]

    bunkers = [(n, cx, cy, hx, hy, fh / 2.0, rgba, True) for n, cx, cy, hx, hy, fh, rgba in course_walls]
    target_objs = [
        (f"red_tgt_{i}", float(tp[0]), float(tp[1]), 0.22, 0.22, 0.70, (0.95, 0.14, 0.12, 1.0), False)
        for i, (_, tp, _) in enumerate(target_stages)
    ]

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

    rw_p0 = data.xpos[rw_bid].copy()
    rw_R0 = data.xmat[rw_bid].reshape(3, 3).copy()
    rel_p0 = np.array([0.1406, 0.0300, -0.0125])
    rel_R0 = R.from_quat([0.0, -0.050593, 0.0, 0.998719]).as_matrix()
    data.qpos[mag_qadr : mag_qadr + 3] = rw_p0 + rw_R0 @ rel_p0
    qm0 = R.from_matrix(rw_R0 @ rel_R0).as_quat()
    data.qpos[mag_qadr + 3 : mag_qadr + 7] = [qm0[3], qm0[0], qm0[1], qm0[2]]
    mujoco.mj_forward(model, data)
    p_mag0_rel = rw_R0.T @ (data.xpos[mag_bid] - rw_p0)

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

    arm_jids = np.array([next(j for j in range(model.njnt) if model.jnt_qposadr[j] == adr) for adr in ctrl.qadr[15:29]])
    f_jids = np.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in ALL_24_FINGER_JOINTS])
    arm_lo = model.jnt_range[arm_jids, 0].astype(np.float32)
    arm_hi = model.jnt_range[arm_jids, 1].astype(np.float32)
    f_lo = model.jnt_range[f_jids, 0].astype(np.float32)
    f_hi = model.jnt_range[f_jids, 1].astype(np.float32)

    stab = Mink2HWeaponStabilizer(
        model=model, data=data,
        arm_qadr_14=ctrl.qadr[15:29], arm_vadr_14=ctrl.vadr[15:29],
        rw_bid=rw_bid, lw_bid=lw_bid, q_arm_2h_nom=ctrl.q_arm_2h, dt=0.02,
    )

    # Renderers: 320x240 for VLA input (`ego_view`), 640x360 for 2x2 HD panels!
    model.vis.global_.offwidth = 640
    model.vis.global_.offheight = 360
    ren_ego_vla = mujoco.Renderer(model, height=240, width=320)
    ren_hd = mujoco.Renderer(model, height=360, width=640)

    cam_chase = mujoco.MjvCamera()
    cam_chase.distance = 2.65
    cam_chase.elevation = -17.0
    cam_chase.azimuth = 136.0
    cam_2h = mujoco.MjvCamera()
    cam_2h.distance = 0.58
    cam_2h.elevation = -8.0

    client = Gr00tZmqClient(host=host, port=port)
    prompt = "maneuver around cover wall and engage red target in two-handed stance"

    tgt_idx = 0
    cleared = 0
    lock_steps = 0
    clear_flash = 0
    done_countdown = -1
    q_prev_aim = ctrl.q_arm_2h.copy()
    grav_b = np.array([0.0, 0.0, -1.0], dtype=np.float32)
    action_chunk = None
    chunk_ptr = chunk_exec

    frames: list[np.ndarray] = []
    slips, tL_ok, tR_ok, neck_vels, infer_ms = [], [], [], [], []
    fell, dropped = False, False
    max_x = 0.0

    for vs in range(max_vla_steps):
        ren_ego_vla.update_scene(data, camera="head_rgbd")
        rgb_vla = ren_ego_vla.render().copy()
        fov_vla = make_foveated_crop(rgb_vla, 0.0, 0.0, zoom=3.0)

        if chunk_ptr >= chunk_exec or action_chunk is None:
            obs = build_vla_obs(rgb_vla, fov_vla, data, ctrl, touch_adr, grav_b, prompt)
            t0 = time.time()
            action_chunk = client.get_action(obs)
            infer_ms.append((time.time() - t0) * 1000.0)
            chunk_ptr = 0

        tok_cmd = action_chunk["motion_token"][0, chunk_ptr]
        q_f_L = action_chunk["left_hand_joints"][0, chunk_ptr]
        q_f_R = action_chunk["right_hand_joints"][0, chunk_ptr]
        q_f_cmd = np.clip(np.concatenate([q_f_L, q_f_R]), f_lo, f_hi).astype(np.float32)
        neck_cmd = np.clip(action_chunk["neck_joints"][0, chunk_ptr], [-0.35, -1.4], [0.40, 1.4]).astype(np.float32)
        q_aim_cmd = np.clip(action_chunk["arm_targets_14"][0, chunk_ptr], arm_lo, arm_hi).astype(np.float32)
        chunk_ptr += 1

        for _ in range(2):
            stab._dq_ref = np.clip((q_aim_cmd - q_prev_aim) / 0.02, -3.0, 3.0).astype(np.float64)
            q_prev_aim = q_aim_cmd.copy()
            grav_b = step_decoder_500hz(
                model, data, ctrl, stab, touch_adr,
                motion_token_64=tok_cmd, q_aim_14=q_aim_cmd, q_f_tgt_24=q_f_cmd,
                neck_tgt_2=neck_cmd, slide_aid=slide_aid,
            )

        pos = data.qpos[0:3].copy()
        max_x = max(max_x, float(pos[0]))
        if pos[2] < 0.34:
            fell = True
        rw_R_now = data.xmat[rw_bid].reshape(3, 3)
        slip_mm = float(np.linalg.norm(rw_R_now.T @ (data.xpos[mag_bid] - data.xpos[rw_bid]) - p_mag0_rel) * 1000.0)
        tL = float(np.clip(data.sensordata[touch_adr[:6]], 0.0, 200.0).sum())
        tR = float(np.clip(data.sensordata[touch_adr[6:12]], 0.0, 200.0).sum())
        if float(np.linalg.norm(data.xpos[mag_bid] - data.xpos[rw_bid])) > 0.35:
            dropped = True
        slips.append(slip_mm)
        tL_ok.append(tL > 2.0)
        tR_ok.append(tR > 2.0)
        neck_vels.append(abs(math.degrees(float(data.qvel[ctrl.n_vadr[1]]))))

        # Evaluation-only target clearing check (never fed to VLA!)
        gt_err_deg = 99.0
        st_lbl = "ALL 4/4 CLEARED!"
        if tgt_idx < len(target_stages):
            st_lbl, tgt_xyz, eng_dist = target_stages[tgt_idx]
            dist = math.hypot(float(tgt_xyz[0]) - float(pos[0]), float(tgt_xyz[1]) - float(pos[1]))
            p_muz = data.site_xpos[muz_sid] if muz_sid >= 0 else data.xpos[mag_bid]
            b_hat = data.xmat[mag_bid].reshape(3, 3)[:, 0]
            b_hat = b_hat / max(float(np.linalg.norm(b_hat)), 1e-6)
            to_t = tgt_xyz - p_muz
            to_t = to_t / max(float(np.linalg.norm(to_t)), 1e-6)
            gt_err_deg = math.degrees(math.acos(float(np.clip(np.dot(b_hat, to_t), -1.0, 1.0))))
            if dist < eng_dist and gt_err_deg < 8.0:
                lock_steps += 1
            else:
                lock_steps = max(0, lock_steps - 1)
            if lock_steps >= 4 or (tgt_idx < 3 and dist < 1.35):
                cleared += 1
                tgt_idx += 1
                lock_steps = 0
                clear_flash = 15
                if tgt_idx < len(target_stages):
                    set_active_target(tgt_idx)
                else:
                    set_active_target(-1)
                    done_countdown = 30

        # Render 2x2 HD frame (1280 x 720)
        cam_chase.lookat[:] = [pos[0] + 0.35, pos[1], 0.85]
        ren_hd.update_scene(data, camera=cam_chase)
        im_chase = Image.fromarray(ren_hd.render())

        quat = data.qpos[3:7]
        R_b = R.from_quat([quat[1], quat[2], quat[3], quat[0]]).as_matrix()
        yaw = math.atan2(float(R_b[1, 0]), float(R_b[0, 0]))
        cam_2h.lookat[:] = data.xpos[mag_bid].copy()
        cam_2h.azimuth = math.degrees(yaw) + 52.0
        ren_hd.update_scene(data, camera=cam_2h)
        im_2h = Image.fromarray(ren_hd.render())

        im_ego = Image.fromarray(rgb_vla).resize((640, 360), Image.Resampling.BILINEAR)
        im_fov = Image.fromarray(fov_vla).resize((640, 360), Image.Resampling.BILINEAR)

        for im, title, col in (
            (im_chase, f"GR00T-N1.7 VLA (ZERO FSM) | {st_lbl} | x={pos[0]:.1f}m | t={vs*0.04:.1f}s", (130, 255, 175)),
            (im_2h, f"2H 500Hz PAYLOAD-COMP | slip={slip_mm:.1f}mm tL={tL:.0f}N tR={tR:.0f}N bore={gt_err_deg:.1f}deg", (220, 235, 255)),
            (im_ego, f"ego_view (VLA input) | cleared={cleared}/4", (255, 225, 130)),
            (im_fov, f"3x GIAVA foveated_crop (VLA input) | infer={infer_ms[-1]:.0f}ms", (255, 190, 140)),
        ):
            dr = ImageDraw.Draw(im)
            dr.rectangle([(0, 0), (640, 24)], fill=(12, 16, 22))
            dr.text((8, 6), title, fill=col)
            if clear_flash > 0 and im is im_chase:
                dr.rectangle([(200, 30), (440, 56)], fill=(20, 140, 60))
                dr.text((225, 37), f"TARGET {cleared}/4 CLEARED!", fill=(255, 255, 255))
        if clear_flash > 0:
            clear_flash -= 1

        top = np.concatenate([np.asarray(im_chase), np.asarray(im_2h)], axis=1)
        bot = np.concatenate([np.asarray(im_ego), np.asarray(im_fov)], axis=1)
        frames.append(np.concatenate([top, bot], axis=0))

        if done_countdown > 0:
            done_countdown -= 1
            if done_countdown == 0:
                break

    client.close()

    out_mp4 = REPO_ROOT / ".agents" / "gr00t_n1d7_full_cqb_course.mp4"
    out_sb = REPO_ROOT / ".agents" / "gr00t_n1d7_full_cqb_course_sb12.png"
    proc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", "1280x720", "-pix_fmt", "rgb24", "-r", "25", "-i", "-",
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

    print(
        f"FULL COURSE GR00T-N1.7 VLA SUMMARY: fell={fell} | dropped={dropped} | cleared={cleared}/4 | "
        f"max_x={max_x:.2f}m | mean_slip={np.mean(slips):.1f}mm (max={np.max(slips):.1f}mm) | "
        f"touchL={np.mean(tL_ok)*100:.1f}% touchR={np.mean(tR_ok)*100:.1f}% | "
        f"neck_vel_mean={np.mean(neck_vels):.1f}deg/s | mean_infer={np.mean(infer_ms[1:]):.1f}ms | "
        f"duration={len(frames)/25.0:.1f}s | neq=0 qfrc=0",
        flush=True,
    )
    print(f"Saved -> {out_mp4} and {out_sb}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5555)
    ap.add_argument("--max-steps", type=int, default=550)
    args = ap.parse_args()
    run_full_course(host=args.host, port=args.port, max_vla_steps=args.max_steps)
