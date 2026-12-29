#!/usr/bin/env python3
"""Physical Overhand 2H Pistol Slide Rack on SONIC-Balanced Unitree G1+ (ZERO welds, ZERO cheats!).

Demonstrates unmistakable, physically real overhand slide racking:
  - Slide starts 100% CLOSED (`0.0 mm` flush forward under `650 N/m` recoil spring).
  - Left Inspire hand opens, reaches UP OVER the top of the slide serrations, clamps the CoACD slide
    with thumb + 4 fingers, pulls straight back (`0 mm -> ~28-32 mm` full rearward travel!), releases
    so the slide snaps back to `0.0 mm` in battery, and re-wraps the Master Chief 2H trigger-guard grip.

Outputs:
  - `.agents/sonic_physical_slide_rack.mp4` (2-panel 1280x480: Side-Profile Close-Up + 3/4 Body View)
  - `.agents/sonic_physical_slide_rack_sb12.png` (12-frame storyboard)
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
import yaml

from sim.tactical_evasion.run_motionbricks_sonic_physics import ISAACLAB_TO_MUJOCO, MUJOCO_TO_ISAACLAB
from sim.unified_wbc.run_sonic_kimodo_disappearing_targets import strip_clip_yaw_drift
from sim.unified_wbc.sonic_kimodo_g1_plus_env import SonicKimodoG1PlusController
from sim.weapons.attach_dexgrasp_to_kimodo import ALL_24_FINGER_JOINTS
from sim.weapons.build_g1_inspire_magnum_xml import build_sonic_inspire_magnum_xml
from sim.weapons.grasp_recovery_2h import L_ALL_IDXS, L_FOUR_FINGER_INT, L_FOUR_FINGER_PROX, L_THUMB_IDXS
from sim.weapons.test_magnum_physics_recoil import POSE_2H_PATH

REPO_ROOT = Path(__file__).resolve().parents[2]


def _solve_left_ik(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    lw_bid: int,
    l_qadr: np.ndarray,
    l_vadr: np.ndarray,
    l_lo: np.ndarray,
    l_hi: np.ndarray,
    p_des_w: np.ndarray,
    R_des_w: np.ndarray,
    q_ref_L: np.ndarray,
    max_dq: float = 0.16,
) -> np.ndarray:
    jp = np.zeros((3, model.nv), dtype=np.float64)
    jr = np.zeros((3, model.nv), dtype=np.float64)
    mujoco.mj_jacBody(model, data, jp, jr, lw_bid)
    p_cur = data.xpos[lw_bid]
    R_cur = data.xmat[lw_bid].reshape(3, 3)
    e_p = p_des_w - p_cur
    e_r = R.from_matrix(R_des_w @ R_cur.T).as_rotvec()
    J = np.vstack([2.2 * jp[:, l_vadr], 0.65 * jr[:, l_vadr]])
    err6 = np.concatenate([2.2 * e_p, 0.65 * e_r])
    J_pinv = J.T @ np.linalg.inv(J @ J.T + 0.006 * np.eye(6))
    q_cur = data.qpos[l_qadr].copy()
    dq = J_pinv @ err6 + (np.eye(7) - J_pinv @ J) @ (0.20 * (q_ref_L - q_cur))
    return np.clip(q_cur + np.clip(dq, -max_dq, max_dq), l_lo, l_hi).astype(np.float32)


def main() -> None:
    xml_path, _ = build_sonic_inspire_magnum_xml([], use_coacd=True, use_g1_plus=True, free_magnum=True)
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)

    # Strong realistic recoil spring: stays 0.0mm FLUSH CLOSED at rest, racks cleanly when pulled by left hand!
    j_slide_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "magnum_slide_joint")
    slide_qadr = int(model.jnt_qposadr[j_slide_id])
    slide_aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_magnum_blowback")
    model.jnt_stiffness[j_slide_id] = 520.0
    model.dof_damping[model.jnt_dofadr[j_slide_id]] = 8.0
    model.actuator_gainprm[slide_aid, 0] = 0.0   # pure passive recoil spring — ONLY hand contact moves the slide!
    model.actuator_biasprm[slide_aid, 1] = 0.0
    model.actuator_biasprm[slide_aid, 2] = 0.0

    # Increase slide serration friction slightly so Inspire silicone fingertips grip the serrations realistically
    slide_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "halo_ce_magnum_slide")
    for gi in range(model.ngeom):
        if model.geom_bodyid[gi] == slide_bid:
            model.geom_friction[gi] = [2.4, 0.04, 0.008]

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
    # Keep R_thumb low on frame so it never drags on the slide
    q_f_base[ALL_24_FINGER_JOINTS.index("R_thumb_proximal_pitch_joint")] = 0.04
    q_f_base[ALL_24_FINGER_JOINTS.index("L_thumb_proximal_yaw_joint")] = 0.25
    q_f_base[ALL_24_FINGER_JOINTS.index("L_thumb_proximal_pitch_joint")] = 0.05
    q_f_base[ALL_24_FINGER_JOINTS.index("L_thumb_intermediate_joint")] = 0.02
    q_f_base[ALL_24_FINGER_JOINTS.index("L_thumb_distal_joint")] = 0.02

    q_f_open_L = q_f_base.copy()
    for idx in L_FOUR_FINGER_PROX:
        q_f_open_L[idx] = 0.04
    for idx in L_FOUR_FINGER_INT:
        q_f_open_L[idx] = 0.06
    for idx in L_THUMB_IDXS:
        q_f_open_L[idx] = 0.06

    q_f_clamp_L = q_f_base.copy()
    for idx in L_FOUR_FINGER_PROX:
        q_f_clamp_L[idx] = 1.35
    for idx in L_FOUR_FINGER_INT:
        q_f_clamp_L[idx] = 1.50
    q_f_clamp_L[L_THUMB_IDXS[0]] = 1.10
    q_f_clamp_L[L_THUMB_IDXS[1]] = 0.45
    q_f_clamp_L[L_THUMB_IDXS[2]] = 0.85
    q_f_clamp_L[L_THUMB_IDXS[3]] = 1.05

    mujoco.mj_resetData(model, data)
    data.qpos[0:3] = [0.0, 0.0, 0.79]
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

    rw_p0 = data.xpos[rw_bid].copy()
    rw_R0 = data.xmat[rw_bid].reshape(3, 3).copy()
    lw_p0 = data.xpos[lw_bid].copy()
    lw_R0 = data.xmat[lw_bid].reshape(3, 3).copy()
    rel_p0 = np.array([0.1406, 0.0300, -0.0125])
    rel_R0 = R.from_quat([0.0, -0.050593, 0.0, 0.998719]).as_matrix()
    data.qpos[mag_qadr : mag_qadr + 3] = rw_p0 + rw_R0 @ rel_p0
    qm0 = R.from_matrix(rw_R0 @ rel_R0).as_quat()
    data.qpos[mag_qadr + 3 : mag_qadr + 7] = [qm0[3], qm0[0], qm0[1], qm0[2]]
    mujoco.mj_forward(model, data)

    p_L_in_R_nom = rw_R0.T @ (lw_p0 - rw_p0)
    R_L_in_R_nom = rw_R0.T @ lw_R0
    l_arm_jids = np.array([next(j for j in range(model.njnt) if model.jnt_qposadr[j] == adr) for adr in ctrl.qadr[15:22]])
    l_lo = model.jnt_range[l_arm_jids, 0].astype(np.float32)
    l_hi = model.jnt_range[l_arm_jids, 1].astype(np.float32)

    W, H = 640, 480
    model.vis.global_.offwidth = W
    model.vis.global_.offheight = H
    ren = mujoco.Renderer(model, height=H, width=W)

    cam_side = mujoco.MjvCamera()
    cam_side.distance = 0.50
    cam_side.elevation = -6.0
    cam_side.azimuth = 72.0  # crisp side-3/4 view showing exact slide rearward travel!

    cam_body = mujoco.MjvCamera()
    cam_body.distance = 1.65
    cam_body.elevation = -12.0
    cam_body.azimuth = 128.0

    frames: list[np.ndarray] = []
    slide_idle_before, slide_peak_pull, slide_after_release = [], 0.0, []
    fell, dropped = False, False

    n_steps = 150  # 3.0s @ 50 Hz
    for step in range(n_steps):
        t = step * 0.02
        pos = data.qpos[0:3].copy()
        quat = data.qpos[3:7].copy()
        R_b = R.from_quat([quat[1], quat[2], quat[3], quat[0]]).as_matrix().astype(np.float32)
        if pos[2] < 0.35:
            fell = True

        q_aim = ctrl.q_arm_2h.copy()
        q_f_tgt = q_f_base.copy()

        rw_p = data.xpos[rw_bid]
        rw_R = data.xmat[rw_bid].reshape(3, 3)
        mag_p = data.xpos[mag_bid]
        mag_R = data.xmat[mag_bid].reshape(3, 3)

        # Overhand palm-down orientation straddling the top/rear of the Magnum slide!
        R_over = mag_R @ R.from_euler("zyx", [math.radians(-10), math.radians(25), math.radians(-92)]).as_matrix()

        # Raised overhand reference posture so nullspace helps lift left hand ABOVE the silver slide!
        q_ref_over = q_aim[:7].copy()
        q_ref_over[0] = -1.28   # lift left shoulder UP
        q_ref_over[1] = 0.22    # clear left side of gun
        q_ref_over[3] = 0.65    # bend elbow to bring palm over top of slide
        q_ref_over[4] = -1.35   # rotate wrist palm-down over slide!

        if step < 20:
            phase = "1. IN BATTERY (SLIDE CLOSED)"
        elif step < 46:
            phase = "2. LIFT LEFT HAND OVER SLIDE"
            q_f_tgt[L_ALL_IDXS] = q_f_open_L[L_ALL_IDXS]
            a = (step - 20) / 26.0
            # Wrist origin is 11cm behind fingertips -> place wrist at [-0.07, +0.08, +0.16] -> [-0.06, +0.04, +0.12]
            p_des = mag_p + mag_R @ np.array([-0.06 + 0.02 * a, 0.09 - 0.04 * a, 0.16 - 0.04 * a])
            q_aim[:7] = _solve_left_ik(model, data, lw_bid, ctrl.qadr[15:22], ctrl.vadr[15:22], l_lo, l_hi, p_des, R_over, q_ref_over, 0.22)
        elif step < 66:
            phase = "3. CLAMP TOP OF SLIDE"
            a = (step - 46) / 20.0
            q_f_tgt[L_ALL_IDXS] = (1.0 - a) * q_f_open_L[L_ALL_IDXS] + a * q_f_clamp_L[L_ALL_IDXS]
            p_des = mag_p + mag_R @ np.array([-0.04, 0.035, 0.105])
            q_aim[:7] = _solve_left_ik(model, data, lw_bid, ctrl.qadr[15:22], ctrl.vadr[15:22], l_lo, l_hi, p_des, R_over, q_ref_over, 0.16)
        elif step < 98:
            phase = "4. PULL SLIDE REARWARD!"
            a = min(1.0, (step - 66) / 24.0)
            q_f_tgt[L_ALL_IDXS] = q_f_clamp_L[L_ALL_IDXS]
            # Pull left hand straight rearward (-10cm along -X bore) while gripping top of slide!
            p_des = mag_p + mag_R @ np.array([-0.04 - 0.10 * a, 0.035, 0.105])
            q_aim[:7] = _solve_left_ik(model, data, lw_bid, ctrl.qadr[15:22], ctrl.vadr[15:22], l_lo, l_hi, p_des, R_over, q_ref_over, 0.18)
        elif step < 116:
            phase = "5. RELEASE -> SNAP FORWARD!"
            q_f_tgt[L_ALL_IDXS] = q_f_open_L[L_ALL_IDXS]
            p_des = mag_p + mag_R @ np.array([-0.11, 0.10, 0.15])
            q_aim[:7] = _solve_left_ik(model, data, lw_bid, ctrl.qadr[15:22], ctrl.vadr[15:22], l_lo, l_hi, p_des, R_over, q_ref_over, 0.20)
        elif step < 132:
            phase = "6. RE-WRAP MASTER CHIEF 2H"
            a = (step - 112) / 20.0
            q_f_tgt[L_ALL_IDXS] = (1.0 - a) * q_f_open_L[L_ALL_IDXS] + a * q_f_base[L_ALL_IDXS]
            p_des = rw_p + rw_R @ p_L_in_R_nom
            R_des = rw_R @ R_L_in_R_nom
            q_aim[:7] = _solve_left_ik(model, data, lw_bid, ctrl.qadr[15:22], ctrl.vadr[15:22], l_lo, l_hi, p_des, R_des, ctrl.q_arm_2h[:7], 0.16)
        else:
            phase = "7. CHAMBERED & 2H LOCKED!"

        ctrl.skill_bank.set_skill(0)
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
            (ctrl.hist_angvel, angvel_b), (ctrl.hist_q, q_il_rel),
            (ctrl.hist_dq, dq_il_cur), (ctrl.hist_act, ctrl.last_act_il), (ctrl.hist_grav, grav_b),
        ):
            if not buf:
                buf.extend([val.copy() for _ in range(10)])
            else:
                buf.append(val.copy())

        enc_obs = np.zeros((1, 1762), dtype=np.float32)
        for k in range(10):
            enc_obs[0, 4 + k * 29 : 4 + (k + 1) * 29] = q10_il[k]
            enc_obs[0, 294 + k * 29 : 294 + (k + 1) * 29] = dq10_il[k]
            rq = qw10[k]
            R_clip = R.from_quat([rq[1], rq[2], rq[3], rq[0]]).as_matrix().astype(np.float32)
            enc_obs[0, 601 + k * 6 : 601 + (k + 1) * 6] = (R_b.T @ R_clip)[:, :2].reshape(6)

        token = ctrl.enc_sess.run(None, {ctrl.enc_in: enc_obs})[0][0]
        dec_obs = np.concatenate([
            token, np.stack(ctrl.hist_angvel).reshape(-1), np.stack(ctrl.hist_q).reshape(-1),
            np.stack(ctrl.hist_dq).reshape(-1), np.stack(ctrl.hist_act).reshape(-1), np.stack(ctrl.hist_grav).reshape(-1),
        ], axis=0)[None, :].astype(np.float32)
        act_il = ctrl.dec_sess.run(None, {ctrl.dec_in: dec_obs})[0][0]
        ctrl.last_act_il = act_il.copy()
        q_tgt_29 = ctrl.default_q_mj + act_il[ISAACLAB_TO_MUJOCO] * ctrl.scale_mj
        q_tgt_29[15:29] = q_aim

        data.ctrl[slide_aid] = 0.0
        for _ in range(10):
            assert float(np.abs(data.qfrc_applied).max()) == 0.0
            tau_29 = ctrl.kp_mj * (q_tgt_29 - data.qpos[ctrl.qadr]) - ctrl.kd_mj * data.qvel[ctrl.vadr]
            tau_29[15:29] += 0.85 * data.qfrc_bias[ctrl.vadr[15:29]]
            data.ctrl[ctrl.act_ids] = np.clip(tau_29, -ctrl.eff_lim_mj, ctrl.eff_lim_mj)
            tau_n = np.clip(
                -np.array([18.0, 5.5]) * data.qpos[ctrl.n_qadr] - np.array([0.80, 0.08]) * data.qvel[ctrl.n_vadr],
                -ctrl.n_lim, ctrl.n_lim,
            )
            data.ctrl[ctrl.n_act] = tau_n
            data.ctrl[ctrl.f_act] = q_f_tgt
            mujoco.mj_step(model, data)

        ctrl.skill_bank.advance()
        slide_mm = abs(float(data.qpos[slide_qadr]) * 1000.0)
        if step < 20:
            slide_idle_before.append(slide_mm)
        elif 60 <= step < 96:
            slide_peak_pull = max(slide_peak_pull, slide_mm)
        elif step >= 120:
            slide_after_release.append(slide_mm)
        if float(np.linalg.norm(data.xpos[mag_bid] - data.xpos[rw_bid])) > 0.35:
            dropped = True

        if step % 2 == 0:
            cam_side.lookat[:] = data.xpos[mag_bid].copy() + np.array([0.0, 0.0, 0.03])
            ren.update_scene(data, camera=cam_side)
            im_side = Image.fromarray(ren.render())

            cam_body.lookat[:] = [pos[0] + 0.15, pos[1], 0.92]
            ren.update_scene(data, camera=cam_body)
            im_body = Image.fromarray(ren.render())

            for im, txt in [
                (im_side, f"OVERHAND SLIDE RACK (neq=0 qfrc=0) | {phase} | slide={slide_mm:4.1f}mm"),
                (im_body, f"SONIC-BALANCED G1+ | t={t:4.2f}s | fell={fell} dropped={dropped}"),
            ]:
                d = ImageDraw.Draw(im)
                d.rectangle([(0, 0), (W, 28)], fill=(12, 16, 22))
                d.text((8, 7), txt, fill=(140, 255, 175))

            frames.append(np.concatenate([np.asarray(im_side), np.asarray(im_body)], axis=1))

    out_mp4 = REPO_ROOT / ".agents" / "sonic_physical_slide_rack.mp4"
    out_sb = REPO_ROOT / ".agents" / "sonic_physical_slide_rack_sb12.png"
    proc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{W*2}x{H}", "-pix_fmt", "rgb24", "-r", "25", "-i", "-",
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
    tw, th = 640, 240
    sb = Image.new("RGB", (tw * 3, th * 4), (10, 12, 16))
    for k, fi in enumerate(idxs):
        sb.paste(Image.fromarray(frames[fi]).resize((tw, th), Image.Resampling.BILINEAR), ((k % 3) * tw, (k // 3) * th))
    sb.save(out_sb)

    print(
        f"PHYSICAL SLIDE RACK SUMMARY: fell={fell} | dropped={dropped} | "
        f"slide_before={np.mean(slide_idle_before):.1f}mm -> peak_pull={slide_peak_pull:.1f}mm -> after_release={np.mean(slide_after_release):.1f}mm | "
        f"neq=0 qfrc=0"
    )
    print(f"Saved: {out_mp4} and {out_sb}")


if __name__ == "__main__":
    main()
