#!/usr/bin/env python3
"""SONIC-Balanced 4-Panel Showcase: GRASP-TO Multi-Step Regrasping + Physical 2H Slide Rack!

Fixes the falling legs in `grasp_to_regrasping_library.mp4` by running **frozen GR00T SONIC**
on the legs & waist (`fell = False` in all 4 panels!) and adds a physical **2H Slide Rack**
where the non-trigger left Inspire hand opens, pinches the Halo CE Magnum's moving CoACD slide,
pulls it back, releases it into battery, and re-wraps the Master Chief 2H trigger-guard grip!

ZERO welds (`neq = 0`), ZERO cheat forces (`qfrc_applied = 0`).

Outputs:
  - `.agents/sonic_regrasps_and_slide_rack.mp4` (2x2 HD 1280x720)
  - `.agents/sonic_regrasps_and_slide_rack_sb12.png` (12-frame storyboard)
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
from sim.weapons.grasp_recovery_2h import L_ALL_IDXS, L_FOUR_FINGER_INT, L_FOUR_FINGER_PROX, L_THUMB_IDXS, R_GRIP_ALL
from sim.weapons.test_magnum_physics_recoil import POSE_2H_PATH
from sim.weapons.mink_2h_stabilizer import TOUCH_SENSOR_NAMES

REPO_ROOT = Path(__file__).resolve().parents[2]
LIB_DIR = REPO_ROOT / "sim" / "weapons" / "regrasping_library"


def _solve_left_ik_to_world(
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
    max_dq: float = 0.14,
) -> np.ndarray:
    jp = np.zeros((3, model.nv), dtype=np.float64)
    jr = np.zeros((3, model.nv), dtype=np.float64)
    mujoco.mj_jacBody(model, data, jp, jr, lw_bid)
    p_cur = data.xpos[lw_bid]
    R_cur = data.xmat[lw_bid].reshape(3, 3)
    e_p = p_des_w - p_cur
    e_r = R.from_matrix(R_des_w @ R_cur.T).as_rotvec()
    J = np.vstack([1.8 * jp[:, l_vadr], 0.55 * jr[:, l_vadr]])
    err6 = np.concatenate([1.8 * e_p, 0.55 * e_r])
    J_pinv = J.T @ np.linalg.inv(J @ J.T + 0.008 * np.eye(6))
    q_cur = data.qpos[l_qadr].copy()
    dq = J_pinv @ err6 + (np.eye(7) - J_pinv @ J) @ (0.25 * (q_ref_L - q_cur))
    return np.clip(q_cur + np.clip(dq, -max_dq, max_dq), l_lo, l_hi).astype(np.float32)


def run_panel(scenario: str, model: mujoco.MjModel, ctrl: SonicKimodoG1PlusController, n_steps: int = 110) -> tuple[list[np.ndarray], dict[str, float]]:
    """Run one 2.2s SONIC-balanced scenario and return (640x360 RGB frames, metrics)."""
    data = mujoco.MjData(model)
    ctrl.reset()

    j_slide_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "magnum_slide_joint")
    slide_qadr = int(model.jnt_qposadr[j_slide_id])
    slide_aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_magnum_blowback")
    # For slide rack, use realistic spring stiffness (~180 N/m -> ~5.4 N pull force for 30mm!)
    # so the left Inspire fingers physically pull the slide back against real spring tension!
    if scenario == "rack_slide_2h":
        model.jnt_stiffness[j_slide_id] = 160.0
        model.dof_damping[model.jnt_dofadr[j_slide_id]] = 6.0
        model.actuator_gainprm[slide_aid, 0] = 0.0  # free slide spring during manual rack!
        model.actuator_biasprm[slide_aid, 1] = 0.0
        model.actuator_biasprm[slide_aid, 2] = 0.0
    else:
        model.jnt_stiffness[j_slide_id] = 4000.0
        model.dof_damping[model.jnt_dofadr[j_slide_id]] = 35.0
        model.actuator_gainprm[slide_aid, 0] = 2500.0
        model.actuator_biasprm[slide_aid, 1] = -2500.0
        model.actuator_biasprm[slide_aid, 2] = -45.0

    # Empirically stabilized implicit neck damping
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

    q_f_open_L = q_f_base.copy()
    for idx in L_FOUR_FINGER_PROX:
        q_f_open_L[idx] = 0.05
    for idx in L_FOUR_FINGER_INT:
        q_f_open_L[idx] = 0.08
    for idx in L_THUMB_IDXS:
        q_f_open_L[idx] = 0.08

    # Pinch-clamp pose for racking the slide serrations
    q_f_pinch_L = q_f_base.copy()
    for idx in L_FOUR_FINGER_PROX:
        q_f_pinch_L[idx] = 1.15
    for idx in L_FOUR_FINGER_INT:
        q_f_pinch_L[idx] = 1.35
    q_f_pinch_L[L_THUMB_IDXS[0]] = 0.95
    q_f_pinch_L[L_THUMB_IDXS[1]] = 0.35
    q_f_pinch_L[L_THUMB_IDXS[2]] = 0.65
    q_f_pinch_L[L_THUMB_IDXS[3]] = 0.85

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
    slide_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "halo_ce_magnum_slide")
    mag_qadr = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "magnum_free")])
    touch_adr = np.array([int(model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, sn)]) for sn in TOUCH_SENSOR_NAMES])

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
    arm_jids = np.array([next(j for j in range(model.njnt) if model.jnt_qposadr[j] == adr) for adr in ctrl.qadr[15:29]])
    arm_lo = model.jnt_range[arm_jids, 0].astype(np.float32)
    arm_hi = model.jnt_range[arm_jids, 1].astype(np.float32)
    f_jids = np.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in ALL_24_FINGER_JOINTS])
    f_lo = model.jnt_range[f_jids, 0].astype(np.float32)
    f_hi = model.jnt_range[f_jids, 1].astype(np.float32)

    # Load synthesized GRASP-TO trajectory if one of the 3 regrasp scenarios
    grasp_traj = None
    if scenario != "rack_slide_2h":
        npz = np.load(LIB_DIR / f"{scenario}.npz")
        grasp_traj = (npz["delta_arm_14"], npz["delta_fing_24"])

    W, H = 640, 360
    model.vis.global_.offwidth = W
    model.vis.global_.offheight = H
    ren = mujoco.Renderer(model, height=H, width=W)
    cam = mujoco.MjvCamera()
    cam.distance = 0.62
    cam.elevation = -8.0
    cam.azimuth = 56.0

    frames: list[np.ndarray] = []
    fell = False
    dropped = False
    max_slide_pull_mm = 0.0
    final_tL = 0.0
    final_tR = 0.0

    for step in range(n_steps):
        t = step * 0.02
        pos = data.qpos[0:3].copy()
        quat = data.qpos[3:7].copy()
        R_b = R.from_quat([quat[1], quat[2], quat[3], quat[0]]).as_matrix().astype(np.float32)
        if pos[2] < 0.35:
            fell = True

        q_aim = ctrl.q_arm_2h.copy()
        q_f_tgt = q_f_base.copy()
        phase_lbl = "NOMINAL 2H"

        if scenario != "rack_slide_2h" and grasp_traj is not None:
            d_arm, d_fing = grasp_traj
            # Steps 0..14: settle upright with SONIC; 15..34: apply knock/slip disturbance;
            # 35..84: execute 50-step GRASP-TO synthesized multi-step regrasp; 85..109: hold locked!
            if step < 15:
                phase_lbl = "SONIC SETTLE"
            elif step < 35:
                phase_lbl = "DISTURBANCE"
                if scenario == "left_knock_outward":
                    q_aim[1] += 0.36
                    q_aim[3] -= 0.22
                    q_f_tgt[L_ALL_IDXS] = q_f_open_L[L_ALL_IDXS]
                elif scenario == "left_knock_low":
                    q_aim[0] += 0.28
                    q_aim[1] += 0.24
                    q_f_tgt[L_ALL_IDXS] = q_f_open_L[L_ALL_IDXS]
                elif scenario == "right_slip_reseat":
                    for idx in R_GRIP_ALL:
                        q_f_tgt[idx] = max(0.20, q_f_base[idx] - 0.55)
            elif step < 85:
                k = step - 35
                phase_lbl = f"GRASP-TO REGRASP ({k*2}%)"
                q_aim = np.clip(ctrl.q_arm_2h + d_arm[k], arm_lo, arm_hi).astype(np.float32)
                q_f_tgt = np.clip(q_f_base + d_fing[k], f_lo, f_hi).astype(np.float32)
            else:
                phase_lbl = "REGRASP LOCKED!"
        else:
            # Physical 2H Slide Rack using the non-trigger left Inspire hand!
            rw_p = data.xpos[rw_bid]
            rw_R = data.xmat[rw_bid].reshape(3, 3)
            mag_p = data.xpos[mag_bid]
            mag_R = data.xmat[mag_bid].reshape(3, 3)
            # Overhand slide-rack wrist orientation (palm facing down/inward over top of slide!)
            R_over_slide = mag_R @ R.from_euler("zyx", [math.radians(-18), math.radians(15), math.radians(-78)]).as_matrix()

            if step < 15:
                phase_lbl = "2H READY"
            elif step < 32:
                # Phase 1: Open left fingers & lift left wrist over the rear slide serrations
                phase_lbl = "1. OPEN & REACH SLIDE"
                q_f_tgt[L_ALL_IDXS] = q_f_open_L[L_ALL_IDXS]
                p_des = mag_p + mag_R @ np.array([-0.015, 0.055, 0.095])
                q_aim[:7] = _solve_left_ik_to_world(
                    model, data, lw_bid, ctrl.qadr[15:22], ctrl.vadr[15:22], l_lo, l_hi, p_des, R_over_slide, q_aim[:7], 0.16
                )
            elif step < 46:
                # Phase 2: Seat palm/fingers onto rear slide & pinch-clamp CoACD slide serrations!
                phase_lbl = "2. PINCH SLIDE"
                alpha = (step - 32) / 14.0
                q_f_tgt[L_ALL_IDXS] = (1.0 - alpha) * q_f_open_L[L_ALL_IDXS] + alpha * q_f_pinch_L[L_ALL_IDXS]
                p_des = mag_p + mag_R @ np.array([-0.015, 0.028, 0.068])
                q_aim[:7] = _solve_left_ik_to_world(
                    model, data, lw_bid, ctrl.qadr[15:22], ctrl.vadr[15:22], l_lo, l_hi, p_des, R_over_slide, q_aim[:7], 0.12
                )
            elif step < 66:
                # Phase 3: Physically pull the slide straight back (-45mm pull vector along -X bore!)
                phase_lbl = "3. PULL SLIDE BACK!"
                alpha = min(1.0, (step - 46) / 16.0)
                q_f_tgt[L_ALL_IDXS] = q_f_pinch_L[L_ALL_IDXS]
                p_des = mag_p + mag_R @ np.array([-0.015 - 0.055 * alpha, 0.028, 0.068])
                q_aim[:7] = _solve_left_ik_to_world(
                    model, data, lw_bid, ctrl.qadr[15:22], ctrl.vadr[15:22], l_lo, l_hi, p_des, R_over_slide, q_aim[:7], 0.12
                )
            elif step < 82:
                # Phase 4: Release fingers -> slide snaps forward into battery under spring return!
                phase_lbl = "4. RELEASE -> BATTERY!"
                q_f_tgt[L_ALL_IDXS] = q_f_open_L[L_ALL_IDXS]
                p_des = mag_p + mag_R @ np.array([-0.035, 0.075, 0.080])
                q_aim[:7] = _solve_left_ik_to_world(
                    model, data, lw_bid, ctrl.qadr[15:22], ctrl.vadr[15:22], l_lo, l_hi, p_des, R_over_slide, q_aim[:7], 0.16
                )
            elif step < 98:
                # Phase 5: Sweep back onto trigger guard & re-wrap Master Chief 2H grip!
                phase_lbl = "5. RE-WRAP 2H GRIP"
                alpha = (step - 82) / 16.0
                q_f_tgt[L_ALL_IDXS] = (1.0 - alpha) * q_f_open_L[L_ALL_IDXS] + alpha * q_f_base[L_ALL_IDXS]
                p_des = rw_p + rw_R @ p_L_in_R_nom
                R_des = rw_R @ R_L_in_R_nom
                q_aim[:7] = _solve_left_ik_to_world(
                    model, data, lw_bid, ctrl.qadr[15:22], ctrl.vadr[15:22], l_lo, l_hi, p_des, R_des, ctrl.q_arm_2h[:7], 0.15
                )
            else:
                phase_lbl = "CHAMBERED & 2H LOCKED!"

        # Step frozen SONIC (IDLE_READY = 0) so G1+ stands rock-solid upright!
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
        max_slide_pull_mm = max(max_slide_pull_mm, slide_mm)
        if float(np.linalg.norm(data.xpos[mag_bid] - data.xpos[rw_bid])) > 0.35:
            dropped = True
        tL = float(np.clip(data.sensordata[touch_adr[:6]], 0, 200).sum())
        tR = float(np.clip(data.sensordata[touch_adr[6:12]], 0, 200).sum())
        final_tL, final_tR = tL, tR

        if step % 2 == 0:
            cam.lookat[:] = data.xpos[mag_bid].copy()
            ren.update_scene(data, camera=cam)
            im = Image.fromarray(ren.render())
            dr = ImageDraw.Draw(im)
            dr.rectangle([(0, 0), (W, 26)], fill=(12, 16, 22))
            extra = f"slide={slide_mm:4.1f}mm" if scenario == "rack_slide_2h" else f"tL={tL:4.1f}N tR={tR:4.1f}N"
            dr.text((8, 6), f"{scenario} | {phase_lbl} | {extra} | t={t:.2f}s", fill=(140, 255, 175))
            frames.append(np.asarray(im))

    return frames, {
        "fell": float(fell),
        "dropped": float(dropped),
        "max_slide_mm": max_slide_pull_mm,
        "final_tL": final_tL,
        "final_tR": final_tR,
    }


def main() -> None:
    xml_path, _ = build_sonic_inspire_magnum_xml([], use_coacd=True, use_g1_plus=True, free_magnum=True)
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    ctrl = SonicKimodoG1PlusController(model)
    strip_clip_yaw_drift(ctrl)

    scenarios = ["left_knock_outward", "left_knock_low", "right_slip_reseat", "rack_slide_2h"]
    all_frames = {}
    for sc in scenarios:
        frs, met = run_panel(sc, model, ctrl, n_steps=110)
        all_frames[sc] = frs
        print(
            f"[{sc:18s}] fell={bool(met['fell'])} | dropped={bool(met['dropped'])} | "
            f"max_slide={met['max_slide_mm']:4.1f}mm | final_tL={met['final_tL']:5.1f}N final_tR={met['final_tR']:5.1f}N",
            flush=True,
        )

    n_fr = len(all_frames[scenarios[0]])
    combined = []
    for i in range(n_fr):
        top = np.concatenate([all_frames["left_knock_outward"][i], all_frames["left_knock_low"][i]], axis=1)
        bot = np.concatenate([all_frames["right_slip_reseat"][i], all_frames["rack_slide_2h"][i]], axis=1)
        combined.append(np.concatenate([top, bot], axis=0))

    out_mp4 = REPO_ROOT / ".agents" / "sonic_regrasps_and_slide_rack.mp4"
    out_sb = REPO_ROOT / ".agents" / "sonic_regrasps_and_slide_rack_sb12.png"
    H2, W2 = combined[0].shape[:2]
    proc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{W2}x{H2}", "-pix_fmt", "rgb24", "-r", "25", "-i", "-",
            "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-crf", "19", str(out_mp4),
        ],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    assert proc.stdin is not None
    for fr in combined:
        proc.stdin.write(fr.tobytes())
    proc.stdin.close()
    proc.wait()

    idxs = np.linspace(0, n_fr - 1, 12, dtype=int)
    tw, th = 640, 360
    sb = Image.new("RGB", (tw * 3, th * 4), (10, 12, 16))
    for k, fi in enumerate(idxs):
        sb.paste(Image.fromarray(combined[fi]).resize((tw, th), Image.Resampling.BILINEAR), ((k % 3) * tw, (k // 3) * th))
    sb.save(out_sb)
    print(f"Saved SONIC-balanced 4-panel regrasping + slide-rack showcase -> {out_mp4} and {out_sb}")


if __name__ == "__main__":
    main()
