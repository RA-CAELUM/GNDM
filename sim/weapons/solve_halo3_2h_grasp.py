#!/usr/bin/env python3
"""Solve & Strictly Audit Halo 3 / ODST-Style 2H Magnum Grasp (Zero Phasing, True 6-DOF Freejoint).

Inspired directly by Halo 3 (Master Chief left-side view & ODST right-side view):
  - Right hand (firing hand): seated cleanly on the rear grip & backstrap, right index on trigger,
    right middle/ring/pinky wrapped around front strap (ZERO clipping into grip or trigger guard!).
  - Left hand (support hand): left elbow slightly lower than right elbow; left palm cupped DIRECTLY
    UNDERNEATH the bottom of the grip / magazine heel & bottom trigger guard (`tguard_bot`), with
    left fingers curling UPWARD around the bottom/front of the trigger guard and left thumb riding
    up along the left frame!
  - Strict phasing audit: prints max penetration depth (mm) across ALL contact pairs
    (R-hand <-> Magnum, L-hand <-> Magnum, L-hand <-> R-hand) after 2.0s of 500 Hz free-body
    `<freejoint>` simulation under gravity + 3 live blowback shots!
  - Renders 4-angle macro close-up `.agents/audit_halo3_2h_grasp.png` matching the exact ODST (Right)
    and Master Chief (Left) camera angles + Top-Down + CoACD Hulls.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "osmesa")

import mujoco
import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R
import yaml

from sim.tactical_evasion.run_motionbricks_sonic_physics import (
    ISAACLAB_TO_MUJOCO,
    MUJOCO_TO_ISAACLAB,
    SONIC_CONSTS,
)
from sim.tactical_evasion.test_motionbricks_g1_combo import MANIFEST_PATH
from sim.unified_wbc.sonic_kimodo_g1_plus_env import SonicKimodoG1PlusController
from sim.weapons.attach_dexgrasp_to_kimodo import ALL_24_FINGER_JOINTS
from sim.weapons.build_g1_inspire_magnum_xml import build_sonic_inspire_magnum_xml
from sim.weapons.test_magnum_physics_recoil import POSE_2H_PATH

REPO_ROOT = Path(__file__).resolve().parents[2]

R_ARM_JOINTS = [
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
]
L_ARM_JOINTS = [
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
]

# Halo 3 / ODST 24-DOF Inspire DFQ finger targets:
#   - Right hand: clean wrap around rear grip, right index straight into trigger guard
#   - Left hand: palm cupped underneath mag/guard, fingers gently curved UP around tguard_bot, thumb up along left frame
HALO3_FINGERS_24 = {
    "R_thumb_proximal_yaw_joint": 0.96, "R_thumb_proximal_pitch_joint": 0.18,
    "R_thumb_intermediate_joint": 0.15, "R_thumb_distal_joint": 0.08,
    "R_index_proximal_joint": 0.52, "R_index_intermediate_joint": 0.76,
    "R_middle_proximal_joint": 1.38, "R_middle_intermediate_joint": 1.54,
    "R_ring_proximal_joint": 1.42, "R_ring_intermediate_joint": 1.58,
    "R_pinky_proximal_joint": 1.35, "R_pinky_intermediate_joint": 1.50,
    "L_thumb_proximal_yaw_joint": 0.85, "L_thumb_proximal_pitch_joint": 0.42,
    "L_thumb_intermediate_joint": 0.30, "L_thumb_distal_joint": 0.20,
    "L_index_proximal_joint": 1.42, "L_index_intermediate_joint": 1.58,
    "L_middle_proximal_joint": 1.46, "L_middle_intermediate_joint": 1.62,
    "L_ring_proximal_joint": 1.46, "L_ring_intermediate_joint": 1.62,
    "L_pinky_proximal_joint": 1.40, "L_pinky_intermediate_joint": 1.56,
}


def audit_contacts(m: mujoco.MjModel, d: mujoco.MjData) -> dict[str, float]:
    """Measure exact worst penetration depth (mm) per pair category (positive = penetration!)."""
    worst = {"R_mag": 0.0, "L_mag": 0.0, "L_R": 0.0}
    worst_pair = {"R_mag": "", "L_mag": "", "L_R": ""}
    counts = {"R_mag": 0, "L_mag": 0, "L_R": 0}
    for ci in range(d.ncon):
        c = d.contact[ci]
        g1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, c.geom1) or ""
        g2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, c.geom2) or ""
        pen_mm = max(0.0, -float(c.dist) * 1000.0)
        is_r = ("hand_R_" in g1 or "R_hand" in g1 or "right_wrist" in g1 or "hand_R_" in g2 or "R_hand" in g2 or "right_wrist" in g2)
        is_l = ("hand_L_" in g1 or "L_hand" in g1 or "left_wrist" in g1 or "hand_L_" in g2 or "L_hand" in g2 or "left_wrist" in g2)
        is_m = ("magnum" in g1 or "magnum" in g2)
        cat = None
        if is_r and is_m:
            cat = "R_mag"
        elif is_l and is_m:
            cat = "L_mag"
        elif is_l and is_r:
            cat = "L_R"
        if cat:
            counts[cat] += 1
            if pen_mm > worst[cat]:
                worst[cat] = pen_mm
                worst_pair[cat] = f"{g1} <-> {g2}"
    print(
        f"PHASING AUDIT: R<->Mag: {counts['R_mag']} pts (max pen={worst['R_mag']:.2f}mm [{worst_pair['R_mag']}]) | "
        f"L<->Mag: {counts['L_mag']} pts (max pen={worst['L_mag']:.2f}mm [{worst_pair['L_mag']}]) | "
        f"L<->R: {counts['L_R']} pts (max pen={worst['L_R']:.2f}mm [{worst_pair['L_R']}])"
    )
    return worst


def solve_and_audit_halo3() -> None:
    # Step 1: Solve exact 7-DOF Right + 7-DOF Left IK on attached model to get exact nominal poses
    xml_att, _ = build_sonic_inspire_magnum_xml([], use_coacd=True, use_g1_plus=True, free_magnum=False)
    m = mujoco.MjModel.from_xml_path(str(xml_att))
    d = mujoco.MjData(m)

    j29 = json.loads(MANIFEST_PATH.read_text())["joint_names"]
    def_q = np.asarray(json.loads(SONIC_CONSTS.read_text())["default_angles"], dtype=np.float32)
    qadr29 = np.array([int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)]) for j in j29])
    r_qadr = np.array([int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)]) for j in R_ARM_JOINTS])
    l_qadr = np.array([int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)]) for j in L_ARM_JOINTS])
    r_lo = np.array([float(m.jnt_range[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j), 0]) for j in R_ARM_JOINTS])
    r_hi = np.array([float(m.jnt_range[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j), 1]) for j in R_ARM_JOINTS])
    l_lo = np.array([float(m.jnt_range[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j), 0]) for j in L_ARM_JOINTS])
    l_hi = np.array([float(m.jnt_range[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j), 1]) for j in L_ARM_JOINTS])

    mag_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "halo_ce_magnum_frame")
    lw_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "left_wrist_yaw_link")
    l_mid_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "L_middle_proximal")
    f_qadr = np.array([int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)]) for j in ALL_24_FINGER_JOINTS])
    q_f_base = np.array([HALO3_FINGERS_24[j] for j in ALL_24_FINGER_JOINTS], dtype=np.float32)

    def reset_base() -> None:
        mujoco.mj_resetData(m, d)
        d.qpos[0:3] = [0.0, 0.0, 0.79]
        d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        d.qpos[qadr29] = def_q
        d.qpos[f_qadr] = q_f_base

    # Right arm: ODST/Master Chief chest-high horizontal aim ([0.35, 0.00, 1.13] -> plenty of left-arm reach!)
    tgt_mag_pos = np.array([0.35, 0.00, 1.13])
    tgt_mag_R = R.from_euler("y", math.radians(-12.0)).as_matrix()  # compensates SONIC slight forward torso lean

    def res_right(q7: np.ndarray) -> np.ndarray:
        reset_base()
        d.qpos[r_qadr] = q7
        mujoco.mj_forward(m, d)
        p = d.xpos[mag_bid]
        Rm = d.xmat[mag_bid].reshape(3, 3)
        return np.concatenate([
            (p - tgt_mag_pos) * 15.0,
            (Rm[:, 0] - tgt_mag_R[:, 0]) * 7.0,
            (Rm[:, 2] - tgt_mag_R[:, 2]) * 7.0,
            [(q7[3] - 0.72) * 0.4, q7[4] * 0.3, q7[5] * 0.3, q7[6] * 0.3],
        ])

    sol_r = least_squares(res_right, np.array([-0.90, -0.15, 0.25, 0.75, 0.0, 0.0, 0.0]), bounds=(r_lo + 0.05, r_hi - 0.05))
    q_r_opt = sol_r.x

    reset_base()
    d.qpos[r_qadr] = q_r_opt
    mujoco.mj_forward(m, d)
    mag_p = d.xpos[mag_bid].copy()
    mag_R = d.xmat[mag_bid].reshape(3, 3).copy()

    # Left arm: HALO 3 / ODST UNDER-GRIP + BOTTOM-TRIGGER-GUARD CUP!
    #   Look at the ODST & Master Chief reference images:
    #     - Left palm sits DIRECTLY UNDERNEATH the bottom of the grip & trigger guard (`x=+0.025, y=+0.014, z=-0.056`)
    #       with palm inner normal (-lw_R[:,1]) pointing UP (+Z_mag) & slightly inward (-Y_mag)!
    #     - Left knuckles sit right underneath the bottom trigger guard (`x=+0.068, y=+0.002, z=-0.048`),
    #       pointing forward (+X_mag) so L_index/middle/ring/pinky curl UPWARD around `tguard_bot` (z=-0.025)!
    #     - Left thumb sits on the left (+Y_mag) side of the grip/frame, riding up toward the slide!
    #     - ZERO overlap with right hand (right hand is at x=0.0, z=-0.01..+0.04; left palm is at z=-0.056, x=+0.025..+0.075)!
    # ZERO-MAGAZINE-COLLISION FORWARD-FACING HALO 3 UNDER-GUARD GRASP:
    #   - Left wrist & palm heel stay cleanly to the LEFT of the magazine (`y=+0.030` -> 0.00mm mag collision at t=0!)
    #   - Left hand faces FORWARD (`[+0.95, -0.30, +0.16]`), knuckles right at front-bottom of trigger guard (`x=+0.102, z=-0.030`)
    #   - All 4 left fingers curl UPWARD around `tguard_bot` / `tguard_front`!
    l_palm_tgt = mag_p + mag_R @ np.array([+0.062, +0.030, -0.040])
    l_knuckle_tgt = mag_p + mag_R @ np.array([+0.102, +0.012, -0.030])
    l_x_des = mag_R @ np.array([+0.95, -0.30, +0.16])   # FACING FORWARD along barrel!
    l_x_des /= np.linalg.norm(l_x_des)
    l_y_des = mag_R @ np.array([+0.12, +0.42, -0.90])   # -l_y points UPWARD & INWARD onto trigger guard!
    l_y_des /= np.linalg.norm(l_y_des)
    l_z_des = np.cross(l_x_des, l_y_des)
    l_z_des /= np.linalg.norm(l_z_des)
    l_y_des = np.cross(l_z_des, l_x_des)

    def res_left(q7: np.ndarray) -> np.ndarray:
        reset_base()
        d.qpos[r_qadr] = q_r_opt
        d.qpos[l_qadr] = q7
        mujoco.mj_forward(m, d)
        lw_p = d.xpos[lw_bid]
        lw_R = d.xmat[lw_bid].reshape(3, 3)
        l_palm = lw_p + lw_R @ np.array([0.135, -0.014, 0.0])
        l_knuck = d.xpos[l_mid_bid]
        return np.concatenate([
            (l_palm - l_palm_tgt) * 18.0,
            (l_knuck - l_knuckle_tgt) * 16.0,
            (lw_R[:, 0] - l_x_des) * 6.0,
            (lw_R[:, 1] - l_y_des) * 8.0,
            (lw_R[:, 2] - l_z_des) * 6.0,
            [(q7[3] - 0.90) * 0.25],
        ])

    q_l0 = np.array([-0.65, 0.15, -0.30, 0.95, -0.90, 0.0, 0.0])
    sol_l = least_squares(res_left, q_l0, bounds=(l_lo + 0.05, l_hi - 0.05), ftol=1e-10, xtol=1e-10)
    q_l_opt = sol_l.x

    # Save into POSE_2H_PATH
    cfg = yaml.safe_load(POSE_2H_PATH.read_text())
    for j, val in zip(R_ARM_JOINTS, q_r_opt):
        cfg["joint_angles"][j] = round(float(val), 4)
    for j, val in zip(L_ARM_JOINTS, q_l_opt):
        cfg["joint_angles"][j] = round(float(val), 4)
    for j, val in HALO3_FINGERS_24.items():
        cfg["joint_angles"][j] = round(float(val), 4)
    POSE_2H_PATH.write_text(yaml.safe_dump(cfg, sort_keys=False))

    # Step 2: Test on TRUE 6-DOF <freejoint> Magnum for 2.0s @ 500 Hz + 3 live blowback shots!
    xml_free, _ = build_sonic_inspire_magnum_xml([], use_coacd=True, use_g1_plus=True, free_magnum=True)
    mf = mujoco.MjModel.from_xml_path(str(xml_free))
    j_slide = mujoco.mj_name2id(mf, mujoco.mjtObj.mjOBJ_JOINT, "magnum_slide_joint")
    if j_slide >= 0:
        mf.jnt_stiffness[j_slide] = 380.0
        mf.dof_damping[mf.jnt_dofadr[j_slide]] = 6.8
    df = mujoco.MjData(mf)
    assert mf.neq == 0

    ctrl = SonicKimodoG1PlusController(mf)
    mag_bid_f = mujoco.mj_name2id(mf, mujoco.mjtObj.mjOBJ_BODY, "halo_ce_magnum_frame")
    mag_jid_f = mujoco.mj_name2id(mf, mujoco.mjtObj.mjOBJ_JOINT, "magnum_free")
    mag_qadr = int(mf.jnt_qposadr[mag_jid_f])
    rw_bid = mujoco.mj_name2id(mf, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_yaw_link")
    lw_bid_f = mujoco.mj_name2id(mf, mujoco.mjtObj.mjOBJ_BODY, "left_wrist_yaw_link")
    slide_aid = mujoco.mj_name2id(mf, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_magnum_blowback")

    mujoco.mj_resetData(mf, df)
    df.qpos[0:3] = [0.0, 0.0, 0.79]
    df.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    q_init = ctrl.default_q_mj.copy()
    q_init[15:29] = ctrl.q_arm_2h.copy()
    df.qpos[ctrl.qadr] = q_init
    # Start fingers cleanly OPEN at t=0 (with R_thumb abducted to 1.25 -> ZERO initial phasing!)
    df.qpos[ctrl.f_qadr] = 0.05
    df.qpos[ctrl.f_qadr[ALL_24_FINGER_JOINTS.index("R_thumb_proximal_yaw_joint")]] = 1.25
    mujoco.mj_forward(mf, df)

    # Seat free-body Magnum at exact nominal grip pose (matches IK 1:1 -> zero step-1 kick!)
    rw_p0 = df.xpos[rw_bid].copy()
    rw_R0 = df.xmat[rw_bid].reshape(3, 3).copy()
    rel_p = np.array([0.1350, 0.0260, -0.0060])
    rel_R = R.from_quat([0.0, -0.050593, 0.0, 0.998719]).as_matrix()
    df.qpos[mag_qadr : mag_qadr + 3] = rw_p0 + rw_R0 @ rel_p
    qm = R.from_matrix(rw_R0 @ rel_R).as_quat()
    df.qpos[mag_qadr + 3 : mag_qadr + 7] = [qm[3], qm[0], qm[1], qm[2]]
    mujoco.mj_forward(mf, df)
    p_mag0_rel = rw_R0.T @ (df.xpos[mag_bid_f] - rw_p0)

    print("=== AT SPAWN (t=0.0s) ===")
    audit_contacts(mf, df)

    max_slip_mm = 0.0
    max_tilt_deg = 0.0
    for step in range(100):
        firing = step in (30, 31, 32, 55, 56, 57, 80, 81, 82)
        if slide_aid >= 0:
            df.ctrl[slide_aid] = -0.025 if firing else 0.0

        ctrl.skill_bank.set_skill(0)
        q10, dq10, qw10 = ctrl.skill_bank.get_10frame_window()
        q10[:, 15:29] = ctrl.q_arm_2h[None, :]
        dq10[:, 15:29] = 0.0
        qw = df.qpos[3:7].copy()
        R_b = R.from_quat([qw[1], qw[2], qw[3], qw[0]]).as_matrix().astype(np.float32)
        angvel_b = df.qvel[3:6].astype(np.float32)
        grav_b = (R_b.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)).astype(np.float32)
        q_il_rel = (df.qpos[ctrl.qadr].astype(np.float32) - ctrl.default_q_mj)[MUJOCO_TO_ISAACLAB]
        dq_il_cur = df.qvel[ctrl.vadr].astype(np.float32)[MUJOCO_TO_ISAACLAB]
        for buf, val in ((ctrl.hist_angvel, angvel_b), (ctrl.hist_q, q_il_rel), (ctrl.hist_dq, dq_il_cur), (ctrl.hist_act, ctrl.last_act_il), (ctrl.hist_grav, grav_b)):
            if not buf:
                buf.extend([val.copy() for _ in range(10)])
            else:
                buf.append(val.copy())
        enc_obs = np.zeros((1, 1762), dtype=np.float32)
        q10_il, dq10_il = q10[:, MUJOCO_TO_ISAACLAB], dq10[:, MUJOCO_TO_ISAACLAB]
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
        q_tgt_29[15:29] = ctrl.q_arm_2h

        ramp = min(1.0, (step + 1) / 8.0)
        q_open = np.full(24, 0.05, dtype=np.float32)
        q_open[ALL_24_FINGER_JOINTS.index("R_thumb_proximal_yaw_joint")] = 1.25
        q_f_tgt = (1.0 - ramp) * q_open + ramp * q_f_base
        if firing:
            q_f_tgt[ALL_24_FINGER_JOINTS.index("R_index_proximal_joint")] = 0.68
            q_f_tgt[ALL_24_FINGER_JOINTS.index("R_index_intermediate_joint")] = 0.92

        for _ in range(10):
            assert float(np.abs(df.qfrc_applied).max()) == 0.0
            df.ctrl[ctrl.act_ids] = np.clip(ctrl.kp_mj * (q_tgt_29 - df.qpos[ctrl.qadr]) - ctrl.kd_mj * df.qvel[ctrl.vadr], -ctrl.eff_lim_mj, ctrl.eff_lim_mj)
            df.ctrl[ctrl.n_act] = np.clip(-np.array([40.0, 28.0]) * df.qpos[ctrl.n_qadr] - np.array([2.8, 2.0]) * df.qvel[ctrl.n_vadr], -ctrl.n_lim, ctrl.n_lim)
            df.ctrl[ctrl.f_act] = q_f_tgt
            mujoco.mj_step(mf, df)
        ctrl.skill_bank.advance()

        rw_p_now = df.xpos[rw_bid]
        rw_R_now = df.xmat[rw_bid].reshape(3, 3)
        slip_mm = float(np.linalg.norm(rw_R_now.T @ (df.xpos[mag_bid_f] - rw_p_now) - p_mag0_rel) * 1000.0)
        mag_fwd = df.xmat[mag_bid_f].reshape(3, 3)[:, 0]
        rw_fwd = (rw_R_now @ rel_R)[:, 0]
        tilt_deg = math.degrees(math.acos(float(np.clip(np.dot(mag_fwd, rw_fwd), -1.0, 1.0))))
        max_slip_mm = max(max_slip_mm, slip_mm)
        max_tilt_deg = max(max_tilt_deg, tilt_deg)

    print(
        f"\n=== AFTER 2.0s FREE-BODY HALO 3 GRASP ===\n"
        f"pelvis_z={df.qpos[2]:.3f}m | max_slip={max_slip_mm:.1f}mm | max_tilt={max_tilt_deg:.1f}deg | "
        f"wrist_d2h={np.linalg.norm(df.xpos[rw_bid]-df.xpos[lw_bid_f])*100:.1f}cm | dropped={df.xpos[mag_bid_f][2] < 0.5}"
    )
    audit_contacts(mf, df)
    for i in range(4, mf.nsensor):
        sn = mujoco.mj_id2name(mf, mujoco.mjtObj.mjOBJ_SENSOR, i)
        print(f"  {sn:18s}: {float(df.sensordata[i]):6.2f} N")

    # Render 4-angle Halo 3 / ODST reference-matched macro views!
    look = df.xpos[mag_bid_f].copy()
    mf.vis.global_.offwidth = 512
    mf.vis.global_.offheight = 512
    rend = mujoco.Renderer(mf, height=512, width=512)
    views = [
        ("ODST VIEW (Right Side - Trigger Hand)", 90, -6, 0.36, False),
        ("MASTER CHIEF VIEW (Left Side - Support Cup)", -70, -6, 0.38, False),
        ("TOP-DOWN (Zero Phasing Check)", 0, -82, 0.36, False),
        ("LEFT SIDE CoACD HULLS (Zero Phasing)", -70, -6, 0.36, True),
    ]
    imgs = []
    for lbl, az, el, dist, show_col in views:
        cam = mujoco.MjvCamera()
        cam.lookat[:] = look
        cam.azimuth = az
        cam.elevation = el
        cam.distance = dist
        opt = mujoco.MjvOption()
        if show_col:
            opt.geomgroup[0] = 0
            opt.geomgroup[1] = 0
            opt.geomgroup[2] = 0
            opt.geomgroup[3] = 1
        rend.update_scene(df, camera=cam, scene_option=opt)
        im = Image.fromarray(rend.render())
        dr = ImageDraw.Draw(im)
        dr.rectangle([(0, 0), (512, 26)], fill=(12, 16, 22))
        dr.text((8, 6), lbl, fill=(240, 248, 255))
        imgs.append(np.asarray(im))
    grid = np.concatenate([np.concatenate(imgs[:2], axis=1), np.concatenate(imgs[2:], axis=1)], axis=0)
    out_png = REPO_ROOT / ".agents" / "audit_halo3_2h_grasp.png"
    Image.fromarray(grid).save(out_png)
    print(f"Saved {out_png}")


if __name__ == "__main__":
    solve_and_audit_halo3()
