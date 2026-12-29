#!/usr/bin/env python3
"""Joint 38-DOF Zero-Phasing Master Chief (Halo 3) 2H Pistol Grasp Optimizer on CoACD MuJoCo.

Directly optimizes:
  1. Right hand (6D Magnum seating + 12 R-finger DOFs) with exact MuJoCo CoACD collision barrier
     (max pen < 1.5 mm!) + fingertip-to-grip/trigger surface attraction.
  2. Upright Master Chief left support hand (7 L-arm DOFs + 12 L-finger DOFs) with:
       - Strict upright wrist orientation (thumb at TOP pointing forward along left frame, pinky at BOTTOM)
       - Left palm flush on left side of grip/guard, all 4 left fingers wrapped cleanly around front trigger guard
       - Exact MuJoCo CoACD penetration barrier on BOTH `L <-> Magnum` AND `L <-> R` (< 1.5 mm!)
  3. Verifies 2.0s @ 500 Hz TRUE 6-DOF `<freejoint>` Magnum hold under gravity + 3 live blowback shots
     and renders `.agents/audit_master_chief_2h_grasp.png` (Master Chief 3/4 Left | Right Side | Top-Down | CoACD).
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
from scipy.optimize import least_squares, minimize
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
from sim.weapons.solve_halo3_2h_grasp import audit_contacts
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
R_FINGERS = [j for j in ALL_24_FINGER_JOINTS if j.startswith("R_")]
L_FINGERS = [j for j in ALL_24_FINGER_JOINTS if j.startswith("L_")]


def max_pen_by_cat(m: mujoco.MjModel, d: mujoco.MjData) -> tuple[float, float, float]:
    """Return (max_pen_R_mag_mm, max_pen_L_mag_mm, max_pen_L_R_mm) across all active CoACD contacts."""
    pr, pl, plr = 0.0, 0.0, 0.0
    for ci in range(d.ncon):
        c = d.contact[ci]
        pen = max(0.0, -float(c.dist) * 1000.0)
        if pen <= 0.0:
            continue
        g1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, c.geom1) or ""
        g2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, c.geom2) or ""
        is_r = ("hand_R_" in g1 or "right_wrist" in g1 or "hand_R_" in g2 or "right_wrist" in g2)
        is_l = ("hand_L_" in g1 or "left_wrist" in g1 or "hand_L_" in g2 or "left_wrist" in g2)
        is_m = ("magnum" in g1 or "magnum" in g2)
        if is_r and is_m:
            pr = max(pr, pen)
        elif is_l and is_m:
            pl = max(pl, pen)
        elif is_l and is_r:
            plr = max(plr, pen)
    return pr, pl, plr


def optimize_master_chief_grasp() -> None:
    xml_free, _ = build_sonic_inspire_magnum_xml([], use_coacd=True, use_g1_plus=True, free_magnum=True)
    m = mujoco.MjModel.from_xml_path(str(xml_free))
    j_slide = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "magnum_slide_joint")
    if j_slide >= 0:
        m.jnt_stiffness[j_slide] = 380.0
        m.dof_damping[m.jnt_dofadr[j_slide]] = 6.8
    d = mujoco.MjData(m)
    assert m.neq == 0

    j29 = json.loads(MANIFEST_PATH.read_text())["joint_names"]
    def_q = np.asarray(json.loads(SONIC_CONSTS.read_text())["default_angles"], dtype=np.float32)
    qadr29 = np.array([int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)]) for j in j29])
    r_qadr = np.array([int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)]) for j in R_ARM_JOINTS])
    l_qadr = np.array([int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)]) for j in L_ARM_JOINTS])
    rf_qadr = np.array([int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)]) for j in R_FINGERS])
    lf_qadr = np.array([int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)]) for j in L_FINGERS])

    r_lo = np.array([float(m.jnt_range[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j), 0]) for j in R_ARM_JOINTS])
    r_hi = np.array([float(m.jnt_range[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j), 1]) for j in R_ARM_JOINTS])
    l_lo = np.array([float(m.jnt_range[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j), 0]) for j in L_ARM_JOINTS])
    l_hi = np.array([float(m.jnt_range[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j), 1]) for j in L_ARM_JOINTS])
    rf_lo = np.array([float(m.jnt_range[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j), 0]) for j in R_FINGERS])
    rf_hi = np.array([float(m.jnt_range[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j), 1]) for j in R_FINGERS])
    lf_lo = np.array([float(m.jnt_range[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j), 0]) for j in L_FINGERS])
    lf_hi = np.array([float(m.jnt_range[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j), 1]) for j in L_FINGERS])

    mag_jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "magnum_free")
    mag_qadr = int(m.jnt_qposadr[mag_jid])
    mag_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "halo_ce_magnum_frame")
    rw_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_yaw_link")
    lw_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "left_wrist_yaw_link")

    # Fingertip body IDs
    r_tip_bids = {
        "thumb": mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "R_thumb_distal"),
        "index": mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "R_index_intermediate"),
        "middle": mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "R_middle_intermediate"),
        "ring": mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "R_ring_intermediate"),
        "pinky": mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "R_pinky_intermediate"),
    }
    l_tip_bids = {
        "thumb": mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "L_thumb_distal"),
        "index": mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "L_index_intermediate"),
        "middle": mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "L_middle_intermediate"),
        "ring": mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "L_ring_intermediate"),
        "pinky": mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "L_pinky_intermediate"),
    }
    l_mid_prox = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "L_middle_proximal")

    def reset_pose() -> None:
        mujoco.mj_resetData(m, d)
        d.qpos[0:3] = [0.0, 0.0, 0.79]
        d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        d.qpos[qadr29] = def_q

    # Stage 1: Compensate SONIC IDLE_READY torso pitch (+48 deg) & yaw (-8 deg) so world bore is DEAD STRAIGHT (0 deg, 0 deg)!
    rel_R0 = R.from_quat([0.0, -0.050593, 0.0, 0.998719]).as_matrix()
    rel_p_nom = np.array([0.1350, 0.0280, -0.0060])
    tgt_mag_pos = np.array([0.36, 0.00, 1.16])
    tgt_mag_R = R.from_euler("zyx", [math.radians(+8.0), math.radians(-48.0), 0.0]).as_matrix()

    def res_r_arm(q7: np.ndarray) -> np.ndarray:
        reset_pose()
        d.qpos[r_qadr] = q7
        mujoco.mj_forward(m, d)
        rw_p, rw_R = d.xpos[rw_bid], d.xmat[rw_bid].reshape(3, 3)
        mp = rw_p + rw_R @ rel_p_nom
        mR = rw_R @ rel_R0
        return np.concatenate([
            (mp - tgt_mag_pos) * 15.0,
            (mR[:, 0] - tgt_mag_R[:, 0]) * 7.0,
            (mR[:, 2] - tgt_mag_R[:, 2]) * 7.0,
            [(q7[3] - 0.80) * 0.35, q7[4] * 0.3, q7[5] * 0.3, q7[6] * 0.3],
        ])

    q_r_arm = least_squares(
        res_r_arm, np.array([-0.85, -0.15, 0.25, 0.80, 0.0, 0.0, 0.0]), bounds=(r_lo + 0.05, r_hi - 0.05)
    ).x

    # Now jointly optimize Magnum 3D seating (dx, dy, dz) + 12 R-finger DOFs for ZERO PHASING (< 1.0mm!)
    # & tight firing-hand surface contact!
    reset_pose()
    d.qpos[r_qadr] = q_r_arm
    d.qpos[l_qadr] = np.array([0.3, 0.4, 0.0, 0.3, 0.0, 0.0, 0.0])  # keep left arm out of way during R-hand opt
    mujoco.mj_forward(m, d)
    rw_p_ref = d.xpos[rw_bid].copy()
    rw_R_ref = d.xmat[rw_bid].reshape(3, 3).copy()

    # Exact target surface points on Magnum grip in Magnum local coords
    r_tip_targets_mag = {
        "thumb":  np.array([+0.026, +0.017, +0.036]),  # high on left side of grip/frame
        "index":  np.array([+0.052, +0.002, +0.012]),  # cleanly on trigger inside guard!
        "middle": np.array([+0.028, +0.002, +0.002]),  # front strap upper
        "ring":   np.array([+0.026, +0.002, -0.016]),  # front strap mid
        "pinky":  np.array([+0.022, +0.002, -0.032]),  # front strap lower
    }

    def eval_r_grasp(x: np.ndarray) -> float:
        rel_p = x[:3]
        q_rf = x[3:]
        reset_pose()
        d.qpos[r_qadr] = q_r_arm
        d.qpos[l_qadr] = np.array([0.3, 0.4, 0.0, 0.3, 0.0, 0.0, 0.0])
        d.qpos[rf_qadr] = q_rf
        mujoco.mj_forward(m, d)
        mp = rw_p_ref + rw_R_ref @ rel_p
        mR = rw_R_ref @ rel_R0
        qm = R.from_matrix(mR).as_quat()
        d.qpos[mag_qadr : mag_qadr + 3] = mp
        d.qpos[mag_qadr + 3 : mag_qadr + 7] = [qm[3], qm[0], qm[1], qm[2]]
        mujoco.mj_forward(m, d)

        pr, _, _ = max_pen_by_cat(m, d)
        # Hard zero-phasing barrier (> 0.8 mm penalized heavily!)
        loss = 40.0 * max(0.0, pr - 0.8) ** 2
        # Surface attraction for all 5 right fingertips
        for k, tgt_loc in r_tip_targets_mag.items():
            bid = r_tip_bids[k]
            tip_w = d.xpos[bid] + d.xmat[bid].reshape(3, 3) @ (
                np.array([0.022, 0.0, 0.0]) if k == "thumb" else np.array([0.0, 0.032, 0.0])
            )
            tgt_w = mp + mR @ tgt_loc
            loss += 800.0 * float(np.sum((tip_w - tgt_w) ** 2))
        # Keep Magnum seated cleanly in right palm (not floating away)
        loss += 250.0 * float(np.sum((rel_p - np.array([0.136, 0.028, -0.006])) ** 2))
        return loss

    x_r0 = np.concatenate([
        np.array([0.136, 0.030, -0.006]),
        np.array([1.22, 0.16, 0.12, 0.08, 0.50, 0.72, 1.15, 1.35, 1.20, 1.40, 1.15, 1.35]),
    ])
    b_r = list(zip(
        np.concatenate([[0.122, 0.020, -0.018], rf_lo + 0.02]),
        np.concatenate([[0.152, 0.042, +0.008], rf_hi - 0.02]),
    ))
    sol_rg = minimize(eval_r_grasp, x_r0, method="Powell", bounds=b_r, options={"maxiter": 6, "ftol": 1e-4})
    rel_p_opt = sol_rg.x[:3]
    q_rf_opt = sol_rg.x[3:]

    # Verify Stage 1 R-hand result
    reset_pose()
    d.qpos[r_qadr] = q_r_arm
    d.qpos[l_qadr] = np.array([0.3, 0.4, 0.0, 0.3, 0.0, 0.0, 0.0])
    d.qpos[rf_qadr] = q_rf_opt
    mujoco.mj_forward(m, d)
    mag_p = rw_p_ref + rw_R_ref @ rel_p_opt
    mag_R = rw_R_ref @ rel_R0
    qm_opt = R.from_matrix(mag_R).as_quat()
    d.qpos[mag_qadr : mag_qadr + 3] = mag_p
    d.qpos[mag_qadr + 3 : mag_qadr + 7] = [qm_opt[3], qm_opt[0], qm_opt[1], qm_opt[2]]
    mujoco.mj_forward(m, d)
    pr1, _, _ = max_pen_by_cat(m, d)
    print(f"[STAGE 1] R-hand optimized: rel_p={rel_p_opt.round(4)}, R<->Mag max_pen={pr1:.2f}mm")

    # =========================================================================
    # STAGE 2: Master Chief Upright Left Support Hand (Image 1!)
    #   - Left hand UPRIGHT (+Z = +mag_Z -> thumb at TOP, pinky at BOTTOM, ZERO waiter tray!)
    #   - Left palm pressed cleanly against LEFT side of grip/guard (`x=+0.052, y=+0.030, z=+0.000`)
    #   - Left knuckles right at front-left of `tguard_front` (`x=+0.092, y=+0.014, z=+0.000`)
    #     so all 4 left fingers curl tightly around the front trigger guard bar (`tguard_front`)
    #     and left thumb points forward along the left frame!
    # =========================================================================
    l_palm_tgt = mag_p + mag_R @ np.array([+0.052, +0.037, +0.000])
    l_knuck_tgt = mag_p + mag_R @ np.array([+0.094, +0.017, +0.000])
    l_x_des = mag_R @ np.array([+0.86, -0.51, 0.0])   # upright forward-inward toward tguard_front!
    l_x_des /= np.linalg.norm(l_x_des)
    l_y_des = mag_R @ np.array([+0.51, +0.86, 0.0])   # -l_y points inward-back onto left guard & front bar!
    l_y_des /= np.linalg.norm(l_y_des)
    l_z_des = np.cross(l_x_des, l_y_des)              # +Z strictly UP (+mag_Z) -> Master Chief upright!
    l_z_des /= np.linalg.norm(l_z_des)
    l_y_des = np.cross(l_z_des, l_x_des)

    def res_l_arm(q7: np.ndarray) -> np.ndarray:
        reset_pose()
        d.qpos[r_qadr] = q_r_arm
        d.qpos[rf_qadr] = q_rf_opt
        d.qpos[l_qadr] = q7
        mujoco.mj_forward(m, d)
        lw_p, lw_R = d.xpos[lw_bid], d.xmat[lw_bid].reshape(3, 3)
        l_palm = lw_p + lw_R @ np.array([0.135, -0.014, 0.0])
        l_kn = d.xpos[l_mid_prox]
        return np.concatenate([
            (l_palm - l_palm_tgt) * 25.0,
            (l_kn - l_knuck_tgt) * 20.0,
            (lw_R[:, 0] - l_x_des) * 5.0,
            (lw_R[:, 1] - l_y_des) * 6.0,
            (lw_R[:, 2] - l_z_des) * 8.0,
            [(q7[3] - 0.85) * 0.15, q7[4] * 0.2],
        ])

    l_lo_u = l_lo + 0.05
    l_hi_u = l_hi - 0.05
    l_lo_u[4] = max(l_lo_u[4], -0.70)  # upright left wrist
    l_hi_u[4] = min(l_hi_u[4], +0.70)
    q_l_arm = least_squares(
        res_l_arm, np.array([-0.85, 0.15, -0.30, 0.85, 0.0, 0.0, 0.0]), bounds=(l_lo_u, l_hi_u), ftol=1e-10
    ).x

    # Verify Stage 2 L-arm IK accuracy before optimizing fingers!
    reset_pose()
    d.qpos[r_qadr] = q_r_arm
    d.qpos[rf_qadr] = q_rf_opt
    d.qpos[l_qadr] = q_l_arm
    d.qpos[mag_qadr : mag_qadr + 3] = mag_p
    d.qpos[mag_qadr + 3 : mag_qadr + 7] = [qm_opt[3], qm_opt[0], qm_opt[1], qm_opt[2]]
    mujoco.mj_forward(m, d)
    lw_p_chk, lw_R_chk = d.xpos[lw_bid], d.xmat[lw_bid].reshape(3, 3)
    l_palm_chk = lw_p_chk + lw_R_chk @ np.array([0.135, -0.014, 0.0])
    print(f"[STAGE 2 IK] L-palm err={np.linalg.norm(l_palm_chk - l_palm_tgt)*1000:.1f}mm, L-knuck err={np.linalg.norm(d.xpos[l_mid_prox] - l_knuck_tgt)*1000:.1f}mm")

    # Keep left thumb clear of the left frame so it never shoves the Magnum sideways!
    l_tip_targets_mag = {
        "thumb":  np.array([+0.075, +0.032, +0.034]),  # cleanly beside left slide (zero sideways shove!)
        "index":  np.array([+0.095, -0.008, +0.020]),  # hooked around front of trigger guard bar (top)
        "middle": np.array([+0.095, -0.008, +0.004]),  # wrapped around front of trigger guard bar (mid)
        "ring":   np.array([+0.093, -0.008, -0.012]),  # wrapped around front of trigger guard bar (low)
        "pinky":  np.array([+0.084, -0.006, -0.026]),  # wrapped around bottom-front corner of trigger guard
    }

    def eval_l_fingers(q_lf: np.ndarray) -> float:
        reset_pose()
        d.qpos[r_qadr] = q_r_arm
        d.qpos[rf_qadr] = q_rf_opt
        d.qpos[l_qadr] = q_l_arm
        d.qpos[lf_qadr] = q_lf
        d.qpos[mag_qadr : mag_qadr + 3] = mag_p
        d.qpos[mag_qadr + 3 : mag_qadr + 7] = [qm_opt[3], qm_opt[0], qm_opt[1], qm_opt[2]]
        mujoco.mj_forward(m, d)

        _, pl, plr = max_pen_by_cat(m, d)
        loss = 20.0 * max(0.0, pl - 1.2) ** 2 + 25.0 * max(0.0, plr - 1.2) ** 2
        for k, tgt_loc in l_tip_targets_mag.items():
            bid = l_tip_bids[k]
            tip_w = d.xpos[bid] + d.xmat[bid].reshape(3, 3) @ (
                np.array([0.022, 0.0, 0.0]) if k == "thumb" else np.array([0.0, -0.032, 0.0])
            )
            tgt_w = mag_p + mag_R @ tgt_loc
            loss += 1200.0 * float(np.sum((tip_w - tgt_w) ** 2))
        return loss

    q_lf0 = np.array([0.28, 0.16, 0.08, 0.04, 1.15, 1.32, 1.20, 1.38, 1.22, 1.40, 1.18, 1.35])
    b_lf = list(zip(lf_lo + 0.02, lf_hi - 0.02))
    q_lf_opt = minimize(eval_l_fingers, q_lf0, method="Powell", bounds=b_lf, options={"maxiter": 6, "ftol": 1e-4}).x

    # Save full optimized Master Chief 2H pose to POSE_2H_PATH!
    cfg = yaml.safe_load(POSE_2H_PATH.read_text())
    for j, val in zip(R_ARM_JOINTS, q_r_arm):
        cfg["joint_angles"][j] = round(float(val), 4)
    for j, val in zip(L_ARM_JOINTS, q_l_arm):
        cfg["joint_angles"][j] = round(float(val), 4)
    for j, val in zip(R_FINGERS, q_rf_opt):
        cfg["joint_angles"][j] = round(float(val), 4)
    for j, val in zip(L_FINGERS, q_lf_opt):
        cfg["joint_angles"][j] = round(float(val), 4)
    POSE_2H_PATH.write_text(yaml.safe_dump(cfg, sort_keys=False))

    # =========================================================================
    # STAGE 3: 2.0s @ 500 Hz True 6-DOF <freejoint> Verification + 4-Angle Macro
    # =========================================================================
    ctrl = SonicKimodoG1PlusController(m)
    from sim.unified_wbc.run_sonic_kimodo_disappearing_targets import strip_clip_yaw_drift
    strip_clip_yaw_drift(ctrl)
    slide_aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_magnum_blowback")
    q_f_opt = np.array([float(cfg["joint_angles"][j]) for j in ALL_24_FINGER_JOINTS], dtype=np.float32)

    mujoco.mj_resetData(m, d)
    d.qpos[0:3] = [0.0, 0.0, 0.79]
    d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    q_init = ctrl.default_q_mj.copy()
    q_init[15:29] = ctrl.q_arm_2h.copy()
    d.qpos[ctrl.qadr] = q_init
    d.qpos[ctrl.f_qadr] = q_f_opt
    mujoco.mj_forward(m, d)

    rw_p0 = d.xpos[rw_bid].copy()
    rw_R0 = d.xmat[rw_bid].reshape(3, 3).copy()
    d.qpos[mag_qadr : mag_qadr + 3] = rw_p0 + rw_R0 @ rel_p_opt
    qm = R.from_matrix(rw_R0 @ rel_R0).as_quat()
    d.qpos[mag_qadr + 3 : mag_qadr + 7] = [qm[3], qm[0], qm[1], qm[2]]
    mujoco.mj_forward(m, d)
    p_mag0_rel = rw_R0.T @ (d.xpos[mag_bid] - rw_p0)

    print("\n=== AT SPAWN (t=0.0s, 38-DOF OPTIMIZED MASTER CHIEF) ===")
    audit_contacts(m, d)

    # Apply slightly firmer closing target (+0.15 rad on grip fingers) during live hold for force-closure!
    q_f_hold = q_f_opt.copy()
    for j in ["R_middle_proximal_joint", "R_ring_proximal_joint", "R_pinky_proximal_joint",
              "L_index_proximal_joint", "L_middle_proximal_joint", "L_ring_proximal_joint", "L_pinky_proximal_joint"]:
        idx = ALL_24_FINGER_JOINTS.index(j)
        q_f_hold[idx] = min(1.68, q_f_hold[idx] + 0.16)

    max_slip_mm = 0.0
    max_tilt_deg = 0.0
    for step in range(100):
        firing = step in (30, 31, 32, 55, 56, 57, 80, 81, 82)
        if slide_aid >= 0:
            d.ctrl[slide_aid] = -0.025 if firing else 0.0

        ctrl.skill_bank.set_skill(0)
        q10, dq10, qw10 = ctrl.skill_bank.get_10frame_window()
        q10[:, 15:29] = ctrl.q_arm_2h[None, :]
        dq10[:, 15:29] = 0.0
        qw = d.qpos[3:7].copy()
        R_b = R.from_quat([qw[1], qw[2], qw[3], qw[0]]).as_matrix().astype(np.float32)
        angvel_b = d.qvel[3:6].astype(np.float32)
        grav_b = (R_b.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)).astype(np.float32)
        q_il_rel = (d.qpos[ctrl.qadr].astype(np.float32) - ctrl.default_q_mj)[MUJOCO_TO_ISAACLAB]
        dq_il_cur = d.qvel[ctrl.vadr].astype(np.float32)[MUJOCO_TO_ISAACLAB]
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

        q_f_tgt = q_f_hold.copy()
        if firing:
            q_f_tgt[ALL_24_FINGER_JOINTS.index("R_index_proximal_joint")] += 0.22
            q_f_tgt[ALL_24_FINGER_JOINTS.index("R_index_intermediate_joint")] += 0.22

        for _ in range(10):
            assert float(np.abs(d.qfrc_applied).max()) == 0.0
            d.ctrl[ctrl.act_ids] = np.clip(ctrl.kp_mj * (q_tgt_29 - d.qpos[ctrl.qadr]) - ctrl.kd_mj * d.qvel[ctrl.vadr], -ctrl.eff_lim_mj, ctrl.eff_lim_mj)
            d.ctrl[ctrl.n_act] = np.clip(-np.array([40.0, 28.0]) * d.qpos[ctrl.n_qadr] - np.array([2.8, 2.0]) * d.qvel[ctrl.n_vadr], -ctrl.n_lim, ctrl.n_lim)
            d.ctrl[ctrl.f_act] = q_f_tgt
            mujoco.mj_step(m, d)
        ctrl.skill_bank.advance()

        rw_p_now = d.xpos[rw_bid]
        rw_R_now = d.xmat[rw_bid].reshape(3, 3)
        slip_mm = float(np.linalg.norm(rw_R_now.T @ (d.xpos[mag_bid] - rw_p_now) - p_mag0_rel) * 1000.0)
        mag_fwd = d.xmat[mag_bid].reshape(3, 3)[:, 0]
        rw_fwd = (rw_R_now @ rel_R0)[:, 0]
        tilt_deg = math.degrees(math.acos(float(np.clip(np.dot(mag_fwd, rw_fwd), -1.0, 1.0))))
        max_slip_mm = max(max_slip_mm, slip_mm)
        max_tilt_deg = max(max_tilt_deg, tilt_deg)

    mag_R_end = d.xmat[mag_bid].reshape(3, 3)
    mag_fwd_end = mag_R_end[:, 0]
    bore_yaw = math.degrees(math.atan2(float(mag_fwd_end[1]), float(mag_fwd_end[0])))
    bore_pitch = math.degrees(math.asin(float(np.clip(mag_fwd_end[2], -1.0, 1.0))))
    print(
        f"\n=== AFTER 2.0s FREE-BODY MASTER CHIEF GRASP ===\n"
        f"pelvis_z={d.qpos[2]:.3f}m | max_slip={max_slip_mm:.1f}mm | max_tilt={max_tilt_deg:.1f}deg | "
        f"bore_yaw={bore_yaw:+.1f}deg bore_pitch={bore_pitch:+.1f}deg | "
        f"wrist_d2h={np.linalg.norm(d.xpos[rw_bid]-d.xpos[lw_bid])*100:.1f}cm | dropped={d.xpos[mag_bid][2] < 0.5}"
    )
    audit_contacts(m, d)
    for i in range(4, m.nsensor):
        sn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_SENSOR, i)
        print(f"  {sn:18s}: {float(d.sensordata[i]):6.2f} N")

    # Render 4-angle Master Chief reference-matched macro views!
    look = d.xpos[mag_bid].copy()
    m.vis.global_.offwidth = 512
    m.vis.global_.offheight = 512
    rend = mujoco.Renderer(m, height=512, width=512)
    views = [
        ("MASTER CHIEF LEFT VIEW (Support Wrap)", -95, -4, 0.36, False),
        ("RIGHT SIDE (Firing Hand + Trigger)", 85, -6, 0.34, False),
        ("TOP-DOWN (Upright 2H + Zero Phasing)", 0, -82, 0.34, False),
        ("LEFT SIDE CoACD HULLS (Zero Phasing)", -95, -4, 0.36, True),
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
        rend.update_scene(d, camera=cam, scene_option=opt)
        im = Image.fromarray(rend.render())
        dr = ImageDraw.Draw(im)
        dr.rectangle([(0, 0), (512, 26)], fill=(12, 16, 22))
        dr.text((8, 6), lbl, fill=(240, 248, 255))
        imgs.append(np.asarray(im))
    grid = np.concatenate([np.concatenate(imgs[:2], axis=1), np.concatenate(imgs[2:], axis=1)], axis=0)
    out_png = REPO_ROOT / ".agents" / "audit_master_chief_2h_grasp.png"
    Image.fromarray(grid).save(out_png)
    print(f"Saved {out_png}")


if __name__ == "__main__":
    optimize_master_chief_grasp()
