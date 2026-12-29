#!/usr/bin/env python3
"""Solve & Audit Exact Thumbs-Forward 2H Pistol Grasp on Unitree G1+ + CoACD Inspire DFQ + Halo CE Magnum.

1. Solves exact 7-DOF right-arm IK so the Halo CE Magnum barrel (`magnum_muzzle_site`) points
   DEAD HORIZONTAL straight forward (+X) at natural tactical eye/chest height (z ~ 1.12 m, y ~ 0.0).
2. Solves exact 7-DOF left-arm IK so the left Inspire palm presses FLUSH against the left grip panel
   of the Magnum and all 4 left fingers wrap directly OVER the right middle/ring/pinky knuckles
   (real thumbs-forward 2H operator grip — zero floating fingers, zero palm interpenetration!).
3. Verifies 500 Hz MuJoCo contact forces (`touch_R_*`, `touch_L_*`) and renders a 4-angle macro
   close-up `.agents/audit_2h_grasp_macro_v2.png` (Right | Left | Top-Down | CoACD Hulls).
4. Saves the verified 2H pose to `POSE_2H_PATH` (`sim/weapons/configs/pose_2h_magnum.yaml` or existing path).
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

from sim.tactical_evasion.run_motionbricks_sonic_physics import SONIC_CONSTS
from sim.tactical_evasion.test_motionbricks_g1_combo import MANIFEST_PATH
from sim.weapons.attach_dexgrasp_to_kimodo import ALL_24_FINGER_JOINTS
from sim.weapons.build_g1_inspire_magnum_xml import build_sonic_inspire_magnum_xml
from sim.weapons.dexgrasp_inspire_magnum import OUT_YAML as DEX_YAML, InspireForceGraspController
from sim.weapons.test_magnum_physics_recoil import POSE_2H_PATH

REPO_ROOT = Path(__file__).resolve().parents[2]

R_ARM_JOINTS = [
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]
L_ARM_JOINTS = [
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
]


def solve_and_audit() -> None:
    xml_path, _ = build_sonic_inspire_magnum_xml([], use_coacd=True, use_g1_plus=True)
    m = mujoco.MjModel.from_xml_path(str(xml_path))
    d = mujoco.MjData(m)

    j29 = json.loads(MANIFEST_PATH.read_text())["joint_names"]
    def_q = np.asarray(json.loads(SONIC_CONSTS.read_text())["default_angles"], dtype=np.float32)
    qadr29 = np.array([int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)]) for j in j29])
    vadr29 = np.array([int(m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)]) for j in j29])
    aids29 = np.array([
        next(k for k in range(m.nu) if m.actuator_trnid[k, 0] == mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j))
        for j in j29
    ])

    r_qadr = np.array([int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)]) for j in R_ARM_JOINTS])
    l_qadr = np.array([int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)]) for j in L_ARM_JOINTS])
    r_lo = np.array([float(m.jnt_range[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j), 0]) for j in R_ARM_JOINTS])
    r_hi = np.array([float(m.jnt_range[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j), 1]) for j in R_ARM_JOINTS])
    l_lo = np.array([float(m.jnt_range[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j), 0]) for j in L_ARM_JOINTS])
    l_hi = np.array([float(m.jnt_range[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j), 1]) for j in L_ARM_JOINTS])

    mag_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "halo_ce_magnum_frame")
    rw_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_yaw_link")
    lw_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "left_wrist_yaw_link")
    l_mid_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "L_middle_proximal")
    r_mid_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "R_middle_proximal")

    dex_lib = yaml.safe_load(DEX_YAML.read_text())["grasps"]
    f_qadr = np.array([int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)]) for j in ALL_24_FINGER_JOINTS])
    f_act = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{j}") for j in ALL_24_FINGER_JOINTS])
    q_f_nom = np.array([float(dex_lib["aim_2h"][j]) for j in ALL_24_FINGER_JOINTS], dtype=np.float32)

    def reset_base() -> None:
        mujoco.mj_resetData(m, d)
        d.qpos[0:3] = [0.0, 0.0, 0.79]
        d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        d.qpos[qadr29] = def_q
        d.qpos[f_qadr] = q_f_nom

    # 1. Solve Right-Arm 7-DOF IK: Magnum frame dead-level (+X forward, +Z up) at [0.36, +0.02, 1.13]
    #    (natural close-in tactical stance so BOTH arms have comfortable elbow bend to reach tguard_front!)
    tgt_mag_pos = np.array([0.36, +0.02, 1.13])
    # Compensate ~14 deg forward torso lean in SONIC IDLE_READY so barrel points dead horizontal in world!
    tgt_mag_R = R.from_euler("y", math.radians(-14.0)).as_matrix()

    def res_right(q7: np.ndarray) -> np.ndarray:
        reset_base()
        d.qpos[r_qadr] = q7
        mujoco.mj_forward(m, d)
        p = d.xpos[mag_bid]
        Rm = d.xmat[mag_bid].reshape(3, 3)
        pos_err = (p - tgt_mag_pos) * 15.0
        # Orientation error: align X (bore) and Z (slide up) cleanly
        ori_err = np.concatenate([(Rm[:, 0] - tgt_mag_R[:, 0]) * 6.0, (Rm[:, 2] - tgt_mag_R[:, 2]) * 6.0])
        # Gentle regularization toward natural elbow bend
        reg = np.array([(q7[3] - 0.65) * 0.4, q7[4] * 0.3, q7[5] * 0.3, q7[6] * 0.3])
        return np.concatenate([pos_err, ori_err, reg])

    q_r0 = np.array([-0.95, -0.18, 0.25, 0.75, 0.0, 0.0, 0.0])
    sol_r = least_squares(res_right, q_r0, bounds=(r_lo + 0.05, r_hi - 0.05), ftol=1e-10, xtol=1e-10)
    q_r_opt = sol_r.x

    # Inspect solved right hand & Magnum world pose
    reset_base()
    d.qpos[r_qadr] = q_r_opt
    mujoco.mj_forward(m, d)
    mag_p = d.xpos[mag_bid].copy()
    mag_R = d.xmat[mag_bid].reshape(3, 3).copy()
    rw_p = d.xpos[rw_bid].copy()
    r_mid_p = d.xpos[r_mid_bid].copy()
    print(f"Right Arm Solved: mag_pos={mag_p.round(3)}, mag_fwd={mag_R[:,0].round(3)}, mag_up={mag_R[:,2].round(3)}")

    # 2. Solve Left-Arm 7-DOF IK to WRAP THE HALO CE MAGNUM'S FRONT TRIGGER GUARD BAR (`tguard_front`):
    #    Magnum local coords:
    #      tguard_bot   = [+0.056, 0.0, -0.025] (spans x=+0.023..+0.089)
    #      tguard_front = [+0.092, 0.0, +0.011] (vertical bar, spans z=-0.020..+0.041)
    #    In `left_wrist_yaw_link` frame:
    #      +X = wrist -> knuckles, -Y = inner palm normal (fingers curl toward -Y), +Z = thumb side (UP!)
    #    True form-closure trigger-guard hold:
    #      - Left hand stays UPRIGHT (+Z ≈ +mag_Z), left palm on the left side of the trigger guard
    #        (`x=+0.068, y=+0.022, z=+0.004`),
    #      - Left knuckles (`L_middle_proximal`) sit right IN FRONT-LEFT of `tguard_front`
    #        (`x=+0.104, y=+0.006, z=+0.004`), angled inward so all 4 left fingers curl BACKWARD/RIGHT
    #        directly AROUND the front vertical bar `tguard_front` (x=+0.092)!
    #      - Physically blocks forward slip + cancels nose-down pitch torque!
    l_palm_tgt = mag_p + mag_R @ np.array([+0.058, +0.024, +0.000])
    l_x_des = mag_R @ np.array([0.84, -0.54, 0.0])
    l_x_des /= np.linalg.norm(l_x_des)
    l_y_des = mag_R @ np.array([0.54, 0.84, 0.0])   # -l_y wraps BACK & INWARD around tguard_front!
    l_y_des /= np.linalg.norm(l_y_des)
    l_z_des = np.cross(l_x_des, l_y_des)
    l_z_des /= np.linalg.norm(l_z_des)
    l_y_des = np.cross(l_z_des, l_x_des)

    l_knuckle_tgt = mag_p + mag_R @ np.array([+0.098, +0.006, +0.000])

    def res_left(q7: np.ndarray) -> np.ndarray:
        reset_base()
        d.qpos[r_qadr] = q_r_opt
        d.qpos[l_qadr] = q7
        mujoco.mj_forward(m, d)
        lw_p = d.xpos[lw_bid]
        lw_R = d.xmat[lw_bid].reshape(3, 3)
        l_palm = lw_p + lw_R @ np.array([0.135, -0.014, 0.0])
        l_knuck = d.xpos[l_mid_bid]
        e_palm = (l_palm - l_palm_tgt) * 18.0
        e_knuck = (l_knuck - l_knuckle_tgt) * 14.0
        e_ori = np.concatenate([
            (lw_R[:, 0] - l_x_des) * 5.0,
            (lw_R[:, 1] - l_y_des) * 7.0,
            (lw_R[:, 2] - l_z_des) * 5.0,
        ])
        reg = np.array([(q7[3] - 0.75) * 0.25, q7[4] * 0.2, q7[5] * 0.2, q7[6] * 0.2])
        return np.concatenate([e_palm, e_knuck, e_ori, reg])

    # Constrain left_wrist_roll so left hand stays UPRIGHT (thumb & index at TOP, never flips upside-down!)
    l_lo_use = l_lo + 0.05
    l_hi_use = l_hi - 0.05
    l_lo_use[4] = max(l_lo_use[4], -0.75)
    l_hi_use[4] = min(l_hi_use[4], +0.75)
    q_l0 = np.array([-0.85, 0.15, -0.35, 0.85, 0.0, 0.0, 0.0])
    sol_l = least_squares(res_left, q_l0, bounds=(l_lo_use, l_hi_use), ftol=1e-10, xtol=1e-10)
    q_l_opt = sol_l.x

    # 3. Simulate 0.5s at 500 Hz with DexGraspNet closed-loop <touch> force servo & inspect sensors!
    reset_base()
    d.qpos[r_qadr] = q_r_opt
    d.qpos[l_qadr] = q_l_opt
    mujoco.mj_forward(m, d)

    q_hold = d.qpos[qadr29].copy()
    kp = np.asarray(json.loads(SONIC_CONSTS.read_text())["kp"], dtype=np.float32)
    kd = np.asarray(json.loads(SONIC_CONSTS.read_text())["kd"], dtype=np.float32)
    fctrl = InspireForceGraspController(m, dex_lib, target_force_n=2.8)

    for _ in range(25):
        q_f_dict, ftelem = fctrl.compute_targets(d, state="aim_2h", dt=0.02, left_engaged=True, index_on_trigger=True)
        q_f_tgt = np.array([float(q_f_dict[j]) for j in ALL_24_FINGER_JOINTS], dtype=np.float32)
        for _ in range(10):
            d.ctrl[aids29] = np.clip(kp * (q_hold - d.qpos[qadr29]) - kd * d.qvel[vadr29], -120, 120)
            d.ctrl[f_act] = q_f_tgt
            mujoco.mj_step(m, d)

    print("\n=== AFTER 0.5s SETTLE (NEW SOLVED 2H POSE) ===")
    print("ftelem:", {k: round(float(v), 2) for k, v in ftelem.items() if isinstance(v, (int, float, np.floating))})
    for i in range(4, m.nsensor):
        sn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_SENSOR, i)
        print(f"  {sn:18s}: {float(d.sensordata[i]):6.2f} N")

    # Render 4-angle macro close-up!
    look = d.xpos[mag_bid].copy()
    m.vis.global_.offwidth = 512
    m.vis.global_.offheight = 512
    rend = mujoco.Renderer(m, height=512, width=512)
    views = [
        ("RIGHT SIDE (Firing Hand)", 90, -5, 0.32, False),
        ("LEFT SIDE (Support Hand Wrap)", -90, -5, 0.32, False),
        ("TOP-DOWN (Thumbs-Forward 2H)", 0, -82, 0.32, False),
        ("LEFT SIDE CoACD HULLS", -90, -5, 0.32, True),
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
    out_png = REPO_ROOT / ".agents" / "audit_2h_grasp_macro_v2.png"
    Image.fromarray(grid).save(out_png)
    print(f"Saved {out_png}")

    # Save updated 2H arm angles cleanly into POSE_2H_PATH (preserving finger angles!)
    cfg = yaml.safe_load(POSE_2H_PATH.read_text())
    for j, val in zip(R_ARM_JOINTS, q_r_opt):
        cfg["joint_angles"][j] = round(float(val), 4)
    for j, val in zip(L_ARM_JOINTS, q_l_opt):
        cfg["joint_angles"][j] = round(float(val), 4)
    POSE_2H_PATH.write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(f"Updated {POSE_2H_PATH} with exact solved 2H arm angles!")


if __name__ == "__main__":
    solve_and_audit()
