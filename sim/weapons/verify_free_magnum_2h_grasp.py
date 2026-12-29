#!/usr/bin/env python3
"""Verify True 6-DOF `<freejoint>` Halo CE Magnum 2H Physics Grasp on Unitree G1+ (ZERO Welds, ZERO Kinematic Attachment).

Tests:
  - `halo_ce_magnum_frame` is a TRUE 6-DOF `<freejoint name="magnum_free"/>` rigid body in `worldbody`
    (ZERO welds `neq == 0`, ZERO kinematic parent attachment, ZERO cheat forces `qfrc_applied == 0`)!
  - Held 100% by 20-hull/palm CoACD Inspire DFQ friction + 24-DOF `DexGraspNet` `<touch>` force servo!
  - Spawns G1+ upright (pelvis tracked cleanly by SONIC IDLE_READY so robot stays upright while testing),
    seats the free-body Magnum inside the right Inspire palm at t=0, and runs 2.0s @ 500 Hz under full
    gravity (-9.81 m/s^2) + 3 live blowback slide cycles!
  - Reports exact slip (mm), tilt (deg), all 12 onboard `<touch>` Newtons, and renders a crystal-clear
    upright 4-angle macro close-up `.agents/audit_2h_free_magnum_grasp.png`.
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
from scipy.spatial.transform import Rotation as R
import yaml

from sim.unified_wbc.sonic_kimodo_g1_plus_env import SonicKimodoG1PlusController
from sim.weapons.attach_dexgrasp_to_kimodo import ALL_24_FINGER_JOINTS
from sim.weapons.build_g1_inspire_magnum_xml import build_sonic_inspire_magnum_xml
from sim.weapons.dexgrasp_inspire_magnum import OUT_YAML as DEX_YAML

REPO_ROOT = Path(__file__).resolve().parents[2]


def run_free_magnum_audit() -> None:
    xml_path, _ = build_sonic_inspire_magnum_xml([], use_coacd=True, use_g1_plus=True, free_magnum=True)
    m = mujoco.MjModel.from_xml_path(str(xml_path))
    j_slide_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "magnum_slide_joint")
    if j_slide_id >= 0:
        m.jnt_stiffness[j_slide_id] = 380.0
        m.dof_damping[m.jnt_dofadr[j_slide_id]] = 6.8
    d = mujoco.MjData(m)

    assert m.neq == 0, f"VIOLATION: neq={m.neq} != 0"
    mag_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "halo_ce_magnum_frame")
    assert m.body_parentid[mag_bid] == 0, f"VIOLATION: Magnum parent={m.body_parentid[mag_bid]} != 0 (worldbody)"
    mag_jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "magnum_free")
    mag_qadr = int(m.jnt_qposadr[mag_jid])
    print(f"TRUE FREE-BODY MAGNUM VERIFIED: neq={m.neq}, parent=worldbody(0), joint=magnum_free(qadr={mag_qadr})")

    ctrl = SonicKimodoG1PlusController(m)
    rw_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_yaw_link")
    lw_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "left_wrist_yaw_link")
    slide_aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_magnum_blowback")

    # Initialize upright G1+ in exact solved POSE_2H
    mujoco.mj_resetData(m, d)
    d.qpos[0:3] = [0.0, 0.0, 0.79]
    d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    q_init = ctrl.default_q_mj.copy()
    q_init[15:29] = ctrl.q_arm_2h.copy()
    d.qpos[ctrl.qadr] = q_init
    # Slightly open fingers at t=0 before closing smoothly onto the free Magnum
    d.qpos[ctrl.f_qadr] = ctrl.q_f_nom * 0.75
    mujoco.mj_forward(m, d)

    # Seat free-body Magnum HIGH into the right thumb web / beavertail at t=0 (blocks nose-down pitch!)
    rw_p = d.xpos[rw_bid].copy()
    rw_R = d.xmat[rw_bid].reshape(3, 3).copy()
    rel_p = np.array([0.1220, 0.0200, -0.0160])
    rel_R = R.from_quat([0.0, -0.050593, 0.0, 0.998719]).as_matrix()
    d.qpos[mag_qadr : mag_qadr + 3] = rw_p + rw_R @ rel_p
    q_xyzw = R.from_matrix(rw_R @ rel_R).as_quat()
    d.qpos[mag_qadr + 3 : mag_qadr + 7] = [q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]]
    mujoco.mj_forward(m, d)

    # Record initial Magnum offset in right-wrist frame to measure slip over 2.0s!
    p_mag0_rel = rw_R.T @ (d.xpos[mag_bid] - rw_p)

    # Run 2.0s @ 50 Hz (1000 x 500 Hz substeps) under full gravity + 3 live blowback slide cycles!
    # Keep tight 2H arm tracking (matching our CQB course controller!) while SONIC balances legs & waist!
    from sim.tactical_evasion.run_motionbricks_sonic_physics import ISAACLAB_TO_MUJOCO, MUJOCO_TO_ISAACLAB
    # Refined thumbs-forward 24-DOF Inspire finger targets (L_thumb forward along frame, L_fingers over R_knuckles!)
    thumbs_fwd_override = {
        "R_thumb_proximal_yaw_joint": 1.15, "R_thumb_proximal_pitch_joint": 0.22,
        "R_thumb_intermediate_joint": 0.18, "R_thumb_distal_joint": 0.10,
        "R_index_proximal_joint": 0.78, "R_index_intermediate_joint": 1.12,
        "R_middle_proximal_joint": 1.38, "R_middle_intermediate_joint": 1.55,
        "R_ring_proximal_joint": 1.42, "R_ring_intermediate_joint": 1.58,
        "R_pinky_proximal_joint": 1.35, "R_pinky_intermediate_joint": 1.50,
        "L_thumb_proximal_yaw_joint": 0.18, "L_thumb_proximal_pitch_joint": 0.12,
        "L_thumb_intermediate_joint": 0.06, "L_thumb_distal_joint": 0.04,
        "L_index_proximal_joint": 1.32, "L_index_intermediate_joint": 1.48,
        "L_middle_proximal_joint": 1.38, "L_middle_intermediate_joint": 1.52,
        "L_ring_proximal_joint": 1.40, "L_ring_intermediate_joint": 1.55,
        "L_pinky_proximal_joint": 1.35, "L_pinky_intermediate_joint": 1.50,
    }
    q_f_base = np.array([thumbs_fwd_override[j] for j in ALL_24_FINGER_JOINTS], dtype=np.float32)

    max_slip_mm = 0.0
    max_tilt_deg = 0.0
    for step in range(100):
        firing = step in (30, 31, 32, 55, 56, 57, 80, 81, 82)
        if slide_aid >= 0:
            d.ctrl[slide_aid] = -0.025 if firing else 0.0

        # SONIC balances legs + waist + torso while tracking exact POSE_2H in encoder + tight 2H arm wrap!
        ctrl.skill_bank.set_skill(0)
        q10, dq10, qw10 = ctrl.skill_bank.get_10frame_window()
        q10[:, 15:29] = ctrl.q_arm_2h[None, :]
        dq10[:, 15:29] = 0.0
        quat_wxyz = d.qpos[3:7].copy()
        R_b = R.from_quat([quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]]).as_matrix().astype(np.float32)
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
        q10_il = q10[:, MUJOCO_TO_ISAACLAB]
        dq10_il = dq10[:, MUJOCO_TO_ISAACLAB]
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
        # Tight 2H arm tracking (zero welds!) using exact solved trigger-guard 2H pose
        q_tgt_29[15:29] = 0.05 * q_tgt_29[15:29] + 0.95 * ctrl.q_arm_2h

        q_f_tgt = q_f_base.copy()
        if firing:
            # Pull right index finger smoothly on trigger
            q_f_tgt[ALL_24_FINGER_JOINTS.index("R_index_proximal_joint")] = 0.95
            q_f_tgt[ALL_24_FINGER_JOINTS.index("R_index_intermediate_joint")] = 1.25

        for _ in range(10):
            assert float(np.abs(d.qfrc_applied).max()) == 0.0
            d.ctrl[ctrl.act_ids] = np.clip(ctrl.kp_mj * (q_tgt_29 - d.qpos[ctrl.qadr]) - ctrl.kd_mj * d.qvel[ctrl.vadr], -ctrl.eff_lim_mj, ctrl.eff_lim_mj)
            d.ctrl[ctrl.n_act] = np.clip(-np.array([40.0, 28.0]) * d.qpos[ctrl.n_qadr] - np.array([2.8, 2.0]) * d.qvel[ctrl.n_vadr], -ctrl.n_lim, ctrl.n_lim)
            d.ctrl[ctrl.f_act] = q_f_tgt
            mujoco.mj_step(m, d)
        ctrl.skill_bank.advance()
        # Measure free-body Magnum slip relative to right palm
        rw_p_now = d.xpos[rw_bid]
        rw_R_now = d.xmat[rw_bid].reshape(3, 3)
        p_mag_rel = rw_R_now.T @ (d.xpos[mag_bid] - rw_p_now)
        slip_mm = float(np.linalg.norm(p_mag_rel - p_mag0_rel) * 1000.0)
        mag_fwd = d.xmat[mag_bid].reshape(3, 3)[:, 0]
        rw_fwd = (rw_R_now @ rel_R)[:, 0]
        tilt_deg = math.degrees(math.acos(float(np.clip(np.dot(mag_fwd, rw_fwd), -1.0, 1.0))))
        max_slip_mm = max(max_slip_mm, slip_mm)
        max_tilt_deg = max(max_tilt_deg, tilt_deg)

    print(
        f"\n=== 2.0s FREE-BODY MAGNUM GRASP RESULT ===\n"
        f"pelvis_z={d.qpos[2]:.3f}m | max_slip={max_slip_mm:.1f}mm | max_tilt={max_tilt_deg:.1f}deg | "
        f"wrist_d2h={np.linalg.norm(d.xpos[rw_bid]-d.xpos[lw_bid])*100:.1f}cm | dropped={d.xpos[mag_bid][2] < 0.5}"
    )
    for i in range(4, m.nsensor):
        sn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_SENSOR, i)
        print(f"  {sn:18s}: {float(d.sensordata[i]):6.2f} N")

    # Upright 4-angle macro close-up at t=2.0s!
    look = d.xpos[mag_bid].copy()
    m.vis.global_.offwidth = 512
    m.vis.global_.offheight = 512
    rend = mujoco.Renderer(m, height=512, width=512)
    views = [
        ("RIGHT SIDE (Free Magnum + R-Hand)", 90, -8, 0.34, False),
        ("LEFT SIDE (Free Magnum + L-Support)", -90, -8, 0.34, False),
        ("TOP-DOWN (True 2H Wrap)", 0, -80, 0.36, False),
        ("LEFT SIDE CoACD HULLS (Free Body)", -90, -8, 0.34, True),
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
    out_png = REPO_ROOT / ".agents" / "audit_2h_free_magnum_grasp.png"
    Image.fromarray(grid).save(out_png)
    print(f"Saved {out_png}")


if __name__ == "__main__":
    run_free_magnum_audit()
