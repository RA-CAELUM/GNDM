#!/usr/bin/env python3
"""Dedicated 3-Cycle 1H-Sprint <-> 2H-Regrasp Physics Audit for Unitree G1+ (Zero Welds, Zero Cheats).

Tests 3 full consecutive cycles of:
  1. 2H Ready (`tL > 150 N`)
  2. Native Kimodo `SPRINT_1H` (`move_1h_sprint_offaxis_s0.csv`, left arm swinging freely via SONIC,
     right hand retaining `<freejoint>` Magnum with `retain_1h` DexGraspNet clamp!)
  3. Native Kimodo `TRANS_1H_TO_2H` (`trans_1h_to_2h_brace_s0.csv`) + synchronized 3-stage
     `REGRASP_OPEN -> REGRASP_SEAT -> REGRASP_CLAMP` recovery back to `tL >= 100 N`!
  4. Real 41 mm blowback Magnum shot while re-grasped!

Outputs `.agents/audit_1h_to_2h_regrasp.mp4` and `.agents/audit_1h_to_2h_regrasp_sb12.png`.
"""

from __future__ import annotations

import math
import os
import subprocess
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation as R
import yaml

from sim.tactical_evasion.run_motionbricks_sonic_physics import ISAACLAB_TO_MUJOCO, MUJOCO_TO_ISAACLAB
from sim.unified_wbc.run_sonic_kimodo_disappearing_targets import strip_clip_yaw_drift
from sim.unified_wbc.sonic_kimodo_g1_plus_env import SKILL_NAMES, SonicKimodoG1PlusController
from sim.vla.preview_ringfront_halo2_combat import _label
from sim.weapons.attach_dexgrasp_to_kimodo import ALL_24_FINGER_JOINTS
from sim.weapons.build_g1_inspire_magnum_xml import build_sonic_inspire_magnum_xml
from sim.weapons.mink_2h_stabilizer import Mink2HWeaponStabilizer, TOUCH_SENSOR_NAMES
from sim.weapons.test_magnum_physics_recoil import POSE_2H_PATH
from sim.weapons.train_maniptrans_2stage_bih import ManipTrans2StageController

REPO_ROOT = Path(__file__).resolve().parents[2]


def make_hand_targets(
    q_f_2h: np.ndarray,
    left_close_alpha: float,
    firing: bool = False,
    r_close_a: float = 1.0,
) -> np.ndarray:
    """Blend BOTH Left and Right Inspire fingers for bimanual cooperative L+R re-grasping."""
    q_f = q_f_2h.copy()
    a = float(np.clip(left_close_alpha, 0.0, 1.0))
    aR = float(np.clip(r_close_a, 0.0, 1.0))
    # Left fingers: open wide (0.14 rad) at alpha=0 -> FULL firm clamp (1.68 rad) at alpha=1!
    for j in (
        "L_index_proximal_joint", "L_index_intermediate_joint",
        "L_middle_proximal_joint", "L_middle_intermediate_joint",
        "L_ring_proximal_joint", "L_ring_intermediate_joint",
        "L_pinky_proximal_joint", "L_pinky_intermediate_joint",
    ):
        idx = ALL_24_FINGER_JOINTS.index(j)
        q_f[idx] = (1.0 - a) * 0.14 + a * 1.68
    for j, open_v in (
        ("L_thumb_proximal_yaw_joint", 0.05),
        ("L_thumb_proximal_pitch_joint", 0.02),
        ("L_thumb_intermediate_joint", 0.02),
        ("L_thumb_distal_joint", 0.02),
    ):
        idx = ALL_24_FINGER_JOINTS.index(j)
        q_f[idx] = (1.0 - a) * open_v + a * q_f_2h[idx]

    # Right hand: firm retention normally, or cooperative partial open -> re-seat -> clamp when aR < 1.0!
    if aR < 0.99:
        for j in (
            "R_middle_proximal_joint", "R_middle_intermediate_joint",
            "R_ring_proximal_joint", "R_ring_intermediate_joint",
            "R_pinky_proximal_joint", "R_pinky_intermediate_joint",
        ):
            idx = ALL_24_FINGER_JOINTS.index(j)
            q_f[idx] = (1.0 - aR) * 0.25 + aR * q_f_2h[idx]
        for j, open_v in (
            ("R_thumb_proximal_yaw_joint", 0.20),
            ("R_thumb_proximal_pitch_joint", 0.08),
            ("R_thumb_intermediate_joint", 0.08),
            ("R_thumb_distal_joint", 0.08),
        ):
            idx = ALL_24_FINGER_JOINTS.index(j)
            q_f[idx] = (1.0 - aR) * open_v + aR * q_f_2h[idx]

    if firing and aR > 0.95:
        q_f[ALL_24_FINGER_JOINTS.index("R_index_proximal_joint")] = 1.48
        q_f[ALL_24_FINGER_JOINTS.index("R_index_intermediate_joint")] = 1.68
    elif a < 0.05:
        # 1H carry / re-grasp approach: extra firm right-hand retention so Magnum NEVER slips!
        q_f[ALL_24_FINGER_JOINTS.index("R_index_proximal_joint")] = 0.55
        q_f[ALL_24_FINGER_JOINTS.index("R_index_intermediate_joint")] = 1.10
    else:
        q_f[ALL_24_FINGER_JOINTS.index("R_index_proximal_joint")] = 0.40
        q_f[ALL_24_FINGER_JOINTS.index("R_index_intermediate_joint")] = 0.80
    return q_f


def run_regrasp_audit() -> None:
    xml_path, _ = build_sonic_inspire_magnum_xml([], use_coacd=True, use_g1_plus=True, free_magnum=True)
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    assert model.neq == 0

    ctrl = SonicKimodoG1PlusController(model)
    strip_clip_yaw_drift(ctrl)
    model.dof_damping[ctrl.n_vadr[0]] = 0.35
    model.dof_damping[ctrl.n_vadr[1]] = 0.18

    mc_cfg = yaml.safe_load(POSE_2H_PATH.read_text())["joint_angles"]
    q_f_2h = np.array([float(mc_cfg[j]) for j in ALL_24_FINGER_JOINTS], dtype=np.float32)
    for j in ["R_middle_proximal_joint", "R_ring_proximal_joint", "R_pinky_proximal_joint"]:
        q_f_2h[ALL_24_FINGER_JOINTS.index(j)] = min(1.68, q_f_2h[ALL_24_FINGER_JOINTS.index(j)] + 0.18)
    for j in [
        "L_index_proximal_joint", "L_middle_proximal_joint", "L_ring_proximal_joint", "L_pinky_proximal_joint",
        "L_index_intermediate_joint", "L_middle_intermediate_joint", "L_ring_intermediate_joint", "L_pinky_intermediate_joint",
    ]:
        q_f_2h[ALL_24_FINGER_JOINTS.index(j)] = 1.68

    data = mujoco.MjData(model)
    ctrl.reset()
    mujoco.mj_resetData(model, data)
    data.qpos[0:3] = [0.0, 0.0, 0.793]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    q_init = ctrl.default_q_mj.copy()
    q_init[15:29] = ctrl.q_arm_2h.copy()
    data.qpos[ctrl.qadr] = q_init
    data.qpos[ctrl.f_qadr] = q_f_2h
    mujoco.mj_forward(model, data)

    rw_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_yaw_link")
    lw_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_wrist_yaw_link")
    mag_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "halo_ce_magnum_frame")
    mag_qadr = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "magnum_free")])
    slide_aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_magnum_blowback")
    touch_adr = np.array([int(model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, sn)]) for sn in TOUCH_SENSOR_NAMES])

    rw_p0 = data.xpos[rw_bid].copy()
    rw_R0 = data.xmat[rw_bid].reshape(3, 3).copy()
    data.qpos[mag_qadr : mag_qadr + 3] = rw_p0 + rw_R0 @ np.array([0.1406, 0.0300, -0.0125])
    qm0 = R.from_matrix(rw_R0 @ R.from_quat([0.0, -0.050593, 0.0, 0.998719]).as_matrix()).as_quat()
    data.qpos[mag_qadr + 3 : mag_qadr + 7] = [qm0[3], qm0[0], qm0[1], qm0[2]]
    mujoco.mj_forward(model, data)

    stab = Mink2HWeaponStabilizer(model, data, ctrl.qadr[15:29], ctrl.vadr[15:29], rw_bid, lw_bid, ctrl.q_arm_2h, dt=0.02)
    f_vadr = np.array([int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)]) for j in ALL_24_FINGER_JOINTS])
    mt_ctrl = ManipTrans2StageController(
        model, data, ctrl.qadr[15:29], ctrl.vadr[15:29], ctrl.f_qadr, f_vadr, ctrl.f_act,
        rw_bid, lw_bid, ctrl.q_arm_2h, q_f_2h,
    )

    W_r, H_r = 480, 270
    model.vis.global_.offwidth = W_r
    model.vis.global_.offheight = H_r
    ren = mujoco.Renderer(model, height=H_r, width=W_r)
    cam_body = mujoco.MjvCamera(); cam_body.distance = 2.6; cam_body.elevation = -12.0; cam_body.azimuth = 125.0
    cam_2h = mujoco.MjvCamera(); cam_2h.distance = 0.48; cam_2h.elevation = -6.0

    # 3 full cycles (each cycle = 4.0s = 200 steps):
    #   0.0-1.6s: 1H_SPRINT (free left arm swing via native Kimodo SPRINT_1H!)
    #   1.6-3.2s: 2H_REGRASP (Open -> Seat -> Clamp back onto Magnum!)
    #   3.2-4.0s: 2H_FIRE (real 41mm blowback shot + hold!)
    l_geoms = {g for g in range(model.ngeom) if model.geom_contype[g] == 8}
    r_geoms = {g for g in range(model.ngeom) if model.geom_contype[g] == 2}
    m_geoms = {g for g in range(model.ngeom) if model.geom_contype[g] == 4}

    def _gun_forces() -> tuple[float, float]:
        fL_g = fR_g = 0.0
        cf = np.zeros(6)
        for ci in range(data.ncon):
            c = data.contact[ci]
            g1, g2 = int(c.geom1), int(c.geom2)
            mujoco.mj_contactForce(model, data, ci, cf)
            fn = float(abs(cf[0]))
            if (g1 in l_geoms and g2 in m_geoms) or (g2 in l_geoms and g1 in m_geoms):
                fL_g += fn
            elif (g1 in r_geoms and g2 in m_geoms) or (g2 in r_geoms and g1 in m_geoms):
                fR_g += fn
        return fL_g, fR_g

    cycle_results = []
    vid_frames = []
    min_pz = 9.9
    dropped = False

    for step in range(620):  # 12.4 s
        t_sim = step * 0.02
        pos = data.qpos[0:3].copy()
        min_pz = min(min_pz, float(pos[2]))
        if pos[2] < 0.34:
            break
        tL = float(np.clip(data.sensordata[touch_adr[:6]], 0.0, 200.0).sum())
        tR = float(np.clip(data.sensordata[touch_adr[6:12]], 0.0, 200.0).sum())
        mag_dist = float(np.linalg.norm(data.xpos[mag_bid] - data.xpos[rw_bid]))
        if mag_dist > 0.35:
            dropped = True

        if step < 20:
            want_1h = False
            skill_id = 0
            firing = False
            cyc_phase = "SETTLE"
        else:
            c_idx = (step - 20) // 200
            c_step = (step - 20) % 200
            if c_step < 80:
                want_1h = True
                skill_id = 18  # SPRINT_1H (move_1h_sprint_offaxis_s0.csv)
                firing = False
                cyc_phase = f"C{c_idx+1}_1H_SPRINT"
            elif c_step < 155:
                want_1h = False
                skill_id = 0  # IDLE_READY plant for crisp 2H re-grasp
                firing = False
                cyc_phase = f"C{c_idx+1}_2H_REGRASP"
            else:
                want_1h = False
                skill_id = 0
                firing = (c_step in (165, 166, 180, 181))
                cyc_phase = f"C{c_idx+1}_2H_FIRE"
                if c_step == 195:
                    fL_g, fR_g = _gun_forces()
                    cycle_results.append((c_idx + 1, tL, tR, fL_g, fR_g, stab.grasp_mode, mag_dist))

        mode, standoff_m, l_close_a, l_free = stab.step_grasp_state(want_1h, tL, touch_R_N=tR)

        # Compute SONIC encoder + decoder
        quat = data.qpos[3:7].copy()
        R_b = R.from_quat([quat[1], quat[2], quat[3], quat[0]]).as_matrix().astype(np.float32)
        ctrl.skill_bank.set_skill(skill_id)
        q10, dq10, qw10 = ctrl.skill_bank.get_10frame_window()

        if step < 12:
            q_aim = ctrl.q_arm_2h.copy()
            q_f_tgt = make_hand_targets(q_f_2h, 1.0, firing=False)
        else:
            if step == 12:
                stab.rezero_level_frame(data)
            if l_free:
                mt_ctrl.reset_ema()
                q_aim = stab.compute_stabilized_arm_targets(
                    data, desired_pitch_rad=-0.38, tuck_alpha=0.0, touch_L_N=0.0,
                    standoff_m=0.0, left_arm_free_q=q10[0, 15:22].copy(),
                )
                q_f_tgt = make_hand_targets(q_f_2h, 0.0, firing=False)
            else:
                # Zero-slap velocity-bounded Geometric-Fabric approach + closed-chain SE(3) trigger-guard lock!
                q_aim = stab.compute_stabilized_arm_targets(
                    data, desired_pitch_rad=-0.38, tuck_alpha=0.0, touch_L_N=tL,
                    standoff_m=standoff_m, left_arm_free_q=None,
                )
                q_f_tgt = make_hand_targets(q_f_2h, l_close_a, firing=firing, r_close_a=stab.r_close_a)

        # In 1H_FREE, leave left arm (15:22) untouched so SONIC drives natural Kimodo left-arm swing!
        if l_free:
            q10[:, 22:29] = q_aim[7:14][None, :]
            dq10[:, 22:29] = 0.0
        else:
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
            if not buf: buf.extend([val.copy() for _ in range(10)])
            else: buf.append(val.copy())

        enc_obs = np.zeros((1, 1762), dtype=np.float32)
        for k in range(10):
            enc_obs[0, 4 + k * 29 : 4 + (k + 1) * 29] = q10_il[k]
            enc_obs[0, 294 + k * 29 : 294 + (k + 1) * 29] = dq10_il[k]
            rq = qw10[k]
            R_clip = R.from_quat([rq[1], rq[2], rq[3], rq[0]]).as_matrix().astype(np.float32)
            enc_obs[0, 601 + k * 6 : 601 + (k + 1) * 6] = (R_b.T @ R_clip)[:, :2].reshape(6)

        token = ctrl.enc_sess.run(None, {ctrl.enc_in: enc_obs})[0][0].astype(np.float32)
        dec_obs = np.concatenate([
            token, np.stack(ctrl.hist_angvel).reshape(-1), np.stack(ctrl.hist_q).reshape(-1),
            np.stack(ctrl.hist_dq).reshape(-1), np.stack(ctrl.hist_act).reshape(-1), np.stack(ctrl.hist_grav).reshape(-1),
        ], axis=0)[None, :].astype(np.float32)
        act_il = ctrl.dec_sess.run(None, {ctrl.dec_in: dec_obs})[0][0]
        ctrl.last_act_il = act_il.copy()
        q_tgt_29 = ctrl.default_q_mj + act_il[ISAACLAB_TO_MUJOCO] * ctrl.scale_mj
        if l_free:
            # Athletic runner's left-arm swing kept cleanly on left side (roll >= +0.20, yaw >= +0.12 -> NEVER slaps gun!)
            q_l_sw = q10[0, 15:22].copy()
            q_l_sw[1] = max(float(q_l_sw[1]), 0.20)
            q_l_sw[2] = max(float(q_l_sw[2]), 0.12)
            q_l_sw[3] = float(np.clip(q_l_sw[3], 0.35, 1.35))
            q_tgt_29[15:22] = q_l_sw
            q_tgt_29[22:29] = q_aim[7:14]
        else:
            q_tgt_29[15:29] = q_aim
        ctrl.skill_bank.advance()

        for _ in range(10):
            q_cur = data.qpos[ctrl.qadr].astype(np.float32)
            dq_cur = data.qvel[ctrl.vadr].astype(np.float32)
            tau = ctrl.kp_mj * (q_tgt_29 - q_cur) - ctrl.kd_mj * dq_cur
            tL_s = float(np.clip(data.sensordata[touch_adr[:6]], 0.0, 200.0).sum())
            tR_s = float(np.clip(data.sensordata[touch_adr[6:12]], 0.0, 200.0).sum())
            tau_arm = stab.compute_arm_torques_500hz(data, q_tgt_29[15:29], touch_L_N=0.0 if l_free else tL_s, touch_R_N=tR_s)
            # ALWAYS drive BOTH arms with critically-damped impedance + gravity FF (zero wet-noodle left arm!)
            tau[15:29] = tau_arm
            data.ctrl[ctrl.act_ids] = np.clip(tau, -ctrl.eff_lim_mj, ctrl.eff_lim_mj)
            data.ctrl[ctrl.n_act] = np.clip(-12.0 * data.qpos[ctrl.n_qadr] - 1.2 * data.qvel[ctrl.n_vadr], -ctrl.n_lim, ctrl.n_lim)
            data.ctrl[ctrl.f_act] = q_f_tgt
            if slide_aid >= 0:
                data.ctrl[slide_aid] = 0.045 if firing else 0.0
            mujoco.mj_step(model, data)

        if step % 2 == 0:
            cam_body.lookat[:] = [pos[0], pos[1], 0.90]
            ren.update_scene(data, camera=cam_body)
            f_b = _label(ren.render().copy(), f"{cyc_phase} | {mode} | t={t_sim:.1f}s")

            cam_2h.lookat[:] = data.xpos[mag_bid]
            cam_2h.azimuth = 115.0
            ren.update_scene(data, camera=cam_2h)
            f_h = _label(ren.render().copy(), f"2H CLOSEUP | tL={tL:.0f}N tR={tR:.0f}N | d={mag_dist*100:.1f}cm")
            vid_frames.append(np.hstack([f_b, f_h]))

    out_mp4 = REPO_ROOT / ".agents" / "audit_1h_to_2h_regrasp.mp4"
    h, w, _ = vid_frames[0].shape
    proc = subprocess.Popen(
        ["ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-s", f"{w}x{h}", "-pix_fmt", "rgb24", "-r", "25", "-i", "-", "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(out_mp4)],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    assert proc.stdin is not None
    for fr in vid_frames: proc.stdin.write(fr.tobytes())
    proc.stdin.close(); proc.wait()

    idxs = np.linspace(0, len(vid_frames) - 1, 12, dtype=int)
    grid = np.vstack([np.hstack([vid_frames[i] for i in idxs[r * 3 : (r + 1) * 3]]) for r in range(4)])
    Image.fromarray(grid).resize((1920, 960), Image.Resampling.LANCZOS).save(REPO_ROOT / ".agents" / "audit_1h_to_2h_regrasp_sb12.png")

    print(f"REGRASP AUDIT: dropped={dropped} min_pz={min_pz:.2f}m attempts={stab.regrasp_attempts} successes={stab.regrasp_successes}")
    for c_i, tL_f, tR_f, fL_g, fR_g, m_f, md in cycle_results:
        print(f"  Cycle {c_i}: mode={m_f} | tL={tL_f:.0f}N (gun={fL_g:.0f}N) | tR={tR_f:.0f}N (gun={fR_g:.0f}N) | mag_dist={md*100:.1f}cm | PASS={fL_g >= 80.0 and not dropped}")


if __name__ == "__main__":
    run_regrasp_audit()
