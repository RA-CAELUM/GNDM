#!/usr/bin/env python3
"""Verify the 28-Clip Kimodo-G1 + GRASP-TO Recovery Bank LIVE on the Full Free-Floating G1+ SONIC Stack.

Runs 6 representative trajectories from `sim/weapons/grasp_to_recovery_bank/` on the ACTUAL
full free-floating Unitree G1+ robot stack (ZERO fixed pelvis, ZERO GRU, ZERO welds `neq=0`,
ZERO cheat forces `qfrc_applied=0`):
  - Lower body (15 DOFs: legs + waist): Frozen GR00T SONIC (`IDLE_READY` / `WALK_FWD`)
  - Neck (2 DOFs: pitch + yaw): Empirically stabilized critically-damped PD + implicit damping (ZERO head flop!)
  - Upper body (14 arm DOFs): 500 Hz critically-damped `G1_ARM14_KP/KD` + `1.0 * qfrc_bias` + `0.52 kg` payload gravity FF
  - Hands (24 finger DOFs): CoACD Inspire DFQ tracking the GRASP-TO 38-DOF recovery trajectory

Outputs:
  - `.agents/recovery_bank_on_full_sonic_stack.mp4` (2x3 HD 1278x720)
  - `.agents/recovery_bank_on_full_sonic_stack_sb12.png` (12-frame storyboard)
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
from sim.weapons.mink_2h_stabilizer import (
    Mink2HWeaponStabilizer,
    TOUCH_SENSOR_NAMES,
)
from sim.weapons.test_magnum_physics_recoil import POSE_2H_PATH

REPO_ROOT = Path(__file__).resolve().parents[2]
BANK_DIR = REPO_ROOT / "sim" / "weapons" / "grasp_to_recovery_bank"

SHOWCASE_SCENARIOS = [
    ("rec_l_knock_wide_stand", 0),   # STAND + L wide knock
    ("rec_l_knock_low_walk", 1),     # WALK + L low knock
    ("rec_r_wall_brush_right", 1),   # WALK + R wall brush
    ("rec_bilat_jolt_stand", 0),     # STAND + bilateral jolt
    ("rec_1h2h_stride_fwd", 1),      # WALK + 1H->2H re-acquire
    ("rec_crouch_drop_to_2h", 0),    # STAND/SETTLE + low-L re-acquire
]


def run_one(
    name: str,
    skill_id: int,
    model: mujoco.MjModel,
    ctrl: SonicKimodoG1PlusController,
    q_f_base: np.ndarray,
    touch_adr: np.ndarray,
    arm_lo: np.ndarray,
    arm_hi: np.ndarray,
    f_lo: np.ndarray,
    f_hi: np.ndarray,
) -> tuple[list[np.ndarray], dict]:
    npz = np.load(BANK_DIR / f"{name}.npz")
    delta_arm_14 = npz["delta_arm_14"].astype(np.float32)   # [60, 14]
    delta_fing_24 = npz["delta_fing_24"].astype(np.float32) # [60, 24]
    n_rec = len(delta_arm_14)

    data = mujoco.MjData(model)
    ctrl.reset()

    rw_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_yaw_link")
    lw_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_wrist_yaw_link")
    mag_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "halo_ce_magnum_frame")
    mag_qadr = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "magnum_free")])
    slide_aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_magnum_blowback")

    # Initialize full free-floating G1+ upright at z=0.793m in nominal 2H pose
    mujoco.mj_resetData(model, data)
    data.qpos[0:3] = [0.0, 0.0, 0.793]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    q_init = ctrl.default_q_mj.copy()
    q_init[15:29] = ctrl.q_arm_2h.copy()
    data.qpos[ctrl.qadr] = q_init
    data.qpos[ctrl.f_qadr] = q_f_base
    mujoco.mj_forward(model, data)

    rw_p0 = data.xpos[rw_bid].copy()
    rw_R0 = data.xmat[rw_bid].reshape(3, 3).copy()
    lw_p0 = data.xpos[lw_bid].copy()
    rel_p0 = np.array([0.1406, 0.0300, -0.0125])
    rel_R0 = R.from_quat([0.0, -0.050593, 0.0, 0.998719]).as_matrix()
    data.qpos[mag_qadr : mag_qadr + 3] = rw_p0 + rw_R0 @ rel_p0
    qm0 = R.from_matrix(rw_R0 @ rel_R0).as_quat()
    data.qpos[mag_qadr + 3 : mag_qadr + 7] = [qm0[3], qm0[0], qm0[1], qm0[2]]
    mujoco.mj_forward(model, data)
    p_mag0_rel = rw_R0.T @ (data.xpos[mag_bid] - rw_p0)
    p_L_in_R_nom = rw_R0.T @ (lw_p0 - rw_p0)

    stabilizer = Mink2HWeaponStabilizer(
        model=model, data=data,
        arm_qadr_14=ctrl.qadr[15:29], arm_vadr_14=ctrl.vadr[15:29],
        rw_bid=rw_bid, lw_bid=lw_bid, q_arm_2h_nom=ctrl.q_arm_2h, dt=0.02,
    )

    W, H = 426, 360
    model.vis.global_.offwidth = W
    model.vis.global_.offheight = H
    ren = mujoco.Renderer(model, height=H, width=W)
    cam = mujoco.MjvCamera()
    cam.distance = 1.65
    cam.elevation = -14.0
    cam.azimuth = 128.0

    # Timeline (130 steps = 2.6s @ 50 Hz):
    #   0..24  (0.5s): Settle upright on SONIC in 2H
    #  25..44  (0.4s): Apply physical knock-off disturbance (ramping to GRASP-TO start delta[0])
    #  45..104 (1.2s): Execute 60-step Kimodo-G1 + GRASP-TO 38-DOF recovery live under SONIC!
    # 105..129 (0.5s): Hold steady 2H aim on SONIC (verify zero flop / zero drop)
    n_total = 130
    frames: list[np.ndarray] = []
    fell, dropped = False, False
    max_slip = 0.0
    neck_vels = []
    post_werr, post_tL, post_tR = [], [], []
    q_prev_aim = ctrl.q_arm_2h.copy()

    for step in range(n_total):
        pos = data.qpos[0:3].copy()
        quat = data.qpos[3:7].copy()
        R_b = R.from_quat([quat[1], quat[2], quat[3], quat[0]]).as_matrix().astype(np.float32)
        if pos[2] < 0.34:
            fell = True

        if step < 25:
            q_aim = ctrl.q_arm_2h.copy()
            q_f_tgt = q_f_base.copy()
            phase = "SONIC 2H READY"
            phase_col = (180, 220, 255)
        elif step < 45:
            alpha = float(step - 24) / 20.0
            q_aim = np.clip(ctrl.q_arm_2h + alpha * delta_arm_14[0], arm_lo, arm_hi)
            q_f_tgt = np.clip(q_f_base + alpha * delta_fing_24[0], f_lo, f_hi)
            phase = "KNOCK-OFF DISTURBANCE"
            phase_col = (255, 130, 110)
        elif step < 45 + n_rec:
            k = step - 45
            q_aim = np.clip(ctrl.q_arm_2h + delta_arm_14[k], arm_lo, arm_hi)
            q_f_tgt = np.clip(q_f_base + delta_fing_24[k], f_lo, f_hi)
            phase = "KIMODO+GRASP-TO 38-DOF"
            phase_col = (140, 255, 170)
        else:
            q_aim = np.clip(ctrl.q_arm_2h + delta_arm_14[-1], arm_lo, arm_hi)
            q_f_tgt = np.clip(q_f_base + delta_fing_24[-1], f_lo, f_hi)
            phase = "2H LOCKED (SONIC)"
            phase_col = (110, 255, 220)

        # Update reference velocity for 500 Hz critically-damped arm impedance
        stabilizer._dq_ref = np.clip((q_aim - q_prev_aim) / 0.02, -3.0, 3.0).astype(np.float64)
        q_prev_aim = q_aim.copy()

        # Step frozen GR00T SONIC for lower-body balance/walking (15 DOFs)
        ctrl.skill_bank.set_skill(skill_id)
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
            R_rel = R_b.T @ R_clip
            enc_obs[0, 601 + k * 6 : 601 + (k + 1) * 6] = R_rel[:, :2].reshape(6)

        token = ctrl.enc_sess.run(None, {ctrl.enc_in: enc_obs})[0][0]
        dec_obs = np.concatenate([
            token,
            np.stack(ctrl.hist_angvel).reshape(-1),
            np.stack(ctrl.hist_q).reshape(-1),
            np.stack(ctrl.hist_dq).reshape(-1),
            np.stack(ctrl.hist_act).reshape(-1),
            np.stack(ctrl.hist_grav).reshape(-1),
        ], axis=0)[None, :].astype(np.float32)
        act_il = ctrl.dec_sess.run(None, {ctrl.dec_in: dec_obs})[0][0]
        ctrl.last_act_il = act_il.copy()
        q_tgt_29 = ctrl.default_q_mj + act_il[ISAACLAB_TO_MUJOCO] * ctrl.scale_mj
        q_tgt_29[15:29] = q_aim

        if slide_aid >= 0:
            data.ctrl[slide_aid] = 0.0
        data.ctrl[ctrl.f_act] = q_f_tgt

        # 500 Hz inner physics loop:
        #   - Lower body (0..14): frozen SONIC native PD
        #   - Upper body (15..28): critically-damped G1_ARM14_KP/KD + 1.0*qfrc_bias + 0.52 kg payload FF
        #   - Neck (2 DOFs): empirically stabilized critically-damped PD (ZERO head flop!)
        neck_tgt = np.array([0.05, 0.0], dtype=np.float32)
        for _ in range(10):
            assert float(np.abs(data.qfrc_applied).max()) == 0.0
            tau_29 = ctrl.kp_mj * (q_tgt_29 - data.qpos[ctrl.qadr]) - ctrl.kd_mj * data.qvel[ctrl.vadr]
            tL_sub = float(np.clip(data.sensordata[touch_adr[:6]], 0.0, 200.0).sum())
            tR_sub = float(np.clip(data.sensordata[touch_adr[6:12]], 0.0, 200.0).sum())
            tau_29[15:29] = stabilizer.compute_arm_torques_500hz(
                data, q_aim, touch_L_N=tL_sub, touch_R_N=tR_sub
            )
            data.ctrl[ctrl.act_ids] = np.clip(tau_29, -ctrl.eff_lim_mj, ctrl.eff_lim_mj)
            tau_n = np.clip(
                np.array([18.0, 5.5]) * (neck_tgt - data.qpos[ctrl.n_qadr])
                - np.array([0.80, 0.08]) * data.qvel[ctrl.n_vadr],
                -ctrl.n_lim, ctrl.n_lim,
            )
            data.ctrl[ctrl.n_act] = tau_n
            mujoco.mj_step(model, data)

        ctrl.skill_bank.advance()

        rw_R_now = data.xmat[rw_bid].reshape(3, 3)
        slip_mm = float(np.linalg.norm(rw_R_now.T @ (data.xpos[mag_bid] - data.xpos[rw_bid]) - p_mag0_rel) * 1000.0)
        werr_mm = float(np.linalg.norm(rw_R_now.T @ (data.xpos[lw_bid] - data.xpos[rw_bid]) - p_L_in_R_nom) * 1000.0)
        tL = float(np.clip(data.sensordata[touch_adr[:6]], 0.0, 200.0).sum())
        tR = float(np.clip(data.sensordata[touch_adr[6:12]], 0.0, 200.0).sum())
        max_slip = max(max_slip, slip_mm)
        neck_vels.append(abs(math.degrees(float(data.qvel[ctrl.n_vadr[1]]))))
        if float(np.linalg.norm(data.xpos[mag_bid] - data.xpos[rw_bid])) > 0.35:
            dropped = True
        if step >= 105:
            post_werr.append(werr_mm)
            post_tL.append(tL)
            post_tR.append(tR)

        cam.lookat[:] = [pos[0] + 0.12, pos[1], 0.88]
        ren.update_scene(data, camera=cam)
        im = Image.fromarray(ren.render())
        dr = ImageDraw.Draw(im)
        dr.rectangle([(0, 0), (W, 38)], fill=(12, 16, 22))
        mode_s = "WALK" if skill_id == 1 else "STAND"
        dr.text((6, 4), f"{name[:20]} [{mode_s}] | {phase}", fill=phase_col)
        dr.text((6, 20), f"w={werr_mm:4.0f}mm slip={slip_mm:4.1f}mm tL={tL:4.0f}N tR={tR:4.0f}N", fill=(220, 235, 250))
        frames.append(np.asarray(im))

    metrics = {
        "fell": fell,
        "dropped": dropped,
        "max_slip_mm": round(max_slip, 1),
        "post_werr_mm": round(float(np.mean(post_werr)), 1),
        "post_tL_N": round(float(np.mean(post_tL)), 1),
        "post_tR_N": round(float(np.mean(post_tR)), 1),
        "neck_yaw_vel_mean": round(float(np.mean(neck_vels)), 1),
    }
    print(
        f"[{name:24s} | {'WALK ' if skill_id == 1 else 'STAND'}] "
        f"fell={fell} | drop={dropped} | slip={metrics['max_slip_mm']:4.1f}mm | "
        f"post_w={metrics['post_werr_mm']:4.1f}mm | tL={metrics['post_tL_N']:5.1f}N tR={metrics['post_tR_N']:5.1f}N | "
        f"neck_vel={metrics['neck_yaw_vel_mean']:4.1f}deg/s",
        flush=True,
    )
    return frames, metrics


def main() -> None:
    xml_path, _ = build_sonic_inspire_magnum_xml([], use_coacd=True, use_g1_plus=True, free_magnum=True)
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    assert model.neq == 0, f"Expected ZERO welds, got neq={model.neq}"

    # Stiff blowback slide + empirically stabilized implicit neck damping
    j_slide_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "magnum_slide_joint")
    if j_slide_id >= 0:
        model.jnt_stiffness[j_slide_id] = 4000.0
        model.dof_damping[model.jnt_dofadr[j_slide_id]] = 35.0
        model.dof_armature[model.jnt_dofadr[j_slide_id]] = 0.002
    for njn, damp in (("neck_pitch_joint", 0.35), ("neck_yaw_joint", 0.18)):
        njid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, njn)
        if njid >= 0:
            model.dof_damping[model.jnt_dofadr[njid]] = damp

    ctrl = SonicKimodoG1PlusController(model)
    strip_clip_yaw_drift(ctrl)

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

    touch_adr = np.array([int(model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, sn)]) for sn in TOUCH_SENSOR_NAMES])
    arm_jids = np.array([next(j for j in range(model.njnt) if model.jnt_qposadr[j] == adr) for adr in ctrl.qadr[15:29]])
    f_jids = np.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in ALL_24_FINGER_JOINTS])
    arm_lo = model.jnt_range[arm_jids, 0].astype(np.float32)
    arm_hi = model.jnt_range[arm_jids, 1].astype(np.float32)
    f_lo = model.jnt_range[f_jids, 0].astype(np.float32)
    f_hi = model.jnt_range[f_jids, 1].astype(np.float32)

    all_panels: dict[str, list[np.ndarray]] = {}
    for name, sid in SHOWCASE_SCENARIOS:
        frs, _ = run_one(name, sid, model, ctrl, q_f_base, touch_adr, arm_lo, arm_hi, f_lo, f_hi)
        all_panels[name] = frs

    W, H = 426, 360
    n_frames = len(next(iter(all_panels.values())))
    combined = []
    names = [s[0] for s in SHOWCASE_SCENARIOS]
    for t in range(n_frames):
        top = np.concatenate([all_panels[n][t] for n in names[:3]], axis=1)
        bot = np.concatenate([all_panels[n][t] for n in names[3:]], axis=1)
        combined.append(np.concatenate([top, bot], axis=0))

    out_mp4 = REPO_ROOT / ".agents" / "recovery_bank_on_full_sonic_stack.mp4"
    out_sb = REPO_ROOT / ".agents" / "recovery_bank_on_full_sonic_stack_sb12.png"
    proc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{W*3}x{H*2}", "-pix_fmt", "rgb24", "-r", "25", "-i", "-",
            "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-crf", "19", str(out_mp4),
        ],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    assert proc.stdin is not None
    for fr in combined:
        proc.stdin.write(fr.tobytes())
    proc.stdin.close()
    proc.wait()

    idxs = np.linspace(0, len(combined) - 1, 12, dtype=int)
    tw, th = 640, 360
    sb = Image.new("RGB", (tw * 3, th * 4), (10, 12, 16))
    for k, fi in enumerate(idxs):
        sb.paste(Image.fromarray(combined[fi]).resize((tw, th), Image.Resampling.BILINEAR), ((k % 3) * tw, (k // 3) * th))
    sb.save(out_sb)
    print(f"Saved full-stack SONIC recovery bank footage -> {out_mp4} and {out_sb}", flush=True)


if __name__ == "__main__":
    main()
