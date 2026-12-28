#!/usr/bin/env python3
"""Verify Frozen Pretrained SONIC + Native Kimodo-G1 + 2-DOF G1+ Active-Vision Head in 500 Hz Zero-Weld CoACD MuJoCo.

ZERO scratch gait learning, ZERO arm-torque overrides, ZERO welds (`neq == 0`), ZERO cheat forces (`qfrc_applied == 0`):
  - 29-DOF Body: 100% pretrained NVIDIA GR00T SONIC (`model_encoder.onnx` + `model_decoder.onnx`)
    tracking 3 chained native `Kimodo-G1` tactical clips (ZERO Mixamo!):
      1. `move_gun_walk_fwd_s0.csv` (armed forward walk)
      2. `tall_peek_high_low_switch_R_s0.csv` (high/low tactical peek)
      3. `aim_snap_targets_3pt_crouch_s0.csv` (crouch + 3-point target sweep)
  - 2-DOF Gimbaling Head (`neck_pitch_joint`, `neck_yaw_joint` on Unitree G1+ `g1_pl.xml`):
    Real-time Vestibulo-Ocular Reflex (VOR) active gaze lock onto downrange red target posts —
    automatically counter-rotates against pelvis bob, crouch, and torso lean so `head_rgbd` stays
    dead-locked on target while SONIC moves underneath!
  - 24-DOF Inspire DFQ Hands: 20-hull/palm CoACD + paired `DexGraspNet` closed-loop `<touch>` force servo.

Outputs:
  - `.agents/sonic_kimodo_g1_plus_head.mp4` (4-panel 1280x720: 3/4 Chase | Front | head_rgbd RGB | head_rgbd Depth)
  - `.agents/sonic_kimodo_g1_plus_head_sb12.png` (12-frame storyboard)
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

REPO_ROOT = Path(__file__).resolve().parents[2]
WEAPONS_DIR = REPO_ROOT / "sim" / "weapons"


def load_kimodo_csv_50hz(csv_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load 30 Hz Kimodo-G1 CSV (XYZ + XYZW + 29 rad) and resample smoothly to 50 Hz.

    Returns (q_50 [T,29], dq_50 [T,29], quat_wxyz_50 [T,4]).
    """
    arr = np.loadtxt(str(csv_path), delimiter=",", dtype=np.float32)
    t30 = np.arange(len(arr), dtype=np.float64) / 30.0
    t50 = np.arange(0.0, t30[-1], 1.0 / 50.0, dtype=np.float64)
    q50 = np.stack([np.interp(t50, t30, arr[:, 7 + i]) for i in range(29)], axis=1).astype(np.float32)
    dq50 = np.gradient(q50, 1.0 / 50.0, axis=0).astype(np.float32)

    # Kimodo-G1 CSV stores root quaternion as WXYZ (scalar-first)!
    q_wxyz = arr[:, 3:7].copy()
    for i in range(1, len(q_wxyz)):
        if np.dot(q_wxyz[i], q_wxyz[i - 1]) < 0.0:
            q_wxyz[i] = -q_wxyz[i]
    q_wxyz_50 = np.stack([np.interp(t50, t30, q_wxyz[:, i]) for i in range(4)], axis=1)
    q_wxyz_50 /= np.linalg.norm(q_wxyz_50, axis=1, keepdims=True)
    # Convert to XYZW for scipy Rotation, remove initial yaw so every clip starts facing +X cleanly
    q_xyzw_50 = np.concatenate([q_wxyz_50[:, 1:4], q_wxyz_50[:, 0:1]], axis=1)
    r0 = R.from_quat(q_xyzw_50[0])
    yaw0 = r0.as_euler("zyx")[0]
    r_align = R.from_euler("z", -yaw0)
    q_aligned = (r_align * R.from_quat(q_xyzw_50)).as_quat()
    quat_wxyz = np.concatenate([q_aligned[:, 3:4], q_aligned[:, 0:3]], axis=1).astype(np.float32)
    return q50, dq50, quat_wxyz


def chain_kimodo_clips_50hz(
    clip_specs: list[tuple[str, Path]]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Chain multiple Kimodo-G1 clips with 15-frame cosine cross-fades at transitions."""
    qs, dqs, quats, labels = [], [], [], []
    blend = 15
    for idx, (lbl, path) in enumerate(clip_specs):
        q, dq, qw = load_kimodo_csv_50hz(path)
        if idx > 0:
            # Smoothly cross-fade last `blend` frames of previous clip into first `blend` of next
            w = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, blend, dtype=np.float32)))[:, None]
            q_prev = qs[-1][-blend:]
            q_next = q[:blend]
            qs[-1][-blend:] = (1.0 - w) * q_prev + w * q_next
            q_m = quats[-1][-blend:]
            q_n = qw[:blend].copy()
            for j in range(blend):
                if np.dot(q_m[j], q_n[j]) < 0.0:
                    q_n[j] = -q_n[j]
            qb = (1.0 - w) * q_m + w * q_n
            qb /= np.linalg.norm(qb, axis=1, keepdims=True)
            quats[-1][-blend:] = qb
            q, dq, qw = q[blend:], dq[blend:], qw[blend:]
        qs.append(q)
        dqs.append(dq)
        quats.append(qw)
        labels.extend([lbl] * len(q))
    q_all = np.concatenate(qs, axis=0)
    dq_all = np.gradient(q_all, 1.0 / 50.0, axis=0).astype(np.float32)
    qw_all = np.concatenate(quats, axis=0)
    return q_all, dq_all, qw_all, labels


def compute_vor_neck_targets(
    torso_pos: np.ndarray, torso_mat: np.ndarray, target_pos: np.ndarray
) -> tuple[float, float]:
    """Compute exact G1+ (neck_pitch, neck_yaw) to lock `head_rgbd` onto `target_pos` in world frame."""
    # Head pivot is ~0.35m above torso_link origin along torso +Z
    head_est = torso_pos + torso_mat @ np.array([0.0, 0.0, 0.35], dtype=np.float64)
    rel_t = torso_mat.T @ (target_pos - head_est)
    # neck_yaw rotates about +Z (+left, -right); neck_pitch rotates about +Y (+down, -up)
    yaw_cmd = math.atan2(float(rel_t[1]), max(float(rel_t[0]), 0.15))
    horiz = math.hypot(float(rel_t[0]), float(rel_t[1]))
    pitch_cmd = -math.atan2(float(rel_t[2]), max(horiz, 0.15))
    # Clamp strictly within official G1+ g1_pl.xml neck joint limits
    yaw_cmd = float(np.clip(yaw_cmd, math.radians(-105.0), math.radians(105.0)))
    pitch_cmd = float(np.clip(pitch_cmd, math.radians(-22.0), math.radians(32.0)))
    return pitch_cmd, yaw_cmd


def depth_to_rgb(depth: np.ndarray) -> Image.Image:
    d_clip = np.clip(depth, 0.25, 6.0)
    norm = (1.0 - (d_clip - 0.25) / 5.75) * 255.0
    u = norm.astype(np.uint8)
    # Clean cyan/amber tactical depth colormap
    rgb = np.stack([
        np.clip(u.astype(np.int32) * 2 - 200, 0, 255).astype(np.uint8),
        u,
        np.clip(255 - u // 2, 0, 255).astype(np.uint8),
    ], axis=-1)
    return Image.fromarray(rgb)


def draw_crosshairs(img: Image.Image, locked: bool = True) -> None:
    d = ImageDraw.Draw(img)
    w, h = img.size
    cx, cy = w // 2, h // 2
    col = (0, 255, 110) if locked else (255, 210, 60)
    d.line([(cx - 18, cy), (cx - 5, cy)], fill=col, width=2)
    d.line([(cx + 5, cy), (cx + 18, cy)], fill=col, width=2)
    d.line([(cx, cy - 18), (cx, cy - 5)], fill=col, width=2)
    d.line([(cx, cy + 5), (cx, cy + 18)], fill=col, width=2)
    d.ellipse([(cx - 22, cy - 22), (cx + 22, cy + 22)], outline=col, width=1)


def main() -> None:
    clip_specs = [
        ("KIMODO: WALK+GUN", WEAPONS_DIR / "kimodo_cqb_dataset" / "shoot_move" / "move_gun_walk_fwd_s0.csv"),
        ("KIMODO: TALL PEEK R", WEAPONS_DIR / "kimodo_composite_cqb" / "tall_wall_seq" / "tall_peek_high_low_switch_R_s0.csv"),
        ("KIMODO: CROUCH 3PT AIM", WEAPONS_DIR / "kimodo_aiming_edge_cases" / "aim_sweeps" / "aim_snap_targets_3pt_crouch_s0.csv"),
    ]
    ref_q_mj, ref_dq_mj, ref_quat_wxyz, clip_labels = chain_kimodo_clips_50hz(clip_specs)
    n_steps = len(ref_q_mj)
    print(f"[SONIC+KIMODO+G1+] Chained {len(clip_specs)} native Kimodo-G1 clips -> {n_steps} steps @ 50 Hz ({n_steps/50.0:.2f}s)")

    # 3 visible red target posts downrange (head_rgbd switches targets smoothly across the sequence!)
    targets_xyz = [
        np.array([4.5,  0.0, 1.15], dtype=np.float64),
        np.array([4.8, -1.5, 1.25], dtype=np.float64),
        np.array([4.6,  1.4, 1.05], dtype=np.float64),
    ]
    scene_objs = [
        ("tgt_center", 4.5,  0.0, 0.14, 0.14, 0.70, (0.94, 0.16, 0.14, 1.0), False),
        ("tgt_right",  4.8, -1.5, 0.14, 0.14, 0.75, (0.96, 0.50, 0.12, 1.0), False),
        ("tgt_left",   4.6,  1.4, 0.14, 0.14, 0.65, (0.18, 0.84, 0.92, 1.0), False),
    ]
    xml_path, _ = build_sonic_inspire_magnum_xml(scene_objs, use_coacd=True, use_g1_plus=True)
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    j_slide_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "magnum_slide_joint")
    if j_slide_id >= 0:
        model.jnt_stiffness[j_slide_id] = 380.0
        model.dof_damping[model.jnt_dofadr[j_slide_id]] = 6.8
    data = mujoco.MjData(model)

    assert model.neq == 0, f"Expected ZERO welds (neq=0), got {model.neq}"
    print(f"Physics verified: neq={model.neq} (ZERO welds), nq={model.nq}, nv={model.nv}, dt={model.opt.timestep}s")

    # SONIC 29-DOF constants & ONNX encoder/decoder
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

    j29 = json.loads(MANIFEST_PATH.read_text())["joint_names"]
    qadr = np.array([int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)]) for j in j29])
    vadr = np.array([int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)]) for j in j29])
    act_ids = np.array([
        next(k for k in range(model.nu) if model.actuator_trnid[k, 0] == mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j))
        for j in j29
    ])

    # Apply official Unitree G1 motor armature (exact match to gear_sonic_deploy)
    A5020, A7520_14, A7520_22, A4010 = 0.003609725, 0.010177520, 0.025101925, 0.00425
    g1_arm = np.array([
        A7520_22, A7520_22, A7520_14, A7520_22, A5020, A5020,
        A7520_22, A7520_22, A7520_14, A7520_22, A5020, A5020,
        A7520_14, A5020, A5020,
        A5020, A5020, A5020, A5020, A5020, A4010, A4010,
        A5020, A5020, A5020, A5020, A5020, A4010, A4010,
    ], dtype=np.float64)
    model.dof_armature[vadr] = np.maximum(model.dof_armature[vadr], g1_arm)

    # 2-DOF G1+ Neck joints
    neck_jns = ["neck_pitch_joint", "neck_yaw_joint"]
    n_qadr = np.array([int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)]) for j in neck_jns])
    n_vadr = np.array([int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)]) for j in neck_jns])
    n_act = np.array([
        next(k for k in range(model.nu) if model.actuator_trnid[k, 0] == mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j))
        for j in neck_jns
    ])
    n_lim = np.array([float(model.actuator_ctrlrange[a, 1]) for a in n_act], dtype=np.float32)

    # 24-DOF Inspire DFQ + DexGraspNet force servo
    dex_lib = yaml.safe_load(DEXGRASP_YAML.read_text())["grasps"]
    fctrl = InspireForceGraspController(model, dex_lib, target_force_n=2.8)
    f_qadr = np.array([int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)]) for j in ALL_24_FINGER_JOINTS])
    f_act = np.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{j}") for j in ALL_24_FINGER_JOINTS])
    q_f_nom = np.array([float(dex_lib["aim_2h"][j]) for j in ALL_24_FINGER_JOINTS], dtype=np.float32)

    torso_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
    head_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "head_link")
    rw_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_yaw_link")
    lw_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_wrist_yaw_link")

    # Spawn upright cleanly
    mujoco.mj_resetData(model, data)
    data.qpos[0:3] = [0.0, 0.0, 0.79]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    data.qpos[qadr] = default_q_mj
    data.qpos[f_qadr] = q_f_nom
    mujoco.mj_forward(model, data)

    ref_q_il = ref_q_mj[:, MUJOCO_TO_ISAACLAB]
    ref_dq_il = ref_dq_mj[:, MUJOCO_TO_ISAACLAB]

    hist_angvel = deque(maxlen=10)
    hist_q = deque(maxlen=10)
    hist_dq = deque(maxlen=10)
    hist_act = deque(maxlen=10)
    hist_grav = deque(maxlen=10)
    last_act_il = np.zeros(29, dtype=np.float32)

    W, H = 640, 360
    model.vis.global_.offwidth = W
    model.vis.global_.offheight = H
    r_rgb = mujoco.Renderer(model, height=H, width=W)
    r_dep = mujoco.Renderer(model, height=H, width=W)
    r_dep.enable_depth_rendering()

    cam_chase = mujoco.MjvCamera()
    cam_chase.distance = 2.65
    cam_chase.elevation = -14.0
    cam_chase.azimuth = 135.0

    cam_front = mujoco.MjvCamera()
    cam_front.distance = 2.15
    cam_front.elevation = -8.0
    cam_front.azimuth = 18.0

    neck_filt = np.zeros(2, dtype=np.float32)
    frames: list[np.ndarray] = []
    gaze_errs, roll_degs, d2hs = [], [], []
    min_z, max_x = 9.9, 0.0
    fell = False

    for step in range(n_steps):
        t = step * 0.02
        lbl = clip_labels[step]
        # Switch active target smoothly every ~3.5s so head actively pans across all 3 targets!
        tgt_idx = min(len(targets_xyz) - 1, int(t // 3.5))
        tgt_pos = targets_xyz[tgt_idx]

        # 1. SONIC 29-DOF Encoder + Decoder (ZERO arm-torque overrides!)
        quat_wxyz = data.qpos[3:7].copy()
        R_base = R.from_quat([quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]]).as_matrix().astype(np.float32)
        angvel_b = data.qvel[3:6].astype(np.float32)
        grav_b = (R_base.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)).astype(np.float32)
        q_il_rel = (data.qpos[qadr].astype(np.float32) - default_q_mj)[MUJOCO_TO_ISAACLAB]
        dq_il_cur = data.qvel[vadr].astype(np.float32)[MUJOCO_TO_ISAACLAB]

        for buf, val in (
            (hist_angvel, angvel_b),
            (hist_q, q_il_rel),
            (hist_dq, dq_il_cur),
            (hist_act, last_act_il),
            (hist_grav, grav_b),
        ):
            if not buf:
                buf.extend([val.copy() for _ in range(10)])
            else:
                buf.append(val.copy())

        enc_obs = np.zeros((1, 1762), dtype=np.float32)
        for k in range(10):
            fi = min(n_steps - 1, step + k * 5)
            enc_obs[0, 4 + k * 29 : 4 + (k + 1) * 29] = ref_q_il[fi]
            enc_obs[0, 294 + k * 29 : 294 + (k + 1) * 29] = ref_dq_il[fi]
            rq = ref_quat_wxyz[fi]
            R_ref = R.from_quat([rq[1], rq[2], rq[3], rq[0]]).as_matrix().astype(np.float32)
            R_rel = R_base.T @ R_ref
            enc_obs[0, 601 + k * 6 : 601 + (k + 1) * 6] = R_rel[:, :2].reshape(6)

        token = enc_sess.run(None, {enc_in: enc_obs})[0][0]
        dec_obs = np.concatenate([
            token,
            np.stack(hist_angvel).reshape(-1),
            np.stack(hist_q).reshape(-1),
            np.stack(hist_dq).reshape(-1),
            np.stack(hist_act).reshape(-1),
            np.stack(hist_grav).reshape(-1),
        ], axis=0)[None, :].astype(np.float32)
        act_il = dec_sess.run(None, {dec_in: dec_obs})[0][0]
        last_act_il = act_il.copy()
        q_tgt_29 = default_q_mj + act_il[ISAACLAB_TO_MUJOCO] * scale_mj

        # 2. Active-Vision VOR 2-DOF Head Gimbal (smoothly tracks target while compensating torso bob/lean!)
        np_cmd, ny_cmd = compute_vor_neck_targets(
            data.xpos[torso_bid].copy(),
            data.xmat[torso_bid].reshape(3, 3).copy(),
            tgt_pos,
        )
        neck_filt = 0.78 * neck_filt + 0.22 * np.array([np_cmd, ny_cmd], dtype=np.float32)

        # 3. 24-DOF Inspire DFQ DexGraspNet <touch> force servo
        q_f_dict, ftelem = fctrl.compute_targets(
            data, state="aim_2h", dt=0.02, left_engaged=True, index_on_trigger=False
        )
        q_f_tgt = np.array([float(q_f_dict[j]) for j in ALL_24_FINGER_JOINTS], dtype=np.float32)

        for _ in range(10):  # 500 Hz physics!
            assert float(np.abs(data.qfrc_applied).max()) == 0.0
            tau_29 = np.clip(kp_mj * (q_tgt_29 - data.qpos[qadr]) - kd_mj * data.qvel[vadr], -eff_lim_mj, eff_lim_mj)
            data.ctrl[act_ids] = tau_29
            tau_n = np.clip(
                np.array([40.0, 28.0]) * (neck_filt - data.qpos[n_qadr]) - np.array([2.8, 2.0]) * data.qvel[n_vadr],
                -n_lim,
                n_lim,
            )
            data.ctrl[n_act] = tau_n
            data.ctrl[f_act] = q_f_tgt
            mujoco.mj_step(model, data)

        # Telemetry
        pz = float(data.qpos[2])
        min_z = min(min_z, pz)
        max_x = max(max_x, float(data.qpos[0]))
        if pz < 0.34:
            fell = True

        # Measure real head_rgbd optical-axis gaze error to active target!
        head_p = data.xpos[head_bid].copy()
        head_R = data.xmat[head_bid].reshape(3, 3).copy()
        head_fwd = head_R[:, 0]
        to_t = tgt_pos - head_p
        to_t /= max(float(np.linalg.norm(to_t)), 1e-6)
        gaze_err = math.degrees(math.acos(float(np.clip(np.dot(head_fwd, to_t), -1.0, 1.0))))
        torso_roll = abs(math.degrees(math.atan2(float(grav_b[1]), max(-float(grav_b[2]), 1e-4))))
        d2h = float(np.linalg.norm(data.xpos[rw_bid] - data.xpos[lw_bid]) * 100.0)
        gaze_errs.append(gaze_err)
        roll_degs.append(torso_roll)
        d2hs.append(d2h)

        # Render @ 25 fps (every 2nd step)
        if step % 2 == 0:
            pelvis = data.qpos[0:3].copy()
            cam_chase.lookat[:] = [pelvis[0], pelvis[1], 0.80]
            r_rgb.update_scene(data, camera=cam_chase)
            im_chase = Image.fromarray(r_rgb.render())

            cam_front.lookat[:] = [pelvis[0] + 0.15, pelvis[1], 0.88]
            r_rgb.update_scene(data, camera=cam_front)
            im_front = Image.fromarray(r_rgb.render())

            r_rgb.update_scene(data, camera="head_rgbd")
            im_pov = Image.fromarray(r_rgb.render())
            draw_crosshairs(im_pov, locked=(gaze_err < 10.0))

            r_dep.update_scene(data, camera="head_rgbd")
            im_dep = depth_to_rgb(r_dep.render())
            draw_crosshairs(im_dep, locked=(gaze_err < 10.0))

            for im, title in [
                (im_chase, f"3/4 CHASE | {lbl} | t={t:4.1f}s"),
                (im_front, f"FRONT VIEW | SONIC+KIMODO+G1+ (neq=0 CoACD)"),
                (im_pov, f"head_rgbd RGB | VOR gaze_err={gaze_err:4.1f}deg (TGT #{tgt_idx+1})"),
                (im_dep, f"head_rgbd DEPTH | torso_roll={torso_roll:4.1f}deg | z={pz:.2f}m"),
            ]:
                d = ImageDraw.Draw(im)
                d.rectangle([(0, 0), (W, 24)], fill=(12, 16, 22))
                d.text((8, 6), title, fill=(235, 245, 255))

            dd = ImageDraw.Draw(im_dep)
            dd.rectangle([(0, H - 26), (W, H)], fill=(12, 16, 22))
            dd.text(
                (8, H - 20),
                f"neck=({math.degrees(data.qpos[n_qadr[1]]):+5.1f}y,{math.degrees(data.qpos[n_qadr[0]]):+4.1f}p) | d2h={d2h:4.1f}cm | neq=0 qfrc=0",
                fill=(130, 255, 170),
            )

            top = np.concatenate([np.asarray(im_chase), np.asarray(im_front)], axis=1)
            bot = np.concatenate([np.asarray(im_pov), np.asarray(im_dep)], axis=1)
            frames.append(np.concatenate([top, bot], axis=0))

    out_mp4 = REPO_ROOT / ".agents" / "sonic_kimodo_g1_plus_head.mp4"
    out_sb = REPO_ROOT / ".agents" / "sonic_kimodo_g1_plus_head_sb12.png"
    proc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{W*2}x{H*2}", "-pix_fmt", "rgb24", "-r", "25", "-i", "-",
            "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-crf", "19", str(out_mp4),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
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
        tile = Image.fromarray(frames[fi]).resize((tw, th), Image.Resampling.BILINEAR)
        sb.paste(tile, ((k % 3) * tw, (k // 3) * th))
    sb.save(out_sb)

    print(
        f"SONIC+KIMODO+G1+ HEAD SUMMARY: fell={fell} | min_z={min_z:.3f}m | max_x={max_x:.2f}m | "
        f"mean_gaze_err={np.mean(gaze_errs):.1f}deg | mean_torso_roll={np.mean(roll_degs):.1f}deg | "
        f"mean_d2h={np.mean(d2hs):.1f}cm"
    )
    print(f"Saved: {out_mp4} and {out_sb}")


if __name__ == "__main__":
    main()
