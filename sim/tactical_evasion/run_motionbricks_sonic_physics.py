#!/usr/bin/env python3
"""Path A Real-Physics MuJoCo Verification: MotionBricks-G1 -> GR00T SONIC (Zero Training, Zero Cheat Forces).

1. MotionBricks-G1 (`mmm_v6_g1_fp32.onnx`) synthesizes a continuous 30 Hz Unitree G1 reference
   trajectory chaining:
     Walk -> Sprint (tall cover) -> Crouch-Run (0.95 m brown waist-high box) -> Duck-Jog -> Combat Quickstep
2. GR00T SONIC (`model_encoder.onnx` + `model_decoder.onnx`) tracks that reference in real
   500 Hz MuJoCo `mj_step` rigid-body physics using ONLY 29-DOF G1 joint PD torques
   (`max(|qfrc_applied|) == 0.0`, `max(|xfrc_applied|) == 0.0`).

Outputs:
  - `.agents/motionbricks_sonic_physics.mp4`
  - `.agents/motionbricks_sonic_physics_sb12.png`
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
from scipy.spatial.transform import Rotation as R

from sim.tactical_evasion.test_motionbricks_g1_combo import (
    MANIFEST_PATH,
    ONNX_PATH,
    load_g1_csv_30hz,
    place_window_ahead,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SONIC_DIR = REPO_ROOT / "thirdparty" / "GR00T-WholeBodyControl" / "gear_sonic_deploy" / "policy" / "release"
SONIC_CONSTS = REPO_ROOT / "datasets" / "g1_depth_dodge" / "sonic_constants.json"
G1_XML = REPO_ROOT / "thirdparty" / "GR00T-WholeBodyControl" / "gear_sonic" / "data" / "robots" / "g1" / "g1_29dof.xml"

# Exact permutations from gear_sonic_deploy/src/g1/g1_deploy_onnx_ref/include/policy_parameters.hpp
ISAACLAB_TO_MUJOCO = np.array([
    0, 3, 6, 9, 13, 17, 1, 4, 7, 10, 14, 18, 2, 5, 8,
    11, 15, 19, 21, 23, 25, 27, 12, 16, 20, 22, 24, 26, 28,
], dtype=np.int64)
MUJOCO_TO_ISAACLAB = np.array([
    0, 6, 12, 1, 7, 13, 2, 8, 14, 3, 9, 15, 22, 4, 10,
    16, 23, 5, 11, 17, 24, 18, 25, 19, 26, 20, 27, 21, 28,
], dtype=np.int64)


def synthesize_motionbricks_50hz() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate Walk -> Sprint -> Crouch-Run -> Duck-Jog -> Combat Quickstep at 30 Hz and resample to 50 Hz.

    Returns (ref_q_50hz [T, 29], ref_dq_50hz [T, 29], ref_quat_wxyz_50hz [T, 4], ref_pos_50hz [T, 3]).
    """
    sess = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    clips = [
        ("WALK",        "locomotion/bs_1d_linear/Neutral_walk_forward_002__A057.csv",             1.2),
        ("SPRINT",      "locomotion/bs_1d_linear/run_loop_180_R_003__A326.csv",                   2.0),
        ("CROUCH_RUN",  "locomotion/bs_2d_directional_crouch/crouch_ff_loop_180_R_001__A196.csv", 1.8),
        ("DUCK_JOG",    "avoidance/neutral_avoid_obstacle_bend_down_jog_ff_180_R_001__A544.csv",  1.8),
        ("COMBAT_STEP", "variations/combat_quickstep_ff_idle_180_R_002__A365.csv",                1.3),
    ]
    loaded = [(name, load_g1_csv_30hz(p), dist) for name, p, dist in clips]

    ctx = place_window_ahead(loaded[0][1][10:14], np.array([0.0, 0.0], dtype=np.float32), 0.0, 0.0)
    segs = [ctx.copy()]
    ones8 = np.ones((1, 8), dtype=np.int32)
    allowed = np.ones((1, 11), dtype=np.int32)

    for idx in range(1, len(loaded)):
        name, arr, fwd_dist = loaded[idx]
        mid = min(len(arr) - 5, max(4, len(arr) // 3))
        tgt = place_window_ahead(arr[mid : mid + 4], ctx[-1, :2].copy(), 0.0, fwd_dist)
        pred_qpos, pred_tokens, _ = sess.run(
            ["pred_qpos", "pred_num_tokens", "pred_foot_contacts"],
            {
                "context_qpos": ctx[None],
                "target_qpos": tgt[None],
                "has_global_root_values": ones8,
                "has_local_root_values": ones8,
                "has_local_poses": ones8,
                "allowed_pred_num_tokens": allowed,
            },
        )
        nf = 4 * int(pred_tokens[0])
        seg = pred_qpos[0, 4:nf]
        segs.append(seg)
        ctx = seg[-4:].copy()

    traj_30 = np.concatenate(segs, axis=0)  # [T30, 36] (XYZ + XYZW + 29 rad)
    t30 = np.arange(len(traj_30), dtype=np.float64) / 30.0
    t50 = np.arange(0.0, t30[-1], 1.0 / 50.0, dtype=np.float64)

    # Linear interp for root xyz & 29 joints; SLERP-like normalized lerp for quats
    pos_50 = np.stack([np.interp(t50, t30, traj_30[:, i]) for i in range(3)], axis=1).astype(np.float32)
    q_50 = np.stack([np.interp(t50, t30, traj_30[:, 7 + i]) for i in range(29)], axis=1).astype(np.float32)
    dq_50 = np.gradient(q_50, 1.0 / 50.0, axis=0).astype(np.float32)

    # Convert XYZW -> WXYZ with sign continuity before interp
    quats_xyzw = traj_30[:, 3:7].copy()
    for i in range(1, len(quats_xyzw)):
        if np.dot(quats_xyzw[i], quats_xyzw[i - 1]) < 0.0:
            quats_xyzw[i] = -quats_xyzw[i]
    q_xyzw_50 = np.stack([np.interp(t50, t30, quats_xyzw[:, i]) for i in range(4)], axis=1)
    q_xyzw_50 /= np.linalg.norm(q_xyzw_50, axis=1, keepdims=True)
    quat_wxyz_50 = np.concatenate([q_xyzw_50[:, 3:4], q_xyzw_50[:, 0:3]], axis=1).astype(np.float32)
    return q_50, dq_50, quat_wxyz_50, pos_50


def main() -> None:
    ref_q_mj, ref_dq_mj, ref_quat_wxyz, ref_pos = synthesize_motionbricks_50hz()
    n_steps_50hz = len(ref_q_mj)
    print(f"[MOTIONBRICKS->SONIC] Synthesized {n_steps_50hz} frames @ 50 Hz ({n_steps_50hz/50.0:.2f}s)", flush=True)

    # Load SONIC constants (MuJoCo order!) + ONNX encoder & decoder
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

    # Build MuJoCo scene with Unitree G1 + visual waist-high 0.95 m brown cover box beside the crouch-run segment!
    spec = mujoco.MjSpec.from_file(str(G1_XML))
    spec.option.timestep = 0.002  # 500 Hz physics!
    if not any(g.type == mujoco.mjtGeom.mjGEOM_PLANE for g in spec.worldbody.geoms):
        g = spec.worldbody.add_geom()
        g.name = "floor"
        g.type = mujoco.mjtGeom.mjGEOM_PLANE
        g.size = [40, 40, 0.1]
        g.rgba = [0.22, 0.26, 0.32, 1.0]
        g.friction = [1.0, 0.005, 0.0001]
    # Place visual reference bunkers beside the lane (tall gray at sprint, 0.95 m brown box at crouch-run!)
    for name, pos, size, rgba in [
        ("tall_bunker_sprint", [1.6, 1.15, 0.92],  [0.35, 0.45, 0.92],  [0.28, 0.34, 0.42, 1.0]),
        ("brown_box_crouch_1", [3.6, 1.05, 0.475], [0.65, 0.35, 0.475], [0.55, 0.38, 0.22, 1.0]),
        ("brown_box_crouch_2", [5.6, 1.05, 0.475], [0.65, 0.35, 0.475], [0.55, 0.38, 0.22, 1.0]),
    ]:
        b = spec.worldbody.add_geom()
        b.name = name
        b.type = mujoco.mjtGeom.mjGEOM_BOX
        b.pos = pos
        b.size = size
        b.rgba = rgba
    light = spec.worldbody.add_light()
    light.name = "sun"
    light.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    light.pos = [6.0, -6.0, 12.0]
    light.dir = [-0.2, 0.2, -1.0]
    light.diffuse = [0.9, 0.9, 0.9]

    model = spec.compile()
    data = mujoco.MjData(model)

    manifest = json.loads(MANIFEST_PATH.read_text())
    joint_names = manifest["joint_names"]
    qadr = np.array([int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)]) for jn in joint_names])
    vadr = np.array([int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)]) for jn in joint_names])
    # Exact Unitree G1 motor armature from gear_sonic_deploy/policy_parameters.hpp!
    A5020, A7520_14, A7520_22, A4010 = 0.003609725, 0.010177520, 0.025101925, 0.00425
    g1_armature = np.array([
        A7520_22, A7520_22, A7520_14, A7520_22, A5020, A5020,
        A7520_22, A7520_22, A7520_14, A7520_22, A5020, A5020,
        A7520_14, A5020, A5020,
        A5020, A5020, A5020, A5020, A5020, A4010, A4010,
        A5020, A5020, A5020, A5020, A5020, A4010, A4010,
    ], dtype=np.float64)
    model.dof_armature[vadr] = np.maximum(model.dof_armature[vadr], g1_armature)
    act_ids = np.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, jn.replace("_joint", "")) for jn in joint_names])
    # Fallback actuator lookup by joint id
    for idx, jn in enumerate(joint_names):
        if act_ids[idx] < 0:
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
            for aid in range(model.nu):
                if model.actuator_trnid[aid, 0] == jid:
                    act_ids[idx] = aid
                    break

    # Initialize G1 cleanly in balanced standing pose before tracking MotionBricks Walk->Sprint->Crouch-Run->Duck->Combat
    data.qpos[0:3] = [ref_pos[0, 0], ref_pos[0, 1], 0.79]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    data.qpos[qadr] = default_q_mj
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    # Pre-convert MotionBricks reference joints to IsaacLab order for SONIC encoder
    ref_q_il = ref_q_mj[:, MUJOCO_TO_ISAACLAB]
    ref_dq_il = ref_dq_mj[:, MUJOCO_TO_ISAACLAB]

    # 10-frame SONIC proprio history buffers (all in IsaacLab order!)
    hist_angvel = deque(maxlen=10)
    hist_q = deque(maxlen=10)
    hist_dq = deque(maxlen=10)
    hist_act = deque(maxlen=10)
    hist_grav = deque(maxlen=10)
    last_act_il = np.zeros(29, dtype=np.float32)

    model.vis.global_.offwidth = 960
    model.vis.global_.offheight = 540
    renderer = mujoco.Renderer(model, height=540, width=960)
    cam = mujoco.MjvCamera()
    cam.distance = 3.4
    cam.elevation = -16.0

    out_mp4 = REPO_ROOT / ".agents" / "motionbricks_sonic_physics.mp4"
    out_sb = REPO_ROOT / ".agents" / "motionbricks_sonic_physics_sb12.png"
    ffmpeg = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", "960x540", "-r", "50", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(out_mp4)],
        stdin=subprocess.PIPE,
    )

    max_cheat = 0.0
    max_spd = 0.0
    min_z = 2.0
    fell = False
    rendered = 0

    for step in range(n_steps_50hz):
        # Current robot state
        quat_wxyz = data.qpos[3:7].copy()
        R_base = R.from_quat([quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]]).as_matrix().astype(np.float32)
        angvel_b = data.qvel[3:6].astype(np.float32)
        grav_b = (R_base.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)).astype(np.float32)
        q_mj_cur = data.qpos[qadr].astype(np.float32)
        dq_mj_cur = data.qvel[vadr].astype(np.float32)
        q_il_rel = (q_mj_cur - default_q_mj)[MUJOCO_TO_ISAACLAB]
        dq_il_cur = dq_mj_cur[MUJOCO_TO_ISAACLAB]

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

        # Pack 1762-dim SONIC encoder obs (mode 0 = g1):
        # [0:4] encoder_mode_4 = [0,0,0,0]
        # [4:294] motion_joint_positions_10frame_step5 (10x29 IsaacLab)
        # [294:584] motion_joint_velocities_10frame_step5 (10x29 IsaacLab)
        # [584:601] zeros (root_z_10 + root_z + anchor_ori_1)
        # [601:661] motion_anchor_orientation_10frame_step5 (10x6 6D rot matrix first 2 cols)
        enc_obs = np.zeros((1, 1762), dtype=np.float32)
        for k in range(10):
            fi = min(n_steps_50hz - 1, step + k * 5)
            enc_obs[0, 4 + k * 29 : 4 + (k + 1) * 29] = ref_q_il[fi]
            enc_obs[0, 294 + k * 29 : 294 + (k + 1) * 29] = ref_dq_il[fi]
            rq = ref_quat_wxyz[fi]
            R_ref = R.from_quat([rq[1], rq[2], rq[3], rq[0]]).as_matrix().astype(np.float32)
            R_rel = R_base.T @ R_ref
            # 6D rotation: first 2 columns flattened row-major [r00, r01, r10, r11, r20, r21]
            enc_obs[0, 601 + k * 6 : 601 + (k + 1) * 6] = R_rel[:, :2].reshape(6)

        token_state = enc_sess.run(None, {enc_in: enc_obs})[0][0]  # (64,)

        # Pack 994-dim SONIC decoder obs:
        # token(64) + angvel(30) + q(290) + dq(290) + last_act(290) + grav(30)
        dec_obs = np.concatenate([
            token_state,
            np.stack(hist_angvel).reshape(-1),
            np.stack(hist_q).reshape(-1),
            np.stack(hist_dq).reshape(-1),
            np.stack(hist_act).reshape(-1),
            np.stack(hist_grav).reshape(-1),
        ]).astype(np.float32)[None]

        act_il = dec_sess.run(None, {dec_in: dec_obs})[0][0].astype(np.float32)
        last_act_il = act_il.copy()
        target_q_mj = act_il[ISAACLAB_TO_MUJOCO] * scale_mj + default_q_mj

        # 10 physics substeps @ 500 Hz (pure joint PD torques, zero qfrc_applied!)
        for _ in range(10):
            q_c = data.qpos[qadr]
            dq_c = data.qvel[vadr]
            tau = np.clip(kp_mj * (target_q_mj - q_c) - kd_mj * dq_c, -eff_lim_mj, eff_lim_mj)
            data.ctrl[act_ids] = tau
            mujoco.mj_step(model, data)
            max_cheat = max(max_cheat, float(np.abs(data.qfrc_applied).max()) + float(np.abs(data.xfrc_applied).max()))

        p_z = float(data.qpos[2])
        spd = float(np.linalg.norm(data.qvel[:2]))
        max_spd = max(max_spd, spd)
        min_z = min(min_z, p_z)
        if p_z < 0.32:
            fell = True

        cam.lookat[:] = [float(data.qpos[0]), float(data.qpos[1]), 0.72]
        cam.azimuth = -112.0 + 10.0 * math.sin(step * 0.02)
        renderer.update_scene(data, camera=cam)
        ffmpeg.stdin.write(renderer.render().tobytes())
        rendered += 1

    ffmpeg.stdin.close()
    ffmpeg.wait()
    renderer.close()

    idxs = np.linspace(0, max(1, rendered - 1), 12, dtype=int)
    sel = "+".join(f"eq(n,{int(i)})" for i in idxs)
    subprocess.check_call(
        ["ffmpeg", "-y", "-i", str(out_mp4), "-vf", f"select='{sel}',scale=480:270,tile=4x3", "-vsync", "vfr", str(out_sb)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    print(
        f"[MOTIONBRICKS->SONIC PHYSICS] final_x={float(data.qpos[0]):.2f}m | max_spd={max_spd:.2f}m/s | "
        f"min_pelvis_z={min_z:.2f}m | fell={fell} | cheat={max_cheat:.6f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
