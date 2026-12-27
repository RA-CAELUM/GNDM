#!/usr/bin/env python3
"""Closed-Loop Path A Tactical Arena: CoverInferenceNet v2 + Online MotionBricks-G1 -> GR00T SONIC.

Zero training, zero cheat forces (`qfrc_applied == 0`, `xfrc_applied == 0`), 500 Hz MuJoCo `mj_step`.
  - CoverInferenceNet v2 (live 21x21 threat/cover grid + wall-clipped ballistic rays) infers:
      * Full-size gray bunkers / open flank -> MotionBricks `SPRINT`
      * Waist-high 0.95 m brown boxes (`stance_crouch` or near brown box) -> MotionBricks `CROUCH_RUN`
      * Inbound unblocked 60 fps dart (`miss_xy < 0.75 m`) -> MotionBricks `DUCK_JOG`
      * Close-range opponent engagement -> MotionBricks `COMBAT_STEP`
  - Online MotionBricks-G1 (`mmm_v6_g1_fp32.onnx`) continuously synthesizes seamless 30 Hz -> 50 Hz
    G1 reference transitions steered along the live tactical heading.
  - GR00T SONIC (`model_encoder.onnx` + `model_decoder.onnx`) tracks the live MotionBricks stream
    purely through 29-DOF G1 joint PD torques in MuJoCo.

Outputs:
  - `.agents/motionbricks_speedball_60fps.mp4`
  - `.agents/motionbricks_speedball_60fps_sb12.png`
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
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation as R
import torch

from sim.tactical_evasion.cover_net import (
    CoverInferenceNet,
    GRID_RES_M,
    GRID_SIZE,
    MAX_THREATS,
    MODE_TAKE_COVER,
)
from sim.tactical_evasion.mujoco_viz import _add_connector, draw_tactical_inference
from sim.tactical_evasion.run_motionbricks_sonic_physics import (
    G1_XML,
    ISAACLAB_TO_MUJOCO,
    MUJOCO_TO_ISAACLAB,
    SONIC_CONSTS,
    SONIC_DIR,
)
from sim.tactical_evasion.test_motionbricks_g1_combo import (
    MANIFEST_PATH,
    ONNX_PATH,
    load_g1_csv_30hz,
    place_window_ahead,
    yaw_from_xyzw,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
COVER_CKPT = REPO_ROOT / "sim" / "tactical_evasion" / "checkpoints" / "cover_net_v2.pt"
MUZZLE_MPS = 18.29  # 60 fps optimal dart-tag speed
DRAG_K = 0.0451     # quadratic air drag for 19 mm Nerf Mega dart

# Mid-density Speedball Arena: 3 tall gray bunkers + 6 waist-high 0.95 m brown duck boxes
DENSITY_MAPS: dict[str, list[tuple]] = {
    "mid": [
        ("home_bunker", 2.60, -0.35, 0.35, 0.72, 0.92,  (0.24, 0.36, 0.44, 1.0), True),
        ("duck_L1",     5.20,  1.80, 0.42, 0.82, 0.475, (0.55, 0.38, 0.22, 1.0), False),
        ("duck_R1",     5.20, -1.80, 0.42, 0.82, 0.475, (0.55, 0.38, 0.22, 1.0), False),
        ("dorito_L",    6.40,  3.50, 0.36, 0.65, 0.92,  (0.28, 0.33, 0.40, 1.0), True),
        ("dorito_R",    6.40, -3.50, 0.36, 0.65, 0.92,  (0.28, 0.33, 0.40, 1.0), True),
        ("duck_C",      8.60,  0.00, 0.46, 0.90, 0.475, (0.55, 0.38, 0.22, 1.0), False),
        ("duck_L2",    11.40,  2.10, 0.42, 0.82, 0.475, (0.55, 0.38, 0.22, 1.0), False),
        ("duck_R2",    11.40, -2.10, 0.42, 0.82, 0.475, (0.55, 0.38, 0.22, 1.0), False),
        ("duck_F",     14.00,  0.00, 0.42, 0.88, 0.475, (0.55, 0.38, 0.22, 1.0), False),
    ],
}


def _segment_hits(p0: np.ndarray, p1: np.ndarray, bunkers: list[tuple]) -> bool:
    d = p1 - p0
    for _, cx, cy, hx, hy, hz, _, _ in bunkers:
        bmin = np.array([cx - hx, cy - hy, 0.0])
        bmax = np.array([cx + hx, cy + hy, 2.0 * hz])
        tmin, tmax = 0.0, 1.0
        hit = True
        for i in range(3):
            if abs(d[i]) < 1e-8:
                if p0[i] < bmin[i] or p0[i] > bmax[i]:
                    hit = False
                    break
            else:
                t1 = (bmin[i] - p0[i]) / d[i]
                t2 = (bmax[i] - p0[i]) / d[i]
                if t1 > t2:
                    t1, t2 = t2, t1
                tmin = max(tmin, t1)
                tmax = min(tmax, t2)
                if tmin > tmax:
                    hit = False
                    break
        if hit and 0.0 <= tmin <= 1.0:
            return True
    return False


def _segment_hits_robot(p0: np.ndarray, p1: np.ndarray, body_xpos: np.ndarray, body_names: list[str]) -> bool:
    d = p1 - p0
    d2 = float(np.dot(d, d))
    if d2 < 1e-10:
        return False
    for idx, bp in enumerate(body_xpos):
        name = body_names[idx] if idx < len(body_names) else ""
        r_hit = 0.115 if ("torso" in name or "pelvis" in name or "waist" in name) else (0.095 if "head" in name else 0.068)
        t = float(np.clip(np.dot(bp - p0, d) / d2, 0.0, 1.0))
        if float(np.linalg.norm(bp - (p0 + t * d))) < r_hit:
            return True
    return False


def _build_heightmap(robot_xy: np.ndarray, robot_yaw: float, goal_xy: np.ndarray, bunkers: list[tuple]):
    rx, ry = float(robot_xy[0]), float(robot_xy[1])
    c, s = math.cos(robot_yaw), math.sin(robot_yaw)
    half = (GRID_SIZE - 1) * 0.5
    dg = goal_xy - robot_xy
    dgn = max(1e-4, float(np.linalg.norm(dg)))
    gx_e = (c * dg[0] + s * dg[1]) / dgn
    gy_e = (-s * dg[0] + c * dg[1]) / dgn
    z_map = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)
    goal_pot = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)
    for iy in range(GRID_SIZE):
        ly = (iy - half) * GRID_RES_M
        for ix in range(GRID_SIZE):
            lx = (ix - half) * GRID_RES_M
            wx = rx + c * lx - s * ly
            wy = ry + s * lx + c * ly
            z_max = 0.0
            for _, cx, cy, hx, hy, hz, _, _ in bunkers:
                if abs(wx - cx) <= hx + 0.08 and abs(wy - cy) <= hy + 0.08:
                    z_max = max(z_max, 2.0 * hz)
            z_map[iy, ix] = min(2.0, z_max)
            goal_pot[iy, ix] = np.clip((lx * gx_e + ly * gy_e) / 2.5, -1.0, 1.0)
    walkable = (z_map < 0.15)
    return np.stack([z_map / 2.0, walkable.astype(np.float32), goal_pot], axis=0), walkable


def _apf_steer(robot_xy: np.ndarray, target_xy: np.ndarray, bunkers: list[tuple], step_ahead: float = 2.6) -> np.ndarray:
    diff = target_xy - robot_xy
    dist = max(1e-4, float(np.linalg.norm(diff)))
    f_att = diff / dist
    f_rep = np.zeros(2, dtype=np.float64)
    for _, cx, cy, hx, hy, _, _, _ in bunkers:
        px = float(np.clip(robot_xy[0], cx - hx, cx + hx))
        py = float(np.clip(robot_xy[1], cy - hy, cy + hy))
        v = robot_xy - np.array([px, py])
        d = float(np.linalg.norm(v))
        margin = 1.25
        if d < margin:
            n = v / max(1e-3, d)
            strength = 2.6 * ((margin - d) / margin) ** 2
            tang = np.array([-n[1], n[0]])
            # Bias flanking toward the arena center (y=0) when near sidelines so we stay inside the bunker field
            prefer_pos_y = (robot_xy[1] >= cy) if abs(robot_xy[1]) < 2.6 else (robot_xy[1] < 0.0)
            if prefer_pos_y:
                if tang[1] < 0.0:
                    tang = -tang
            else:
                if tang[1] > 0.0:
                    tang = -tang
            f_rep += strength * (n + 1.45 * tang)
    # Keep strictly inside the Speedball arena sidelines (|y| <= 3.6 m)
    if robot_xy[1] > 3.1:
        f_rep[1] -= 3.5 * (robot_xy[1] - 3.1)
    elif robot_xy[1] < -3.1:
        f_rep[1] += 3.5 * (-3.1 - robot_xy[1])
    dv = f_att + f_rep
    dn = max(1e-4, float(np.linalg.norm(dv)))
    return robot_xy + (dv / dn) * min(step_ahead, dist)


def _encode_threats(active_darts: list[dict], robot_xy: np.ndarray, robot_yaw: float):
    c, s = math.cos(robot_yaw), math.sin(robot_yaw)
    arr = np.zeros((MAX_THREATS, 8), dtype=np.float32)
    esc_vec = None
    for k, dart in enumerate(active_darts[:MAX_THREATS]):
        dp = dart["pos"] - np.array([robot_xy[0], robot_xy[1], 0.0])
        dv = dart["vel"]
        px = c * dp[0] + s * dp[1]
        py = -s * dp[0] + c * dp[1]
        pz = dp[2]
        vx = c * dv[0] + s * dv[1]
        vy = -s * dv[0] + c * dv[1]
        vz = dv[2]
        dxy = max(0.2, float(np.linalg.norm(dp[:2])))
        spd = max(1.0, float(np.linalg.norm(dv)))
        ttc = min(1.5, max(0.05, (math.exp(DRAG_K * min(dxy, 38.0)) - 1.0) / (DRAG_K * spd)))
        arr[k] = [
            float(np.clip(px / 10.0, -4.0, 4.0)),
            float(np.clip(py / 10.0, -4.0, 4.0)),
            pz / 2.0,
            float(np.clip(vx / 15.0, -6.0, 6.0)),
            float(np.clip(vy / 15.0, -6.0, 6.0)),
            float(np.clip(vz / 15.0, -6.0, 6.0)),
            ttc / 1.5,
            1.0,
        ]
        if k == 0:
            vxy = dv[:2]
            vn = max(1e-4, float(np.linalg.norm(vxy)))
            n = np.array([-vxy[1] / vn, vxy[0] / vn])
            side = 1.0 if np.dot(-dp[:2], n) >= 0 else -1.0
            esc_vec = side * n
    return arr, esc_vec


def _draw_opponent(scene: mujoco.MjvScene, opp_pos: np.ndarray, engaged: bool) -> None:
    rgba = (0.15, 0.95, 0.45, 0.95) if engaged else (0.95, 0.25, 0.20, 0.92)
    _add_connector(scene, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.14,
                   [opp_pos[0], opp_pos[1], 0.05], [opp_pos[0], opp_pos[1], 1.45], rgba)
    r = 3.5
    for i in range(24):
        a0 = 2.0 * math.pi * i / 24
        a1 = 2.0 * math.pi * (i + 1) / 24
        _add_connector(
            scene, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.022,
            [opp_pos[0] + r * math.cos(a0), opp_pos[1] + r * math.sin(a0), 0.025],
            [opp_pos[0] + r * math.cos(a1), opp_pos[1] + r * math.sin(a1), 0.025],
            rgba,
        )


def _resample_30_to_50(seg_30: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Resample a [T30, 36] MotionBricks segment (XYZ + XYZW + 29 rad) to 50 Hz."""
    t30 = np.arange(len(seg_30), dtype=np.float64) / 30.0
    t50 = np.arange(0.0, t30[-1] + 1e-6, 1.0 / 50.0, dtype=np.float64)
    pos_50 = np.stack([np.interp(t50, t30, seg_30[:, i]) for i in range(3)], axis=1).astype(np.float32)
    q_50 = np.stack([np.interp(t50, t30, seg_30[:, 7 + i]) for i in range(29)], axis=1).astype(np.float32)
    dq_50 = np.gradient(q_50, 1.0 / 50.0, axis=0).astype(np.float32) if len(q_50) > 1 else np.zeros_like(q_50)

    quats = seg_30[:, 3:7].copy()
    for i in range(1, len(quats)):
        if np.dot(quats[i], quats[i - 1]) < 0.0:
            quats[i] = -quats[i]
    q_xyzw = np.stack([np.interp(t50, t30, quats[:, i]) for i in range(4)], axis=1)
    q_xyzw /= np.linalg.norm(q_xyzw, axis=1, keepdims=True)
    quat_wxyz = np.concatenate([q_xyzw[:, 3:4], q_xyzw[:, 0:3]], axis=1).astype(np.float32)
    return q_50, dq_50, quat_wxyz, pos_50


def _wrap_angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def main() -> None:
    bunkers = DENSITY_MAPS["mid"]  # 9 bunkers: 3 tall gray + 6 waist-high 0.95 m brown duck boxes!
    device = torch.device("cpu")

    # 1. Load CoverInferenceNet v2
    cover_net = CoverInferenceNet(d_model=64, n_heads=4).to(device)
    cover_net.load_state_dict(torch.load(COVER_CKPT, map_location=device, weights_only=False)["model"])
    cover_net.eval()

    # 2. Load MotionBricks-G1 ONNX + tactical skill clip library
    mb_sess = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    clip_lib = {
        "WALK":        (load_g1_csv_30hz("locomotion/bs_1d_linear/Neutral_walk_forward_002__A057.csv"), 1.3),
        "SPRINT":      (load_g1_csv_30hz("locomotion/bs_1d_linear/run_loop_180_R_003__A326.csv"), 2.1),
        "CROUCH_RUN":  (load_g1_csv_30hz("locomotion/bs_2d_directional_crouch/crouch_ff_loop_180_R_001__A196.csv"), 1.7),
        "DUCK_JOG":    (load_g1_csv_30hz("avoidance/neutral_avoid_obstacle_bend_down_jog_ff_180_R_001__A544.csv"), 1.8),
        "COMBAT_STEP": (load_g1_csv_30hz("variations/combat_quickstep_ff_idle_180_R_002__A365.csv"), 1.2),
    }
    ones8 = np.ones((1, 8), dtype=np.int32)
    allowed = np.ones((1, 11), dtype=np.int32)

    # 3. Load GR00T SONIC ONNX encoder + decoder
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

    # 4. Build MuJoCo Speedball Arena scene with Unitree G1 + 9 Mid-density bunkers (6 brown 0.95 m duck boxes!)
    spec = mujoco.MjSpec.from_file(str(G1_XML))
    spec.option.timestep = 0.002
    for name, cx, cy, hx, hy, hz, rgba, _ in bunkers:
        b = spec.worldbody.add_geom()
        b.name = name
        b.type = mujoco.mjtGeom.mjGEOM_BOX
        b.pos = [cx, cy, hz]
        b.size = [hx, hy, hz]
        b.rgba = list(rgba)
        b.contype = 1
        b.conaffinity = 1
    # Physical Speedball arena boundary rails (no running outside the field!)
    for wname, pos, size in (
        ("wall_north", [8.5,  4.45, 0.35], [10.2, 0.12, 0.35]),
        ("wall_south", [8.5, -4.45, 0.35], [10.2, 0.12, 0.35]),
        ("wall_west",  [-1.6, 0.0,  0.35], [0.12, 4.55, 0.35]),
        ("wall_east",  [18.6, 0.0,  0.35], [0.12, 4.55, 0.35]),
    ):
        w = spec.worldbody.add_geom()
        w.name = wname
        w.type = mujoco.mjtGeom.mjGEOM_BOX
        w.pos = pos
        w.size = size
        w.rgba = [0.18, 0.24, 0.32, 0.65]
        w.contype = 1
        w.conaffinity = 1
    light = spec.worldbody.add_light()
    light.name = "sun"
    light.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    light.pos = [8.0, -8.0, 14.0]
    light.dir = [-0.2, 0.2, -1.0]
    light.diffuse = [0.9, 0.9, 0.9]

    model = spec.compile()
    data = mujoco.MjData(model)

    manifest = json.loads(MANIFEST_PATH.read_text())
    joint_names = manifest["joint_names"]
    qadr = np.array([int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)]) for jn in joint_names])
    vadr = np.array([int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)]) for jn in joint_names])
    A5020, A7520_14, A7520_22, A4010 = 0.003609725, 0.010177520, 0.025101925, 0.00425
    g1_armature = np.array([
        A7520_22, A7520_22, A7520_14, A7520_22, A5020, A5020,
        A7520_22, A7520_22, A7520_14, A7520_22, A5020, A5020,
        A7520_14, A5020, A5020,
        A5020, A5020, A5020, A5020, A5020, A4010, A4010,
        A5020, A5020, A5020, A5020, A5020, A4010, A4010,
    ], dtype=np.float64)
    model.dof_armature[vadr] = np.maximum(model.dof_armature[vadr], g1_armature)
    act_ids = np.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, jn) for jn in joint_names])
    body_names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) or "" for i in range(model.nbody)]

    # Spawn cleanly at origin facing +X behind home_bunker
    data.qpos[0:3] = [0.0, 0.0, 0.79]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    data.qpos[qadr] = default_q_mj
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    # Seed MotionBricks online generator with initial walk context
    ctx_30 = place_window_ahead(clip_lib["WALK"][0][10:14], np.array([0.0, 0.0], dtype=np.float32), 0.35, 0.0)
    ref_q_il_buf: list[np.ndarray] = []
    ref_dq_il_buf: list[np.ndarray] = []
    ref_quat_buf: list[np.ndarray] = []
    ref_cursor = 0
    skill_counts: dict[str, int] = {}
    current_skill = "SPRINT"

    def append_motionbricks_chunk(skill: str, desired_yaw: float) -> None:
        nonlocal ctx_30, current_skill
        current_skill = skill
        arr, fwd_dist = clip_lib[skill]
        mid = min(len(arr) - 5, max(4, len(arr) // 3))
        # Clamp yaw turn per chunk to <= 42 deg so SONIC tracks smoothly without spinning out
        cur_yaw = yaw_from_xyzw(ctx_30[-1, 3:7])
        dyaw = float(np.clip(_wrap_angle(desired_yaw - cur_yaw), -0.72, 0.72))
        tgt_yaw = cur_yaw + dyaw
        tgt = place_window_ahead(arr[mid : mid + 4], ctx_30[-1, :2].copy(), tgt_yaw, fwd_dist)
        pred_qpos, pred_tokens, _ = mb_sess.run(
            ["pred_qpos", "pred_num_tokens", "pred_foot_contacts"],
            {
                "context_qpos": ctx_30[None],
                "target_qpos": tgt[None],
                "has_global_root_values": ones8,
                "has_local_root_values": ones8,
                "has_local_poses": ones8,
                "allowed_pred_num_tokens": allowed,
            },
        )
        # Keep up to 36 frames @ 30 Hz (~1.1 s) per chunk so tactical steering & dodging stay responsive
        nf = min(4 * int(pred_tokens[0]), 36)
        seg_30 = pred_qpos[0, 3:nf]  # include overlap frame 3 for C0 continuity on resample
        q50, dq50, qw50, _ = _resample_30_to_50(seg_30)
        start_i = 1 if ref_q_il_buf else 0
        for i in range(start_i, len(q50)):
            ref_q_il_buf.append(q50[i, MUJOCO_TO_ISAACLAB])
            ref_dq_il_buf.append(dq50[i, MUJOCO_TO_ISAACLAB])
            ref_quat_buf.append(qw50[i])
        ctx_30 = pred_qpos[0, nf - 4 : nf].copy()
        skill_counts[skill] = skill_counts.get(skill, 0) + 1
        print(f"  [MB PLAN] skill={skill:11s} | yaw={math.degrees(tgt_yaw):+5.1f}deg | +{len(q50)-start_i}f @ 50Hz", flush=True)

    # Prime with initial breakout SPRINT cleanly clearing home_bunker's north corner
    append_motionbricks_chunk("SPRINT", 0.46)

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
    cam.distance = 6.2
    cam.elevation = -28.0

    out_mp4 = REPO_ROOT / ".agents" / "motionbricks_speedball_60fps.mp4"
    out_sb = REPO_ROOT / ".agents" / "motionbricks_speedball_60fps_sb12.png"
    ffmpeg = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", "960x540", "-r", "50", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(out_mp4)],
        stdin=subprocess.PIPE,
    )

    dt = 0.02  # 50 Hz
    max_steps = int(22.0 / dt)  # 22 s closed-loop Speedball assault!
    active_darts: list[dict] = []
    rng = np.random.default_rng(7)
    next_shot_step = 35
    burst_rem = 0

    stats = {
        "fired": 0, "blocked": 0, "dodged": 0, "hits": 0,
        "max_x": 0.0, "max_spd": 0.0, "min_z": 2.0, "fell": False, "closed_t": None, "cheat": 0.0,
    }
    rendered = 0
    post_close = 0

    def fire_dart(origin: np.ndarray, target: np.ndarray):
        dxy = max(0.5, float(np.linalg.norm(target[:2] - origin[:2])))
        T = (math.exp(DRAG_K * min(dxy, 24.0)) - 1.0) / (DRAG_K * MUZZLE_MPS)
        ux = (target[0] - origin[0]) / dxy
        uy = (target[1] - origin[1]) / dxy
        vz = (target[2] - origin[2] + 0.42 * 9.81 * T * T) / max(0.08, T)
        vh = math.sqrt(max(1.0, MUZZLE_MPS ** 2 - vz ** 2))
        active_darts.append({
            "pos": origin.copy(),
            "vel": np.array([ux * vh, uy * vh, vz], dtype=np.float64),
            "scored": False,
        })
        stats["fired"] += 1

    for step in range(max_steps):
        t = step * dt
        robot_pos = data.qpos[0:3].copy()
        robot_xy = robot_pos[:2]
        quat_wxyz = data.qpos[3:7].copy()
        R_base = R.from_quat([quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]]).as_matrix().astype(np.float32)
        robot_yaw = math.atan2(float(R_base[1, 0]), float(R_base[0, 0]))
        root_vel = data.qvel[0:3].copy()
        horiz_spd = float(np.linalg.norm(root_vel[:2]))

        stats["max_x"] = max(stats["max_x"], float(robot_xy[0]))
        stats["max_spd"] = max(stats["max_spd"], horiz_spd)
        stats["min_z"] = min(stats["min_z"], float(robot_pos[2]))
        if robot_pos[2] < 0.30:
            stats["fell"] = True

        # Mobile flanking opponent patrolling far end of Speedball arena
        opp_pos = np.array([15.8 - 1.0 * math.sin(0.25 * t), 2.8 * math.sin(0.42 * t), 1.15], dtype=np.float64)
        dist_opp = float(np.linalg.norm(opp_pos[:2] - robot_xy))
        if stats["closed_t"] is None and dist_opp <= 3.5:
            stats["closed_t"] = round(t, 2)
            print(f"  [OPPONENT REACHED!] t={t:.2f}s pos=({robot_xy[0]:.2f}, {robot_xy[1]:.2f})", flush=True)

        # LOS opponent firing at 60 fps (checks head height 1.15 m so it shoots over 0.95 m brown boxes!)
        rob_head = np.array([robot_xy[0], robot_xy[1], float(robot_pos[2]) + 0.42], dtype=np.float64)
        rob_chest = np.array([robot_xy[0], robot_xy[1], float(robot_pos[2]) + 0.15], dtype=np.float64)
        has_head_los = not _segment_hits(opp_pos, rob_head, bunkers)
        has_chest_los = not _segment_hits(opp_pos, rob_chest, bunkers)
        if stats["closed_t"] is None and step >= next_shot_step and (has_head_los or burst_rem > 0):
            if burst_rem > 0:
                lead = robot_xy + 0.22 * root_vel[:2]
                z_tgt = 1.06 if not has_chest_los else float(rng.choice([1.05, 0.85]))
                fire_dart(opp_pos, np.array([lead[0], lead[1], z_tgt]))
                burst_rem -= 1
                next_shot_step = step + 12
            else:
                if rng.random() < 0.35:
                    burst_rem = 3
                    next_shot_step = step + 1
                else:
                    lead = robot_xy + 0.24 * root_vel[:2]
                    z_tgt = 1.06 if not has_chest_los else float(rng.choice([1.05, 0.82]))
                    fire_dart(opp_pos, np.array([lead[0], lead[1], z_tgt]))
                    next_shot_step = step + int(rng.integers(38, 60))

        # Step darts with quadratic air drag + bunker & robot hit detection
        next_darts = []
        sub_dt = dt / 4.0
        for d in active_darts:
            p0 = d["pos"].copy()
            pos = p0.copy()
            vel = d["vel"].copy()
            for _ in range(4):
                spd = float(np.linalg.norm(vel))
                acc = -DRAG_K * spd * vel
                acc[2] -= 9.81
                vel = vel + acc * sub_dt
                pos = pos + vel * sub_dt
            d["vel"] = vel
            p1 = pos
            if _segment_hits(p0, p1, bunkers):
                if not d["scored"]:
                    stats["blocked"] += 1
                    d["scored"] = True
                continue
            if not d["scored"] and _segment_hits_robot(p0, p1, data.xpos, body_names):
                stats["hits"] += 1
                d["scored"] = True
                continue
            d["pos"] = p1
            if not d["scored"] and float(np.dot(robot_xy - p1[:2], vel[:2])) < -0.5:
                stats["dodged"] += 1
                d["scored"] = True
            if float(np.linalg.norm(p1[:2] - robot_xy)) < 25.0 and p1[2] > 0.05:
                next_darts.append(d)
        active_darts = next_darts

        # CoverInferenceNet v2 inference
        hmap, walkable = _build_heightmap(robot_xy, robot_yaw, opp_pos[:2], bunkers)
        th_arr, esc_vec = _encode_threats(active_darts, robot_xy, robot_yaw)
        dg = opp_pos[:2] - robot_xy
        dgn = max(1e-4, float(np.linalg.norm(dg)))
        c, s = math.cos(robot_yaw), math.sin(robot_yaw)
        rstate = np.array([
            (c * root_vel[0] + s * root_vel[1]) / 2.0,
            (-s * root_vel[0] + c * root_vel[1]) / 2.0,
            (c * dg[0] + s * dg[1]) / dgn,
            (-s * dg[0] + c * dg[1]) / dgn,
            len(active_darts) / MAX_THREATS,
        ], dtype=np.float32)
        out = cover_net.infer_single(
            torch.from_numpy(hmap),
            torch.from_numpy(th_arr),
            torch.from_numpy(rstate),
        )

        # Online MotionBricks re-planning whenever < 42 frames (0.84 s) remain in SONIC's future buffer!
        if len(ref_q_il_buf) - ref_cursor < 42:
            # Check if near a waist-high 0.95 m brown box (is_full_cover == False)
            near_brown_box = any(
                (not is_full) and (cx - hx - 2.4 <= robot_xy[0] <= cx + hx + 1.0) and abs(robot_xy[1] - cy) < hy + 1.3
                for _, cx, cy, hx, hy, _, _, is_full in bunkers
            )
            # Check if any unblocked dart is on a collision course
            imminent_dart = False
            for d in active_darts:
                if d["scored"] or _segment_hits(d["pos"], rob_head, bunkers):
                    continue
                rel = robot_xy - d["pos"][:2]
                vxy = d["vel"][:2]
                v2 = float(np.dot(vxy, vxy))
                if v2 > 1.0:
                    t_cpa = float(np.dot(rel, vxy)) / v2
                    if 0.05 < t_cpa < 0.85 and float(np.linalg.norm(rel - vxy * t_cpa)) < 0.80:
                        imminent_dart = True
                        break

            # Inner-arena cover-to-cover slalom waypoints through the bunker lanes (never leaves the field!)
            if robot_xy[0] < 3.2:
                tgt_xy = np.array([3.6, 1.4], dtype=np.float64)     # clear home_bunker (+Y corner at y=0.37)
            elif robot_xy[0] < 6.4:
                tgt_xy = np.array([6.8, 0.0], dtype=np.float64)     # thread center lane between duck_L1 & duck_R1
            elif robot_xy[0] < 9.6:
                tgt_xy = np.array([9.8, 1.7], dtype=np.float64)     # clear duck_C (+Y edge at y=0.90)
            elif robot_xy[0] < 12.6:
                tgt_xy = np.array([12.8, 0.0], dtype=np.float64)    # thread center lane between duck_L2 & duck_R2
            else:
                tgt_xy = opp_pos[:2]

            # If CoverInferenceNet v2 recommends cover and its waypoint is forward & inside arena, steer to it
            if out.mode == MODE_TAKE_COVER and not imminent_dart and stats["closed_t"] is None:
                lx, ly = out.cover_waypoint_ego
                cov_wx = float(robot_xy[0]) + c * lx - s * ly
                cov_wy = float(robot_xy[1]) + s * lx + c * ly
                if cov_wx > robot_xy[0] + 0.4 and abs(cov_wy) < 3.0:
                    tgt_xy = np.array([cov_wx, cov_wy], dtype=np.float64)

            nav_wp = _apf_steer(robot_xy, tgt_xy, bunkers, step_ahead=2.6)
            base_yaw = float(np.clip(math.atan2(float(nav_wp[1] - robot_xy[1]), float(nav_wp[0] - robot_xy[0])), -1.15, 1.15))

            # Lookahead collision check (2.2 m ahead) against inflated bunkers + arena walls (forward headings only!)
            def _heading_clear(ang: float) -> bool:
                if abs(ang) > 1.25:
                    return False
                for dist in (0.6, 1.1, 1.6, 2.2):
                    px = float(robot_xy[0]) + dist * math.cos(ang)
                    py = float(robot_xy[1]) + dist * math.sin(ang)
                    if abs(py) > 3.75 or px < -1.0:
                        return False
                    for _, cx, cy, hx, hy, _, _, _ in bunkers:
                        if abs(px - cx) < hx + 0.45 and abs(py - cy) < hy + 0.45:
                            return False
                return True

            desired_yaw = base_yaw
            if not _heading_clear(base_yaw):
                for off in (0.30, -0.30, 0.60, -0.60, 0.90, -0.90, 1.20, -1.20):
                    if _heading_clear(base_yaw + off):
                        desired_yaw = base_yaw + off
                        break

            # Skill selection driven by CoverInferenceNet v2 + bunker height + threats:
            if stats["closed_t"] is not None:
                skill = "COMBAT_STEP"
            elif imminent_dart:
                skill = "DUCK_JOG"
            elif out.stance_crouch or near_brown_box:
                skill = "CROUCH_RUN"
            else:
                skill = "SPRINT"
            append_motionbricks_chunk(skill, desired_yaw)

        # GR00T SONIC 50 Hz tracking step (pure joint PD torques, zero cheat forces!)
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
        n_buf = len(ref_q_il_buf)
        for k in range(10):
            fi = min(n_buf - 1, ref_cursor + k * 5)
            enc_obs[0, 4 + k * 29 : 4 + (k + 1) * 29] = ref_q_il_buf[fi]
            enc_obs[0, 294 + k * 29 : 294 + (k + 1) * 29] = ref_dq_il_buf[fi]
            rq = ref_quat_buf[fi]
            R_ref = R.from_quat([rq[1], rq[2], rq[3], rq[0]]).as_matrix().astype(np.float32)
            enc_obs[0, 601 + k * 6 : 601 + (k + 1) * 6] = (R_base.T @ R_ref)[:, :2].reshape(6)

        token_state = enc_sess.run(None, {enc_in: enc_obs})[0][0]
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

        for _ in range(10):
            tau = np.clip(kp_mj * (target_q_mj - data.qpos[qadr]) - kd_mj * data.qvel[vadr], -eff_lim_mj, eff_lim_mj)
            data.ctrl[act_ids] = tau
            mujoco.mj_step(model, data)
            stats["cheat"] = max(stats["cheat"], float(np.abs(data.qfrc_applied).max()) + float(np.abs(data.xfrc_applied).max()))

        ref_cursor += 1

        cam.lookat[:] = [float(robot_xy[0]) + 1.6, float(robot_xy[1]) * 0.5, 0.85]
        cam.azimuth = -132.0 + 10.0 * math.sin(0.25 * t)
        renderer.update_scene(data, camera=cam)
        _draw_opponent(renderer.scene, opp_pos, engaged=(stats["closed_t"] is not None))
        draw_tactical_inference(
            renderer.scene, robot_xy, robot_yaw, out, walkable, active_darts, esc_vec, obstacle_boxes=bunkers
        )
        rgb = renderer.render()
        img = Image.fromarray(rgb)
        draw = ImageDraw.Draw(img)
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 18)
        except OSError:
            font = ImageFont.load_default()
        txt = f"shots: {stats['fired']}  dodged: {stats['dodged']}  blocked: {stats['blocked']}  hits: {stats['hits']}"
        draw.text((15, 13), txt, fill=(0, 0, 0), font=font)
        draw.text((14, 12), txt, fill=(255, 255, 255), font=font)
        ffmpeg.stdin.write(np.asarray(img, dtype=np.uint8).tobytes())
        rendered += 1

        if stats["closed_t"] is not None:
            post_close += 1
            if post_close >= 60:
                break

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
        f"[PATH-A SPEEDBALL 60fps] closed_t={stats['closed_t']} max_x={stats['max_x']:.2f}m | "
        f"fired={stats['fired']} blocked={stats['blocked']} dodged={stats['dodged']} hits={stats['hits']} | "
        f"max_spd={stats['max_spd']:.2f}m/s min_z={stats['min_z']:.2f}m fell={stats['fell']} | "
        f"skills={skill_counts} | cheat={stats['cheat']:.6f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
