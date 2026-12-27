#!/usr/bin/env python3
"""MotionBricks-G1 ONNX Chained Tactical Combo Smoke Test (CPU/GPU, Zero Retraining).

Chains 5 real neural transitions using NVIDIA's pretrained `mmm_v6_g1_fp32.onnx` (195M params):
  Walk -> Sprint -> Crouch-Run -> Duck-While-Jogging -> Vault 0.75 m -> Combat Quickstep

Renders the continuous 30 Hz Unitree G1 kinematic reference trajectory in MuJoCo
(ready to be tracked in physics by GR00T SONIC or instantACP with zero cheat forces).

Outputs:
  - `.agents/motionbricks_g1_combo.mp4`
  - `.agents/motionbricks_g1_combo_sb12.png`
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import time

os.environ.setdefault("MUJOCO_GL", "osmesa")

import mujoco
import numpy as np
import onnxruntime as ort
from scipy.spatial.transform import Rotation as R

REPO_ROOT = Path(__file__).resolve().parents[2]
MB_ROOT = REPO_ROOT / "thirdparty" / "motionbricks"
ONNX_PATH = MB_ROOT / "motionbricks" / "assets" / "onnx" / "unitree_g1" / "mmm_v6_g1_fp32.onnx"
MANIFEST_PATH = MB_ROOT / "motionbricks" / "assets" / "onnx" / "unitree_g1" / "unitree_g1_n1.json"
MOTIONS_DIR = MB_ROOT / "assets" / "motions" / "unitree_g1"

# Use Unitree G1 29-DOF MJCF from perceptive_cbf_rl (matches exact 29 joints + free root)
G1_XML = REPO_ROOT / "thirdparty" / "perceptive_cbf_rl" / "src" / "assets" / "robots" / "g1" / "xmls" / "g1_29dof.xml"


def load_g1_csv_30hz(rel_path: str) -> np.ndarray:
    """Load a 120 Hz MotionBricks G1 CSV and downsample 4x to 30 Hz [T, 36] (XYZ + XYZW + 29 rad)."""
    path = MOTIONS_DIR / rel_path
    data = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    data = data[::4]  # 120 Hz -> 30 Hz
    q = np.empty((len(data), 36), dtype=np.float32)
    q[:, :3] = data[:, 1:4] * 0.01
    q[:, 3:7] = R.from_euler("xyz", data[:, 4:7], degrees=True).as_quat()
    q[:, 7:] = np.deg2rad(data[:, 7:])
    return q


def yaw_from_xyzw(quat: np.ndarray) -> float:
    rot = R.from_quat(quat).as_matrix()
    return math.atan2(rot[1, 0], rot[0, 0])


def place_window_ahead(window: np.ndarray, anchor_xy: np.ndarray, anchor_yaw: float, forward_dist: float) -> np.ndarray:
    """Re-root a 4-frame target window `forward_dist` meters ahead of `anchor_xy` along `anchor_yaw`."""
    w = window.copy()
    src_xy = w[0, :2].copy()
    src_yaw = yaw_from_xyzw(w[0, 3:7])
    dyaw = anchor_yaw - src_yaw
    Rz = R.from_euler("z", dyaw)
    Rm = Rz.as_matrix()[:2, :2]
    fwd = np.array([math.cos(anchor_yaw), math.sin(anchor_yaw)], dtype=np.float32)
    dst_xy = anchor_xy + fwd * forward_dist

    for i in range(len(w)):
        dxy = w[i, :2] - src_xy
        w[i, :2] = dst_xy + Rm @ dxy
        w[i, 3:7] = (Rz * R.from_quat(w[i, 3:7])).as_quat().astype(np.float32)
    return w


def main() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text())
    joint_names = manifest["joint_names"]

    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    sess = ort.InferenceSession(str(ONNX_PATH), providers=providers)
    active_prov = sess.get_providers()[0]
    print(f"[MOTIONBRICKS-G1] Loaded {ONNX_PATH.name} on {active_prov}", flush=True)

    # Load 6 diverse tactical clips (all 30 Hz [T, 36])
    clips = [
        ("WALK",        "locomotion/bs_1d_linear/Neutral_walk_forward_002__A057.csv",       1.4),
        ("SPRINT",      "locomotion/bs_1d_linear/run_loop_180_R_003__A326.csv",             2.2),
        ("CROUCH_RUN",  "locomotion/bs_2d_directional_crouch/crouch_ff_loop_180_R_001__A196.csv", 1.8),
        ("DUCK_JOG",    "avoidance/neutral_avoid_obstacle_bend_down_jog_ff_180_R_001__A544.csv",  2.0),
        ("VAULT_075M",  "jump/jump_over_obstacle_0_75m_R_102__A416.csv",                    2.1),
        ("COMBAT_STEP", "variations/combat_quickstep_ff_idle_180_R_002__A365.csv",          1.4),
    ]
    loaded = [(name, load_g1_csv_30hz(p), dist) for name, p, dist in clips]

    # Seed context with first 4 frames of WALK re-rooted at origin facing +X
    ctx = place_window_ahead(loaded[0][1][10:14], np.array([0.0, 0.0], dtype=np.float32), 0.0, 0.0)
    full_traj = [ctx.copy()]

    has_global = np.ones((1, 8), dtype=np.int32)
    has_local_r = np.ones((1, 8), dtype=np.int32)
    has_local_p = np.ones((1, 8), dtype=np.int32)
    allowed = np.ones((1, 11), dtype=np.int32)

    latencies_ms = []
    for idx in range(1, len(loaded)):
        name, arr, fwd_dist = loaded[idx]
        # Pick 4 representative frames from the middle of the target clip
        mid = min(len(arr) - 5, max(4, len(arr) // 3))
        tgt_raw = arr[mid : mid + 4]
        anchor_xy = ctx[-1, :2].copy()
        anchor_yaw = 0.0  # keep advancing cleanly along +X
        tgt = place_window_ahead(tgt_raw, anchor_xy, anchor_yaw, fwd_dist)

        t0 = time.perf_counter()
        pred_qpos, pred_tokens, pred_contacts = sess.run(
            ["pred_qpos", "pred_num_tokens", "pred_foot_contacts"],
            {
                "context_qpos": ctx[None, :, :],
                "target_qpos": tgt[None, :, :],
                "has_global_root_values": has_global,
                "has_local_root_values": has_local_r,
                "has_local_poses": has_local_p,
                "allowed_pred_num_tokens": allowed,
            },
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)

        n_frames = 4 * int(pred_tokens[0])
        seg = pred_qpos[0, 4:n_frames]  # skip the 4 context frames already appended
        min_z = float(seg[:, 2].min())
        max_z = float(seg[:, 2].max())
        print(
            f"  -> {name:11s} | {n_frames:2d} frames ({n_frames/30.0:.2f}s) | "
            f"x: {seg[0,0]:.2f}->{seg[-1,0]:.2f}m | z:[{min_z:.2f}, {max_z:.2f}]m | {dt_ms:.1f} ms",
            flush=True,
        )
        full_traj.append(seg)
        ctx = seg[-4:].copy()

    traj = np.concatenate(full_traj, axis=0)
    print(
        f"[MOTIONBRICKS-G1] Total chained motion: {len(traj)} frames ({len(traj)/30.0:.2f}s) | "
        f"mean inference={np.mean(latencies_ms):.1f} ms",
        flush=True,
    )

    # Render in MuJoCo using G1 MJCF + visual checker floor
    # Find any G1 29-DOF XML with freejoint
    xml_candidates = [
        G1_XML,
        REPO_ROOT / "sim" / "mjcf" / "scenes" / "g1_halo_magnum_2h.xml",
    ]
    xml_path = next((p for p in xml_candidates if p.exists()), None)
    if xml_path is None:
        xml_path = next((REPO_ROOT / "thirdparty" / "perceptive_cbf_rl").rglob("*g1*.xml"))

    spec = mujoco.MjSpec.from_file(str(xml_path))
    has_plane = any(g.type == mujoco.mjtGeom.mjGEOM_PLANE for g in spec.worldbody.geoms)
    if not has_plane:
        g = spec.worldbody.add_geom()
        g.name = "floor"
        g.type = mujoco.mjtGeom.mjGEOM_PLANE
        g.size = [30, 30, 0.1]
        g.rgba = [0.22, 0.26, 0.32, 1.0]
    light = spec.worldbody.add_light()
    light.name = "sun"
    light.pos = [5.0, -5.0, 12.0]
    light.dir = [-0.2, 0.2, -1.0]
    light.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    light.diffuse = [0.9, 0.9, 0.9]
    model = spec.compile()
    data = mujoco.MjData(model)

    # Map MotionBricks 29 joint names -> MuJoCo qpos indices
    j_map = []
    for i, jn in enumerate(joint_names):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
        if jid >= 0:
            j_map.append((i, int(model.jnt_qposadr[jid])))

    has_free = model.njnt > 0 and model.jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE
    model.vis.global_.offwidth = 960
    model.vis.global_.offheight = 540
    renderer = mujoco.Renderer(model, height=540, width=960)
    cam = mujoco.MjvCamera()
    cam.distance = 3.2
    cam.elevation = -16.0

    out_mp4 = REPO_ROOT / ".agents" / "motionbricks_g1_combo.mp4"
    out_sb = REPO_ROOT / ".agents" / "motionbricks_g1_combo_sb12.png"
    ffmpeg = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", "960x540", "-r", "30", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(out_mp4)],
        stdin=subprocess.PIPE,
    )

    for f_idx, frame in enumerate(traj):
        if has_free:
            data.qpos[0:3] = frame[0:3]
            # MotionBricks XYZW -> MuJoCo WXYZ
            data.qpos[3] = frame[6]
            data.qpos[4:7] = frame[3:6]
        for mb_i, mj_adr in j_map:
            data.qpos[mj_adr] = frame[7 + mb_i]
        mujoco.mj_forward(model, data)

        pelvis_pos = data.xpos[1] if model.nbody > 1 else frame[0:3]
        cam.lookat[:] = [float(pelvis_pos[0]), float(pelvis_pos[1]), 0.72]
        cam.azimuth = -115.0 + 10.0 * math.sin(f_idx * 0.025)
        renderer.update_scene(data, camera=cam)
        ffmpeg.stdin.write(renderer.render().tobytes())

    ffmpeg.stdin.close()
    ffmpeg.wait()
    renderer.close()

    idxs = np.linspace(0, len(traj) - 1, 12, dtype=int)
    sel = "+".join(f"eq(n,{int(i)})" for i in idxs)
    subprocess.check_call(
        ["ffmpeg", "-y", "-i", str(out_mp4), "-vf", f"select='{sel}',scale=480:270,tile=4x3", "-vsync", "vfr", str(out_sb)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    print(f"[MOTIONBRICKS-G1] Wrote {out_mp4} and {out_sb}", flush=True)


if __name__ == "__main__":
    main()
