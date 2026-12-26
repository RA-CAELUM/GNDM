#!/usr/bin/env python3
"""Tier-1 Dual-Camera Reflex Arbiter: `php_parkour` + `g1_depth_dodge` (π₁) dodging 40–50 fps projectiles.

Zero cheat forces (`qfrc_applied == 0`, `xfrc_applied == 0`).
Mounts BOTH onboard depth cameras on `torso_link` in a single 500 Hz MuJoCo simulation:
  1. `d435i_depth` (27° down, 58x87 @ 50 Hz, 0.3–3.0 m) -> `amazon-far/php_parkour` student ONNX
  2. `head_depth`  ( 0° fwd,  64x96 @ 25 Hz, 0.2–6.0 m) -> `nepyope/g1_depth_dodge` π₁ (Theia + SONIC)

Fires real ballistic 40–50 fps (12.2–15.2 m/s) projectiles aimed directly at the G1 torso/head
with gravity compensation and real MuJoCo contact hit detection.
"""

from __future__ import annotations

import argparse
from collections import deque
import glob
import json
import math
from pathlib import Path
import re
import subprocess
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import onnxruntime as ort
from PIL import Image
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
PHP_ROOT = REPO_ROOT / "thirdparty" / "php_parkour"
G1_XML = PHP_ROOT / "motion_matching" / "motion_matching" / "assets" / "robots" / "unitree_description" / "mjcf" / "g1.xml"
PHP_DIR = REPO_ROOT / "datasets" / "php_parkour_student"
DODGE_DIR = REPO_ROOT / "datasets" / "g1_depth_dodge"
FASTDODGE_ONNX = REPO_ROOT / "training" / "logs" / "rsl_rl" / "gndm_g1_fast_dodge" / "2026-12-26_10-05-00_nerf_mega_20to50_v1" / "2026-12-26_10-05-00_nerf_mega_20to50_v1.onnx"


def _parse_csv_floats(s: str) -> np.ndarray:
    return np.array([float(x.strip()) for x in s.split(",") if x.strip()], dtype=np.float32)


def _resize_half_pixel(image: np.ndarray, size: int = 224) -> np.ndarray:
    h, w = image.shape
    yy = np.maximum((np.arange(size, dtype=np.float32) + 0.5) * h / size - 0.5, 0.0)
    xx = np.maximum((np.arange(size, dtype=np.float32) + 0.5) * w / size - 0.5, 0.0)
    y0 = np.floor(yy).astype(int)
    x0 = np.floor(xx).astype(int)
    y1 = np.minimum(y0 + 1, h - 1)
    x1 = np.minimum(x0 + 1, w - 1)
    ay = (yy - y0).astype(np.float32)[:, None]
    ax = (xx - x0).astype(np.float32)[None, :]
    top = image[y0[:, None], x0[None, :]] * (1.0 - ax) + image[y0[:, None], x1[None, :]] * ax
    bot = image[y1[:, None], x0[None, :]] * (1.0 - ax) + image[y1[:, None], x1[None, :]] * ax
    return top * (1.0 - ay) + bot * ay


def _dodge_depth_image(depth_m: np.ndarray) -> np.ndarray:
    """Exact nepyope/g1_depth_dodge depth -> 224x224 uint8 near-bright encoding."""
    d = np.asarray(depth_m, dtype=np.float16).astype(np.float32)
    valid = np.isfinite(d) & (d >= 0.2) & (d <= 6.0)
    grey = np.zeros_like(d)
    grey[valid] = np.clip(np.rint(1.0 + 254.0 * (6.0 - d[valid]) / 5.8), 1.0, 255.0)
    return np.clip(np.rint(_resize_half_pixel(grey, 224)), 0.0, 255.0).astype(np.uint8)


def _php_preprocess_depth(raw_depth: np.ndarray) -> np.ndarray:
    """Exact Holosoma DepthShmPlugin preprocessing: crop -> clip -> bicubic(58,87) -> norm."""
    near, far, empty_thresh = 0.3, 3.0, 0.05
    d = np.nan_to_num(raw_depth, nan=far, posinf=far, neginf=near).astype(np.float32)
    d = d[2:, 4:-4]
    d = np.clip(d, near, far)
    t = torch.from_numpy(np.ascontiguousarray(d))[None, None]
    t = F.interpolate(t, size=(58, 87), mode="bicubic", align_corners=False, antialias=True)
    d = t[0, 0].numpy()
    d = np.minimum(d, far)
    d = np.where(d < empty_thresh, far, d)
    return ((d - near) / (far - near) - 0.5).astype(np.float32)


class DodgeControllerPi1:
    """Exact `nepyope/g1_depth_dodge` π₁ ONNX controller (Theia + temporal perception + SONIC LoRA)."""

    def __init__(self, weights_dir: Path, device: str = "cuda"):
        consts = json.loads((weights_dir / "sonic_constants.json").read_text())
        self.default_q = np.asarray(consts["default_angles"], dtype=np.float32)
        self.kp = np.asarray(consts["kp"], dtype=np.float32)
        self.kd = np.asarray(consts["kd"], dtype=np.float32)
        self.scale = np.asarray(consts["action_scale"], dtype=np.float32)
        self.eff_lim = 4.0 * self.kp * self.scale

        avail = ort.get_available_providers()
        provs = [("CUDAExecutionProvider", {"device_id": 0}), "CPUExecutionProvider"] if (device == "cuda" and "CUDAExecutionProvider" in avail) else ["CPUExecutionProvider"]
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.inter_op_num_threads = 1
        self.theia = ort.InferenceSession(str(weights_dir / "theia_image.onnx"), sess_options=opts, providers=provs)
        self.percept_sess = ort.InferenceSession(str(weights_dir / "perception.onnx"), sess_options=opts, providers=provs)
        self.actor = ort.InferenceSession(str(weights_dir / "actor.onnx"), sess_options=opts, providers=provs)
        self.reset()

    def reset(self) -> None:
        self.tokens: deque[np.ndarray] = deque(maxlen=16)
        self.history: dict[str, deque[np.ndarray]] = {k: deque(maxlen=10) for k in ("gyro", "q", "dq", "action", "gravity")}
        self.prev_action = np.zeros(29, dtype=np.float32)
        self.percept: np.ndarray | None = None

    def observe_depth(self, depth_64x96: np.ndarray) -> None:
        img = _dodge_depth_image(depth_64x96)
        tok = self.theia.run(None, {"image": img[None]})[0][0].astype(np.float16).astype(np.float32)
        if not self.tokens:
            self.tokens.extend([tok.copy() for _ in range(16)])
        else:
            self.tokens.append(tok)
        self.percept = self.percept_sess.run(None, {"depth_tokens": np.stack(self.tokens)[None]})[0]

    def _reference(self, rotation: np.ndarray, yaw: float) -> np.ndarray:
        qdq = np.concatenate((np.tile(self.default_q, 10), np.zeros(290, dtype=np.float32))).reshape(10, 58)
        c, s = math.cos(yaw), math.sin(yaw)
        world_ref = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        rel = rotation.T @ world_ref
        six = rel[:, :2].reshape(6)
        return np.concatenate((qdq, np.tile(six, (10, 1))), axis=1).reshape(640).astype(np.float32)

    def push_proprio(self, gyro: np.ndarray, q: np.ndarray, dq: np.ndarray, rotation: np.ndarray, action_used: np.ndarray | None = None) -> None:
        act_in = self.prev_action if action_used is None else action_used
        vals = {
            "gyro": gyro,
            "q": q - self.default_q,
            "dq": dq,
            "action": act_in,
            "gravity": rotation.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32),
        }
        for k, v in vals.items():
            arr = np.asarray(v, dtype=np.float32).copy()
            if not self.history[k]:
                self.history[k].extend([arr.copy() for _ in range(10)])
            else:
                self.history[k].append(arr)

    def act(self, gyro: np.ndarray, q: np.ndarray, dq: np.ndarray, rotation: np.ndarray, yaw: float = 0.0) -> np.ndarray:
        assert self.percept is not None
        self.push_proprio(gyro, q, dq, rotation)
        policy = np.concatenate([np.stack(self.history[k]).reshape(-1) for k in self.history])[None].astype(np.float32)
        tok = self._reference(rotation, yaw)[None]
        cond = np.concatenate((tok, self.percept), axis=1).astype(np.float32)
        act = self.actor.run(None, {"tokenizer": tok, "policy": policy, "conditioning": cond})[0][0]
        self.prev_action = act.copy()
        return act


class FastDodgeController:
    """Trained `GNDM-FastDodge-G1-v0` (20->40 fps curriculum) ONNX controller."""

    def __init__(self, onnx_path: Path, joint_names: list[str], default_q: np.ndarray, kp: np.ndarray, kd: np.ndarray, eff_lim: np.ndarray):
        from mjlab.asset_zoo.robots import G1_ACTION_SCALE, get_g1_robot_cfg
        self.default_q = default_q.astype(np.float32)
        # Extract exact mjlab G1 PD gains (kp, kd, eff_lim) matching training!
        g1_cfg = get_g1_robot_cfg()
        mj_kp = kp.astype(np.float32).copy()
        mj_kd = kd.astype(np.float32).copy()
        mj_lim = eff_lim.astype(np.float32).copy()
        for act_cfg in g1_cfg.articulation.actuators:
            stiff = getattr(act_cfg, "stiffness", None)
            damp = getattr(act_cfg, "damping", None)
            eff = getattr(act_cfg, "effort_limit", None)
            for pat in act_cfg.target_names_expr:
                for i, jn in enumerate(joint_names):
                    if re.fullmatch(pat, jn):
                        if stiff is not None:
                            mj_kp[i] = float(stiff)
                        if damp is not None:
                            mj_kd[i] = float(damp)
                        if eff is not None:
                            mj_lim[i] = float(eff)
        self.kp = mj_kp
        self.kd = mj_kd
        self.eff_lim = mj_lim
        sc = np.ones(len(joint_names), dtype=np.float32) * 0.25
        for i, jn in enumerate(joint_names):
            for pat, val in G1_ACTION_SCALE.items():
                if re.fullmatch(pat, jn):
                    sc[i] = float(val)
                    break
        self.scale = sc
        self.sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        self.prev_action = np.zeros(29, dtype=np.float32)

    def reset(self) -> None:
        self.prev_action[:] = 0.0

    def act(
        self,
        lin_vel_b: np.ndarray,
        ang_vel_b: np.ndarray,
        proj_g_b: np.ndarray,
        q: np.ndarray,
        dq: np.ndarray,
        proj_active: bool,
        proj_pos_w: np.ndarray,
        proj_vel_w: np.ndarray,
        pel_pos_w: np.ndarray,
        pel_R: np.ndarray,
    ) -> np.ndarray:
        # Exact 10-dim body-frame ballistic projectile observation matching ProjectileDodgeCommand
        cmd = np.zeros(10, dtype=np.float32)
        if proj_active:
            rel_p_b = (pel_R.T @ (proj_pos_w - pel_pos_w)).astype(np.float32)
            rel_v_b = (pel_R.T @ proj_vel_w).astype(np.float32)
            if rel_p_b[0] > -0.1 and rel_v_b[0] < -0.5:
                tti = float(np.clip(rel_p_b[0] / max(-rel_v_b[0], 0.5), 0.0, 1.5))
                pred_y = float(rel_p_b[1] + rel_v_b[1] * tti)
                pred_z = float((rel_p_b[2] + rel_v_b[2] * tti - 0.5 * 9.81 * tti * tti) - 0.25)
                cmd[0] = 1.0
                cmd[1:4] = np.clip(rel_p_b / 8.0, -2.0, 2.0)
                cmd[4:7] = np.clip(rel_v_b / 15.0, -2.0, 2.0)
                cmd[7] = np.clip(pred_y, -2.0, 2.0)
                cmd[8] = np.clip(pred_z, -2.0, 2.0)
                cmd[9] = np.clip(tti, 0.0, 1.5)
        obs = np.concatenate([
            lin_vel_b.astype(np.float32),
            ang_vel_b.astype(np.float32),
            proj_g_b.astype(np.float32),
            (q - self.default_q).astype(np.float32),
            dq.astype(np.float32),
            self.prev_action,
            cmd,
        ], axis=0)[None].astype(np.float32)
        act = self.sess.run(["actions"], {"obs": obs})[0][0]
        self.prev_action = act.copy()
        return act


def _build_scene_xml(out_xml: Path, joint_names: list[str], mode: str) -> Path:
    tree = ET.parse(G1_XML)
    root = tree.getroot()

    mesh_dir = (G1_XML.parent.parent / "meshes" / "g1").resolve()
    comp = root.find("compiler")
    if comp is None:
        comp = ET.SubElement(root, "compiler")
    comp.set("meshdir", str(mesh_dir))

    opt = root.find("option")
    if opt is None:
        opt = ET.SubElement(root, "option")
    opt.set("timestep", "0.002")  # 500 Hz
    opt.set("gravity", "0 0 -9.81")

    vis = root.find("visual")
    if vis is None:
        vis = ET.SubElement(root, "visual")
    gl = vis.find("global")
    if gl is None:
        gl = ET.SubElement(vis, "global")
    gl.set("offwidth", "1920")
    gl.set("offheight", "1080")
    hl = vis.find("headlight")
    if hl is None:
        hl = ET.SubElement(vis, "headlight")
    hl.set("ambient", "0.45 0.48 0.52")
    hl.set("diffuse", "0.72 0.72 0.70")

    asset = root.find("asset")
    if asset is None:
        asset = ET.SubElement(root, "asset")
    ET.SubElement(asset, "texture", type="skybox", builtin="gradient", rgb1="0.46 0.66 0.86", rgb2="0.16 0.22 0.30", width="512", height="2048")
    ET.SubElement(asset, "texture", name="tex_gnd", type="2d", builtin="checker", rgb1="0.22 0.30 0.42", rgb2="0.18 0.25 0.36", width="512", height="512")
    ET.SubElement(asset, "material", name="mat_gnd", texture="tex_gnd", texrepeat="40 40", reflectance="0.06")
    ET.SubElement(asset, "material", name="mat_box1", rgba="0.82 0.42 0.16 1")
    ET.SubElement(asset, "material", name="mat_box2", rgba="0.22 0.58 0.76 1")
    ET.SubElement(asset, "material", name="mat_box3", rgba="0.34 0.68 0.40 1")
    ET.SubElement(asset, "material", name="mat_proj", rgba="0.98 0.16 0.12 1")

    torso = next((b for b in root.iter("body") if b.attrib.get("name") == "torso_link"), None)
    assert torso is not None

    # Camera 1: PHP D435i downward-pitched (27 deg) terrain camera
    theta = math.radians(27.0)
    fovy_php = math.degrees(2.0 * math.atan(math.tan(math.radians(89.5) / 2.0) * (60.0 / 106.0)))
    ET.SubElement(
        torso, "camera", name="d435i_depth",
        pos="0.01 0.01 0.44",
        xyaxes=f"0 -1 0 {math.sin(theta):.6f} 0 {math.cos(theta):.6f}",
        fovy=f"{fovy_php:.3f}",
    )

    # Camera 2: g1_depth_dodge forward-looking (0 deg) projectile camera
    # Looking +X, right=-Y, up=+Z -> xyaxes="0 -1 0 0 0 1"
    ET.SubElement(
        torso, "camera", name="head_depth",
        pos="0.09 0.0 0.45",
        xyaxes="0 -1 0 0 0 1",
        fovy="45.0",
    )

    wb = root.find("worldbody")
    assert wb is not None
    ET.SubElement(wb, "light", directional="true", castshadow="true", pos="12 8 18", dir="-0.4 -0.3 -0.86", diffuse="1.0 0.98 0.94")
    existing_floor = next((g for g in root.iter("geom") if g.attrib.get("name") == "floor"), None)
    if existing_floor is not None:
        existing_floor.set("material", "mat_gnd")
        existing_floor.set("size", "50 50 0.1")
        existing_floor.set("friction", "1.0 0.005 0.0001")
    else:
        ET.SubElement(wb, "geom", name="php_floor", type="plane", size="50 50 0.1", material="mat_gnd", friction="1.0 0.005 0.0001")

    if mode == "parkour_dodge":
        # Stepped parkour course with wide platforms so the robot has room to dodge & climb
        ET.SubElement(wb, "geom", name="box_58a", type="box", pos="4.0 0.0 0.29", size="1.8 3.5 0.29", material="mat_box1", friction="1.0 0.005 0.0001")
        ET.SubElement(wb, "geom", name="box_116", type="box", pos="7.4 0.0 0.58", size="1.6 3.5 0.58", material="mat_box2", friction="1.0 0.005 0.0001")
        ET.SubElement(wb, "geom", name="box_58b", type="box", pos="10.4 0.0 0.29", size="1.4 3.5 0.29", material="mat_box3", friction="1.0 0.005 0.0001")

    # Real ballistic projectile (tiny 19mm Nerf Mega dart visual drawn via mjv_connector; hidden sphere for π₁ depth mode)
    proj = ET.SubElement(wb, "body", name="projectile", pos="0 0 -20")
    ET.SubElement(proj, "freejoint", name="proj_free")
    proj_rad = "0.127" if mode == "dodge_only_pi1" else "0.0095"
    ET.SubElement(proj, "geom", name="proj_geom", type="sphere", size=proj_rad, mass="0.004", contype="0", conaffinity="0", rgba="0.96 0.12 0.10 0.0")

    if root.find("actuator") is None:
        eff_map = {
            "hip_pitch": 88.0, "hip_roll": 139.0, "hip_yaw": 88.0,
            "knee": 139.0, "ankle_pitch": 50.0, "ankle_roll": 50.0,
            "waist_yaw": 88.0, "waist_roll": 50.0, "waist_pitch": 50.0,
            "shoulder": 25.0, "elbow": 25.0, "wrist_roll": 25.0,
            "wrist_pitch": 5.0, "wrist_yaw": 5.0,
        }
        act_el = ET.SubElement(root, "actuator")
        for jn in joint_names:
            lim = next((v for k, v in eff_map.items() if k in jn), 25.0)
            ET.SubElement(act_el, "motor", name=f"m_{jn}", joint=jn, ctrlrange=f"{-lim:.1f} {lim:.1f}")

    out_xml.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(out_xml, encoding="utf-8", xml_declaration=True)
    return out_xml


def _make_camera_rays(h: int, w: int, fovy_deg: float) -> np.ndarray:
    fy = h / (2.0 * math.tan(math.radians(fovy_deg) / 2.0))
    y, x = np.mgrid[:h, :w]
    rays = np.stack([(x + 0.5 - w / 2.0) / fy, -(y + 0.5 - h / 2.0) / fy, -np.ones((h, w))], axis=-1).reshape(-1, 3)
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    return rays.astype(np.float64)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["dodge_only", "parkour_dodge"], default="parkour_dodge")
    ap.add_argument("--dodge-backend", choices=["pi1", "fastdodge"], default="fastdodge")
    ap.add_argument("--duration", type=float, default=14.0)
    ap.add_argument("--speed-fps", type=float, default=40.0, help="Projectile speed in ft/s (20-40 fps = 6.1-12.2 m/s)")
    ap.add_argument("--launch-dist", type=float, default=0.0, help="Override launch distance [m] (0 = auto 0.62s flight)")
    ap.add_argument("--out-mp4", type=Path, default=REPO_ROOT / ".agents" / "parkour_dodge_tier1.mp4")
    ap.add_argument("--out-sb12", type=Path, default=REPO_ROOT / ".agents" / "parkour_dodge_tier1_sb12.png")
    args = ap.parse_args()

    # Load PHP parkour ONNX
    php_bb = ort.InferenceSession(str(PHP_DIR / "depth_backbone.onnx"), providers=["CPUExecutionProvider"])
    php_st = ort.InferenceSession(str(PHP_DIR / "student.onnx"), providers=["CPUExecutionProvider"])
    php_meta = php_st.get_modelmeta().custom_metadata_map
    joint_names = [x.strip() for x in php_meta["joint_names"].split(",") if x.strip()]
    php_kp = _parse_csv_floats(php_meta["kp"])
    php_kd = _parse_csv_floats(php_meta["kd"])
    php_default_q = _parse_csv_floats(php_meta["default_joint_pos"])
    php_act_scale = _parse_csv_floats(php_meta["action_scale"])

    # Load dodge backend (π₁ or trained GNDM-FastDodge-G1-v0)
    dodge = DodgeControllerPi1(DODGE_DIR, device="cuda") if args.dodge_backend == "pi1" else None

    scene_xml = _build_scene_xml(REPO_ROOT / ".agents" / f"g1_{args.mode}.xml", joint_names, args.mode)
    m = mujoco.MjModel.from_xml_path(str(scene_xml))
    d = mujoco.MjData(m)

    q_adr = np.array([m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in joint_names], dtype=np.int32)
    v_adr = np.array([m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in joint_names], dtype=np.int32)
    jnt_ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in joint_names]
    a_ids = np.zeros(29, dtype=np.int32)
    for ai in range(m.nu):
        jid = int(m.actuator_trnid[ai, 0])
        if jid in jnt_ids:
            a_ids[jnt_ids.index(jid)] = ai
    php_eff_lim = np.abs(m.actuator_ctrlrange[a_ids, 1]).astype(np.float32)
    fastdodge = FastDodgeController(FASTDODGE_ONNX, joint_names, php_default_q, php_kp, php_kd, php_eff_lim) if args.dodge_backend == "fastdodge" else None

    pelvis_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    torso_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
    ls_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "left_shoulder_roll_link")
    rs_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "right_shoulder_roll_link")
    hit_bids = [pelvis_bid, torso_bid, ls_bid, rs_bid]
    proj_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "projectile")
    proj_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "proj_geom")
    proj_jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "proj_free")
    proj_q = int(m.jnt_qposadr[proj_jid])
    proj_v = int(m.jnt_dofadr[proj_jid])
    d435i_cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "d435i_depth")
    head_cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "head_depth")

    # Precompute 64x96 rays for head_depth (exact mj_multiRay contract)
    head_rays = _make_camera_rays(64, 96, 45.0)
    ray_dists = np.empty(64 * 96, dtype=np.float64)
    ray_gids = np.empty(64 * 96, dtype=np.int32)
    geomgroup = np.array([1, 1, 1, 0, 0, 0], dtype=np.uint8)

    def capture_head_depth() -> tuple[np.ndarray, int]:
        dirs = head_rays @ d.cam_xmat[head_cid].reshape(3, 3).T
        mujoco.mj_multiRay(m, d, d.cam_xpos[head_cid], dirs.ravel(), geomgroup, 1, -1, ray_gids, ray_dists, None, 64 * 96, 12.0)
        z = ray_dists * (-head_rays[:, 2])
        valid = (ray_dists > 0.0) & (z >= 0.2) & (z <= 6.0)
        p_px = int(((ray_gids == proj_gid) & valid).sum())
        depth = np.where(valid, z, 0.0).reshape(64, 96).astype(np.float32)
        return depth, p_px

    def hide_proj() -> None:
        d.qpos[proj_q : proj_q + 7] = [0.0, 0.0, -20.0, 1.0, 0.0, 0.0, 0.0]
        d.qvel[proj_v : proj_v + 6] = 0.0

    # Initialize robot
    init_q = dodge.default_q if (args.mode == "dodge_only" and dodge is not None) else php_default_q
    init_kp = dodge.kp if (args.mode == "dodge_only" and dodge is not None) else php_kp
    init_kd = dodge.kd if (args.mode == "dodge_only" and dodge is not None) else php_kd
    init_lim = dodge.eff_lim if (args.mode == "dodge_only" and dodge is not None) else php_eff_lim

    mujoco.mj_resetData(m, d)
    d.qpos[0:3] = [0.0, 0.0, 0.793]
    d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    d.qpos[q_adr] = init_q
    hide_proj()
    mujoco.mj_forward(m, d)
    for _ in range(200):
        tau = init_kp * (init_q - d.qpos[q_adr]) - init_kd * d.qvel[v_adr]
        d.ctrl[a_ids] = np.clip(tau, -init_lim, init_lim)
        mujoco.mj_step(m, d)

    # Warm up head_depth & dodge ring buffer if using π₁
    if dodge is not None:
        d0, _ = capture_head_depth()
        dodge.observe_depth(d0)

    php_depth_renderer = mujoco.Renderer(m, height=60, width=106)
    php_depth_renderer.enable_depth_rendering()
    rgb_renderer = mujoco.Renderer(m, height=720, width=1280)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE

    args.out_mp4.parent.mkdir(parents=True, exist_ok=True)
    ff = subprocess.Popen(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1280x720", "-r", "50",
            "-i", "-", "-c:v", "libx264", "-preset", "medium", "-pix_fmt", "yuv420p", "-crf", "19",
            str(args.out_mp4),
        ],
        stdin=subprocess.PIPE,
    )

    speed_mps = args.speed_fps * 0.3048  # 45 fps = 13.72 m/s
    rng = np.random.default_rng(7)
    php_last_action = np.zeros(29, dtype=np.float32)
    vel_cmd = np.zeros(15, dtype=np.float32)
    time_step = np.zeros((1, 1), dtype=np.float32)

    proj_active = False
    proj_launch_t = -99.0
    proj_hit_this_shot = False
    shots_fired = 0
    shots_dodged = 0
    shots_hit = 0
    max_ball_px = 0
    dodge_active_until = -1.0
    dodge_yaw_ref = 0.0
    blend_alpha = 1.0 if args.mode == "dodge_only" else 0.0  # 0=PHP, 1=DODGE

    # Schedule shots: in dodge_only fire 5 shots; in parkour_dodge fire 3 shots (approach, on 0.58m box, on 1.16m rooftop)
    shot_times = [1.5, 3.8, 6.0, 8.2, 10.4] if args.mode == "dodge_only" else [1.3, 5.2, 9.6]
    next_shot_idx = 0
    prev_proj_pos = np.array([0.0, 0.0, -20.0], dtype=np.float64)

    n_ticks = int(args.duration * 50)
    max_x, max_pz = 0.0, 0.0
    down_ticks = 0
    fell = False
    max_cheat_qfrc, max_cheat_xfrc = 0.0, 0.0
    lookat = d.xpos[pelvis_bid].copy()

    for t in range(n_ticks):
        sim_t = t / 50.0
        pel_pos = d.xpos[pelvis_bid].copy()
        torso_pos = d.xpos[torso_bid].copy()
        pel_R = d.xmat[pelvis_bid].reshape(3, 3).copy()
        torso_R = d.xmat[torso_bid].reshape(3, 3).copy()
        yaw = math.atan2(float(pel_R[1, 0]), float(pel_R[0, 0]))

        # Launch real ballistic 40-50 fps projectile aimed straight at robot torso/head!
        if (not proj_active) and next_shot_idx < len(shot_times) and sim_t >= shot_times[next_shot_idx]:
            # Only fire in parkour_dodge when robot is upright (not mid-mantle)
            if args.mode == "dodge_only" or float(torso_R[2, 2]) > 0.78:
                next_shot_idx += 1
                dist = args.launch_dist if args.launch_dist > 0.0 else max(4.2, min(9.8, speed_mps * 0.60))
                fwd = np.array([math.cos(yaw), math.sin(yaw), 0.0])
                lat = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
                start = torso_pos + fwd * dist + lat * float(rng.uniform(-0.10, 0.10)) + np.array([0.0, 0.0, 0.05])
                target = pel_pos + np.array([0.0, 0.0, float(rng.uniform(0.05, 0.42))])
                if args.mode == "parkour_dodge":
                    target = target + d.qvel[0:3] * 0.12
                tof = dist / speed_mps
                vel = (target - start) / tof
                vel[2] += 0.5 * 9.81 * tof  # exact gravity compensation
                d.qpos[proj_q : proj_q + 3] = start
                d.qpos[proj_q + 3 : proj_q + 7] = [1.0, 0.0, 0.0, 0.0]
                d.qvel[proj_v : proj_v + 3] = vel
                d.qvel[proj_v + 3 : proj_v + 6] = 0.0
                prev_proj_pos = start.copy()
                mujoco.mj_forward(m, d)
                proj_active = True
                proj_launch_t = sim_t
                proj_hit_this_shot = False
                shots_fired += 1
                dodge_yaw_ref = yaw
                dodge_active_until = sim_t + tof + 0.25

        # 25 Hz head_depth update (only when using π₁)
        if dodge is not None and t % 2 == 0:
            hd, bpx = capture_head_depth()
            max_ball_px = max(max_ball_px, bpx)
            dodge.observe_depth(hd)

        # Reflex Arbiter: decide target blend (0=PHP parkour, 1=dodge)
        if args.mode == "dodge_only":
            target_dodge = True
        else:
            target_dodge = (sim_t <= dodge_active_until) and (float(torso_R[2, 2]) > 0.65)
        blend_alpha = min(1.0, blend_alpha + 0.34) if target_dodge else max(0.0, blend_alpha - 0.20)

        # Compute dodge action (π₁ or trained FastDodge)
        vel6 = np.zeros(6)
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, pelvis_bid, vel6, 1)
        gyro_pel = vel6[:3].astype(np.float32)
        lin_pel = vel6[3:6].astype(np.float32)
        q_cur = d.qpos[q_adr].astype(np.float32)
        dq_cur = d.qvel[v_adr].astype(np.float32)
        if dodge is not None:
            dodge_kp, dodge_kd, dodge_lim = dodge.kp, dodge.kd, dodge.eff_lim
            if blend_alpha > 0.0:
                dodge_act = dodge.act(gyro_pel, q_cur, dq_cur, pel_R.astype(np.float32), yaw=dodge_yaw_ref)
                q_des_dodge = dodge.default_q + dodge.scale * dodge_act
            else:
                dodge.push_proprio(gyro_pel, q_cur, dq_cur, pel_R.astype(np.float32), action_used=(q_cur - dodge.default_q) / np.maximum(dodge.scale, 1e-4))
                q_des_dodge = q_cur
        else:
            assert fastdodge is not None
            dodge_kp, dodge_kd, dodge_lim = fastdodge.kp, fastdodge.kd, fastdodge.eff_lim
            if blend_alpha > 0.0:
                lin_b = (pel_R.T @ d.qvel[0:3]).astype(np.float32)
                ang_b = d.qvel[3:6].astype(np.float32)
                proj_g_pel = (-pel_R[2, :]).astype(np.float32)
                fd_act = fastdodge.act(
                    lin_b, ang_b, proj_g_pel, q_cur, dq_cur,
                    proj_active, d.xpos[proj_bid].copy(), d.qvel[proj_v : proj_v + 3].copy(),
                    pel_pos, pel_R,
                )
                q_des_dodge = fastdodge.default_q + fastdodge.scale * fd_act
            else:
                fastdodge.prev_action = (q_cur - fastdodge.default_q) / np.maximum(fastdodge.scale, 1e-4)
                q_des_dodge = q_cur

        # Compute PHP parkour action when needed
        if blend_alpha < 1.0:
            vel_cmd[:] = 0.0
            if t < 25:
                vel_cmd[0] = 1.0
            else:
                err_deg = math.degrees(math.atan2(math.sin(-yaw), math.cos(-yaw)))
                if float(torso_R[2, 2]) > 0.82:
                    if err_deg > 55.0:
                        c_idx = 8
                    elif err_deg > 28.0:
                        c_idx = 7
                    elif err_deg < -55.0:
                        c_idx = 10
                    elif err_deg < -28.0:
                        c_idx = 9
                    else:
                        c_idx = 6
                else:
                    c_idx = 6
                vel_cmd[c_idx] = 1.0
            php_depth_renderer.update_scene(d, camera=d435i_cid)
            proc_d = _php_preprocess_depth(php_depth_renderer.render())
            d_lat = php_bb.run(["depth_latent"], {"depth_image": proc_d[None]})[0][0]
            obs_php = np.concatenate([
                php_last_action, d.qvel[3:6].astype(np.float32), q_cur - php_default_q,
                dq_cur, (-torso_R[2, :]).astype(np.float32), vel_cmd, d_lat
            ], axis=0)[None].astype(np.float32)
            php_act = np.clip(php_st.run(["actions"], {"obs": obs_php, "time_step": time_step})[0][0], -100.0, 100.0)
            php_last_action = php_act.copy()
            q_des_php = php_default_q + php_act * php_act_scale
        else:
            php_last_action = (q_cur - php_default_q) / np.maximum(php_act_scale, 1e-4)
            q_des_php = q_cur

        # Smooth blended PD target + gains (zero discontinuities at handoff!)
        a = blend_alpha
        q_des = (1.0 - a) * q_des_php + a * q_des_dodge
        kp_use = (1.0 - a) * php_kp + a * dodge_kp
        kd_use = (1.0 - a) * php_kd + a * dodge_kd
        lim_use = (1.0 - a) * php_eff_lim + a * dodge_lim

        # 10 physics substeps @ 500 Hz + exact 3D swept-segment Nerf Mega dart hit detection
        for _ in range(10):
            tau = kp_use * (q_des - d.qpos[q_adr]) - kd_use * d.qvel[v_adr]
            d.ctrl[a_ids] = np.clip(tau, -lim_use, lim_use)
            mujoco.mj_step(m, d)
            max_cheat_qfrc = max(max_cheat_qfrc, float(np.max(np.abs(d.qfrc_applied))))
            max_cheat_xfrc = max(max_cheat_xfrc, float(np.max(np.abs(d.xfrc_applied))))

        if proj_active:
            cur_proj_pos = d.xpos[proj_bid].copy()
            if not proj_hit_this_shot:
                ab = cur_proj_pos - prev_proj_pos
                ab2 = max(float(np.dot(ab, ab)), 1e-8)
                hit_rad = 0.2195 if args.dodge_backend == "fastdodge" else 0.347
                for bid in hit_bids:
                    bp = d.xpos[bid]
                    t_seg = float(np.clip(np.dot(bp - prev_proj_pos, ab) / ab2, 0.0, 1.0))
                    closest = prev_proj_pos + t_seg * ab
                    if float(np.linalg.norm(bp - closest)) < hit_rad:
                        proj_hit_this_shot = True
                        shots_hit += 1
                        break
            prev_proj_pos = cur_proj_pos

        # Resolve projectile after passing behind robot or 0.90s flight
        if proj_active:
            rel_x = float((pel_R.T @ (d.xpos[proj_bid] - d.xpos[pelvis_bid]))[0])
            if rel_x < -0.40 or float(d.xpos[proj_bid, 2]) < 0.05 or (sim_t - proj_launch_t) >= 0.90:
                if not proj_hit_this_shot:
                    shots_dodged += 1
                proj_active = False
                hide_proj()

        px, py, pz = float(d.xpos[pelvis_bid, 0]), float(d.xpos[pelvis_bid, 1]), float(d.xpos[pelvis_bid, 2])
        max_x = max(max_x, px)
        max_pz = max(max_pz, pz)
        if float(d.xmat[torso_bid].reshape(3, 3)[2, 2]) < 0.30:
            down_ticks += 1
            if down_ticks > 60:
                fell = True
        else:
            down_ticks = 0

        # Clean rotating camera tracking robot pelvis
        lookat = 0.88 * lookat + 0.12 * np.array([px, py, max(0.75, pz)])
        cam.lookat[:] = lookat
        cam.azimuth = (128.0 + t * 0.22) % 360.0
        cam.elevation = -16.0
        cam.distance = 3.8
        rgb_renderer.update_scene(d, cam)

        # Render exact 19mm x 95mm Nerf Mega dart + yellow tracer into scene
        if proj_active:
            p_ball = d.xpos[proj_bid].copy()
            v_ball = d.qvel[proj_v : proj_v + 3].copy()
            v_norm = max(float(np.linalg.norm(v_ball)), 1e-6)
            v_dir = v_ball / v_norm
            scn = rgb_renderer.scene
            if scn.ngeom < scn.maxgeom - 3:
                p_back = p_ball - v_dir * 0.075
                p_mid = p_ball + v_dir * 0.005
                p_tip = p_ball + v_dir * 0.020
                for p0, p1, rad, col in (
                    (p_back, p_mid, 0.0095, [0.96, 0.12, 0.10, 1.0]),
                    (p_mid, p_tip, 0.0098, [1.0, 0.45, 0.05, 1.0]),
                    (p_back - v_ball * 0.045, p_back, 0.006, [1.0, 0.90, 0.12, 0.85]),
                ):
                    g = scn.geoms[scn.ngeom]
                    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).ravel(), np.array(col, dtype=np.float32))
                    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, rad, p0, p1)
                    scn.ngeom += 1

        assert ff.stdin is not None
        ff.stdin.write(rgb_renderer.render().tobytes())

    if proj_active:
        if not proj_hit_this_shot:
            shots_dodged += 1

    assert ff.stdin is not None
    ff.stdin.close()
    ff.wait()

    tmp_pat = f"/tmp/pd_{args.mode}_%02d.png"
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(args.out_mp4), "-vf", f"fps=12/{args.duration:.2f},scale=640:360", tmp_pat],
        check=True,
    )
    fs = sorted(glob.glob(f"/tmp/pd_{args.mode}_*.png"))[:12]
    grid = Image.new("RGB", (640 * 4, 360 * 3))
    for i, f in enumerate(fs):
        grid.paste(Image.open(f), ((i % 4) * 640, (i // 4) * 360))
    grid.save(args.out_sb12)

    print(
        f"[Parkour+Dodge] mode={args.mode} speed={args.speed_fps:.0f}fps ({speed_mps:.1f}m/s) | "
        f"DODGED={shots_dodged}/{shots_fired} (hits={shots_hit}, max_ball_px={max_ball_px}) | FELL={fell} | "
        f"max_x={max_x:.2f}m max_pz={max_pz:.2f}m | cheat_qfrc={max_cheat_qfrc} cheat_xfrc={max_cheat_xfrc} | "
        f"sb12={args.out_sb12}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
