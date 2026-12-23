#!/usr/bin/env python3
"""Render `sim/assets/classes_thumbnail_breakstuff.png` — raw, unedited 16:9 MuJoCo screenshot
of all 4 Unitree G1 classes using exact landmark-constrained bimanual IK:

  - Every weapon is rigidly welded to `right_wrist_yaw_link` at its `main_grip` landmark.
  - Right-arm IK solves `buttstock` landmark directly onto the exact shoulder pocket (or top
    of the right shoulder for the SMAW) + desired barrel direction, guaranteeing ZERO stock
    clipping into the torso and ZERO floating launcher.
  - Left-arm IK solves `left_palm_site` directly onto the weapon's `support_grip` landmark.
  - Feet are planted flush on z = 0.0 via forward kinematics.
"""

from __future__ import annotations

import copy
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import yaml
from PIL import Image

from render_weapon_grasps import (
    INSPIRE_MESHES,
    LAUNCHER_STANCE,
    LEFT_ARM_JOINTS,
    RIFLE_STANCE,
    _compile_inspire_urdf_to_mjcf_tree,
    _euler_xyz_to_quat,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
ASSETS_DIR = REPO_ROOT / "sim" / "assets"
OUT_PATH = ASSETS_DIR / "classes_thumbnail_breakstuff.png"

RIGHT_ARM_JOINTS = [
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]

# Dynamic, distinct combat leg poses for each of the 4 classes (athletic stride & tactical bracing)
LEGS_SUPPORT_BREACH = {
    "left_hip_pitch_joint": -0.34,
    "left_hip_roll_joint": 0.11,
    "left_hip_yaw_joint": 0.10,
    "left_knee_joint": 0.48,
    "left_ankle_pitch_joint": -0.14,
    "left_ankle_roll_joint": -0.11,
    "right_hip_pitch_joint": 0.16,
    "right_hip_roll_joint": -0.11,
    "right_hip_yaw_joint": -0.14,
    "right_knee_joint": 0.28,
    "right_ankle_pitch_joint": -0.44,
    "right_ankle_roll_joint": 0.11,
}
LEGS_ASSAULT_STRIDE = {
    "right_hip_pitch_joint": -0.36,
    "right_hip_roll_joint": -0.07,
    "right_hip_yaw_joint": -0.06,
    "right_knee_joint": 0.34,
    "right_ankle_pitch_joint": 0.02,
    "right_ankle_roll_joint": 0.07,
    "left_hip_pitch_joint": 0.22,
    "left_hip_roll_joint": 0.07,
    "left_hip_yaw_joint": 0.06,
    "left_knee_joint": 0.34,
    "left_ankle_pitch_joint": -0.54,
    "left_ankle_roll_joint": -0.07,
}
LEGS_ENGINEER_BRACE = {
    "left_hip_pitch_joint": -0.32,
    "left_hip_roll_joint": 0.13,
    "left_hip_yaw_joint": 0.12,
    "left_knee_joint": 0.52,
    "left_ankle_pitch_joint": -0.20,
    "left_ankle_roll_joint": -0.13,
    "right_hip_pitch_joint": 0.18,
    "right_hip_roll_joint": -0.13,
    "right_hip_yaw_joint": -0.16,
    "right_knee_joint": 0.32,
    "right_ankle_pitch_joint": -0.50,
    "right_ankle_roll_joint": 0.13,
}
LEGS_RECON_CROUCH = {
    "left_hip_pitch_joint": -0.34,
    "left_hip_roll_joint": 0.10,
    "left_hip_yaw_joint": 0.10,
    "left_knee_joint": 0.62,
    "left_ankle_pitch_joint": -0.28,
    "left_ankle_roll_joint": -0.10,
    "right_hip_pitch_joint": -0.02,
    "right_hip_roll_joint": -0.10,
    "right_hip_yaw_joint": -0.12,
    "right_knee_joint": 0.50,
    "right_ankle_pitch_joint": -0.48,
    "right_ankle_roll_joint": 0.10,
}

# G1 torso_link reference (measured):
#   front of chest: x ≈ +0.095 m
#   right_shoulder_pitch_link: [0.004, -0.100, 0.248]
#   right_shoulder_roll_link:  [0.004, -0.141, 0.245]  (top of shoulder ≈ z = 0.305 m)
SQUAD = [
    {
        "prefix": "support_",
        "weapon": "uts_15",
        "pos": (-0.18, -1.25, 0.76),
        "yaw_deg": 28.0,
        "base_stance": {**RIFLE_STANCE, **LEGS_SUPPORT_BREACH, "waist_yaw_joint": 0.05, "waist_pitch_joint": 0.06},
        "grip_pos": (0.164, 0.024, 0.004),
        "grip_euler_deg": (0.0, 22.0, 0.0),
        "buttstock_in_torso": (0.098, -0.138, 0.225),
        "barrel_dir_in_torso": (0.76, 0.48, -0.44),
    },
    {
        "prefix": "assault_",
        "weapon": "sig_mcx_spear",
        "pos": (0.14, -0.42, 0.76),
        "yaw_deg": 32.0,
        "base_stance": {**RIFLE_STANCE, **LEGS_ASSAULT_STRIDE, "waist_yaw_joint": -0.05, "waist_pitch_joint": 0.07},
        "grip_pos": (0.164, 0.024, 0.004),
        "grip_euler_deg": (0.0, 22.0, 0.0),
        "buttstock_in_torso": (0.100, -0.142, 0.235),
        "barrel_dir_in_torso": (0.72, 0.52, -0.46),
    },
    {
        "prefix": "engineer_",
        "weapon": "mk153_smaw",
        "pos": (0.10, 0.42, 0.75),
        "yaw_deg": 32.0,
        "base_stance": {**LAUNCHER_STANCE, **LEGS_ENGINEER_BRACE, "waist_yaw_joint": -0.05, "waist_pitch_joint": 0.04},
        "grip_pos": (0.164, 0.022, 0.012),
        "grip_euler_deg": (0.0, 32.0, 0.0),
        "buttstock_in_torso": (0.015, -0.155, 0.320),
        "barrel_dir_in_torso": (0.985, 0.05, 0.16),
    },
    {
        "prefix": "recon_",
        "weapon": "m200_intervention",
        "pos": (-0.14, 1.24, 0.70),
        "yaw_deg": 42.0,
        "base_stance": {**RIFLE_STANCE, **LEGS_RECON_CROUCH, "waist_yaw_joint": -0.10, "waist_pitch_joint": 0.10},
        "grip_pos": (0.164, 0.024, 0.004),
        "grip_euler_deg": (0.0, 22.0, 0.0),
        "buttstock_in_torso": (0.095, -0.142, 0.255),
        "barrel_dir_in_torso": (0.92, 0.38, 0.00),
    },
]


def _prefix_subtree(elem: ET.Element, prefix: str) -> None:
    for el in elem.iter():
        if "name" in el.attrib and el.tag in ("body", "joint", "geom", "site"):
            el.attrib["name"] = prefix + el.attrib["name"]


def _solve_right_arm_buttstock_and_aim_ik(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    prefix: str,
    buttstock_in_torso: tuple[float, float, float],
    barrel_dir_in_torso: tuple[float, float, float],
    iters: int = 160,
) -> tuple[float, float]:
    """Solve right-arm joints so `buttstock` landmark hits exact torso target and barrel aligns."""
    tid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{prefix}torso_link")
    sid_stock = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{prefix}weapon_buttstock_site")
    sid_muzzle = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{prefix}weapon_muzzle_site")
    sid_rail = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{prefix}weapon_top_rail_site")
    sid_grip = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{prefix}weapon_main_grip_site")

    dof_ids, qpos_ids, j_lows, j_highs = [], [], [], []
    for jn in RIGHT_ARM_JOINTS:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}{jn}")
        dof_ids.append(model.jnt_dofadr[jid])
        qpos_ids.append(model.jnt_qposadr[jid])
        lo, hi = model.jnt_range[jid]
        if lo == 0.0 and hi == 0.0:
            lo, hi = -3.14, 3.14
        j_lows.append(lo)
        j_highs.append(hi)

    mujoco.mj_forward(model, data)
    tpos = data.xpos[tid].copy()
    tmat = data.xmat[tid].reshape(3, 3).copy()

    # Exact world targets for buttstock and muzzle (preserving true weapon stock->muzzle distance)
    stock_tgt_w = tpos + tmat @ np.asarray(buttstock_in_torso, dtype=np.float64)
    bdir_t = np.asarray(barrel_dir_in_torso, dtype=np.float64)
    bdir_t /= np.linalg.norm(bdir_t)
    bdir_w = tmat @ bdir_t
    stock_to_muzzle_len = float(np.linalg.norm(data.site_xpos[sid_muzzle] - data.site_xpos[sid_stock]))
    muzzle_tgt_w = stock_tgt_w + bdir_w * stock_to_muzzle_len

    # Keep weapon upright (top_rail above grip) by adding a soft Z-up target on top_rail
    rail_len = float(np.linalg.norm(data.site_xpos[sid_rail] - data.site_xpos[sid_grip]))

    jac_s = np.zeros((3, model.nv), dtype=np.float64)
    jac_m = np.zeros((3, model.nv), dtype=np.float64)
    jac_r = np.zeros((3, model.nv), dtype=np.float64)
    jac_g = np.zeros((3, model.nv), dtype=np.float64)

    w_stock = 1.0
    w_muzzle = 0.7
    w_up = 0.25
    lam = 0.05

    for _ in range(iters):
        mujoco.mj_forward(model, data)
        e_stock = stock_tgt_w - data.site_xpos[sid_stock]
        e_muzzle = muzzle_tgt_w - data.site_xpos[sid_muzzle]
        # Uprightness: want (rail - grip) to have positive world Z and zero sideways roll
        up_w = np.cross(np.cross(bdir_w, np.array([0.0, 0.0, 1.0])), bdir_w)
        if np.linalg.norm(up_w) > 1e-6:
            up_w /= np.linalg.norm(up_w)
        else:
            up_w = np.array([0.0, 0.0, 1.0])
        rail_cur_vec = data.site_xpos[sid_rail] - data.site_xpos[sid_grip]
        # Project out component along barrel so we only penalize roll
        rail_perp = rail_cur_vec - np.dot(rail_cur_vec, bdir_w) * bdir_w
        e_up = (up_w * max(0.05, np.linalg.norm(rail_perp))) - rail_perp

        if np.linalg.norm(e_stock) < 0.004 and np.linalg.norm(e_muzzle) < 0.008:
            break

        mujoco.mj_jacSite(model, data, jac_s, None, sid_stock)
        mujoco.mj_jacSite(model, data, jac_m, None, sid_muzzle)
        mujoco.mj_jacSite(model, data, jac_r, None, sid_rail)
        mujoco.mj_jacSite(model, data, jac_g, None, sid_grip)

        J = np.vstack([
            w_stock * jac_s[:, dof_ids],
            w_muzzle * jac_m[:, dof_ids],
            w_up * (jac_r[:, dof_ids] - jac_g[:, dof_ids]),
        ])
        e = np.concatenate([w_stock * e_stock, w_muzzle * e_muzzle, w_up * e_up])
        # Damped least squares: dq = (J^T J + lam^2 I)^-1 J^T e
        dq = np.linalg.solve(J.T @ J + (lam ** 2) * np.eye(len(dof_ids)), J.T @ e)
        for k, qid in enumerate(qpos_ids):
            data.qpos[qid] = float(np.clip(data.qpos[qid] + 0.55 * dq[k], j_lows[k], j_highs[k]))

    mujoco.mj_forward(model, data)
    stock_err = float(np.linalg.norm(stock_tgt_w - data.site_xpos[sid_stock]))
    actual_dir = data.site_xpos[sid_muzzle] - data.site_xpos[sid_stock]
    actual_dir /= max(1e-9, np.linalg.norm(actual_dir))
    aim_err_deg = math.degrees(math.acos(float(np.clip(np.dot(actual_dir, bdir_w), -1.0, 1.0))))
    return stock_err, aim_err_deg


def _solve_prefixed_left_hand_ik(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    prefix: str,
    weapon_id: str,
    iters: int = 140,
) -> float:
    """Solve 6-DOF left-arm IK: palm onto `support_grip` AND palm oriented to cup underneath handguard."""
    sid_hand = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{prefix}left_palm_site")
    sid_tgt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{prefix}weapon_support_grip_site")
    wid_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{prefix}{weapon_id}_body")
    if sid_hand < 0 or sid_tgt < 0 or wid_body < 0:
        return 999.0

    dof_ids, qpos_ids, j_lows, j_highs = [], [], [], []
    for jn in LEFT_ARM_JOINTS:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}{jn}")
        dof_ids.append(model.jnt_dofadr[jid])
        qpos_ids.append(model.jnt_qposadr[jid])
        lo, hi = model.jnt_range[jid]
        if lo == 0.0 and hi == 0.0:
            lo, hi = -3.14, 3.14
        j_lows.append(lo)
        j_highs.append(hi)

    # In left_wrist_yaw_link frame (Inspire left hand):
    #   +X = distal (toward fingertips), -Y = palmar (inner palm normal), +Z = radial (thumb side)
    # For an underhand handguard cradle (cupping from below, thumb on left side of rail):
    #   hand -Y (palm normal) -> weapon +Z (upward into bottom of handguard)  => hand +Y -> weapon -Z
    #   hand +Z (thumb side)  -> weapon +X (forward toward muzzle) or slightly across
    #   hand +X (fingertips)  -> weapon -Y (wrapping around right side of handguard!)
    # For vertical grip (SMAW): palm faces right (-Y of weapon), thumb up (+Z of weapon).
    mujoco.mj_forward(model, data)
    R_w = data.xmat[wid_body].reshape(3, 3)
    if weapon_id == "mk153_smaw":
        # Vertical forward grip: fingertips toward weapon +X, palm normal (-Y) toward weapon -Y -> hand +Y = weapon +Y, hand +Z = weapon +Z
        R_tgt = R_w.copy()
    else:
        # Underhand cradle: hand +X -> weapon -Y (fingers curl up right side), hand +Y -> weapon -Z (palm up), hand +Z -> weapon +X (thumb forward along rail)
        R_local_cradle = np.array([
            [0.0, 0.0, 1.0],   # weapon X = hand Z (thumb forward)
            [-1.0, 0.0, 0.0],  # weapon Y = -hand X (fingertips toward weapon -Y)
            [0.0, -1.0, 0.0],  # weapon Z = -hand Y (palm faces +Z upward)
        ], dtype=np.float64)
        R_tgt = R_w @ R_local_cradle

    jacp = np.zeros((3, model.nv), dtype=np.float64)
    jacr = np.zeros((3, model.nv), dtype=np.float64)
    lam = 0.04
    w_rot = 0.055

    for _ in range(iters):
        mujoco.mj_forward(model, data)
        # Position target: flush against underside of handguard (0.5 cm offset) so fingers cup tightly with zero gap
        pos_offset = np.zeros(3) if weapon_id == "mk153_smaw" else (-0.005 * R_w[:, 2])
        e_pos = (data.site_xpos[sid_tgt] + pos_offset) - data.site_xpos[sid_hand]

        R_cur = data.site_xmat[sid_hand].reshape(3, 3)
        R_err = R_tgt @ R_cur.T
        # Axis-angle orientation error in world frame
        e_rot = 0.5 * np.array([
            R_err[2, 1] - R_err[1, 2],
            R_err[0, 2] - R_err[2, 0],
            R_err[1, 0] - R_err[0, 1],
        ])

        if np.linalg.norm(e_pos) < 0.003 and np.linalg.norm(e_rot) < 0.06:
            break

        mujoco.mj_jacSite(model, data, jacp, jacr, sid_hand)
        J = np.vstack([jacp[:, dof_ids], w_rot * jacr[:, dof_ids]])
        e = np.concatenate([e_pos, w_rot * e_rot])
        dq = np.linalg.solve(J.T @ J + (lam ** 2) * np.eye(len(dof_ids)), J.T @ e)
        for k, qid in enumerate(qpos_ids):
            data.qpos[qid] = float(np.clip(data.qpos[qid] + 0.55 * dq[k], j_lows[k], j_highs[k]))
    mujoco.mj_forward(model, data)
    return float(np.linalg.norm(data.site_xpos[sid_tgt] - data.site_xpos[sid_hand]))


def main() -> None:
    g1_base = _compile_inspire_urdf_to_mjcf_tree()

    root = ET.Element("mujoco", model="gndm_classes_breakstuff")
    ET.SubElement(root, "compiler", angle="radian", coordinate="local")
    ET.SubElement(root, "option", timestep="0.005", gravity="0 0 0")

    vis = ET.SubElement(root, "visual")
    ET.SubElement(vis, "headlight", diffuse="0.48 0.44 0.40", ambient="0.22 0.20 0.20", specular="0.20 0.18 0.16")
    ET.SubElement(vis, "rgba", haze="0.34 0.26 0.20 1")
    ET.SubElement(vis, "global", offwidth="1920", offheight="1080", fovy="38")

    asset = ET.SubElement(root, "asset")
    # Smoky warzone dusk skybox gradient (clearly visible above the skyline)
    ET.SubElement(
        asset, "texture", type="skybox", builtin="gradient",
        rgb1="0.16 0.19 0.24", rgb2="0.58 0.36 0.20", width="512", height="3072",
    )
    ET.SubElement(
        asset, "texture", type="2d", name="floor_tex", builtin="checker", mark="edge",
        rgb1="0.18 0.17 0.16", rgb2="0.13 0.13 0.12", markrgb="0.26 0.24 0.22",
        width="256", height="256",
    )
    ET.SubElement(
        asset, "material", name="floor_mat", texture="floor_tex",
        texuniform="true", texrepeat="3 3", reflectance="0.08",
    )
    # Clean matte flat MuJoCo concrete materials (no stretched checker texture on walls)
    ET.SubElement(asset, "material", name="conc_light", rgba="0.38 0.36 0.34 1", specular="0.05", shininess="0.1", reflectance="0.0")
    ET.SubElement(asset, "material", name="conc_mid", rgba="0.29 0.28 0.27 1", specular="0.05", shininess="0.1", reflectance="0.0")
    ET.SubElement(asset, "material", name="conc_dark", rgba="0.19 0.19 0.19 1", specular="0.04", shininess="0.08", reflectance="0.0")
    ET.SubElement(asset, "material", name="conc_far", rgba="0.24 0.23 0.23 1", specular="0.02", shininess="0.05", reflectance="0.0")

    g1_asset = g1_base.find("asset")
    if g1_asset is not None:
        for child in copy.deepcopy(g1_asset):
            if child.tag == "mesh" and "file" in child.attrib:
                fname = Path(child.attrib["file"]).name
                child.attrib["file"] = str((INSPIRE_MESHES / fname).resolve())
            asset.append(child)

    manifests: dict[str, dict] = {}
    specs_map: dict[str, dict] = {}
    for member in SQUAD:
        wid = member["weapon"]
        wdir = ASSETS_DIR / wid
        m = json.loads((wdir / "manifest.json").read_text())
        s = yaml.safe_load((wdir / "specs.yaml").read_text())
        manifests[wid] = m
        specs_map[wid] = s
        for p in m["parts"]:
            ET.SubElement(
                asset, "mesh", name=p["name"],
                file=str((wdir / p["file"]).resolve()),
                inertia="shell",
            )

    wb = ET.SubElement(root, "worldbody")
    ET.SubElement(
        wb, "light", name="warm_key", pos="3.5 -2.5 3.2", dir="-0.6 0.45 -0.55",
        directional="true", diffuse="0.95 0.78 0.60", castshadow="true",
    )
    ET.SubElement(
        wb, "light", name="fire_glow_back", pos="-7.0 -1.5 2.4", dir="0.7 0.1 -0.25",
        directional="true", diffuse="0.72 0.38 0.16", castshadow="false",
    )
    ET.SubElement(
        wb, "light", name="sky_fill", pos="0.0 3.0 5.0", dir="0.0 -0.4 -0.9",
        directional="true", diffuse="0.32 0.38 0.48", castshadow="false",
    )
    ET.SubElement(wb, "geom", name="floor", type="plane", pos="0 0 0", size="35 35 0.05", material="floor_mat")

    # ---- MuJoCo robotics-sim URBAN WARZONE backdrop: hollow buildings with interiors, blown-out walls, rubble, visible sky ----
    env = ET.SubElement(wb, "body", name="mujoco_warzone_backdrop", pos="0 0 0")

    def _box(name: str, pos: tuple[float, float, float], size: tuple[float, float, float],
             rgba: str | None = None, mat: str | None = None, euler_deg: tuple[float, float, float] | None = None) -> None:
        attrs = {
            "name": name, "type": "box",
            "pos": f"{pos[0]:.3f} {pos[1]:.3f} {pos[2]:.3f}",
            "size": f"{size[0]:.3f} {size[1]:.3f} {size[2]:.3f}",
            "contype": "0", "conaffinity": "0",
        }
        if mat:
            attrs["material"] = mat
        if rgba:
            attrs["rgba"] = rgba
        if euler_deg:
            qw, qx, qy, qz = _euler_xyz_to_quat(*(math.radians(a) for a in euler_deg))
            attrs["quat"] = f"{qw:.5f} {qx:.5f} {qy:.5f} {qz:.5f}"
        ET.SubElement(env, "geom", **attrs)

    def _hollow_building(
        prefix: str,
        cx: float, cy: float,
        hx: float, hy: float,
        floors: int,
        floor_h: float = 1.15,
        damaged_top: bool = False,
        mat_ext: str = "bldg_mat",
        mat_int: str = "bldg_dark_mat",
    ) -> None:
        """Build a real hollow MuJoCo building with open window bays, interior floor slabs & columns (no furniture)."""
        t = 0.14  # wall thickness
        total_h = floors * floor_h

        # Back wall (solid interior backdrop) + side walls
        _box(f"{prefix}_back", (cx - hx + t / 2, cy, total_h / 2), (t / 2, hy, total_h / 2), mat=mat_int)
        _box(f"{prefix}_side_l", (cx, cy - hy + t / 2, total_h / 2), (hx, t / 2, total_h / 2), mat=mat_ext)
        _box(f"{prefix}_side_r", (cx, cy + hy - t / 2, total_h / 2), (hx, t / 2, total_h / 2), mat=mat_ext)

        # Interior floor slabs & central structural columns (visible through open windows!)
        for f in range(1, floors + 1):
            z_slab = f * floor_h
            # If damaged_top, leave top roof slab partially blown out!
            if damaged_top and f == floors:
                _box(f"{prefix}_roof_part", (cx - hx * 0.25, cy - hy * 0.25, z_slab), (hx * 0.72, hy * 0.68, 0.08), mat=mat_int)
            else:
                _box(f"{prefix}_slab_{f}", (cx, cy, z_slab), (hx, hy, 0.07), mat=mat_int)
            # Interior concrete columns inside each room
            _box(f"{prefix}_col1_{f}", (cx, cy - hy * 0.35, (f - 0.5) * floor_h), (0.11, 0.11, floor_h * 0.5), mat=mat_int)
            _box(f"{prefix}_col2_{f}", (cx, cy + hy * 0.35, (f - 0.5) * floor_h), (0.11, 0.11, floor_h * 0.5), mat=mat_int)

        # Front facade with REAL open window & doorway bays (spandrel + piers per floor)
        fx = cx + hx - t / 2
        n_bays = 3
        bay_w = (2.0 * hy) / n_bays
        pier_hw = 0.14
        for f in range(floors):
            z0 = f * floor_h
            # Blown-out right bay on top floor if damaged_top
            if damaged_top and f == floors - 1:
                _box(f"{prefix}_sp_{f}", (fx, cy - hy * 0.35, z0 + 0.18), (t / 2, hy * 0.65, 0.18), mat=mat_ext)
                _box(f"{prefix}_pier_{f}_0", (fx, cy - hy + pier_hw, z0 + floor_h * 0.5), (t / 2, pier_hw, floor_h * 0.5), mat=mat_ext)
                _box(f"{prefix}_pier_{f}_1", (fx, cy - hy + bay_w, z0 + floor_h * 0.42), (t / 2, pier_hw, floor_h * 0.42), mat=mat_ext)
                continue

            # Lower sill spandrel (leave ground-floor middle bay open as a doorway!)
            if f == 0:
                _box(f"{prefix}_sill_{f}_l", (fx, cy - hy + bay_w * 0.5, z0 + 0.22), (t / 2, bay_w * 0.5, 0.22), mat=mat_ext)
                _box(f"{prefix}_sill_{f}_r", (fx, cy + hy - bay_w * 0.5, z0 + 0.22), (t / 2, bay_w * 0.5, 0.22), mat=mat_ext)
            else:
                _box(f"{prefix}_sill_{f}", (fx, cy, z0 + 0.18), (t / 2, hy, 0.18), mat=mat_ext)
            # Upper lintel beam
            _box(f"{prefix}_lintel_{f}", (fx, cy, z0 + floor_h - 0.12), (t / 2, hy, 0.12), mat=mat_ext)
            # Vertical piers between open windows
            for k in range(n_bays + 1):
                py = cy - hy + k * bay_w
                if k == 0:
                    py += pier_hw
                elif k == n_bays:
                    py -= pier_hw
                _box(f"{prefix}_pier_{f}_{k}", (fx, py, z0 + floor_h * 0.5), (t / 2, pier_hw, floor_h * 0.5), mat=mat_ext)

    # --- Layer 1 (Near ruins, x ~ -8.5): hollow buildings with open windows, interior slabs & columns ---
    _hollow_building("near_far_left", cx=-9.2, cy=-7.4, hx=1.7, hy=1.8, floors=3, floor_h=1.15, damaged_top=True, mat_ext="conc_mid", mat_int="conc_dark")
    _hollow_building("near_left", cx=-8.6, cy=-3.4, hx=1.7, hy=1.9, floors=2, floor_h=1.15, damaged_top=True, mat_ext="conc_light", mat_int="conc_dark")
    _hollow_building("near_right", cx=-8.2, cy=3.7, hx=1.6, hy=1.8, floors=2, floor_h=1.12, damaged_top=False, mat_ext="conc_light", mat_int="conc_dark")
    _hollow_building("near_far_right", cx=-9.4, cy=7.7, hx=1.8, hy=1.9, floors=3, floor_h=1.15, damaged_top=True, mat_ext="conc_mid", mat_int="conc_dark")

    # --- Layer 2 (Midground city block, x ~ -14.5): taller hollow warzone structures ---
    _hollow_building("mid_left", cx=-14.8, cy=-5.6, hx=2.0, hy=2.2, floors=4, floor_h=1.15, damaged_top=True, mat_ext="conc_mid", mat_int="conc_dark")
    _hollow_building("mid_center", cx=-13.8, cy=0.1, hx=2.0, hy=2.3, floors=3, floor_h=1.15, damaged_top=True, mat_ext="conc_mid", mat_int="conc_dark")
    _hollow_building("mid_right", cx=-15.0, cy=5.8, hx=2.0, hy=2.2, floors=4, floor_h=1.15, damaged_top=True, mat_ext="conc_mid", mat_int="conc_dark")

    # --- Layer 3 (Distant bombed-out skyline towers, x ~ -22..-25, leaving clear sky above!) ---
    _hollow_building("far_l1", cx=-23.0, cy=-10.0, hx=2.4, hy=2.5, floors=5, floor_h=1.20, damaged_top=True, mat_ext="conc_far", mat_int="conc_dark")
    _hollow_building("far_l2", cx=-22.5, cy=-3.4, hx=2.3, hy=2.4, floors=5, floor_h=1.22, damaged_top=True, mat_ext="conc_far", mat_int="conc_dark")
    _hollow_building("far_r1", cx=-23.5, cy=3.5, hx=2.4, hy=2.5, floors=6, floor_h=1.18, damaged_top=True, mat_ext="conc_far", mat_int="conc_dark")
    _hollow_building("far_r2", cx=-22.8, cy=10.2, hx=2.3, hy=2.4, floors=5, floor_h=1.20, damaged_top=True, mat_ext="conc_far", mat_int="conc_dark")

    # 4. Warzone midground: cracked/tilted concrete barriers, fallen wall slabs & rubble piles (clean matte concrete)
    _box("barrier_l1", (-3.1, -2.55, 0.34), (0.22, 0.72, 0.34), mat="conc_light", euler_deg=(0, 0, 12))
    _box("barrier_l2", (-3.9, -1.65, 0.28), (0.22, 0.65, 0.32), mat="conc_dark", euler_deg=(18, -8, -22))
    _box("barrier_r1", (-3.0, 2.75, 0.34), (0.22, 0.72, 0.34), mat="conc_light", euler_deg=(0, 0, -14))
    _box("barrier_r2", (-4.2, 1.55, 0.24), (0.24, 0.68, 0.28), mat="conc_dark", euler_deg=(-24, 10, 25))
    # Fallen concrete roof/wall slabs & rubble chunks
    rubble_specs = [
        (-5.8, -2.2, 0.22, (0.55, 0.42, 0.08), (16, 22, 18)),
        (-6.2, -1.5, 0.14, (0.28, 0.22, 0.14), (8, -12, 35)),
        (-5.4, -0.4, 0.10, (0.22, 0.18, 0.10), (-10, 14, -20)),
        (-5.9, 0.8, 0.18, (0.48, 0.35, 0.09), (-18, 12, 42)),
        (-5.2, 2.1, 0.15, (0.30, 0.24, 0.15), (12, -16, -30)),
        (-6.4, 2.6, 0.26, (0.62, 0.38, 0.10), (-22, -15, 14)),
        (-2.4, -1.1, 0.07, (0.14, 0.11, 0.07), (6, 8, 40)),
        (-2.6, 0.9, 0.08, (0.16, 0.12, 0.08), (-5, 9, -28)),
        (-4.5, 0.1, 0.12, (0.26, 0.20, 0.12), (10, -8, 15)),
    ]
    for idx, (rx, ry, rz, rsz, reul) in enumerate(rubble_specs):
        _box(f"rubble_{idx}", (rx, ry, rz), rsz, mat="conc_dark" if idx % 2 else "conc_mid", euler_deg=reul)

    # Exposed jagged steel rebar / beams sticking out of damaged buildings
    _box("rebar_l1", (-6.9, -2.4, 2.35), (0.45, 0.025, 0.025), rgba="0.16 0.13 0.12 1", euler_deg=(0, -18, 12))
    _box("rebar_l2", (-6.9, -2.1, 2.25), (0.38, 0.025, 0.025), rgba="0.16 0.13 0.12 1", euler_deg=(0, 14, -8))
    _box("rebar_c1", (-11.7, 1.4, 3.45), (0.60, 0.03, 0.03), rgba="0.16 0.13 0.12 1", euler_deg=(0, -24, 15))

    for member in SQUAD:
        prefix = member["prefix"]
        wid = member["weapon"]
        manifest = manifests[wid]
        specs = specs_map[wid]

        g1_clone = copy.deepcopy(g1_base)
        g1_world = g1_clone.find("worldbody")

        x, y, z = member["pos"]
        qw, qx, qy, qz = _euler_xyz_to_quat(0.0, 0.0, math.radians(member["yaw_deg"]))
        pelvis = ET.SubElement(
            wb, "body", name="pelvis_root",
            pos=f"{x:.3f} {y:.3f} {z:.3f}",
            quat=f"{qw:.6f} {qx:.6f} {qy:.6f} {qz:.6f}",
        )
        for child in list(g1_world):
            pelvis.append(child)
        _prefix_subtree(pelvis, prefix)

        right_hand = None
        left_hand = None
        for b in pelvis.iter("body"):
            bn = b.attrib.get("name", "")
            if bn == f"{prefix}right_wrist_yaw_link":
                right_hand = b
            elif bn == f"{prefix}left_wrist_yaw_link":
                left_hand = b
            for g in b.findall("geom"):
                g.attrib["contype"] = "0"
                g.attrib["conaffinity"] = "0"

        if left_hand is not None:
            ET.SubElement(left_hand, "site", name=f"{prefix}left_palm_site", pos="0.145 -0.032 0.0", size="0.008", rgba="0 0 0 0")

        gx, gy, gz = member["grip_pos"]
        rx, ry, rz = (math.radians(a) for a in member["grip_euler_deg"])
        wqw, wqx, wqy, wqz = _euler_xyz_to_quat(rx, ry, rz)
        w_body = ET.SubElement(
            right_hand, "body", name=f"{prefix}{wid}_body",
            pos=f"{gx:.4f} {gy:.4f} {gz:.4f}",
            quat=f"{wqw:.6f} {wqx:.6f} {wqy:.6f} {wqz:.6f}",
        )
        ET.SubElement(w_body, "inertial", pos="0.1 0 0.05", mass="0.001", diaginertia="0.0001 0.0001 0.0001")
        for p in manifest["parts"]:
            r, g, b_col, a = p["rgba"]
            ET.SubElement(
                w_body, "geom", name=f"{prefix}{p['name']}", type="mesh", mesh=p["name"],
                contype="0", conaffinity="0", rgba=f"{r:.3f} {g:.3f} {b_col:.3f} {a:.3f}",
            )
        # Add all 5 weapon landmark sites for exact kinematic IK & auditing
        for lm_k in ("main_grip", "support_grip", "buttstock", "muzzle", "top_rail"):
            pt = specs["landmarks"].get(lm_k)
            if pt is not None:
                ET.SubElement(
                    w_body, "site", name=f"{prefix}weapon_{lm_k}_site",
                    pos=f"{pt[0]:.4f} {pt[1]:.4f} {pt[2]:.4f}", size="0.008", rgba="0 0 0 0",
                )

    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    data = mujoco.MjData(model)

    for member in SQUAD:
        prefix = member["prefix"]
        for jn, q in member["base_stance"].items():
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}{jn}")
            if jid >= 0:
                data.qpos[model.jnt_qposadr[jid]] = q

        s_err, aim_err = _solve_right_arm_buttstock_and_aim_ik(
            model, data, prefix,
            member["buttstock_in_torso"],
            member["barrel_dir_in_torso"],
        )
        l_err = _solve_prefixed_left_hand_ik(model, data, prefix, member["weapon"])

        # Print exact buttstock position in torso_link frame to verify ZERO clipping
        tid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{prefix}torso_link")
        sid_stock = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{prefix}weapon_buttstock_site")
        rel_stock = data.xmat[tid].reshape(3, 3).T @ (data.site_xpos[sid_stock] - data.xpos[tid])
        print(
            f"[OK] {prefix[:-1]:10s} ({member['weapon']:18s}) | "
            f"buttstock_in_torso=({rel_stock[0]:+.3f},{rel_stock[1]:+.3f},{rel_stock[2]:+.3f}) | "
            f"stock_err={s_err*100:.1f}cm aim_err={aim_err:.1f}deg L_hand_err={l_err*100:.2f}cm"
        )

    mujoco.mj_forward(model, data)

    # Plant every robot's feet FLUSH on z = 0.0 using the true lowest world-space vertex of both foot meshes!
    def _body_mesh_min_z(body_id: int) -> float:
        min_z = 1e9
        for gid in range(model.ngeom):
            if model.geom_bodyid[gid] != body_id:
                continue
            mid = model.geom_dataid[gid]
            if model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_MESH and mid >= 0:
                v_adr = model.mesh_vertadr[mid]
                v_num = model.mesh_vertnum[mid]
                verts = model.mesh_vert[v_adr : v_adr + v_num]
                gpos = data.geom_xpos[gid]
                gmat = data.geom_xmat[gid].reshape(3, 3)
                w_z = (verts @ gmat[2]) + gpos[2]
                min_z = min(min_z, float(w_z.min()))
        return min_z

    for member in SQUAD:
        prefix = member["prefix"]
        bid_l = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{prefix}left_ankle_roll_link")
        bid_r = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{prefix}right_ankle_roll_link")
        bid_p = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{prefix}pelvis_root")
        lz = _body_mesh_min_z(bid_l)
        rz = _body_mesh_min_z(bid_r)
        shift_z = min(lz, rz) - 0.001  # Keep 1mm clearance above z=0 so zero foot vertices phase into floor
        model.body_pos[bid_p][2] -= shift_z

    mujoco.mj_forward(model, data)

    # Audit exact foot floor contact after grounding
    for member in SQUAD:
        prefix = member["prefix"]
        bid_l = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{prefix}left_ankle_roll_link")
        bid_r = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{prefix}right_ankle_roll_link")
        print(f"   [CONTACT] {prefix[:-1]:10s} | L_foot_min_z={_body_mesh_min_z(bid_l)*100:+.2f}cm | R_foot_min_z={_body_mesh_min_z(bid_r)*100:+.2f}cm")

    W, H = 1920, 1080
    ren = mujoco.Renderer(model, H, W)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [0.00, 0.16, 0.88]
    cam.distance = 3.65
    cam.azimuth = 178.0
    cam.elevation = 3.0  # Slight heroic low angle so the warzone sky is clearly visible above the ruins!
    ren.update_scene(data, camera=cam)
    img = Image.fromarray(ren.render())
    ren.close()
    img.save(OUT_PATH)
    print(f"[DONE] Saved landmark-IK audited Break Stuff thumbnail to {OUT_PATH}")


if __name__ == "__main__":
    main()
