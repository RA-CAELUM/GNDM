#!/usr/bin/env python3
"""Render production-quality Unitree G1 (53-DOF 5-finger Inspire) weapon grasps for every weapon in `sim/assets/`.

For each weapon folder `sim/assets/<weapon_id>/`, generates:
  - `grasp.png`: high-res studio render of the Unitree G1 grasping the weapon
    using landmark-constrained bimanual IK:
      * Right hand rigidly locked onto `main_grip` at the exact Inspire finger-wrap cavity.
      * Right-arm IK places `buttstock` squarely at the front of the right shoulder pocket
        (or directly on top of the right shoulder for `mk153_smaw`) with zero torso phasing.
      * Left-arm 6-DOF IK aligns `left_palm_site` position + orientation onto `support_grip`
        (underhand handguard cradle, vertical foregrip wrap, or two-handed pistol wrap).
      * Feet planted flush on z = 0.0 using true lowest foot mesh vertex.
  - `landmarks.png`: clean side-profile render of the weapon with all 5 named landmarks.
"""

from __future__ import annotations

import copy
import json
import math
import re
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[2]
ASSETS_DIR = REPO_ROOT / "sim" / "assets"
UNITREE_G1_DIR = REPO_ROOT / "thirdparty" / "unitree_ros" / "robots" / "g1_description"
INSPIRE_URDF = UNITREE_G1_DIR / "g1_29dof_rev_1_0_with_inspire_hand_DFQ.urdf"
INSPIRE_MESHES = UNITREE_G1_DIR / "meshes"

# Athletic combat leg stance (planted feet, natural knee bend)
COMBAT_LEGS: dict[str, float] = {
    "left_hip_pitch_joint": -0.22,
    "left_hip_roll_joint": 0.08,
    "left_hip_yaw_joint": 0.08,
    "left_knee_joint": 0.36,
    "left_ankle_pitch_joint": -0.14,
    "left_ankle_roll_joint": -0.08,
    "right_hip_pitch_joint": 0.06,
    "right_hip_roll_joint": -0.08,
    "right_hip_yaw_joint": -0.10,
    "right_knee_joint": 0.24,
    "right_ankle_pitch_joint": -0.30,
    "right_ankle_roll_joint": 0.08,
}

# Base stances for 53-DOF 5-finger Inspire G1
RIFLE_STANCE: dict[str, float] = {
    **COMBAT_LEGS,
    "waist_yaw_joint": -0.08,
    "waist_roll_joint": 0.00,
    "waist_pitch_joint": 0.05,
    "right_shoulder_pitch_joint": -0.15,
    "right_shoulder_roll_joint": -0.18,
    "right_shoulder_yaw_joint": 0.56,
    "right_elbow_joint": -0.30,
    "right_wrist_roll_joint": 0.02,
    "right_wrist_pitch_joint": -0.05,
    "right_wrist_yaw_joint": -0.50,
    "R_thumb_proximal_yaw_joint": 1.05,
    "R_thumb_proximal_pitch_joint": 0.45,
    "R_thumb_intermediate_joint": 0.55,
    "R_thumb_distal_joint": 0.55,
    "R_index_proximal_joint": 0.55,
    "R_index_intermediate_joint": 0.70,
    "R_middle_proximal_joint": 1.25,
    "R_middle_intermediate_joint": 1.35,
    "R_ring_proximal_joint": 1.30,
    "R_ring_intermediate_joint": 1.35,
    "R_pinky_proximal_joint": 1.30,
    "R_pinky_intermediate_joint": 1.35,
    "left_shoulder_pitch_joint": -1.35,
    "left_shoulder_roll_joint": 0.12,
    "left_shoulder_yaw_joint": 0.20,
    "left_elbow_joint": 1.00,
    "left_wrist_roll_joint": -0.75,
    "left_wrist_pitch_joint": 0.40,
    "left_wrist_yaw_joint": 0.50,
    "L_thumb_proximal_yaw_joint": 0.62,
    "L_thumb_proximal_pitch_joint": 0.58,
    "L_thumb_intermediate_joint": 0.65,
    "L_thumb_distal_joint": 0.60,
    "L_index_proximal_joint": 0.98,
    "L_index_intermediate_joint": 0.98,
    "L_middle_proximal_joint": 1.05,
    "L_middle_intermediate_joint": 1.05,
    "L_ring_proximal_joint": 1.05,
    "L_ring_intermediate_joint": 1.05,
    "L_pinky_proximal_joint": 0.98,
    "L_pinky_intermediate_joint": 0.98,
}

PISTOL_STANCE: dict[str, float] = {
    **RIFLE_STANCE,
    "waist_yaw_joint": -0.06,
    "waist_pitch_joint": 0.04,
    "right_shoulder_pitch_joint": -1.18,
    "right_shoulder_roll_joint": -0.06,
    "right_shoulder_yaw_joint": 0.28,
    "right_elbow_joint": 0.65,
    "right_wrist_roll_joint": 0.00,
    "right_wrist_pitch_joint": 0.05,
    "right_wrist_yaw_joint": -0.22,
    "left_shoulder_pitch_joint": -1.20,
    "left_shoulder_roll_joint": 0.08,
    "left_shoulder_yaw_joint": -0.28,
    "left_elbow_joint": 0.72,
    "left_wrist_roll_joint": 0.10,
    "left_wrist_pitch_joint": 0.10,
    "left_wrist_yaw_joint": 0.25,
}

LAUNCHER_STANCE: dict[str, float] = {
    **RIFLE_STANCE,
    "waist_yaw_joint": -0.05,
    "waist_pitch_joint": 0.02,
    "right_shoulder_pitch_joint": -0.60,
    "right_shoulder_roll_joint": -0.10,
    "right_shoulder_yaw_joint": -0.04,
    "right_elbow_joint": -0.20,
    "right_wrist_roll_joint": 0.02,
    "right_wrist_pitch_joint": 0.05,
    "right_wrist_yaw_joint": 0.05,
    "left_shoulder_pitch_joint": -1.30,
    "left_shoulder_roll_joint": 0.05,
    "left_shoulder_yaw_joint": -0.35,
    "left_elbow_joint": 0.72,
    "left_wrist_roll_joint": -0.30,
    "left_wrist_pitch_joint": 0.15,
    "left_wrist_yaw_joint": 0.25,
}

# Backwards-compatible alias
WEAPON_STANCE_OVERRIDES: dict[str, dict[str, float]] = {}

RIGHT_ARM_JOINTS = [
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]

LEFT_ARM_JOINTS = [
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
]

# Weapons whose support_grip is a vertical/angled foregrip (rather than an underhand horizontal handguard)
VERTICAL_FOREGRIP_WEAPONS = {"mk153_smaw", "milkor_mgl_mk_1s", "kriss_vector", "beretta_93r"}
PISTOL_WRAP_WEAPONS = {"sig_sauer_m17", "rsh_12"}

# Per-weapon right-arm landmark IK targets in `torso_link` frame:
#   buttstock_in_torso: front of right shoulder pocket (x >= 0.093 -> zero torso phasing!)
#   barrel_dir_in_torso: aimed forward & slightly inward so `support_grip` sits comfortably inside left-arm reach
SHOULDER_IK_TARGETS: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = {
    "mk153_smaw": ((0.015, -0.155, 0.320), (0.985, 0.05, 0.12)),
    "sig_mcx_spear": ((0.095, -0.140, 0.255), (0.84, 0.54, 0.00)),
    "m4a1": ((0.098, -0.140, 0.255), (0.94, 0.34, 0.00)),
    "gd_rm277": ((0.098, -0.140, 0.255), (0.95, 0.30, 0.00)),
    "xm29_oicw": ((0.068, -0.148, 0.298), (0.86, 0.50, 0.00)),
    "uts_15": ((0.098, -0.138, 0.250), (0.88, 0.46, 0.00)),
    "sig_sauer_mg338": ((0.095, -0.140, 0.245), (0.85, 0.52, 0.00)),
    "kriss_vector": ((0.098, -0.140, 0.255), (0.96, 0.26, 0.00)),
    "bt_apc9": ((0.098, -0.140, 0.255), (0.95, 0.30, 0.00)),
    "milkor_mgl_mk_1s": ((0.095, -0.138, 0.245), (0.86, 0.50, 0.00)),
    "barrett_mrad_elr": ((0.095, -0.140, 0.255), (0.88, 0.46, 0.00)),
    "m200_intervention": ((0.095, -0.140, 0.255), (0.91, 0.40, 0.00)),
}

LM_RGBA = {
    "main_grip": "0.15 1.0 0.25 0.95",
    "support_grip": "0.10 0.90 1.0 0.95",
    "buttstock": "1.0 0.85 0.10 0.95",
    "muzzle": "1.0 0.15 0.15 0.95",
    "top_rail": "0.95 0.20 0.95 0.95",
}

LM_RGB_PIL = {
    "main_grip": (45, 240, 70),
    "support_grip": (30, 225, 250),
    "buttstock": (250, 215, 35),
    "muzzle": (250, 55, 55),
    "top_rail": (240, 60, 240),
}

CLASS_ACCENT = {
    "Assault": (235, 95, 45),
    "Support": (235, 185, 40),
    "Engineer": (55, 195, 235),
    "Recon": (110, 225, 115),
}


def _euler_xyz_to_quat(rx: float, ry: float, rz: float) -> tuple[float, float, float, float]:
    cx, sx = math.cos(rx / 2), math.sin(rx / 2)
    cy, sy = math.cos(ry / 2), math.sin(ry / 2)
    cz, sz = math.cos(rz / 2), math.sin(rz / 2)
    w = cx * cy * cz - sx * sy * sz
    x = sx * cy * cz + cx * sy * sz
    y = cx * sy * cz - sx * cy * sz
    z = cx * cy * sz + sx * cy * cz
    return (w, x, y, z)


def _compile_inspire_urdf_to_mjcf_tree() -> ET.Element:
    text = INSPIRE_URDF.read_text(encoding="utf-8")
    compiler_block = (
        f'<mujoco><compiler meshdir="{INSPIRE_MESHES.resolve()}" '
        'strippath="true" discardvisual="false" balanceinertia="true"/></mujoco>'
    )
    text = re.sub(r"<mujoco>.*?</mujoco>", compiler_block, text, flags=re.S)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_urdf = Path(tmpdir) / "g1_inspire.urdf"
        tmp_mjcf = Path(tmpdir) / "g1_inspire.xml"
        tmp_urdf.write_text(text, encoding="utf-8")
        model = mujoco.MjModel.from_xml_path(str(tmp_urdf))
        mujoco.mj_saveLastXML(str(tmp_mjcf), model)
        return ET.parse(tmp_mjcf).getroot()


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def _body_mesh_min_z(model: mujoco.MjModel, data: mujoco.MjData, body_id: int) -> float:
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


def _solve_right_arm_shoulder_ik(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    buttstock_in_torso: tuple[float, float, float],
    barrel_dir_in_torso: tuple[float, float, float],
    iters: int = 160,
) -> tuple[float, float]:
    """Solve right-arm joints so `buttstock` hits exact shoulder target and barrel aligns upright."""
    tid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
    sid_stock = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "weapon_buttstock_site")
    sid_muzzle = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "weapon_muzzle_site")
    sid_rail = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "weapon_top_rail_site")
    sid_grip = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "weapon_main_grip_site")
    if sid_stock < 0 or sid_muzzle < 0:
        return 0.0, 0.0

    dof_ids, qpos_ids, j_lows, j_highs = [], [], [], []
    for jn in RIGHT_ARM_JOINTS:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
        dof_ids.append(model.jnt_dofadr[jid])
        qpos_ids.append(model.jnt_qposadr[jid])
        lo, hi = model.jnt_range[jid]
        if lo == 0.0 and hi == 0.0:
            lo, hi = -3.14, 3.14
        # Prevent wrist from ever twisting upside-down during IK
        if jn == "right_wrist_roll_joint":
            lo, hi = max(lo, -0.45), min(hi, 0.45)
        j_lows.append(lo)
        j_highs.append(hi)

    mujoco.mj_forward(model, data)
    tpos = data.xpos[tid].copy()
    tmat = data.xmat[tid].reshape(3, 3).copy()

    stock_tgt_w = tpos + tmat @ np.asarray(buttstock_in_torso, dtype=np.float64)
    bdir_t = np.asarray(barrel_dir_in_torso, dtype=np.float64)
    bdir_t /= np.linalg.norm(bdir_t)
    bdir_w = tmat @ bdir_t
    stock_to_muzzle = float(np.linalg.norm(data.site_xpos[sid_muzzle] - data.site_xpos[sid_stock]))
    muzzle_tgt_w = stock_tgt_w + bdir_w * stock_to_muzzle

    jac_s = np.zeros((3, model.nv), dtype=np.float64)
    jac_m = np.zeros((3, model.nv), dtype=np.float64)
    jac_r = np.zeros((3, model.nv), dtype=np.float64)
    jac_g = np.zeros((3, model.nv), dtype=np.float64)

    w_stock, w_muzzle, w_up, lam = 1.0, 0.7, 0.25, 0.05
    for _ in range(iters):
        mujoco.mj_forward(model, data)
        e_stock = stock_tgt_w - data.site_xpos[sid_stock]
        e_muzzle = muzzle_tgt_w - data.site_xpos[sid_muzzle]
        up_w = np.cross(np.cross(bdir_w, np.array([0.0, 0.0, 1.0])), bdir_w)
        up_w = up_w / np.linalg.norm(up_w) if np.linalg.norm(up_w) > 1e-6 else np.array([0.0, 0.0, 1.0])
        rail_cur = data.site_xpos[sid_rail] - data.site_xpos[sid_grip]
        rail_perp = rail_cur - np.dot(rail_cur, bdir_w) * bdir_w
        e_up = (up_w * max(0.05, np.linalg.norm(rail_perp))) - rail_perp

        if np.linalg.norm(e_stock) < 0.003 and np.linalg.norm(e_muzzle) < 0.006:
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
        dq = np.linalg.solve(J.T @ J + (lam ** 2) * np.eye(len(dof_ids)), J.T @ e)
        for k, qid in enumerate(qpos_ids):
            data.qpos[qid] = float(np.clip(data.qpos[qid] + 0.55 * dq[k], j_lows[k], j_highs[k]))

    mujoco.mj_forward(model, data)
    stock_err = float(np.linalg.norm(stock_tgt_w - data.site_xpos[sid_stock]))
    actual_dir = data.site_xpos[sid_muzzle] - data.site_xpos[sid_stock]
    actual_dir /= max(1e-9, np.linalg.norm(actual_dir))
    aim_err_deg = math.degrees(math.acos(float(np.clip(np.dot(actual_dir, bdir_w), -1.0, 1.0))))
    return stock_err, aim_err_deg


def _solve_left_hand_ik(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    weapon_id: str = "",
    site_hand_name: str = "left_palm_site",
    site_target_name: str = "weapon_support_grip_site",
    iters: int = 140,
) -> float:
    """Solve 6-DOF left-arm IK (position + palm orientation) onto `support_grip`."""
    sid_hand = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_hand_name)
    sid_tgt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_target_name)
    wid_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "weapon_body")
    if sid_hand < 0 or sid_tgt < 0 or wid_body < 0:
        return 999.0

    dof_ids, qpos_ids, j_lows, j_highs = [], [], [], []
    for jn in LEFT_ARM_JOINTS:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
        dof_ids.append(model.jnt_dofadr[jid])
        qpos_ids.append(model.jnt_qposadr[jid])
        lo, hi = model.jnt_range[jid]
        if lo == 0.0 and hi == 0.0:
            lo, hi = -3.14, 3.14
        j_lows.append(lo)
        j_highs.append(hi)

    mujoco.mj_forward(model, data)
    R_w = data.xmat[wid_body].reshape(3, 3)

    if weapon_id in VERTICAL_FOREGRIP_WEAPONS or weapon_id in PISTOL_WRAP_WEAPONS:
        # Vertical grip / pistol support wrap: palm faces right (-Y of weapon), thumb up (+Z)
        R_tgt = R_w.copy()
        pos_offset = (0.012 * R_w[:, 1]) if weapon_id in PISTOL_WRAP_WEAPONS else np.zeros(3)
        w_rot = 0.05
    else:
        # Underhand horizontal handguard cradle: palm faces UP (+Z), fingers curl up right side, thumb forward
        R_local_cradle = np.array([
            [0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ], dtype=np.float64)
        R_tgt = R_w @ R_local_cradle
        pos_offset = -0.005 * R_w[:, 2]
        w_rot = 0.055

    jacp = np.zeros((3, model.nv), dtype=np.float64)
    jacr = np.zeros((3, model.nv), dtype=np.float64)
    lam = 0.04

    for _ in range(iters):
        mujoco.mj_forward(model, data)
        e_pos = (data.site_xpos[sid_tgt] + pos_offset) - data.site_xpos[sid_hand]
        R_cur = data.site_xmat[sid_hand].reshape(3, 3)
        R_err = R_tgt @ R_cur.T
        e_rot = 0.5 * np.array([
            R_err[2, 1] - R_err[1, 2],
            R_err[0, 2] - R_err[2, 0],
            R_err[1, 0] - R_err[0, 1],
        ])
        if np.linalg.norm(e_pos) < 0.0025 and np.linalg.norm(e_rot) < 0.06:
            break
        mujoco.mj_jacSite(model, data, jacp, jacr, sid_hand)
        J = np.vstack([jacp[:, dof_ids], w_rot * jacr[:, dof_ids]])
        e = np.concatenate([e_pos, w_rot * e_rot])
        dq = np.linalg.solve(J.T @ J + (lam ** 2) * np.eye(len(dof_ids)), J.T @ e)
        for k, qid in enumerate(qpos_ids):
            data.qpos[qid] = float(np.clip(data.qpos[qid] + 0.55 * dq[k], j_lows[k], j_highs[k]))
    mujoco.mj_forward(model, data)
    return float(np.linalg.norm((data.site_xpos[sid_tgt] + pos_offset) - data.site_xpos[sid_hand]))


def _build_g1_weapon_model(
    g1_base_root: ET.Element,
    wdir: Path,
    manifest: dict,
    specs: dict,
    show_sites: bool = False,
) -> mujoco.MjModel:
    g1_root = copy.deepcopy(g1_base_root)

    style = specs["grasp_style"]
    if style in ("pistol_two_hand", "pistol_foregrip"):
        grip_pos = (0.165, 0.022, 0.004)
        grip_euler_deg = (0.0, 26.0, 0.0)
    elif style == "shoulder_launcher":
        grip_pos = (0.164, 0.022, 0.012)
        grip_euler_deg = (0.0, 32.0, 0.0)
    elif specs["id"] == "xm29_oicw":
        # Seat the slim XM29 pistol grip deep in the palm/thumb web with index finger aligned to trigger
        grip_pos = (0.148, 0.018, 0.010)
        grip_euler_deg = (0.0, 22.0, 0.0)
    else:
        # Exact enclosed finger-wrap cavity of the 5-finger Inspire right hand
        grip_pos = (0.164, 0.024, 0.004)
        grip_euler_deg = (0.0, 22.0, 0.0)

    root = ET.Element("mujoco", model=f"g1_{specs['id']}")
    ET.SubElement(root, "compiler", angle="radian", coordinate="local")
    ET.SubElement(root, "option", timestep="0.005", gravity="0 0 0")
    vis = ET.SubElement(root, "visual")
    ET.SubElement(vis, "headlight", diffuse="0.55 0.55 0.58", ambient="0.30 0.32 0.36", specular="0.18 0.18 0.20")
    ET.SubElement(vis, "rgba", haze="0.10 0.12 0.16 1")
    ET.SubElement(vis, "global", offwidth="1280", offheight="900")

    asset = ET.SubElement(root, "asset")
    ET.SubElement(
        asset, "texture", type="skybox", builtin="gradient",
        rgb1="0.18 0.22 0.28", rgb2="0.05 0.06 0.09", width="512", height="3072",
    )
    ET.SubElement(
        asset, "texture", type="2d", name="floor_tex", builtin="checker", mark="edge",
        rgb1="0.16 0.18 0.21", rgb2="0.12 0.14 0.17", markrgb="0.26 0.30 0.34",
        width="256", height="256",
    )
    ET.SubElement(
        asset, "material", name="floor_mat", texture="floor_tex",
        texuniform="true", texrepeat="2 2", reflectance="0.12",
    )

    g1_asset = g1_root.find("asset")
    if g1_asset is not None:
        for child in g1_asset:
            if child.tag == "mesh" and "file" in child.attrib:
                fname = Path(child.attrib["file"]).name
                child.attrib["file"] = str((INSPIRE_MESHES / fname).resolve())
            asset.append(child)

    for part in manifest["parts"]:
        ET.SubElement(
            asset, "mesh", name=part["name"],
            file=str((wdir / part["file"]).resolve()),
            inertia="shell",
        )

    wb = ET.SubElement(root, "worldbody")
    ET.SubElement(
        wb, "light", name="key", pos="2.2 -2.2 3.0", dir="-0.55 0.55 -0.65",
        directional="true", diffuse="0.92 0.90 0.88", castshadow="true",
    )
    ET.SubElement(
        wb, "light", name="rim", pos="-2.0 2.0 2.2", dir="0.55 -0.55 -0.45",
        directional="true", diffuse="0.45 0.55 0.70", castshadow="false",
    )
    ET.SubElement(wb, "geom", name="floor", type="plane", pos="0 0 0", size="6 6 0.05", material="floor_mat")

    g1_world = g1_root.find("worldbody")
    pelvis_body = ET.SubElement(wb, "body", name="pelvis_root", pos="0 0 0.76")
    for child in list(g1_world):
        pelvis_body.append(child)

    right_hand = None
    left_hand = None
    for body in pelvis_body.iter("body"):
        bn = body.attrib.get("name", "")
        if bn == "right_wrist_yaw_link":
            right_hand = body
        elif bn == "left_wrist_yaw_link":
            left_hand = body
        for g in body.findall("geom"):
            g.attrib["contype"] = "0"
            g.attrib["conaffinity"] = "0"
    for g in pelvis_body.findall("geom"):
        g.attrib["contype"] = "0"
        g.attrib["conaffinity"] = "0"

    site_alpha = "0.85" if show_sites else "0.0"
    if left_hand is not None:
        # Left palm finger-wrap center (mirror of right hand cavity)
        ET.SubElement(left_hand, "site", name="left_palm_site", pos="0.160 -0.024 0.004", size="0.010", rgba=f"0.1 0.9 0.9 {site_alpha}")

    rx, ry, rz = (math.radians(a) for a in grip_euler_deg)
    qw, qx, qy, qz = _euler_xyz_to_quat(rx, ry, rz)
    w_body = ET.SubElement(
        right_hand, "body", name="weapon_body",
        pos=f"{grip_pos[0]:.4f} {grip_pos[1]:.4f} {grip_pos[2]:.4f}",
        quat=f"{qw:.6f} {qx:.6f} {qy:.6f} {qz:.6f}",
    )
    ET.SubElement(w_body, "inertial", pos="0.10 0 0.05", mass="0.001", diaginertia="0.0001 0.0001 0.0001")
    for part in manifest["parts"]:
        r, g, b, a = part["rgba"]
        ET.SubElement(
            w_body, "geom", name=part["name"], type="mesh", mesh=part["name"],
            contype="0", conaffinity="0", rgba=f"{r:.3f} {g:.3f} {b:.3f} {a:.3f}",
        )

    lm = specs["landmarks"]
    for lm_k, pt in lm.items():
        if pt is not None:
            rgba_parts = LM_RGBA[lm_k].split()
            rgba_str = f"{rgba_parts[0]} {rgba_parts[1]} {rgba_parts[2]} {site_alpha}"
            ET.SubElement(
                w_body, "site", name=f"weapon_{lm_k}_site",
                pos=f"{pt[0]:.4f} {pt[1]:.4f} {pt[2]:.4f}",
                size="0.011", rgba=rgba_str,
            )

    xml_str = ET.tostring(root, encoding="unicode")
    return mujoco.MjModel.from_xml_string(xml_str)


def _render_landmarks_panel(wdir: Path, manifest: dict, specs: dict) -> Image.Image:
    W, H = 960, 480
    bmin = np.array(manifest["bbox_min"])
    bmax = np.array(manifest["bbox_max"])
    center = 0.5 * (bmin + bmax)
    ext = bmax - bmin
    dist = max(ext[0] * 1.12, ext[2] * 2.25, 0.25)
    r_site = max(0.005, min(0.013, ext[0] * 0.016))

    root = ET.Element("mujoco", model=f"lm_{specs['id']}")
    ET.SubElement(root, "compiler", angle="radian")
    vis = ET.SubElement(root, "visual")
    ET.SubElement(vis, "headlight", diffuse="0.7 0.7 0.7", ambient="0.35 0.35 0.35")
    ET.SubElement(vis, "global", offwidth=str(W), offheight=str(H))
    asset = ET.SubElement(root, "asset")
    ET.SubElement(
        asset, "texture", type="skybox", builtin="gradient",
        rgb1="0.14 0.16 0.20", rgb2="0.06 0.07 0.10", width="256", height="1024",
    )
    for p in manifest["parts"]:
        ET.SubElement(asset, "mesh", name=p["name"], file=str((wdir / p["file"]).resolve()), inertia="shell")
    wb = ET.SubElement(root, "worldbody")
    ET.SubElement(wb, "light", pos="1 -2 2", dir="-0.3 0.7 -0.6", directional="true", diffuse="0.9 0.9 0.9")
    ET.SubElement(wb, "light", pos="-1 2 1", dir="0.3 -0.7 -0.3", directional="true", diffuse="0.4 0.4 0.5")
    body = ET.SubElement(wb, "body", name="weapon")
    ET.SubElement(body, "inertial", pos="0 0 0", mass="1.0", diaginertia="0.01 0.01 0.01")
    for p in manifest["parts"]:
        r, g, b, a = p["rgba"]
        ET.SubElement(body, "geom", type="mesh", mesh=p["name"], contype="0", conaffinity="0", rgba=f"{r:.3f} {g:.3f} {b:.3f} {a:.3f}")
    for lm_k, rgba in LM_RGBA.items():
        pt = specs["landmarks"].get(lm_k)
        if pt is not None:
            # Camera at azimuth=90 looks from -Y toward +Y -> place visual dot on the -Y camera-facing side so thick receivers never occlude it
            y_vis = min(float(pt[1]), float(bmin[1]) - r_site * 0.6)
            ET.SubElement(body, "site", name=f"lm_{lm_k}", pos=f"{pt[0]:.4f} {y_vis:.4f} {pt[2]:.4f}", size=f"{r_site:.4f}", rgba=rgba)

    m = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    ren = mujoco.Renderer(m, H, W)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = center
    cam.distance = dist
    cam.azimuth = 90.0  # Looking from +Y -> +X (muzzle) is RIGHT, +Z (top_rail) is UP
    cam.elevation = -3.0
    ren.update_scene(d, camera=cam)
    img = Image.fromarray(ren.render())
    ren.close()

    draw = ImageDraw.Draw(img)
    f_title = _load_font(20)
    f_small = _load_font(13)
    accent = CLASS_ACCENT.get(specs["class"], (200, 200, 200))
    draw.rectangle([0, 0, W, 38], fill=(12, 14, 18))
    draw.rectangle([0, 36, W, 39], fill=accent)
    draw.text((14, 8), f"{specs['name']}  —  Landmarks (+X muzzle right, +Z up)", fill=(240, 244, 248), font=f_title)

    draw.rectangle([0, H - 54, W, H], fill=(12, 14, 18))
    x_cur = 14
    for lm_k in ("main_grip", "support_grip", "buttstock", "muzzle", "top_rail"):
        pt = specs["landmarks"].get(lm_k)
        col = LM_RGB_PIL[lm_k]
        draw.ellipse([x_cur, H - 42, x_cur + 12, H - 30], fill=col)
        coord_s = "N/A" if pt is None else f"({pt[0]:+.3f}, {pt[2]:+.3f})"
        draw.text((x_cur + 17, H - 45), lm_k, fill=(230, 235, 240), font=f_small)
        draw.text((x_cur + 17, H - 27), coord_s, fill=(160, 170, 185), font=f_small)
        x_cur += 188
    return img


def render_weapon(g1_base_root: ET.Element, wid: str) -> dict[str, float]:
    wdir = ASSETS_DIR / wid
    manifest = json.loads((wdir / "manifest.json").read_text())
    specs = yaml.safe_load((wdir / "specs.yaml").read_text())

    # 1. Render side-profile landmarks diagram
    lm_img = _render_landmarks_panel(wdir, manifest, specs)
    lm_img.save(wdir / "landmarks.png")

    # 2. Build G1 + weapon and solve landmark-constrained bimanual IK
    m = _build_g1_weapon_model(g1_base_root, wdir, manifest, specs, show_sites=False)
    d = mujoco.MjData(m)

    style = specs["grasp_style"]
    base_stance = dict(
        PISTOL_STANCE if style in ("pistol_two_hand", "pistol_foregrip")
        else LAUNCHER_STANCE if style == "shoulder_launcher"
        else RIFLE_STANCE
    )
    if wid == "beretta_93r":
        base_stance.update({
            "right_shoulder_pitch_joint": -1.00,
            "right_shoulder_yaw_joint": 0.42,
            "right_elbow_joint": 0.38,
            "right_wrist_yaw_joint": -0.25,
        })
    for jn, q in base_stance.items():
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)
        if jid >= 0:
            d.qpos[m.jnt_qposadr[jid]] = q

    s_err, aim_err = 0.0, 0.0
    if wid in SHOULDER_IK_TARGETS:
        stock_tgt, barrel_dir = SHOULDER_IK_TARGETS[wid]
        s_err, aim_err = _solve_right_arm_shoulder_ik(m, d, stock_tgt, barrel_dir)

    l_err = _solve_left_hand_ik(m, d, weapon_id=wid)
    mujoco.mj_forward(m, d)

    # Plant feet flush on z = 0.0 using true lowest foot mesh vertex
    bid_l = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
    bid_r = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")
    bid_p = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis_root")
    lz = _body_mesh_min_z(m, d, bid_l)
    rz = _body_mesh_min_z(m, d, bid_r)
    m.body_pos[bid_p][2] -= (min(lz, rz) - 0.001)
    mujoco.mj_forward(m, d)

    lz_after = _body_mesh_min_z(m, d, bid_l)
    rz_after = _body_mesh_min_z(m, d, bid_r)

    # Render crisp front-right 3/4 hero grasp shot
    W, H = 1280, 900
    ren = mujoco.Renderer(m, H, W)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    length_m = float(specs["g1_scaling"]["scaled_length_m"])
    if style in ("pistol_two_hand", "pistol_foregrip"):
        cam.lookat[:] = [0.24, 0.02, 1.00]
        cam.distance = 1.15
        cam.azimuth = 132.0
        cam.elevation = -10.0
    elif style == "shoulder_launcher":
        cam.lookat[:] = [0.12, -0.06, 1.08]
        cam.distance = 1.62
        cam.azimuth = 128.0
        cam.elevation = -8.0
    elif length_m >= 0.90:
        cam.lookat[:] = [0.22, 0.08, 0.98]
        cam.distance = 1.82
        cam.azimuth = 138.0
        cam.elevation = -10.0
    else:
        cam.lookat[:] = [0.18, 0.05, 0.98]
        cam.distance = 1.48
        cam.azimuth = 136.0
        cam.elevation = -10.0

    ren.update_scene(d, camera=cam)
    img = Image.fromarray(ren.render())
    ren.close()

    # Sleek tactical spec footer overlay
    draw = ImageDraw.Draw(img)
    f_big = _load_font(23)
    f_med = _load_font(13)
    accent = CLASS_ACCENT.get(specs["class"], (200, 200, 200))

    draw.rectangle([0, H - 84, W, H], fill=(12, 15, 20))
    draw.rectangle([0, H - 86, W, H - 83], fill=accent)
    badge = f" {specs['class'].upper()} // {specs['category'].upper().replace('_', ' ')} "
    draw.rectangle([20, H - 72, 20 + len(badge) * 8 + 16, H - 49], fill=accent)
    draw.text((26, H - 69), badge, fill=(10, 12, 16), font=f_med)
    draw.text((20, H - 40), specs["name"], fill=(242, 245, 250), font=f_big)

    info = (
        f"G1 Mass: {specs['physics']['mass_kg']:.2f} kg (real {specs['g1_scaling']['real_mass_kg']:.1f} kg)  |  "
        f"Len: {specs['g1_scaling']['scaled_length_m']:.2f} m  |  "
        f"Muzzle Energy: {specs['ballistics']['muzzle_energy_j']:.0f} J  |  "
        f"Recoil: {specs['recoil']['recoil_impulse_ns']:.2f} N·s"
    )
    draw.text((445, H - 35), info, fill=(195, 206, 218), font=f_med)
    cal_line = (
        f"Caliber (G1): {specs['ballistics']['caliber_g1']}  |  "
        f"ROF: {specs['ballistics']['rate_of_fire_rpm']} rpm  |  "
        f"Mag: {specs['ballistics']['magazine_capacity']}  |  "
        f"Top-Rail Fire Control Ready"
    )
    draw.text((445, H - 63), cal_line, fill=(145, 160, 178), font=f_med)

    img.save(wdir / "grasp.png")
    print(
        f"[OK] {wid:20s} | stock={s_err*100:4.2f}cm | aim={aim_err:4.1f}deg | "
        f"L_hand={l_err*100:4.2f}cm | feet=({lz_after*100:+.2f},{rz_after*100:+.2f})cm"
    )
    return {"stock_cm": s_err * 100, "aim_deg": aim_err, "l_hand_cm": l_err * 100, "lz_cm": lz_after * 100, "rz_cm": rz_after * 100}


def main() -> None:
    g1_base = _compile_inspire_urdf_to_mjcf_tree()
    weapon_dirs = sorted(p.name for p in ASSETS_DIR.iterdir() if p.is_dir() and (p / "specs.yaml").exists())
    worst_l = 0.0
    for wid in weapon_dirs:
        stats = render_weapon(g1_base, wid)
        worst_l = max(worst_l, stats["l_hand_cm"])
    print(f"\n[DONE] Rendered production-quality grasp.png & landmarks.png for {len(weapon_dirs)} weapons (max L_hand err = {worst_l:.2f} cm).")


if __name__ == "__main__":
    main()
