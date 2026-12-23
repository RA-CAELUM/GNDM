#!/usr/bin/env python3
"""Render a raw, unedited 16:9 MuJoCo screenshot of all 4 Unitree G1 classes in squad formation.

Saves directly to `sim/assets/classes_thumbnail.png` with zero post-processing,
text overlays, or external effects — pure MuJoCo footage.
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
    WEAPON_STANCE_OVERRIDES,
    _compile_inspire_urdf_to_mjcf_tree,
    _euler_xyz_to_quat,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
ASSETS_DIR = REPO_ROOT / "sim" / "assets"
OUT_PATH = ASSETS_DIR / "classes_thumbnail.png"

# 4-class hero squad lineup (staggered V-formation angled so every weapon silhouette pops):
SQUAD = [
    {
        "prefix": "recon_",
        "weapon": "barrett_mrad_elr",
        "pos": (-0.52, -0.98, 0.775),
        "yaw_deg": -24.0,
        "extra_back_weapon": None,
    },
    {
        "prefix": "engineer_",
        "weapon": "kriss_vector",
        "pos": (0.18, -0.34, 0.775),
        "yaw_deg": -16.0,
        "extra_back_weapon": "mk153_smaw",
    },
    {
        "prefix": "assault_",
        "weapon": "sig_mcx_spear",
        "pos": (0.24, 0.30, 0.775),
        "yaw_deg": -10.0,
        "extra_back_weapon": None,
    },
    {
        "prefix": "support_",
        "weapon": "uts_15",
        "pos": (-0.06, 1.16, 0.775),
        "yaw_deg": -8.0,
        "extra_back_weapon": None,
    },
]

# Athletic combat leg stance (slightly bent knees & staggered feet instead of stiff standing)
COMBAT_LEGS = {
    "left_hip_pitch_joint": -0.18,
    "left_hip_roll_joint": 0.06,
    "left_knee_joint": 0.34,
    "left_ankle_pitch_joint": -0.16,
    "left_ankle_roll_joint": -0.06,
    "right_hip_pitch_joint": -0.10,
    "right_hip_roll_joint": -0.06,
    "right_knee_joint": 0.24,
    "right_ankle_pitch_joint": -0.14,
    "right_ankle_roll_joint": 0.06,
}


def _prefix_subtree(elem: ET.Element, prefix: str) -> None:
    """Namespace all body/joint/geom/site names in a G1 subtree so 4 robots coexist cleanly."""
    for el in elem.iter():
        if "name" in el.attrib and el.tag in ("body", "joint", "geom", "site"):
            el.attrib["name"] = prefix + el.attrib["name"]


def _solve_prefixed_left_hand_ik(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    prefix: str,
    iters: int = 80,
) -> float:
    sid_hand = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{prefix}left_palm_site")
    sid_tgt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{prefix}weapon_support_grip_site")
    if sid_hand < 0 or sid_tgt < 0:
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

    jacp = np.zeros((3, model.nv), dtype=np.float64)
    lam = 0.04
    for _ in range(iters):
        mujoco.mj_forward(model, data)
        err = data.site_xpos[sid_tgt] - data.site_xpos[sid_hand]
        if np.linalg.norm(err) < 0.004:
            break
        mujoco.mj_jacSite(model, data, jacp, None, sid_hand)
        J = jacp[:, dof_ids]
        dq = J.T @ np.linalg.solve(J @ J.T + (lam ** 2) * np.eye(3), err)
        for k, qid in enumerate(qpos_ids):
            data.qpos[qid] = float(np.clip(data.qpos[qid] + 0.65 * dq[k], j_lows[k], j_highs[k]))
    mujoco.mj_forward(model, data)
    return float(np.linalg.norm(data.site_xpos[sid_tgt] - data.site_xpos[sid_hand]))


def main() -> None:
    g1_base = _compile_inspire_urdf_to_mjcf_tree()

    root = ET.Element("mujoco", model="gndm_4_classes_squad")
    ET.SubElement(root, "compiler", angle="radian", coordinate="local")
    ET.SubElement(root, "option", timestep="0.005", gravity="0 0 0")

    vis = ET.SubElement(root, "visual")
    ET.SubElement(vis, "headlight", diffuse="0.55 0.56 0.60", ambient="0.28 0.30 0.34", specular="0.22 0.22 0.25")
    ET.SubElement(vis, "rgba", haze="0.10 0.13 0.17 1")
    ET.SubElement(vis, "global", offwidth="1920", offheight="1080", fovy="38")

    asset = ET.SubElement(root, "asset")
    ET.SubElement(
        asset, "texture", type="skybox", builtin="gradient",
        rgb1="0.24 0.30 0.38", rgb2="0.05 0.07 0.10", width="512", height="3072",
    )
    ET.SubElement(
        asset, "texture", type="2d", name="floor_tex", builtin="checker", mark="edge",
        rgb1="0.18 0.20 0.24", rgb2="0.13 0.15 0.18", markrgb="0.28 0.32 0.37",
        width="256", height="256",
    )
    ET.SubElement(
        asset, "material", name="floor_mat", texture="floor_tex",
        texuniform="true", texrepeat="3 3", reflectance="0.14",
    )

    # Add shared G1 STL meshes once
    g1_asset = g1_base.find("asset")
    if g1_asset is not None:
        for child in copy.deepcopy(g1_asset):
            if child.tag == "mesh" and "file" in child.attrib:
                fname = Path(child.attrib["file"]).name
                child.attrib["file"] = str((INSPIRE_MESHES / fname).resolve())
            asset.append(child)

    # Add weapon meshes for all squad weapons
    loaded_weapons: set[str] = set()
    manifests: dict[str, dict] = {}
    specs_map: dict[str, dict] = {}
    for member in SQUAD:
        for wid in (member["weapon"], member["extra_back_weapon"]):
            if wid and wid not in loaded_weapons:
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
                loaded_weapons.add(wid)

    wb = ET.SubElement(root, "worldbody")
    ET.SubElement(
        wb, "light", name="key", pos="3.5 -2.5 3.6", dir="-0.6 0.45 -0.65",
        directional="true", diffuse="0.95 0.90 0.84", castshadow="true",
    )
    ET.SubElement(
        wb, "light", name="rim_warm", pos="-3.0 2.5 2.5", dir="0.6 -0.5 -0.4",
        directional="true", diffuse="0.50 0.58 0.72", castshadow="false",
    )
    ET.SubElement(wb, "geom", name="floor", type="plane", pos="0 0 0", size="10 10 0.05", material="floor_mat")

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
            wb, "body", name=f"{prefix}pelvis_root",
            pos=f"{x:.3f} {y:.3f} {z:.3f}",
            quat=f"{qw:.6f} {qx:.6f} {qy:.6f} {qz:.6f}",
        )
        for child in list(g1_world):
            pelvis.append(child)
        _prefix_subtree(pelvis, prefix)

        right_hand = None
        left_hand = None
        torso_body = None
        for b in pelvis.iter("body"):
            bn = b.attrib.get("name", "")
            if bn == f"{prefix}right_wrist_yaw_link":
                right_hand = b
            elif bn == f"{prefix}left_wrist_yaw_link":
                left_hand = b
            elif bn == f"{prefix}torso_link":
                torso_body = b
            for g in b.findall("geom"):
                g.attrib["contype"] = "0"
                g.attrib["conaffinity"] = "0"

        if left_hand is not None:
            ET.SubElement(left_hand, "site", name=f"{prefix}left_palm_site", pos="0.145 -0.032 0.0", size="0.008", rgba="0 0 0 0")

        # Weld primary weapon to right palm
        rx, ry, rz = (math.radians(a) for a in (0.0, 22.0, 0.0))
        wqw, wqx, wqy, wqz = _euler_xyz_to_quat(rx, ry, rz)
        w_body = ET.SubElement(
            right_hand, "body", name=f"{prefix}{wid}_body",
            pos="0.142 0.034 0.004",
            quat=f"{wqw:.6f} {wqx:.6f} {wqy:.6f} {wqz:.6f}",
        )
        ET.SubElement(w_body, "inertial", pos="0.1 0 0.05", mass="0.001", diaginertia="0.0001 0.0001 0.0001")
        for p in manifest["parts"]:
            r, g, b_col, a = p["rgba"]
            ET.SubElement(
                w_body, "geom", name=f"{prefix}{p['name']}", type="mesh", mesh=p["name"],
                contype="0", conaffinity="0", rgba=f"{r:.3f} {g:.3f} {b_col:.3f} {a:.3f}",
            )
        sg = specs["landmarks"]["support_grip"]
        if sg is not None:
            ET.SubElement(
                w_body, "site", name=f"{prefix}weapon_support_grip_site",
                pos=f"{sg[0]:.4f} {sg[1]:.4f} {sg[2]:.4f}", size="0.008", rgba="0 0 0 0",
            )

        # Optional slung launcher on Engineer's back
        back_wid = member["extra_back_weapon"]
        if back_wid and torso_body is not None:
            bm = manifests[back_wid]
            bqw, bqx, bqy, bqz = _euler_xyz_to_quat(math.radians(0.0), math.radians(-58.0), math.radians(15.0))
            b_body = ET.SubElement(
                torso_body, "body", name=f"{prefix}{back_wid}_back",
                pos="-0.155 0.02 0.24",
                quat=f"{bqw:.6f} {bqx:.6f} {bqy:.6f} {bqz:.6f}",
            )
            ET.SubElement(b_body, "inertial", pos="0 0 0", mass="0.001", diaginertia="0.0001 0.0001 0.0001")
            for p in bm["parts"]:
                r, g, b_col, a = p["rgba"]
                ET.SubElement(
                    b_body, "geom", name=f"{prefix}back_{p['name']}", type="mesh", mesh=p["name"],
                    contype="0", conaffinity="0", rgba=f"{r:.3f} {g:.3f} {b_col:.3f} {a:.3f}",
                )

    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    data = mujoco.MjData(model)

    for member in SQUAD:
        prefix = member["prefix"]
        wid = member["weapon"]
        stance = dict(RIFLE_STANCE)
        stance.update(COMBAT_LEGS)
        stance.update(WEAPON_STANCE_OVERRIDES.get(wid, {}))
        for jn, q in stance.items():
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}{jn}")
            if jid >= 0:
                data.qpos[model.jnt_qposadr[jid]] = q
        err = _solve_prefixed_left_hand_ik(model, data, prefix)
        print(f"[OK] {prefix[:-1]:10s} ({wid:18s}) | left-hand IK err={err*100:.2f} cm")

    mujoco.mj_forward(model, data)

    W, H = 1920, 1080
    ren = mujoco.Renderer(model, H, W)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [0.05, 0.02, 0.80]
    cam.distance = 3.25
    cam.azimuth = 148.0   # Hero 3/4 angle so every weapon's full profile is clearly visible
    cam.elevation = -5.0  # Slight heroic low angle
    ren.update_scene(data, camera=cam)
    img = Image.fromarray(ren.render())
    ren.close()
    img.save(OUT_PATH)
    print(f"[DONE] Saved raw MuJoCo 4-class thumbnail to {OUT_PATH}")


if __name__ == "__main__":
    main()
