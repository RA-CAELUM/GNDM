#!/usr/bin/env python3
"""Render `sim/assets/classes_wallpaper_iphone.png` — raw, unedited 1290x2796 (iPhone Pro Max
Super Retina XDR) vertical MuJoCo warzone wallpaper of all 4 Unitree G1 classes.

Vertical movie-poster pyramid composition (clean sky in top ~32% for iPhone lock-screen clock):
  - Front Center       : Assault  (SIG MCX Spear, mid-stride walk)
  - Mid-Left           : Support  (UTAS UTS-15 Shotgun, breacher stance)
  - Mid-Right          : Engineer (Mk 153 SMAW Launcher resting on right shoulder)
  - Back Center-Elevated (standing on concrete barrier/platform): Recon (CheyTac M200 with scope)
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

from render_classes_breakstuff import (
    LEGS_ASSAULT_STRIDE,
    LEGS_ENGINEER_BRACE,
    LEGS_RECON_CROUCH,
    LEGS_SUPPORT_BREACH,
    _prefix_subtree,
    _solve_prefixed_left_hand_ik,
    _solve_right_arm_buttstock_and_aim_ik,
)
from render_weapon_grasps import (
    INSPIRE_MESHES,
    LAUNCHER_STANCE,
    RIFLE_STANCE,
    _body_mesh_min_z,
    _compile_inspire_urdf_to_mjcf_tree,
    _euler_xyz_to_quat,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
ASSETS_DIR = REPO_ROOT / "sim" / "assets"
OUT_PATH = ASSETS_DIR / "classes_wallpaper_iphone.png"

# Portrait pyramid formation (camera from +X -> -Y is screen-LEFT, +Y is screen-RIGHT)
RECON_PLATFORM_TOP_Z = 0.44

SQUAD = [
    {
        "prefix": "support_",
        "weapon": "uts_15",
        "pos": (-0.25, -0.56, 0.76),
        "floor_z": 0.0,
        "yaw_deg": 24.0,
        "base_stance": {**RIFLE_STANCE, **LEGS_SUPPORT_BREACH, "waist_yaw_joint": 0.05, "waist_pitch_joint": 0.06},
        "grip_pos": (0.164, 0.024, 0.004),
        "grip_euler_deg": (0.0, 22.0, 0.0),
        "buttstock_in_torso": (0.098, -0.138, 0.225),
        "barrel_dir_in_torso": (0.76, 0.48, -0.44),
    },
    {
        "prefix": "assault_",
        "weapon": "sig_mcx_spear",
        "pos": (0.52, -0.04, 0.76),    # Front center hero lead!
        "floor_z": 0.0,
        "yaw_deg": 28.0,
        "base_stance": {**RIFLE_STANCE, **LEGS_ASSAULT_STRIDE, "waist_yaw_joint": -0.05, "waist_pitch_joint": 0.07},
        "grip_pos": (0.164, 0.024, 0.004),
        "grip_euler_deg": (0.0, 22.0, 0.0),
        "buttstock_in_torso": (0.100, -0.142, 0.235),
        "barrel_dir_in_torso": (0.72, 0.52, -0.46),
    },
    {
        "prefix": "engineer_",
        "weapon": "mk153_smaw",
        "pos": (-0.18, 0.54, 0.75),    # Mid-right with SMAW shouldered cleanly!
        "floor_z": 0.0,
        "yaw_deg": 28.0,
        "base_stance": {**LAUNCHER_STANCE, **LEGS_ENGINEER_BRACE, "waist_yaw_joint": -0.05, "waist_pitch_joint": 0.04},
        "grip_pos": (0.164, 0.022, 0.012),
        "grip_euler_deg": (0.0, 32.0, 0.0),
        "buttstock_in_torso": (0.015, -0.155, 0.320),
        "barrel_dir_in_torso": (0.985, 0.05, 0.16),
    },
    {
        "prefix": "recon_",
        "weapon": "m200_intervention",
        "pos": (-1.10, -0.02, 0.70 + RECON_PLATFORM_TOP_Z),  # Elevated rear overwatch on concrete platform!
        "floor_z": RECON_PLATFORM_TOP_Z,
        "yaw_deg": 40.0,
        "base_stance": {**RIFLE_STANCE, **LEGS_RECON_CROUCH, "waist_yaw_joint": -0.10, "waist_pitch_joint": 0.08},
        "grip_pos": (0.164, 0.024, 0.004),
        "grip_euler_deg": (0.0, 22.0, 0.0),
        "buttstock_in_torso": (0.095, -0.142, 0.255),
        "barrel_dir_in_torso": (0.92, 0.38, 0.00),
    },
]


def main() -> None:
    g1_base = _compile_inspire_urdf_to_mjcf_tree()

    root = ET.Element("mujoco", model="gndm_iphone_wallpaper")
    ET.SubElement(root, "compiler", angle="radian", coordinate="local")
    ET.SubElement(root, "option", timestep="0.005", gravity="0 0 0")

    vis = ET.SubElement(root, "visual")
    ET.SubElement(vis, "headlight", diffuse="0.48 0.44 0.40", ambient="0.22 0.20 0.20", specular="0.20 0.18 0.16")
    ET.SubElement(vis, "rgba", haze="0.34 0.26 0.20 1")
    ET.SubElement(vis, "global", offwidth="1290", offheight="2796", fovy="52")

    asset = ET.SubElement(root, "asset")
    ET.SubElement(
        asset, "texture", type="skybox", builtin="gradient",
        rgb1="0.14 0.17 0.22", rgb2="0.58 0.36 0.20", width="512", height="3072",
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
        wb, "light", name="warm_key", pos="3.5 -2.5 3.4", dir="-0.6 0.45 -0.55",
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

    env = ET.SubElement(wb, "body", name="warzone_env", pos="0 0 0")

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
        prefix: str, cx: float, cy: float, hx: float, hy: float,
        floors: int, floor_h: float = 1.15, damaged_top: bool = False,
        mat_ext: str = "conc_light", mat_int: str = "conc_dark",
    ) -> None:
        t = 0.14
        total_h = floors * floor_h
        _box(f"{prefix}_back", (cx - hx + t / 2, cy, total_h / 2), (t / 2, hy, total_h / 2), mat=mat_int)
        _box(f"{prefix}_side_l", (cx, cy - hy + t / 2, total_h / 2), (hx, t / 2, total_h / 2), mat=mat_ext)
        _box(f"{prefix}_side_r", (cx, cy + hy - t / 2, total_h / 2), (hx, t / 2, total_h / 2), mat=mat_ext)
        for f in range(1, floors + 1):
            z_slab = f * floor_h
            if damaged_top and f == floors:
                _box(f"{prefix}_roof_part", (cx - hx * 0.25, cy - hy * 0.25, z_slab), (hx * 0.72, hy * 0.68, 0.08), mat=mat_int)
            else:
                _box(f"{prefix}_slab_{f}", (cx, cy, z_slab), (hx, hy, 0.07), mat=mat_int)
            _box(f"{prefix}_col1_{f}", (cx, cy - hy * 0.35, (f - 0.5) * floor_h), (0.11, 0.11, floor_h * 0.5), mat=mat_int)
            _box(f"{prefix}_col2_{f}", (cx, cy + hy * 0.35, (f - 0.5) * floor_h), (0.11, 0.11, floor_h * 0.5), mat=mat_int)
        fx = cx + hx - t / 2
        n_bays = 3
        bay_w = (2.0 * hy) / n_bays
        pier_hw = 0.14
        for f in range(floors):
            z0 = f * floor_h
            if damaged_top and f == floors - 1:
                _box(f"{prefix}_sp_{f}", (fx, cy - hy * 0.35, z0 + 0.18), (t / 2, hy * 0.65, 0.18), mat=mat_ext)
                _box(f"{prefix}_pier_{f}_0", (fx, cy - hy + pier_hw, z0 + floor_h * 0.5), (t / 2, pier_hw, floor_h * 0.5), mat=mat_ext)
                _box(f"{prefix}_pier_{f}_1", (fx, cy - hy + bay_w, z0 + floor_h * 0.42), (t / 2, pier_hw, floor_h * 0.42), mat=mat_ext)
                continue
            if f == 0:
                _box(f"{prefix}_sill_{f}_l", (fx, cy - hy + bay_w * 0.5, z0 + 0.22), (t / 2, bay_w * 0.5, 0.22), mat=mat_ext)
                _box(f"{prefix}_sill_{f}_r", (fx, cy + hy - bay_w * 0.5, z0 + 0.22), (t / 2, bay_w * 0.5, 0.22), mat=mat_ext)
            else:
                _box(f"{prefix}_sill_{f}", (fx, cy, z0 + 0.18), (t / 2, hy, 0.18), mat=mat_ext)
            _box(f"{prefix}_lintel_{f}", (fx, cy, z0 + floor_h - 0.12), (t / 2, hy, 0.12), mat=mat_ext)
            for k in range(n_bays + 1):
                py = cy - hy + k * bay_w
                if k == 0:
                    py += pier_hw
                elif k == n_bays:
                    py -= pier_hw
                _box(f"{prefix}_pier_{f}_{k}", (fx, py, z0 + floor_h * 0.5), (t / 2, pier_hw, floor_h * 0.5), mat=mat_ext)

    # Elevated concrete platform for Recon overwatch (top at z = RECON_PLATFORM_TOP_Z = 0.44)
    _box("recon_platform", (-1.12, -0.02, RECON_PLATFORM_TOP_Z / 2), (0.58, 0.62, RECON_PLATFORM_TOP_Z / 2), mat="conc_mid")
    _box("recon_step_r", (-1.15, 0.72, 0.14), (0.36, 0.24, 0.14), mat="conc_dark", euler_deg=(0, 0, -10))

    # Multi-layer hollow MuJoCo warzone skyline framed for vertical 9:19.5 portrait
    _hollow_building("near_l", cx=-8.0, cy=-2.8, hx=1.7, hy=1.7, floors=3, floor_h=1.15, damaged_top=True, mat_ext="conc_light", mat_int="conc_dark")
    _hollow_building("near_r", cx=-8.2, cy=2.9, hx=1.7, hy=1.7, floors=3, floor_h=1.15, damaged_top=True, mat_ext="conc_light", mat_int="conc_dark")
    _hollow_building("mid_c", cx=-13.2, cy=0.0, hx=2.0, hy=2.2, floors=4, floor_h=1.15, damaged_top=True, mat_ext="conc_mid", mat_int="conc_dark")
    _hollow_building("mid_l", cx=-14.5, cy=-4.8, hx=2.0, hy=2.1, floors=4, floor_h=1.15, damaged_top=True, mat_ext="conc_mid", mat_int="conc_dark")
    _hollow_building("mid_r", cx=-14.5, cy=4.8, hx=2.0, hy=2.1, floors=4, floor_h=1.15, damaged_top=True, mat_ext="conc_mid", mat_int="conc_dark")
    _hollow_building("far_l", cx=-21.5, cy=-2.6, hx=2.3, hy=2.4, floors=6, floor_h=1.18, damaged_top=True, mat_ext="conc_far", mat_int="conc_dark")
    _hollow_building("far_r", cx=-22.0, cy=2.8, hx=2.3, hy=2.4, floors=6, floor_h=1.20, damaged_top=True, mat_ext="conc_far", mat_int="conc_dark")

    # Rubble & tilted barriers
    _box("barrier_l", (-2.6, -1.65, 0.30), (0.22, 0.65, 0.30), mat="conc_light", euler_deg=(0, 0, 18))
    _box("barrier_r", (-2.5, 1.75, 0.30), (0.22, 0.65, 0.30), mat="conc_light", euler_deg=(0, 0, -16))
    for idx, (rx, ry, rz, rsz, reul) in enumerate([
        (-4.5, -1.2, 0.16, (0.45, 0.34, 0.08), (15, 18, 22)),
        (-4.8, 1.1, 0.18, (0.48, 0.32, 0.09), (-16, 12, -25)),
        (-2.2, -0.7, 0.07, (0.14, 0.11, 0.07), (6, 8, 40)),
        (-2.1, 0.85, 0.08, (0.16, 0.12, 0.08), (-5, 9, -28)),
    ]):
        _box(f"rubble_{idx}", (rx, ry, rz), rsz, mat="conc_dark" if idx % 2 else "conc_mid", euler_deg=reul)

    # Spawn 4 G1 robots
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
            ET.SubElement(left_hand, "site", name=f"{prefix}left_palm_site", pos="0.160 -0.024 0.004", size="0.008", rgba="0 0 0 0")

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
            model, data, prefix, member["buttstock_in_torso"], member["barrel_dir_in_torso"]
        )
        l_err = _solve_prefixed_left_hand_ik(model, data, prefix, member["weapon"])
        print(f"[OK] {prefix[:-1]:10s} ({member['weapon']:18s}) | stock={s_err*100:.2f}cm aim={aim_err:.1f}deg L_hand={l_err*100:.2f}cm")

    mujoco.mj_forward(model, data)

    # Plant every robot's feet flush on its supporting surface (z=0 or Recon's concrete platform)
    for member in SQUAD:
        prefix = member["prefix"]
        bid_l = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{prefix}left_ankle_roll_link")
        bid_r = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{prefix}right_ankle_roll_link")
        bid_p = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{prefix}pelvis_root")
        lz = _body_mesh_min_z(model, data, bid_l)
        rz = _body_mesh_min_z(model, data, bid_r)
        target_z = float(member["floor_z"]) + 0.001
        model.body_pos[bid_p][2] -= (min(lz, rz) - target_z)

    mujoco.mj_forward(model, data)

    W, H = 1290, 2796
    ren = mujoco.Renderer(model, H, W)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    # Portrait framing: sky fills upper ~32% for iPhone clock, pyramid squad fills lower-middle cleanly
    cam.lookat[:] = [0.00, 0.02, 1.30]
    cam.distance = 3.85
    cam.azimuth = 179.0
    cam.elevation = 4.0
    ren.update_scene(data, camera=cam)
    img = Image.fromarray(ren.render())
    ren.close()
    img.save(OUT_PATH)
    print(f"[DONE] Saved 1290x2796 iPhone wallpaper to {OUT_PATH}")


if __name__ == "__main__":
    main()
