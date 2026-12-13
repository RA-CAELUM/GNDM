#!/usr/bin/env python3
"""Generate `sim/mjcf/scenes/g1_rifle_pose.xml` — Unitree G1 (29-DOF body +
5-finger Inspire DFQ hands = 53 DOF) with the M4A1 rifle rigidly welded to the
right hand, configured for interactive manual posing in MuJoCo Viewer.

Uses the official 5-finger G1 Inspire URDF from `thirdparty/unitree_ros`
(GR00T-WholeBodyControl only ships the 3-finger Dex3-1 hand; the 29-DOF body
kinematics are identical so all arm/waist/leg joint angles transfer 1:1).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import tempfile
import xml.etree.ElementTree as ET

import mujoco


REPO_ROOT = Path(__file__).resolve().parents[2]
UNITREE_G1_DIR = REPO_ROOT / "thirdparty" / "unitree_ros" / "robots" / "g1_description"
INSPIRE_URDF = UNITREE_G1_DIR / "g1_29dof_rev_1_0_with_inspire_hand_DFQ.urdf"
INSPIRE_MESHES = UNITREE_G1_DIR / "meshes"
M4A1_DIR = REPO_ROOT / "sim" / "assets" / "m4a1"
DEFAULT_OUT = REPO_ROOT / "sim" / "mjcf" / "scenes" / "g1_rifle_pose.xml"

# Initial IK-solved bimanual tactical rifle stance for 53-DOF 5-finger Inspire G1 (radians):
#   - Solved strictly inside GR00T GEAR-SONIC's natural human-mocap tracking sweet spot
#   - Right hand welded on pistol grip, buttstock tucked at right shoulder pocket, barrel level
#   - Left hand cradling & gripping the quad-rail handguard (<0.5 cm alignment error)
INITIAL_RIFLE_STANCE: dict[str, float] = {
    # Upright torso (SONIC tracks waist_yaw near 0 most accurately)
    "waist_yaw_joint": 0.0000,
    "waist_roll_joint": 0.0000,
    "waist_pitch_joint": 0.0400,
    # Right arm (buttstock seated squarely in right shoulder pocket, elbow tucked low, barrel dead straight)
    "right_shoulder_pitch_joint": -0.1500,
    "right_shoulder_roll_joint": -0.1800,
    "right_shoulder_yaw_joint": 0.5574,
    "right_elbow_joint": -0.3007,
    "right_wrist_roll_joint": 0.0245,
    "right_wrist_pitch_joint": -0.0523,
    "right_wrist_yaw_joint": -0.5000,
    # Right 5-finger Inspire hand: tight pistol grip, index finger curved along trigger
    "R_thumb_proximal_yaw_joint": 1.0500,
    "R_thumb_proximal_pitch_joint": 0.4500,
    "R_thumb_intermediate_joint": 0.5500,
    "R_thumb_distal_joint": 0.5500,
    "R_index_proximal_joint": 0.5500,
    "R_index_intermediate_joint": 0.7000,
    "R_middle_proximal_joint": 1.2500,
    "R_middle_intermediate_joint": 1.3500,
    "R_ring_proximal_joint": 1.3000,
    "R_ring_intermediate_joint": 1.3500,
    "R_pinky_proximal_joint": 1.3000,
    "R_pinky_intermediate_joint": 1.3500,
    # Left arm (athletic forward C-clamp further out on quad-rail handguard, x=0.265 m)
    "left_shoulder_pitch_joint": -1.5000,
    "left_shoulder_roll_joint": 0.0807,
    "left_shoulder_yaw_joint": 0.1836,
    "left_elbow_joint": 1.0558,
    "left_wrist_roll_joint": -0.7917,
    "left_wrist_pitch_joint": 0.4586,
    "left_wrist_yaw_joint": 0.5717,
    # Left 5-finger Inspire hand: tight C-clamp (thumb over 12-o'clock rail, fingers curled under 6-o'clock rail)
    "L_thumb_proximal_yaw_joint": 0.6200,
    "L_thumb_proximal_pitch_joint": 0.5800,
    "L_thumb_intermediate_joint": 0.6500,
    "L_thumb_distal_joint": 0.6000,
    "L_index_proximal_joint": 0.9800,
    "L_index_intermediate_joint": 0.9800,
    "L_middle_proximal_joint": 1.0500,
    "L_middle_intermediate_joint": 1.0500,
    "L_ring_proximal_joint": 1.0500,
    "L_ring_intermediate_joint": 1.0500,
    "L_pinky_proximal_joint": 0.9800,
    "L_pinky_intermediate_joint": 0.9800,
}


def _indent_xml(elem: ET.Element, level: int = 0) -> None:
    indent = "\n" + "  " * level
    if len(elem):
        if not elem.text or not elem.text.strip():
            elem.text = indent + "  "
        if not elem.tail or not elem.tail.strip():
            elem.tail = indent
        for child in elem:
            _indent_xml(child, level + 1)
        if not elem[-1].tail or not elem[-1].tail.strip():
            elem[-1].tail = indent
    else:
        if level and (not elem.tail or not elem.tail.strip()):
            elem.tail = indent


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
    """Use MuJoCo's native URDF compiler to convert the 53-DOF G1 Inspire URDF to MJCF."""
    if not INSPIRE_URDF.exists():
        raise FileNotFoundError(
            f"5-finger G1 Inspire URDF not found at {INSPIRE_URDF}. Run `just import` first."
        )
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


def build_g1_rifle_pose_xml(
    out_path: Path = DEFAULT_OUT,
    grip_pos_in_right_hand: tuple[float, float, float] = (0.142, 0.034, 0.004),
    grip_euler_deg: tuple[float, float, float] = (0.0, 22.0, 0.0),
) -> Path:
    manifest_path = M4A1_DIR / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"M4A1 OBJ manifest not found at {manifest_path}. Run `python sim/assets/convert_m4a1_usd.py` first."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    g1_root = _compile_inspire_urdf_to_mjcf_tree()

    root = ET.Element("mujoco", model="g1_5finger_m4a1_rifle_pose")
    ET.SubElement(root, "compiler", angle="radian", coordinate="local")
    # Zero gravity + pinned pelvis makes manual joint-slider posing rock-steady
    ET.SubElement(root, "option", timestep="0.005", gravity="0 0 0")
    ET.SubElement(root, "statistic", center="0.15 0 0.95", extent="1.5")

    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "headlight", diffuse="0.65 0.65 0.65", ambient="0.35 0.35 0.35", specular="0.15 0.15 0.15")
    ET.SubElement(visual, "rgba", haze="0.15 0.20 0.25 1")
    ET.SubElement(visual, "global", azimuth="-55", elevation="-18", offwidth="1920", offheight="1080")

    # Build <asset>: skybox, floor texture, all G1 + Inspire STL meshes (absolute paths), all M4A1 OBJ meshes
    asset = ET.SubElement(root, "asset")
    ET.SubElement(
        asset,
        "texture",
        type="skybox",
        builtin="gradient",
        rgb1="0.32 0.45 0.60",
        rgb2="0.10 0.13 0.18",
        width="512",
        height="3072",
    )
    ET.SubElement(
        asset,
        "texture",
        type="2d",
        name="pose_floor_tex",
        builtin="checker",
        mark="edge",
        rgb1="0.22 0.25 0.28",
        rgb2="0.17 0.20 0.23",
        markrgb="0.38 0.42 0.46",
        width="256",
        height="256",
    )
    ET.SubElement(
        asset,
        "material",
        name="pose_floor_mat",
        texture="pose_floor_tex",
        texuniform="true",
        texrepeat="2 2",
        reflectance="0.08",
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
            asset,
            "mesh",
            name=part["name"],
            file=str((M4A1_DIR / part["file"]).resolve()),
        )

    # Build <worldbody>
    worldbody = ET.SubElement(root, "worldbody")
    ET.SubElement(
        worldbody,
        "light",
        name="key_light",
        pos="2.0 -2.0 3.0",
        dir="-0.5 0.5 -0.7",
        directional="true",
        diffuse="0.85 0.85 0.85",
        castshadow="true",
    )
    ET.SubElement(
        worldbody,
        "light",
        name="fill_light",
        pos="-2.0 2.0 2.2",
        dir="0.5 -0.5 -0.6",
        directional="true",
        diffuse="0.40 0.44 0.50",
        castshadow="false",
    )
    ET.SubElement(
        worldbody,
        "geom",
        name="floor",
        type="plane",
        pos="0 0 0",
        size="4 4 0.05",
        material="pose_floor_mat",
    )

    # Wrap compiled G1 worldbody children into a pinned `pelvis` body at z = 0.793 m
    g1_world = g1_root.find("worldbody")
    if g1_world is None:
        raise RuntimeError("Missing <worldbody> in compiled G1 Inspire MJCF")

    pelvis_body = ET.SubElement(worldbody, "body", name="pelvis_root", pos="0 0 0.793")
    for child in list(g1_world):
        pelvis_body.append(child)

    joints_info: list[tuple[str, str]] = []
    right_hand_body = None
    left_hand_body = None

    for body in pelvis_body.iter("body"):
        bname = body.attrib.get("name", "")
        if bname == "right_wrist_yaw_link":
            right_hand_body = body
        elif bname == "left_wrist_yaw_link":
            left_hand_body = body

        for g in body.findall("geom"):
            g.attrib["contype"] = "0"
            g.attrib["conaffinity"] = "0"

        for j in body.findall("joint"):
            jname = j.attrib["name"]
            jrange = j.attrib.get("range", "-3.1416 3.1416")
            j.attrib.setdefault("damping", "0.5")
            j.attrib.setdefault("armature", "0.01")
            joints_info.append((jname, jrange))

    # Also disable collisions on geoms directly inside pelvis_root
    for g in pelvis_body.findall("geom"):
        g.attrib["contype"] = "0"
        g.attrib["conaffinity"] = "0"

    if right_hand_body is None:
        raise RuntimeError("Could not find `right_wrist_yaw_link` in G1 Inspire MJCF")

    # Palm alignment sites (Inspire palm sits ~0.145 m distal of wrist_yaw_link)
    if left_hand_body is not None:
        ET.SubElement(
            left_hand_body,
            "site",
            name="left_palm_site",
            pos="0.145 -0.032 0.0",
            size="0.015",
            rgba="0.1 0.9 0.9 0.8",
        )
    ET.SubElement(
        right_hand_body,
        "site",
        name="right_palm_site",
        pos=f"{grip_pos_in_right_hand[0]:.4f} {grip_pos_in_right_hand[1]:.4f} {grip_pos_in_right_hand[2]:.4f}",
        size="0.014",
        rgba="0.2 1.0 0.2 0.8",
    )

    # Rigidly weld the M4A1 rifle body onto right_wrist_yaw_link (right 5-finger Inspire palm)
    rx, ry, rz = (math.radians(a) for a in grip_euler_deg)
    qw, qx, qy, qz = _euler_xyz_to_quat(rx, ry, rz)
    rifle_body = ET.SubElement(
        right_hand_body,
        "body",
        name="m4a1_rifle",
        pos=f"{grip_pos_in_right_hand[0]:.4f} {grip_pos_in_right_hand[1]:.4f} {grip_pos_in_right_hand[2]:.4f}",
        quat=f"{qw:.6f} {qx:.6f} {qy:.6f} {qz:.6f}",
    )
    ET.SubElement(
        rifle_body,
        "inertial",
        pos="0.10 0 0.05",
        mass="0.001",
        diaginertia="0.0001 0.0001 0.0001",
    )
    for part in manifest["parts"]:
        r, g, b, a = part["rgba"]
        ET.SubElement(
            rifle_body,
            "geom",
            name=part["name"],
            type="mesh",
            mesh=part["name"],
            contype="0",
            conaffinity="0",
            rgba=f"{r:.3f} {g:.3f} {b:.3f} {a:.3f}",
        )

    lm = manifest["landmarks"]
    site_specs = [
        ("rifle_grip_site", lm["grip"], "0.2 1.0 0.2 0.65", "0.012"),
        ("rifle_foregrip_site", lm["foregrip"], "0.1 0.9 1.0 0.85", "0.018"),
        ("rifle_muzzle_site", lm["muzzle"], "1.0 0.2 0.2 0.85", "0.014"),
        ("rifle_stock_site", lm["stock"], "1.0 0.85 0.1 0.85", "0.018"),
    ]
    for sname, spos, srgba, ssize in site_specs:
        ET.SubElement(
            rifle_body,
            "site",
            name=sname,
            pos=f"{spos[0]:.4f} {spos[1]:.4f} {spos[2]:.4f}",
            size=ssize,
            rgba=srgba,
        )

    # Position actuators for all 53 joints -> clean MuJoCo Viewer Control sliders!
    actuator = ET.SubElement(root, "actuator")
    for jname, jrange in joints_info:
        is_finger = jname.startswith(("R_", "L_"))
        kp = "35" if is_finger else "250"
        kv = "4" if is_finger else "25"
        ET.SubElement(
            actuator,
            "position",
            name=jname.replace("_joint", ""),
            joint=jname,
            kp=kp,
            kv=kv,
            ctrlrange=jrange,
            ctrllimited="true",
        )

    # Starting keyframes: `rifle_stance` and `zero`
    keyframe = ET.SubElement(root, "keyframe")
    q_stance = [f"{INITIAL_RIFLE_STANCE.get(jname, 0.0):.4f}" for jname, _ in joints_info]
    q_zero = ["0"] * len(joints_info)
    ET.SubElement(keyframe, "key", name="rifle_stance", qpos=" ".join(q_stance), ctrl=" ".join(q_stance))
    ET.SubElement(keyframe, "key", name="zero", qpos=" ".join(q_zero), ctrl=" ".join(q_zero))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    _indent_xml(root)
    header = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<!-- Generated by sim/mjcf/build_g1_rifle_pose.py: 53-DOF 5-finger Inspire G1 + welded M4A1 -->\n'
    )
    out_path.write_text(header + ET.tostring(root, encoding="unicode") + "\n", encoding="utf-8")
    print(f"[OK] Generated {out_path} ({len(joints_info)} poseable joints [5-finger Inspire], {len(manifest['parts'])} rifle mesh parts)")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 53-DOF 5-finger Inspire G1 + welded M4A1 posing MJCF.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--grip-pos",
        type=float,
        nargs=3,
        default=[0.142, 0.036, 0.004],
        metavar=("X", "Y", "Z"),
        help="Rifle grip origin position in right_wrist_yaw_link frame (meters)",
    )
    parser.add_argument(
        "--grip-euler-deg",
        type=float,
        nargs=3,
        default=[0.0, 22.0, 0.0],
        metavar=("ROLL", "PITCH", "YAW"),
        help="Rifle orientation in right_wrist_yaw_link frame (degrees)",
    )
    args = parser.parse_args()
    build_g1_rifle_pose_xml(args.output, tuple(args.grip_pos), tuple(args.grip_euler_deg))


if __name__ == "__main__":
    main()
