#!/usr/bin/env python3
"""Launch the GR00T GEAR-SONIC MuJoCo simulator inside a GNDM paintball arena.

Dynamically merges GR00T's Unitree G1 (43-DOF) robot XML with one of the
procedurally generated paintball arenas in `sim/mjcf/scenes/` without modifying
anything inside `thirdparty/GR00T-WholeBodyControl`.

With `--rifle`, visually swaps G1's 3-finger Dex3 hands for the posed 5-finger
Inspire hands from `sim/configs/rifle_stance_pose.yaml` and welds the M4A1
rifle onto `right_wrist_yaw_link` (while keeping the exact 29+7+7 DOF layout
required by GEAR-SONIC's simulator and policy).

Usage:
    python sim/runners/run_paintball_sim.py --scene flat
    python sim/runners/run_paintball_sim.py --scene flat --rifle
    python sim/runners/run_paintball_sim.py --scene two-level --spawn ramp
    python sim/runners/run_paintball_sim.py --scene two-level --spawn stairs
    python sim/runners/run_paintball_sim.py --scene two-level --spawn upper
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from typing import Any
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import yaml

from gear_sonic.data.robot_model.instantiation.g1 import instantiate_g1_robot_model
from gear_sonic.utils.mujoco_sim.configs import SimLoopConfig
from gear_sonic.utils.mujoco_sim.simulator_factory import SimulatorFactory, init_channel


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from sim.configs.rifle_config import (  # noqa: E402
    DEFAULT_RIFLE_CONFIG_YAML,
    load_rifle_config,
    resolve_repo_path,
)
GROOT_ROOT = REPO_ROOT / "thirdparty" / "GR00T-WholeBodyControl"
G1_MODEL_DIR = GROOT_ROOT / "gear_sonic" / "data" / "robot_model" / "model_data" / "g1"
G1_ROBOT_XML = G1_MODEL_DIR / "g1_29dof_with_hand.xml"
G1_MESH_DIR = G1_MODEL_DIR / "meshes"
SCENES_DIR = REPO_ROOT / "sim" / "mjcf" / "scenes"
M4A1_DIR = REPO_ROOT / "sim" / "assets" / "m4a1"


def _weapon_dir(cfg: dict[str, Any] | None = None) -> Path:
    """Mesh folder of the in-hand weapon: the rifle config's `weapon_id` (sim/weapons/configs/<id>.yaml), default M4A1."""
    wid = str((cfg or {}).get("weapon_id") or "m4a1")
    return M4A1_DIR if wid == "m4a1" else REPO_ROOT / "sim" / "assets" / wid
RIFLE_POSE_XML = SCENES_DIR / "g1_rifle_pose.xml"
DEFAULT_POSE_YAML = REPO_ROOT / "sim" / "configs" / "rifle_stance_pose.yaml"
INSPIRE_MESH_DIR = REPO_ROOT / "thirdparty" / "unitree_ros" / "robots" / "g1_description" / "meshes"

# Verified ergonomic weld transform of M4A1 pistol grip in right_wrist_yaw_link frame
# (5-finger Inspire hand; +22 deg pitch matches real M4A1 pistol grip rake so barrel is dead level with ~0 rad wrist)
DEFAULT_GRIP_POS = (0.142, 0.034, 0.004)
DEFAULT_GRIP_EULER_DEG = (0.0, 22.0, 0.0)
# Athletic forward tactical C-clamp: left 5-finger Inspire hand pocket <-> M4A1 quad-rail handguard (x=0.265 m)
# (thumb over 12-o'clock top rail, palm hugging 9-o'clock left rail, 4 fingers curled under 6-o'clock rail)
LEFT_PALM_ANCHOR = (0.154, -0.025, 0.004)
HANDGUARD_GRASP_POS = (0.265, 0.008, 0.091)
HANDGUARD_GRASP_QUAT = (0.944660, -0.266535, 0.189087, -0.028679)

SCENE_FILES = {
    "flat": SCENES_DIR / "paintball_flat.xml",
    "two-level": SCENES_DIR / "paintball_two_level.xml",
    "two_level": SCENES_DIR / "paintball_two_level.xml",
    "course": SCENES_DIR / "combat_obstacle_course.xml",
    "combat_obstacle_course": SCENES_DIR / "combat_obstacle_course.xml",
    "ops-compound": SCENES_DIR / "ops_compound.xml",
    "training-complex": SCENES_DIR / "training_complex.xml",
    "training_complex": SCENES_DIR / "training_complex.xml",
}

# Spawn presets: (x, y, floor_z, yaw_rad); the pelvis starts at floor_z + 0.90 m
SPAWN_PRESETS: dict[str, dict[str, tuple[float, float, float, float]]] = {
    "ops-compound": {   # sim/mjcf/generate_ops_compound.py; spawn_west / spawn_east also exist as map sites
        "west": (-54.0, 0.0, 0.0, 0.0),            # blue staging area outside the west gate
        "east": (38.0, 0.0, 0.0, np.pi),           # red staging area, east yard
        "b-door": (3.6, 8.2, 0.0, np.pi / 2),      # outside HQ B's main door, facing it
        "b-stairs": (-7.25, 10.8, 0.0, 0.0),       # HQ B ground floor, at the foot of flight A
        "t-door": (18.74, 21.8, 0.0, -np.pi / 2),  # outside tower T's kick door
        "t-stairs": (14.75, 14.8, 0.0, 0.0),       # tower T ground floor, foot of the stairs
        "c-bay": (-10.0, -10.5, 0.0, -np.pi / 2),  # in front of warehouse C's vehicle bay
    },
    "flat": {
        "red": (-14.2, -1.0, 0.0, 0.0),       # Red spawn yard facing +X toward doorway
        "blue": (14.2, 1.0, 0.0, np.pi),      # Blue spawn yard facing -X toward doorway
        "center": (0.0, -0.5, 0.0, 0.0),      # Inside central CQB killhouse
        "open": (-6.0, -2.5, 0.0, 0.0),       # Open mid-field lane
    },
    "two-level": {
        "red": (-18.0, -1.0, 0.0, 0.0),       # Red spawn yard facing +X
        "blue": (18.0, 1.0, 0.0, np.pi),      # Blue spawn yard facing -X
        "center": (0.0, -0.4, 0.0, 0.0),      # Ground floor of central fort
        "stairs": (-11.2, 4.6, 0.0, 0.0),     # Foot of NW staircase facing +X (up stairs)
        "ramp": (0.0, 4.8, 0.0, 0.0),         # Foot of Blue incline ramp facing +X (up ramp)
        "upper": (-1.5, 0.0, 2.40, 0.0),      # Upper deck (Level 1, z = 2.40 m)
    },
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


def _extract_posed_inspire_hand_geoms(
    pose_yaml_path: Path,
    open_hand: bool = False,
) -> dict[str, list[dict[str, object]]]:
    """Compute posed 5-finger Inspire hand mesh transforms relative to wrist_yaw_link frames.

    Evaluates FK on `sim/mjcf/scenes/g1_rifle_pose.xml` using the finger joint
    angles from `pose_yaml_path` so the 5-finger Inspire hands visually replace
    the 3-finger Dex3 hands while preserving G1's 43-DOF physics topology.
    """
    if not RIFLE_POSE_XML.exists():
        raise FileNotFoundError(
            f"5-finger rifle pose MJCF not found at {RIFLE_POSE_XML}. "
            "Run `python sim/mjcf/build_g1_rifle_pose.py` first."
        )

    pose_tree = ET.parse(RIFLE_POSE_XML)
    pose_root = pose_tree.getroot()
    mesh_files: dict[str, str] = {}
    pose_asset = pose_root.find("asset")
    if pose_asset is not None:
        for child in pose_asset:
            if child.tag == "mesh" and "name" in child.attrib and "file" in child.attrib:
                mesh_files[child.attrib["name"]] = child.attrib["file"]

    # Read raw XML <geom pos="..." quat="..."> per body (including geoms nested
    # inside MuJoCo <frame> elements like L_hand_base_link / R_hand_base_link!)
    # BEFORE MuJoCo's internal mesh-center offset is baked into m.geom_pos.
    def _quat_to_mat(q: np.ndarray) -> np.ndarray:
        mat = np.zeros(9, dtype=np.float64)
        mujoco.mju_quat2Mat(mat, q)
        return mat.reshape(3, 3)

    def _collect_geoms_in_body(
        elem: ET.Element,
        p_acc: np.ndarray,
        R_acc: np.ndarray,
        seen_in_body: set[str],
        out_list: list[tuple[str, np.ndarray, np.ndarray]],
    ) -> None:
        for child in elem:
            if child.tag == "body":
                continue  # Child bodies are evaluated using their own d.xpos/d.xmat
            if child.tag == "frame":
                fpos = np.fromstring(child.attrib.get("pos", "0 0 0"), sep=" ", dtype=np.float64)
                fquat = np.fromstring(child.attrib.get("quat", "1 0 0 0"), sep=" ", dtype=np.float64)
                p_next = p_acc + R_acc @ fpos
                R_next = R_acc @ _quat_to_mat(fquat)
                _collect_geoms_in_body(child, p_next, R_next, seen_in_body, out_list)
            elif child.tag == "geom":
                mname = child.attrib.get("mesh", "")
                if not mname or mname in seen_in_body:
                    continue
                if mname in ("left_wrist_yaw_link", "right_wrist_yaw_link") or mname.startswith("m4a1_"):
                    continue
                seen_in_body.add(mname)
                gpos = np.fromstring(child.attrib.get("pos", "0 0 0"), sep=" ", dtype=np.float64)
                gquat = np.fromstring(child.attrib.get("quat", "1 0 0 0"), sep=" ", dtype=np.float64)
                p_local = p_acc + R_acc @ gpos
                R_local = R_acc @ _quat_to_mat(gquat)
                out_list.append((mname, p_local, R_local))

    xml_body_geoms: dict[str, list[tuple[str, np.ndarray, np.ndarray]]] = {}
    for body_el in pose_root.iter("body"):
        bname = body_el.attrib.get("name", "")
        if not bname or bname == "m4a1_rifle":
            continue
        geoms_here: list[tuple[str, np.ndarray, np.ndarray]] = []
        _collect_geoms_in_body(
            body_el,
            np.zeros(3, dtype=np.float64),
            np.eye(3, dtype=np.float64),
            set(),
            geoms_here,
        )
        if geoms_here:
            xml_body_geoms[bname] = geoms_here

    m = mujoco.MjModel.from_xml_path(str(RIFLE_POSE_XML))
    d = mujoco.MjData(m)

    # Start from rifle_stance keyframe if present, then overlay YAML joint angles
    key_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, "rifle_stance")
    if key_id >= 0:
        mujoco.mj_resetDataKeyframe(m, d, key_id)

    if pose_yaml_path.exists():
        cfg = yaml.safe_load(pose_yaml_path.read_text(encoding="utf-8")) or {}
        joint_angles = cfg.get("joint_angles", {})
        for jname, angle in joint_angles.items():
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jname)
            if jid >= 0:
                d.qpos[m.jnt_qposadr[jid]] = float(angle)

    if open_hand:
        # Open palm (pushing doors/crates): straight fingers, thumb resting beside the index
        for j in range(m.njnt):
            jn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
            if jn.startswith(("L_", "R_")) and m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE:
                lo, hi = m.jnt_range[j]
                d.qpos[m.jnt_qposadr[j]] = float(np.clip(0.10 if "thumb_proximal_yaw" in jn else 0.04, lo, hi))

    mujoco.mj_forward(m, d)

    result: dict[str, list[dict[str, object]]] = {
        "left_wrist_yaw_link": [],
        "right_wrist_yaw_link": [],
    }

    for wrist_name in result:
        wid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, wrist_name)
        if wid < 0:
            continue

        # Collect wrist + all Inspire finger descendant bodies (excluding m4a1_rifle)
        descendants: list[int] = [wid]
        for b in range(m.nbody):
            bname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or ""
            if bname == "m4a1_rifle":
                continue
            p = m.body_parentid[b]
            while p > 0:
                if p == wid:
                    descendants.append(b)
                    break
                p = m.body_parentid[p]

        p_wrist = d.xpos[wid].copy()
        R_wrist = d.xmat[wid].reshape(3, 3).copy()
        seen_meshes: set[str] = set()

        for b in descendants:
            bname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or ""
            if bname not in xml_body_geoms:
                continue
            p_body = d.xpos[b]
            R_body = d.xmat[b].reshape(3, 3)

            for mname, gpos, R_local in xml_body_geoms[bname]:
                if mname in seen_meshes:
                    continue
                seen_meshes.add(mname)

                p_world = p_body + R_body @ gpos
                R_world = R_body @ R_local

                p_rel = R_wrist.T @ (p_world - p_wrist)
                R_rel = R_wrist.T @ R_world
                q_rel = np.zeros(4, dtype=np.float64)
                mujoco.mju_mat2Quat(q_rel, R_rel.reshape(9))

                mfile = mesh_files.get(mname) or str((INSPIRE_MESH_DIR / f"{mname}.STL").resolve())
                result[wrist_name].append(
                    {
                        "mesh_name": f"inspire_{mname}",
                        "file": mfile,
                        "pos": p_rel.tolist(),
                        "quat": q_rel.tolist(),
                        "rgba": [0.85, 0.87, 0.90, 1.0],
                    }
                )

    return result


def _attach_rifle_and_inspire_hands(
    asset_el: ET.Element,
    pelvis_el: ET.Element,
    pose_yaml_path: Path,
    rifle_mass: float,
    rifle_cfg: dict[str, Any] | None = None,
) -> None:
    """Visually swap 3-finger Dex3 hands for posed 5-finger Inspire hands and weld M4A1."""
    cfg = rifle_cfg if rifle_cfg is not None else load_rifle_config()
    phys = cfg["physics"]
    hw = phys["handguard_weld"]
    grip_pos = tuple(float(v) for v in phys.get("grip_pos", DEFAULT_GRIP_POS))
    grip_euler_deg = tuple(float(v) for v in phys.get("grip_euler_deg", DEFAULT_GRIP_EULER_DEG))
    left_palm_anchor = tuple(float(v) for v in hw.get("left_palm_anchor", LEFT_PALM_ANCHOR))
    hg_pos = tuple(float(v) for v in hw.get("handguard_pos", HANDGUARD_GRASP_POS))
    hg_quat = tuple(float(v) for v in hw.get("handguard_quat", HANDGUARD_GRASP_QUAT))

    wdir = _weapon_dir(cfg)
    manifest_path = wdir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"M4A1 OBJ manifest not found at {manifest_path}. "
            "Run `python sim/assets/convert_m4a1_usd.py` first."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    inspire_geoms = _extract_posed_inspire_hand_geoms(pose_yaml_path)
    # Second, hidden open-palm hand set: OffhandManipulator swaps it in (alpha) while pushing doors/crates
    inspire_open = _extract_posed_inspire_hand_geoms(pose_yaml_path, open_hand=True)

    # Register Inspire hand STL meshes and M4A1 OBJ meshes in <asset>
    added_meshes: set[str] = set()
    for geom_list in inspire_geoms.values():
        for spec in geom_list:
            mname = str(spec["mesh_name"])
            if mname not in added_meshes:
                ET.SubElement(asset_el, "mesh", name=mname, file=str(spec["file"]))
                added_meshes.add(mname)

    for part in manifest["parts"]:
        ET.SubElement(
            asset_el,
            "mesh",
            name=part["name"],
            file=str((wdir / part["file"]).resolve()),
            inertia="shell",  # visual-only parts; thin parts fail MuJoCo's volume check otherwise
        )

    wrist_bodies: dict[str, ET.Element] = {}
    torso_body: ET.Element | None = None
    for body in pelvis_el.iter("body"):
        bname = body.attrib.get("name", "")
        if bname == "torso_link":
            torso_body = body
        if bname in ("left_wrist_yaw_link", "right_wrist_yaw_link"):
            wrist_bodies[bname] = body
            # Hide Dex3 palm meshes on the wrist body while keeping the wrist mesh visible
            for g in body.findall("geom"):
                gmesh = g.attrib.get("mesh", "")
                if gmesh.startswith(("left_hand_", "right_hand_")):
                    g.attrib["rgba"] = "0 0 0 0"
                    g.attrib["contype"] = "0"
                    g.attrib["conaffinity"] = "0"
        elif bname.startswith(("left_hand_", "right_hand_")):
            # Hide 3-finger Dex3 phalanges (keep bodies & joints for BaseSim 29+7+7 asserts)
            for g in body.findall("geom"):
                g.attrib["rgba"] = "0 0 0 0"
                g.attrib["contype"] = "0"
                g.attrib["conaffinity"] = "0"

    # Inject pre-posed 5-finger Inspire hand visual meshes onto both wrist_yaw_links
    # (keep heavy visual STL meshes non-colliding; add lightweight primitive palm/knuckle colliders below)
    for wrist_name, geom_list, tag, alpha_scale in (
        *((w, gl, "hgrip", 1.0) for w, gl in inspire_geoms.items()),
        *((w, gl, "hopen", 0.0) for w, gl in inspire_open.items()),
    ):
        wbody = wrist_bodies.get(wrist_name)
        if wbody is None:
            continue
        side = wrist_name.split("_", 1)[0]
        for gi, spec in enumerate(geom_list):
            px, py, pz = spec["pos"]  # type: ignore[misc]
            qw, qx, qy, qz = spec["quat"]  # type: ignore[misc]
            r, g, b, a = spec["rgba"]  # type: ignore[misc]
            a = float(a) * alpha_scale
            ET.SubElement(
                wbody,
                "geom",
                name=f"{side}_{tag}_{gi}",
                type="mesh",
                mesh=str(spec["mesh_name"]),
                pos=f"{px:.6f} {py:.6f} {pz:.6f}",
                quat=f"{qw:.6f} {qx:.6f} {qy:.6f} {qz:.6f}",
                rgba=f"{r:.3f} {g:.3f} {b:.3f} {a:.3f}",
                contype="0",
                conaffinity="0",
            )

    # Inject physical primitive palm & finger/knuckle colliders onto both wrist_yaw_links
    # so G1 makes genuine MuJoCo contact with doors and movable crates in both COMBAT and GENERAL modes.
    for side, y_sign in (("left", -1.0), ("right", 1.0)):
        wbody = wrist_bodies.get(f"{side}_wrist_yaw_link")
        if wbody is None:
            continue
        ET.SubElement(
            wbody,
            "geom",
            name=f"{side}_hand_palm_col",
            type="box",
            pos=f"0.105 {y_sign * 0.006:.4f} 0.002",
            size="0.045 0.020 0.038",
            contype="1",
            conaffinity="1",
            friction="0.9 0.005 0.0001",
            rgba="0 0 0 0",
            density="0",
        )
        ET.SubElement(
            wbody,
            "geom",
            name=f"{side}_hand_fingers_col",
            type="box",
            pos=f"0.165 {y_sign * 0.012:.4f} 0.002",
            size="0.026 0.018 0.036",
            contype="1",
            conaffinity="1",
            friction="0.9 0.005 0.0001",
            rgba="0 0 0 0",
            density="0",
        )

    # Add invisible palm grasp site on left_wrist_yaw_link for bimanual foregrip constraint
    left_wrist = wrist_bodies.get("left_wrist_yaw_link")
    if left_wrist is not None:
        ET.SubElement(
            left_wrist,
            "site",
            name="left_palm_site",
            pos=f"{left_palm_anchor[0]:.4f} {left_palm_anchor[1]:.4f} {left_palm_anchor[2]:.4f}",
            size="0.008",
            rgba="0.1 0.9 1.0 0.0",
        )

    # Weld the M4A1 rifle body onto right_wrist_yaw_link
    right_wrist = wrist_bodies.get("right_wrist_yaw_link")
    if right_wrist is None:
        raise RuntimeError("Could not find `right_wrist_yaw_link` in G1 robot XML")

    rx, ry, rz = (math.radians(a) for a in grip_euler_deg)
    qw, qx, qy, qz = _euler_xyz_to_quat(rx, ry, rz)
    rifle_body = ET.SubElement(
        right_wrist,
        "body",
        name="m4a1_rifle",
        pos=f"{grip_pos[0]:.4f} {grip_pos[1]:.4f} {grip_pos[2]:.4f}",
        quat=f"{qw:.6f} {qx:.6f} {qy:.6f} {qz:.6f}",
    )
    # Near-massless inertial by default so G1's 4010 wrist motor (5 Nm) does not sag
    mass = max(float(rifle_mass), 0.005)
    ix = mass * 0.004
    iy = mass * 0.035
    iz = mass * 0.035
    ET.SubElement(
        rifle_body,
        "inertial",
        pos="0.10 0 0.05",
        mass=f"{mass:.4f}",
        diaginertia=f"{ix:.6f} {iy:.6f} {iz:.6f}",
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
    for sname, key, srgba in (
        ("rifle_muzzle_site", "muzzle", "1.0 0.2 0.2 0.0"),
        ("rifle_alt_muzzle_site", "alt_muzzle", "1.0 0.55 0.1 0.0"),
        ("rifle_foregrip_site", "foregrip", "0.1 0.9 1.0 0.0"),
        ("rifle_stock_site", "stock", "1.0 0.85 0.1 0.0"),
    ):
        spos = lm.get(key)
        if spos is None:  # e.g. pistols have no stock
            continue
        ET.SubElement(
            rifle_body,
            "site",
            name=sname,
            pos=f"{spos[0]:.4f} {spos[1]:.4f} {spos[2]:.4f}",
            size="0.010",
            rgba=srgba,
        )

    # Fire-control sensor mount (sim/fire_control): bore-aligned gun cameras and a laser rangefinder at the weapon's
    # `fire_control_mount` (top rail). MuJoCo cameras look along -z with +y up -> xyaxes maps -z to the bore (+x);
    # the rangefinder measures along its site's +z -> zaxis = bore.
    fc_pos = lm.get("top_rail") or (0.10, 0.0, 0.12)
    fc_p = f"{fc_pos[0]:.4f} {fc_pos[1]:.4f} {fc_pos[2] + 0.025:.4f}"
    ET.SubElement(rifle_body, "site", name="fc_mount_site", pos=fc_p, size="0.006", rgba="1 0 1 0")
    ET.SubElement(rifle_body, "site", name="fc_rangefinder_site", pos=fc_p, zaxis="1 0 0", size="0.004",
                  rgba="1 0 0 0")
    ET.SubElement(rifle_body, "camera", name="fc_gun_camera", pos=fc_p, xyaxes="0 -1 0 0 0 1", fovy="12")
    ET.SubElement(rifle_body, "camera", name="fc_gun_camera_wide", pos=fc_p, xyaxes="0 -1 0 0 0 1", fovy="45")

    ET.SubElement(
        rifle_body,
        "site",
        name="rifle_handguard_grasp_site",
        pos=f"{hg_pos[0]:.4f} {hg_pos[1]:.4f} {hg_pos[2]:.4f}",
        quat=f"{hg_quat[0]:.6f} {hg_quat[1]:.6f} {hg_quat[2]:.6f} {hg_quat[3]:.6f}",
        size="0.008",
        rgba="0.1 0.9 1.0 0.0",
    )

    # Secondary back-slung mount on torso_link: starts invisible & massless (0.005 kg) in COMBAT mode.
    # When G1 switches to GENERAL / ATHLETIC mode (`H` or Space auto-sling), visibility & real 1.5 kg
    # mass swap atomically onto `m4a1_rifle_slung` so both arms are 100% free for 29-DOF hurdling,
    # box climbing, and two-handed manipulation!
    if torso_body is not None:
        sling_cfg = phys.get("back_sling", {})
        # Compute exact diagonal back-sling quaternion:
        #   rifle +X (barrel) = down-left across back (0, +0.45, -0.893)
        #   rifle +Y (receiver flat) = forward into back (+1, 0, 0) -> lies completely flat on back!
        #   rifle +Z (top optic rail) = X x Y = (0, +0.893, +0.45)
        sl_pos = tuple(float(v) for v in sling_cfg.get("pos", (-0.118, -0.055, 0.245)))
        if "quat" in sling_cfg:
            sqw, sqx, sqy, sqz = (float(v) for v in sling_cfg["quat"])
        else:
            ax_x = np.array([0.0, 0.45, -0.89302855], dtype=np.float64)
            ax_x /= np.linalg.norm(ax_x)
            ax_y = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            ax_z = np.cross(ax_x, ax_y)
            R_sl = np.column_stack([ax_x, ax_y, ax_z])
            sq = np.zeros(4, dtype=np.float64)
            mujoco.mju_mat2Quat(sq, R_sl.reshape(-1))
            sqw, sqx, sqy, sqz = (float(sq[0]), float(sq[1]), float(sq[2]), float(sq[3]))
        slung_body = ET.SubElement(
            torso_body,
            "body",
            name="m4a1_rifle_slung",
            pos=f"{sl_pos[0]:.4f} {sl_pos[1]:.4f} {sl_pos[2]:.4f}",
            quat=f"{sqw:.6f} {sqx:.6f} {sqy:.6f} {sqz:.6f}",
        )
        ET.SubElement(
            slung_body,
            "inertial",
            pos="0.10 0 0.05",
            mass="0.0050",
            diaginertia="0.000020 0.000175 0.000175",
        )
        for part in manifest["parts"]:
            r, g, b, _ = part["rgba"]
            ET.SubElement(
                slung_body,
                "geom",
                name=f"slung_{part['name']}",
                type="mesh",
                mesh=part["name"],
                contype="0",
                conaffinity="0",
                rgba=f"{r:.3f} {g:.3f} {b:.3f} 0.000",
            )
        # Tactical 2-point nylon sling strap flush across chest & right shoulder (visible only when slung)
        ET.SubElement(
            torso_body,
            "geom",
            name="slung_tactical_strap_front",
            type="capsule",
            fromto="0.088 -0.075 0.282 0.086 0.085 0.105",
            size="0.009",
            contype="0",
            conaffinity="0",
            rgba="0.10 0.11 0.10 0.000",
        )
        ET.SubElement(
            torso_body,
            "geom",
            name="slung_tactical_strap_shoulder",
            type="capsule",
            fromto="0.088 -0.075 0.282 -0.105 -0.075 0.275",
            size="0.009",
            contype="0",
            conaffinity="0",
            rgba="0.10 0.11 0.10 0.000",
        )


def _inject_foot_toe_colliders(pelvis_el: ET.Element) -> None:
    """Inject physical toe/instep collision geoms onto both feet without editing thirdparty XML."""
    foot_bodies: dict[str, ET.Element] = {}
    for body in pelvis_el.iter("body"):
        bname = body.attrib.get("name", "")
        if bname in ("left_ankle_roll_link", "right_ankle_roll_link"):
            foot_bodies[bname] = body

    for side in ("left", "right"):
        fbody = foot_bodies.get(f"{side}_ankle_roll_link")
        if fbody is None:
            continue
        # Sits cleanly at the forward toe cap (x in [0.066, 0.138], z in [-0.030, -0.010]) above
        # the sole box and clear of the shin/ankle cylinder during ankle dorsiflexion.
        ET.SubElement(
            fbody,
            "geom",
            name=f"{side}_foot_toe_col",
            type="box",
            pos="0.102 0 -0.020",
            size="0.036 0.028 0.010",
            contype="1",
            conaffinity="1",
            friction="0.9 0.005 0.0001",
            rgba="0 0 0 0",
            density="0",
        )


# ---------------------------------------------------------------------------------------------------------------
# Training-match robot model: stacks opt in with `course_model: train` (or GNDM_COURSE_MODEL=train).
# Every GNDM policy was trained on the mjlab G1 (training/gndm_train/tasks, compiled from the task cfg with
# .agents/tmp/dump_train_robot.py). The GR00T deployment MJCF differs in ways that matter on stairs:
#   * contact: mesh/box collision with friction 0.8 on every link vs mjlab's frictionless (condim 1) capsules and
#     seven 1 cm sole capsules per foot (condim 3, priority 1, friction 0.6; foot friction randomised 0.3-1.2);
#   * joints: uniform armature ~0.01 + damping 0.05 + frictionloss 0.2 vs per-actuator reflected inertia; passive
#     damping/frictionloss only on the legs, randomised 0-0.08 / 0-0.25 (we use the mid-points);
#   * torso/wrist mass and 1-2 cm waist/shoulder frame offsets (GR00T G1 revision) are left: training adds 1.5-4.5 kg
#     to the torso and 0.5-2 kg to the right wrist (rifle payload) and shifts the torso COM +-2.5-3 cm, which covers them.
#   * hip-roll effort 88 N m vs 139 N m (Unitree g1_29dof URDF and the COMBAT training cfg).
# Model fidelity only: the robot still moves only through its own joint torques. The palm/finger boxes and the
# rifle are added after this and keep their own collision (doors, crate, sling).
_TRAIN_ARMATURE = {
    "left_hip_pitch_joint": 0.012,
    "left_hip_roll_joint": 0.02,
    "left_hip_yaw_joint": 0.012,
    "left_knee_joint": 0.02,
    "left_ankle_pitch_joint": 0.01,
    "left_ankle_roll_joint": 0.01,
    "right_hip_pitch_joint": 0.012,
    "right_hip_roll_joint": 0.02,
    "right_hip_yaw_joint": 0.012,
    "right_knee_joint": 0.02,
    "right_ankle_pitch_joint": 0.01,
    "right_ankle_roll_joint": 0.01,
    "waist_yaw_joint": 0.012,
    "waist_roll_joint": 0.01,
    "waist_pitch_joint": 0.01,
    "left_shoulder_pitch_joint": 0.006,
    "left_shoulder_roll_joint": 0.006,
    "left_shoulder_yaw_joint": 0.006,
    "left_elbow_joint": 0.006,
    "left_wrist_roll_joint": 0.004,
    "left_wrist_pitch_joint": 0.003,
    "left_wrist_yaw_joint": 0.003,
    "right_shoulder_pitch_joint": 0.006,
    "right_shoulder_roll_joint": 0.006,
    "right_shoulder_yaw_joint": 0.006,
    "right_elbow_joint": 0.006,
    "right_wrist_roll_joint": 0.004,
    "right_wrist_pitch_joint": 0.003,
    "right_wrist_yaw_joint": 0.003,
}
_LEG_JOINT_KEYS = ("hip_", "knee", "ankle")
_TRAIN_SELF_EXCLUDES = (("pelvis", "left_hip_roll_link"), ("pelvis", "right_hip_roll_link"),
                        ("left_elbow_link", "left_wrist_pitch_link"), ("right_elbow_link", "right_wrist_pitch_link"))
_TRAIN_LEG_FRICTIONLOSS = 0.125  # leg_friction_dr 0-0.25 mid-point
_TRAIN_FOOT_FRICTION = 0.75  # foot_friction DR 0.3-1.2 mid-point (feet have contact priority, so this is the grip)
_TRAIN_LEG_DAMPING = 0.04  # leg_damping_dr 0-0.08 mid-point (the PD kd is added on top, implicitly)
_TRAIN_EFFORT_OVERRIDES = {"left_hip_roll": 139.0, "right_hip_roll": 139.0}  # actuator name -> N m
# (name, body, type, size, pos, quat) of the training collision geoms (mjlab G1, compiled); hand capsules omitted
_TRAIN_COLLISION = (
    ("pelvis_collision", "pelvis", "sphere", "0.07", "0 0 -0.08", "1 0 0 0"),
    ("left_hip_collision", "left_hip_roll_link", "capsule", "0.06 0.04", "0.02 0 -0.04", "1 0 0 0"),
    ("left_thigh_collision", "left_hip_yaw_link", "capsule", "0.055 0.0761577", "-0.03 0 -0.1", "0.979578 0 0.201066 0"),
    ("left_shin_collision", "left_knee_link", "capsule", "0.045 0.075", "0.01 0 -0.075", "1 0 0 0"),
    ("left_linkage_brace_collision", "left_knee_link", "capsule", "0.03 0.04", "0.01 0 -0.24", "1 0 0 0"),
    ("left_foot1_collision", "left_ankle_roll_link", "capsule", "0.01 0.025005", "0.075 -0.0265 -0.025", "0.707107 -0.0141393 0.706965 0"),
    ("left_foot2_collision", "left_ankle_roll_link", "capsule", "0.01 0.0835", "0.0395 -0.018 -0.025", "0.707107 0 -0.707107 0"),
    ("left_foot3_collision", "left_ankle_roll_link", "capsule", "0.01 0.091", "0.039 -0.01 -0.025", "0.707107 0 -0.707107 0"),
    ("left_foot4_collision", "left_ankle_roll_link", "capsule", "0.01 0.093", "0.039 0 -0.025", "0.707107 0 -0.707107 0"),
    ("left_foot5_collision", "left_ankle_roll_link", "capsule", "0.01 0.091", "0.039 0.01 -0.025", "0.707107 0 -0.707107 0"),
    ("left_foot6_collision", "left_ankle_roll_link", "capsule", "0.01 0.0835", "0.0395 0.018 -0.025", "0.707107 0 -0.707107 0"),
    ("left_foot7_collision", "left_ankle_roll_link", "capsule", "0.01 0.025", "0.075 0.026 -0.025", "0.707107 0 0.707107 0"),
    ("right_hip_collision", "right_hip_roll_link", "capsule", "0.06 0.04", "0.02 0 -0.04", "1 0 0 0"),
    ("right_thigh_collision", "right_hip_yaw_link", "capsule", "0.055 0.0761577", "-0.03 0 -0.1", "0.979578 0 0.201066 0"),
    ("right_shin_collision", "right_knee_link", "capsule", "0.045 0.075", "0.01 0 -0.075", "1 0 0 0"),
    ("right_linkage_brace_collision", "right_knee_link", "capsule", "0.03 0.04", "0.01 0 -0.24", "1 0 0 0"),
    ("right_foot1_collision", "right_ankle_roll_link", "capsule", "0.01 0.025", "0.075 -0.026 -0.025", "0.707107 0 0.707107 0"),
    ("right_foot2_collision", "right_ankle_roll_link", "capsule", "0.01 0.0835", "0.0395 -0.018 -0.025", "0.707107 0 -0.707107 0"),
    ("right_foot3_collision", "right_ankle_roll_link", "capsule", "0.01 0.091", "0.039 -0.01 -0.025", "0.707107 0 -0.707107 0"),
    ("right_foot4_collision", "right_ankle_roll_link", "capsule", "0.01 0.093", "0.039 0 -0.025", "0.707107 0 -0.707107 0"),
    ("right_foot5_collision", "right_ankle_roll_link", "capsule", "0.01 0.091", "0.039 0.01 -0.025", "0.707107 0 -0.707107 0"),
    ("right_foot6_collision", "right_ankle_roll_link", "capsule", "0.01 0.0835", "0.0395 0.018 -0.025", "0.707107 0 -0.707107 0"),
    ("right_foot7_collision", "right_ankle_roll_link", "capsule", "0.01 0.025", "0.075 0.026 -0.025", "0.707107 0 0.707107 0"),
    ("torso_collision", "torso_link", "capsule", "0.09 0.06", "0.01 0 0.14", "6.12323e-17 1 0 0"),
    ("head_collision", "torso_link", "sphere", "0.06", "0 0 0.43", "1 0 0 0"),
    ("left_shoulder_yaw_collision", "left_shoulder_yaw_link", "capsule", "0.035 0.065", "0 0 -0.015", "6.12323e-17 1 0 0"),
    ("left_elbow_yaw_collision", "left_elbow_link", "capsule", "0.035 0.045", "0.035 0 -0.01", "0.707107 0 -0.707107 0"),
    ("left_wrist_collision", "left_wrist_pitch_link", "capsule", "0.035 0.035", "0.025 0 0", "0.707107 0 -0.707107 0"),
    ("right_shoulder_yaw_collision", "right_shoulder_yaw_link", "capsule", "0.035 0.065", "0 0 -0.015", "6.12323e-17 1 0 0"),
    ("right_elbow_yaw_collision", "right_elbow_link", "capsule", "0.035 0.045", "0.035 0 -0.01", "0.707107 0 -0.707107 0"),
    ("right_wrist_collision", "right_wrist_pitch_link", "capsule", "0.035 0.035", "0.025 0 0", "0.707107 0 -0.707107 0"),
)


def course_model_mode() -> str:
    # default legacy: stacks opt in with `course_model: train` (run_training_complex exports it); old configs were
    # tuned on the GR00T model and keep it
    return os.environ.get("GNDM_COURSE_MODEL", "legacy").strip().lower()


def _tm(part: str) -> bool:
    """Is training-model part ('joints', 'collision', 'effort') on? GNDM_COURSE_MODEL = train (all) | legacy (none)
    | a comma list of parts (diagnostics)."""
    mode = course_model_mode()
    return mode == "train" or (mode != "legacy" and part in {x.strip() for x in mode.split(",")})


def _apply_training_model(pelvis_el: ET.Element) -> None:
    """Switch the G1 subtree to the mjlab training model: joints, and robot collision geometry."""
    bodies = {b.attrib.get("name", ""): b for b in pelvis_el.iter("body")}
    bodies[pelvis_el.attrib.get("name", "pelvis")] = pelvis_el
    for j in pelvis_el.iter("joint") if _tm("joints") else ():
        n = j.attrib.get("name", "")
        if n in _TRAIN_ARMATURE:
            j.set("armature", f"{_TRAIN_ARMATURE[n]:.6g}")
            leg = any(k in n for k in _LEG_JOINT_KEYS)
            j.set("damping", f"{_TRAIN_LEG_DAMPING:g}" if leg else "0")
            j.set("frictionloss", f"{_TRAIN_LEG_FRICTIONLOSS:g}" if leg else "0")
    if not _tm("collision"):
        return
    for g in pelvis_el.iter("geom"):  # GR00T meshes/boxes stay as visuals only
        g.set("contype", "0")
        g.set("conaffinity", "0")
    for name, body, gtype, size, pos, quat in _TRAIN_COLLISION:
        b = bodies.get(body)
        if b is None:
            raise RuntimeError(f"training collision geom {name}: body {body} not in the G1 model")
        foot = "_foot" in name
        ET.SubElement(b, "geom", name=name, type=gtype, size=size, pos=pos, quat=quat, contype="1", conaffinity="1",
                      condim="3" if foot else "1", priority="1" if foot else "0",
                      friction=f"{_TRAIN_FOOT_FRICTION:g} 0.005 0.0001" if foot else "1 0.005 0.0001", density="0", group="3",
                      rgba="0.9 0.2 0.2 0")


def _apply_training_efforts(actuator_el: ET.Element | None) -> None:
    if actuator_el is None:
        return
    for a in actuator_el:
        lim = _TRAIN_EFFORT_OVERRIDES.get(a.attrib.get("name", ""))
        if lim is not None:
            a.set("ctrlrange", f"{-lim:g} {lim:g}")


def compose_g1_arena_xml(
    arena_xml_path: Path,
    spawn_xyz: tuple[float, float, float],
    spawn_yaw: float,
    out_xml_path: Path,
    *,
    with_rifle: bool = False,
    pose_yaml_path: Path = DEFAULT_POSE_YAML,
    rifle_mass: float | None = None,
    foregrip_lock: bool | None = None,
    rifle_cfg: dict[str, Any] | None = None,
    rifle_collision: bool = False,
) -> Path:
    """Merge the paintball arena MJCF and G1 robot MJCF into a standalone XML file.

    rifle_collision: add the M4A1 capsule collision proxies (`sim/rifle_collision.py`) to the in-hand rifle (active)
    and the slung rifle (inactive until slung), excluded against every robot body.
    """
    cfg = rifle_cfg if rifle_cfg is not None else load_rifle_config()
    eff_mass = float(cfg["physics"]["mass_kg"]) if rifle_mass is None else float(rifle_mass)
    hw_cfg = cfg["physics"]["handguard_weld"]
    eff_lock = bool(hw_cfg["enabled"]) if foregrip_lock is None else bool(foregrip_lock)
    solref = hw_cfg.get("solref", [0.018, 1.0])
    solimp = hw_cfg.get("solimp", [0.92, 0.97, 0.004])

    arena_tree = ET.parse(arena_xml_path)
    arena_root = arena_tree.getroot()

    g1_tree = ET.parse(G1_ROBOT_XML)
    g1_root = g1_tree.getroot()

    suffix = "_rifle" if with_rifle else ""
    merged = ET.Element("mujoco", model=f"g1_{arena_xml_path.stem}{suffix}")

    # Single unified compiler block with absolute meshdir so G1 STL meshes resolve anywhere
    ET.SubElement(
        merged,
        "compiler",
        angle="radian",
        coordinate="local",
        meshdir=str(G1_MESH_DIR),
    )

    # Copy option / statistic / visual from arena (keep arena shadows & sky)
    for tag in ("option", "statistic", "visual"):
        elem = arena_root.find(tag)
        if elem is not None:
            merged.append(elem)

    # Render laser rangefinder beam in red (distinct from yellow ballistic bullet trails)
    vis_el = merged.find("visual")
    if vis_el is None:
        vis_el = ET.SubElement(merged, "visual")
    rgba_el = vis_el.find("rgba")
    if rgba_el is None:
        rgba_el = ET.SubElement(vis_el, "rgba")
    rgba_el.set("rangefinder", "0.98 0.12 0.12 0.85")

    # Merge <default> blocks: arena ground defaults + G1 motor classes
    default_el = ET.SubElement(merged, "default")
    arena_def = arena_root.find("default")
    if arena_def is not None:
        for child in arena_def:
            default_el.append(child)
    g1_def = g1_root.find("default")
    if g1_def is not None:
        for child in g1_def:
            default_el.append(child)

    # Merge <asset> blocks; resolve relative heightfield paths to absolute paths
    asset_el = ET.SubElement(merged, "asset")
    arena_asset = arena_root.find("asset")
    if arena_asset is not None:
        for child in arena_asset:
            if child.tag == "hfield" and "file" in child.attrib:
                hf_path = (arena_xml_path.parent / child.attrib["file"]).resolve()
                child.attrib["file"] = str(hf_path)
            asset_el.append(child)
    g1_asset = g1_root.find("asset")
    if g1_asset is not None:
        for child in g1_asset:
            asset_el.append(child)

    # Merge <worldbody>: static arena geoms/lights/sites -> G1 robot (always qpos[0:7]!) ->
    # dynamic arena bodies (hinged doors, movable props) appended AFTER G1 so G1's freejoint
    # and 0..42 joint indices stay bit-for-bit identical for GEAR-SONIC & RL policies!
    world_el = ET.SubElement(merged, "worldbody")
    arena_dynamic_bodies: list[ET.Element] = []
    arena_world = arena_root.find("worldbody")
    if arena_world is not None:
        for child in arena_world:
            if child.tag == "body":
                arena_dynamic_bodies.append(child)
            else:
                world_el.append(child)

    pelvis_el: ET.Element | None = None
    g1_world = g1_root.find("worldbody")
    if g1_world is not None:
        sx, sy, sz = spawn_xyz
        qw = float(np.cos(spawn_yaw * 0.5))
        qz = float(np.sin(spawn_yaw * 0.5))
        for child in g1_world:
            if child.tag == "body" and child.attrib.get("name") == "pelvis":
                child.attrib["pos"] = f"{sx:.4f} {sy:.4f} {sz:.4f}"
                child.attrib["quat"] = f"{qw:.6f} 0 0 {qz:.6f}"
                pelvis_el = child
            world_el.append(child)

    for dyn_body in arena_dynamic_bodies:
        world_el.append(dyn_body)

    if pelvis_el is not None:
        if course_model_mode() != "legacy":
            _apply_training_model(pelvis_el)
        # toe caps (kick contact on doors): 5 mm above the sole, so they never touch flat ground
        _inject_foot_toe_colliders(pelvis_el)

    if with_rifle:
        if pelvis_el is None:
            raise RuntimeError("Could not find `pelvis` body in G1 robot XML")
        _attach_rifle_and_inspire_hands(asset_el, pelvis_el, pose_yaml_path, eff_mass, cfg)

    ET.SubElement(
        world_el,
        "site",
        name="com_marker",
        pos=f"{spawn_xyz[0] + 0.1:.4f} {spawn_xyz[1]:.4f} {spawn_xyz[2]:.4f}",
        size="0.05",
        rgba="1 0 0 0" if with_rifle else "1 0 0 1",
        type="sphere",
    )

    # Copy G1 actuators, sensors, contact, equality, tendons (if any)
    for tag in ("contact", "equality", "tendon", "actuator", "sensor"):
        for src in (arena_root, g1_root):
            elem = src.find(tag)
            if elem is not None:
                merged.append(elem)
    if _tm("collision"):
        for act_el in merged.findall("actuator"):
            _apply_training_efforts(act_el)
    if with_rifle:
        # gun laser rangefinder (fire-control prep): distance along the bore from the top-rail mount, -1 = no return
        sens_el = merged.find("sensor")
        if sens_el is None:
            sens_el = ET.SubElement(merged, "sensor")
        ET.SubElement(sens_el, "rangefinder", name="fc_laser_range", site="fc_rangefinder_site")

    # Prevent foot toe colliders from self-colliding against the shin cylinder during deep ankle dorsiflexion.
    contact_el = merged.find("contact")
    if contact_el is None:
        contact_el = ET.SubElement(merged, "contact")
    if with_rifle and rifle_collision:
        from sim.rifle_collision import xml_proxy_geoms

        pelvis_el = next((b for b in merged.iter("body") if b.get("name") == "pelvis"), None)
        robot_names = [b.get("name") for b in pelvis_el.iter("body")] if pelvis_el is not None else []
        for rname, slung in (("m4a1_rifle", False), ("m4a1_rifle_slung", True)):
            rb = next((b for b in merged.iter("body") if b.get("name") == rname), None)
            if rb is None:
                continue
            for attrs in xml_proxy_geoms(slung=slung, active=not slung):
                ET.SubElement(rb, "geom", **attrs)
            for other in robot_names:
                if other and other != rname:
                    ET.SubElement(contact_el, "exclude", body1=rname, body2=other)
    if _tm("effort"):
        # the mjlab G1's own self-contact excludes: without them the pelvis sphere presses on both hip capsules and
        # each elbow capsule overlaps its wrist (2 cm) all the time -- a constant internal shove training never had
        for b1, b2 in _TRAIN_SELF_EXCLUDES:
            ET.SubElement(contact_el, "exclude", body1=b1, body2=b2)
    for side in ("left", "right"):
        ET.SubElement(
            contact_el,
            "exclude",
            body1=f"{side}_knee_link",
            body2=f"{side}_ankle_roll_link",
        )

    # Compliant bimanual C-clamp weld: couples both 3D position AND C-clamp orientation
    # of the left 5-finger Inspire hand directly onto the M4A1 quad-rail handguard.
    if with_rifle and eff_lock:
        eq_el = merged.find("equality")
        if eq_el is None:
            eq_el = ET.SubElement(merged, "equality")
        ET.SubElement(
            eq_el,
            "weld",
            name="left_hand_handguard",
            site1="left_palm_site",
            site2="rifle_handguard_grasp_site",
            solref=f"{float(solref[0]):.4f} {float(solref[1]):.4f}",
            solimp=f"{float(solimp[0]):.4f} {float(solimp[1]):.4f} {float(solimp[2]):.4f}",
        )

    out_xml_path.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(merged).write(out_xml_path, encoding="utf-8", xml_declaration=True)
    return out_xml_path


_CHANNEL_INITIALIZED = False


def _resolve_spawn(
    scene_key: str,
    arena_xml: Path,
    spawn: str,
) -> tuple[float, float, float, float]:
    presets = SPAWN_PRESETS.get(scene_key, {})
    if spawn in presets:
        return presets[spawn]
    if spawn in ("start", "wp_start"):
        tree = ET.parse(arena_xml)
        for site in tree.getroot().iter("site"):
            if site.attrib.get("name") == "wp_start":
                vals = [float(v) for v in site.attrib.get("pos", "0 0 0").split()]
                floor_z = max(0.0, vals[2] - 0.85) if len(vals) >= 3 and vals[2] > 0.5 else (vals[2] if len(vals) >= 3 else 0.0)
                return (vals[0], vals[1], floor_z, 0.0)
    # Generic map spawn sites: <site name="spawn_<name>" pos="x y floor_z" euler="0 0 yaw"/>
    for site in ET.parse(arena_xml).getroot().iter("site"):
        if site.attrib.get("name") == f"spawn_{spawn}":
            sx_, sy_, sz_ = (float(v) for v in site.attrib.get("pos", "0 0 0").split()[:3])
            syaw_ = float(site.attrib.get("euler", "0 0 0").split()[2])
            return (sx_, sy_, sz_, syaw_)
    if presets:
        raise ValueError(f"Unknown spawn '{spawn}' for '{scene_key}'. Choose from: {', '.join(presets)}")
    return (0.0, 0.0, 0.0, 0.0)


def create_paintball_runtime(
    *,
    scene: str = "flat",
    spawn: str = "red",
    spawn_override: tuple[float, float, float, float] | None = None,
    no_band: bool = False,
    with_rifle: bool = True,
    rifle_config: Path = DEFAULT_RIFLE_CONFIG_YAML,
    pose_path_override: Path | None = None,
    rifle_mass: float | None = None,
    no_foregrip_lock: bool = False,
    stair_config: Path = REPO_ROOT / "sim" / "configs" / "stair_policy_config.yaml",
    headless: bool = False,
    classic_viewer: bool = False,
    camera: str = "third-person",
    cam_dist: float = 2.65,
    enable_telemetry: bool = False,
    rifle_collision: bool = False,
    enable_fcs: bool = False,
) -> dict[str, Any]:
    """Build and wire the unified MuJoCo simulation + policy/offhand/telemetry runtime."""
    global _CHANNEL_INITIALIZED

    if scene in ("two-level", "two_level"):
        scene_key = "two-level"
    elif scene in ("course", "combat_obstacle_course"):
        scene_key = "course"
    elif scene in ("ops-compound", "ops_compound"):
        scene_key = "ops-compound"
    elif scene in ("training-complex", "training_complex"):
        scene_key = "training-complex"
    else:
        scene_key = "flat"

    arena_xml = SCENE_FILES[scene_key]
    if not arena_xml.exists():
        raise FileNotFoundError(f"Arena XML not found: {arena_xml}. Run `just generate-scenes` first.")

    if spawn_override is not None:
        sx, sy, floor_z, syaw = spawn_override
    else:
        sx, sy, floor_z, syaw = _resolve_spawn(scene_key, arena_xml, spawn)
    pelvis_z = floor_z + 0.90

    rifle_cfg = load_rifle_config(rifle_config)
    pose_path = resolve_repo_path(pose_path_override if pose_path_override is not None else rifle_cfg["pose_yaml"])
    eff_mass = float(rifle_cfg["physics"]["mass_kg"]) if rifle_mass is None else float(rifle_mass)
    eff_lock = False if no_foregrip_lock else bool(rifle_cfg["physics"]["handguard_weld"]["enabled"])

    tag = "_rifle" if with_rifle else ""
    tmp_xml = Path(tempfile.gettempdir()) / f"gndm_g1_{scene_key}_{spawn}{tag}.xml"
    compose_g1_arena_xml(
        arena_xml,
        (sx, sy, pelvis_z),
        syaw,
        tmp_xml,
        with_rifle=with_rifle,
        pose_yaml_path=pose_path,
        rifle_mass=eff_mass,
        foregrip_lock=eff_lock,
        rifle_cfg=rifle_cfg,
        rifle_collision=rifle_collision,
    )

    sim_cfg = SimLoopConfig()
    wbc_config = sim_cfg.load_wbc_yaml()
    wbc_config["ENV_NAME"] = sim_cfg.env_name
    wbc_config["ROBOT_SCENE"] = str(tmp_xml)

    if not _CHANNEL_INITIALIZED:
        init_channel(config=wbc_config)
        _CHANNEL_INITIALIZED = True
    _ = instantiate_g1_robot_model()

    use_gameplay_viewer = with_rifle and (not headless) and (not classic_viewer)

    sim = SimulatorFactory.create_simulator(
        config=wbc_config,
        env_name=sim_cfg.env_name,
        onscreen=(not headless) and (not use_gameplay_viewer),
        offscreen=False,
        enable_image_publish=False,
    )

    sim_env = getattr(sim, "sim_env", None)

    # Anchor the elastic band at our paintball spawn position AND target yaw so
    # it holds G1 steadily at any spawn orientation without snapping back to (0, 0, yaw=0).
    band = getattr(sim_env, "elastic_band", None)
    if band is not None:
        from scipy.spatial.transform import Rotation

        band.point = np.array([sx, sy, pelvis_z], dtype=float)
        target_rot_inv = Rotation.from_euler("z", syaw).inv()

        def _anchored_advance(pose):
            pos = pose[0:3]
            quat = pose[3:7]
            lin_vel = pose[7:10]
            ang_vel = pose[10:13]
            dx = band.point - pos
            f = band.kp_pos * (dx + np.array([0.0, 0.0, band.length])) + band.kd_pos * (-lin_vel)
            rot = Rotation.from_quat([quat[1], quat[2], quat[3], quat[0]])
            rel_rotvec = (rot * target_rot_inv).as_rotvec()
            torque = -band.kp_ang * rel_rotvec - band.kd_ang * ang_vel
            return np.concatenate([f, torque])

        band.Advance = _anchored_advance
        if no_band:
            band.enable = False
            if sim_env is not None:
                sim_env.mj_data.xfrc_applied[:] = 0.0
                sim_env.mj_data.qfrc_applied[:] = 0.0

    # Configure smooth third-person over-the-shoulder follow camera (toggle with 'v' in classic viewer)
    viewer = getattr(sim_env, "viewer", None)
    if sim_env is not None and viewer is not None:
        tpv_state = {
            "enabled": camera == "third-person",
            "yaw": float(syaw),
            "pitch": 0.0,
            "lookat": np.array([sx, sy, pelvis_z + 0.25], dtype=float),
            "pelvis_id": mujoco.mj_name2id(sim_env.mj_model, mujoco.mjtObj.mjOBJ_BODY, "pelvis"),
            "torso_id": mujoco.mj_name2id(sim_env.mj_model, mujoco.mjtObj.mjOBJ_BODY, "torso_link"),
        }

        def _apply_tpv(instant: bool = False) -> None:
            if not tpv_state["enabled"]:
                return
            d = sim_env.mj_data
            pid = tpv_state["pelvis_id"]
            tid = tpv_state["torso_id"]
            p = d.xpos[pid]
            R = d.xmat[pid].reshape(3, 3)
            raw_yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
            R_t = d.xmat[tid].reshape(3, 3) if tid >= 0 else R
            raw_pitch = math.asin(float(np.clip(-R_t[2, 0], -0.8, 0.8)))

            if instant:
                tpv_state["yaw"] = raw_yaw
                tpv_state["pitch"] = raw_pitch
            else:
                diff = math.atan2(
                    math.sin(raw_yaw - tpv_state["yaw"]),
                    math.cos(raw_yaw - tpv_state["yaw"]),
                )
                tpv_state["yaw"] += 0.14 * diff
                tpv_state["pitch"] += 0.14 * (raw_pitch - tpv_state["pitch"])

            cy = tpv_state["yaw"]
            fwd = np.array([math.cos(cy), math.sin(cy), 0.0], dtype=float)
            right = np.array([math.sin(cy), -math.cos(cy), 0.0], dtype=float)
            target_lookat = p + fwd * 0.55 + right * 0.22 + np.array([0.0, 0.0, 0.25], dtype=float)

            if instant:
                tpv_state["lookat"] = target_lookat
            else:
                tpv_state["lookat"] = 0.78 * tpv_state["lookat"] + 0.22 * target_lookat

            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            viewer.cam.lookat[:] = tpv_state["lookat"]
            viewer.cam.azimuth = math.degrees(cy)
            viewer.cam.elevation = float(np.clip(-15.0 + 0.55 * math.degrees(tpv_state["pitch"]), -35.0, 15.0))

        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        viewer.cam.elevation = -15.0
        viewer.cam.distance = float(cam_dist)
        _apply_tpv(instant=True)

        orig_update_viewer = sim_env.update_viewer

        def _tpv_update_viewer() -> None:
            _apply_tpv(instant=False)
            orig_update_viewer()

        def _tpv_toggle_camera() -> None:
            tpv_state["enabled"] = not tpv_state["enabled"]
            if tpv_state["enabled"]:
                viewer.cam.elevation = -15.0
                _apply_tpv(instant=True)
                print("[Camera] Third-person follow ON (press 'v' for free orbit)", flush=True)
            else:
                viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
                print("[Camera] Free orbit ON (press 'v' for third-person follow)", flush=True)

        sim_env.update_viewer = _tpv_update_viewer
        sim_env.update_viewer_camera = _tpv_toggle_camera

    stair_router = None
    offhand = None
    bullets = None
    lidar_3d = None
    telemetry = None

    if sim_env is not None and (with_rifle or enable_telemetry):
        from sim.telemetry import PhysicsTelemetryRecorder

        if enable_telemetry:
            telemetry = PhysicsTelemetryRecorder(sim_env.mj_model)

    if sim_env is not None and with_rifle:
        runner_dir = str(Path(__file__).resolve().parent)
        if runner_dir not in sys.path:
            sys.path.insert(0, runner_dir)
        from gameplay_viewer import BulletSystem
        from policies.offhand_manipulator import OffhandManipulator
        from policies.stair_policy_router import StairPolicyRouter
        from sim.sensors.lidar_3d import Lidar3DSensor

        stair_router = StairPolicyRouter(
            sim_env.mj_model,
            config_path=stair_config,
            rifle_pose_path=pose_path,
        )
        offhand = OffhandManipulator(sim_env.mj_model)
        if not use_gameplay_viewer:
            stair_router.attach_offhand_manipulator(offhand)

        lidar_3d = Lidar3DSensor(sim_env.mj_model)
        if lidar_3d.available and (not headless):
            stair_router.attach_lidar_sensor(lidar_3d)

        bullets = BulletSystem(sim_env.mj_model, rifle_cfg)

        orig_compute_body_torques = sim_env.compute_body_torques
        router_dt = float(sim_env.mj_model.opt.timestep)

        if stair_router.mj_model is not sim_env.mj_model:
            raise RuntimeError("StairPolicyRouter must be built on the simulated model (it writes the implicit PD damping)")

        teleop_fcs = None
        if enable_fcs and with_rifle:
            from sim.fire_control.stabilized_fcs import HighRateStabilizedFCS
            stair_router.upper_gravity_comp = True
            # Disable router's secondary 50 Hz shoulder-gyro loop so it never fights the 200/500 Hz FCS
            stair_router.stabilize_rifle_gyro = False
            weapon_id = str(rifle_cfg.get("name") or Path(rifle_config_path).stem)
            exec_cfg = rifle_cfg.get("executive") or {}
            teleop_fcs = HighRateStabilizedFCS(
                sim_env.mj_model,
                muzzle_vel=float(rifle_cfg["firing"]["muzzle_velocity_mps"]),
                aim_yaw_bias=float(exec_cfg.get("aim_yaw_bias", -0.22)),
                aim_pitch_bias=float(exec_cfg.get("aim_pitch_bias", 0.0)),
                weapon_id=weapon_id,
            )
            print(
                f"[run_paintball_sim] Stabilized FCS enabled for {weapon_id} "
                f"(kp={teleop_fcs.kp_inner:.2f}, kd={teleop_fcs.kd_inner:.3f}, dt={router_dt:.4f}s, upper_gravity_comp=True)",
                flush=True,
            )

        def _routed_compute_body_torques() -> np.ndarray:
            if teleop_fcs is not None:
                if (not stair_router.is_general_mode) and (not stair_router.rifle_slung) and (not getattr(stair_router, "is_getup_mode", False)):
                    d_now = sim_env.mj_data
                    R_pel = d_now.xmat[stair_router._pelvis_id].reshape(3, 3)
                    pel_yaw = math.atan2(float(R_pel[1, 0]), float(R_pel[0, 0]))
                    des_yaw_w = pel_yaw + float(stair_router._aim_yaw)
                    des_pit_w = -float(stair_router._aim_pitch)
                    delta_17, _ = teleop_fcs.step_teleop_direction(d_now, des_yaw_w, des_pit_w, router_dt)
                    stair_router.fcs_upper_delta_17 = delta_17
                else:
                    stair_router.fcs_upper_delta_17 = None
            # the router also writes the motor's -kd*dq as joint damping (implicit PD, see StairPolicyRouter)
            return stair_router.blend_torques(sim_env.mj_data, orig_compute_body_torques(), router_dt)

        sim_env.compute_body_torques = _routed_compute_body_torques

        # GEAR-SONIC's sim_step calls check_fall() after every mj_step and *resets the whole simulation* when the
        # pelvis is below 0.2 m (world z): a robot lying on the ground floor was teleported back to the spawn, which
        # looked like a physics divergence (time -> 0). GNDM handles falls itself (fall detection + GET-UP skill), so
        # keep the flag but never reset.
        def _check_fall_no_reset() -> None:
            sim_env.fall = bool(sim_env.mj_data.qpos[2] < 0.2)

        sim_env.check_fall = _check_fall_no_reset

    # GEAR-SONIC clips torques to its own effort list (hip roll 88 N m) before writing ctrl: raise it to the training /
    # URDF value too, or the ctrlrange override would never be reached.
    if _tm("effort"):
        lim = np.asarray(sim_env.torque_limit, dtype=np.float64).copy()
        for aname, val in _TRAIN_EFFORT_OVERRIDES.items():
            jid = mujoco.mj_name2id(sim_env.mj_model, mujoco.mjtObj.mjOBJ_JOINT, f"{aname}_joint")
            idx = int(sim_env.mj_model.jnt_dofadr[jid]) - 6  # body motors are ordered like the body dofs after the free joint
            if jid < 0 or not (0 <= idx < len(lim)) or abs(lim[idx] - 88.0) > 1e-6:
                raise RuntimeError(f"torque_limit layout unexpected for {aname}: idx={idx}")
            lim[idx] = val
        sim_env.torque_limit = lim

    # Unified sim_step wrapper: zero external xfrc_applied / qfrc_applied!
    # In headless mode, advances BulletSystem & 30 Hz CPU LiDAR; always feeds telemetry if enabled.
    if sim_env is not None and (telemetry is not None or (with_rifle and not use_gameplay_viewer)):
        orig_sim_step = sim_env.sim_step
        sim_dt = float(sim_env.mj_model.opt.timestep)
        step_counter = {"n": 0}
        lidar_stride = max(1, int(round((1.0 / 30.0) / max(sim_dt, 1e-4))))

        def _unified_sim_step() -> None:
            orig_sim_step()
            step_counter["n"] += 1
            if (not use_gameplay_viewer) and bullets is not None:
                bullets.step(sim_env.mj_data, sim_dt)
            if (
                (not use_gameplay_viewer)
                and lidar_3d is not None
                and lidar_3d.available
                and (step_counter["n"] % lidar_stride == 0)
            ):
                lidar_3d.scan(sim_env.mj_data)
            if telemetry is not None:
                telemetry.record_step(sim_env.mj_data, sim_dt)
                if bullets is not None:
                    telemetry.shots_fired = bullets.shots_fired
                    telemetry.bullet_impacts = bullets.hits
                    telemetry.targets_hit = int(getattr(bullets, "target_hits", 0))
                    telemetry.target_hit_names = list(getattr(bullets, "target_hit_names", []))

        sim_env.sim_step = _unified_sim_step

    # Destructibles (maps with `dst_*` bodies/geoms): structure release only, zero applied forces.
    destruction = None
    if sim_env is not None:
        from sim.destructibles import DestructionSystem

        destruction = DestructionSystem.from_model(sim_env.mj_model)
        if destruction is not None:
            if bullets is not None:
                bullets.hit_callbacks.append(destruction.register_bullet_hit)
                bullets.ray_geomgroup = DestructionSystem.ray_geomgroup()
            levo_prev_step = sim_env.sim_step
            levo_dt = float(sim_env.mj_model.opt.timestep)

            def _destruction_sim_step() -> None:
                levo_prev_step()
                destruction.step(sim_env.mj_data, levo_dt)

            sim_env.sim_step = _destruction_sim_step
            print(f"[DESTRUCTIBLES] {len(destruction.items)} destructibles armed "
                  f"(groups: {', '.join(sorted(destruction.groups)) or 'none'})")

    return {
        "destruction": destruction,
        "sim": sim,
        "sim_env": sim_env,
        "sim_cfg": sim_cfg,
        "arena_xml": arena_xml,
        "scene_key": scene_key,
        "spawn_xyz": (sx, sy, pelvis_z),
        "floor_z": floor_z,
        "spawn_yaw": syaw,
        "rifle_cfg": rifle_cfg,
        "pose_path": pose_path,
        "eff_mass": eff_mass,
        "use_gameplay_viewer": use_gameplay_viewer,
        "stair_router": stair_router,
        "offhand": offhand,
        "bullets": bullets,
        "lidar_3d": lidar_3d,
        "telemetry": telemetry,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GR00T GEAR-SONIC MuJoCo simulator in a paintball arena.")
    parser.add_argument(
        "--scene",
        default="flat",
        choices=["flat", "two-level", "two_level", "course", "combat_obstacle_course", "ops-compound", "ops_compound",
                 "training-complex", "training_complex"],
        help="Which paintball arena to load (default: flat)",
    )
    parser.add_argument(
        "--spawn",
        default="red",
        help="Spawn preset (flat: red/blue/center/open; two-level: red/blue/center/stairs/ramp/upper; course: start)",
    )
    parser.add_argument(
        "--no-band",
        action="store_true",
        help="Start with the virtual support elastic band disabled (robot stands directly on ground)",
    )
    parser.add_argument(
        "--rifle",
        action="store_true",
        help="Equip G1 with posed 5-finger Inspire hands and welded M4A1 rifle",
    )
    parser.add_argument(
        "--rifle-config",
        type=Path,
        default=DEFAULT_RIFLE_CONFIG_YAML,
        help="Path to rifle properties YAML (default: sim/configs/rifle_config.yaml)",
    )
    parser.add_argument(
        "--pose",
        type=Path,
        default=None,
        help="Override rifle stance YAML path (defaults to `pose_yaml` in rifle_config.yaml)",
    )
    parser.add_argument(
        "--rifle-mass",
        type=float,
        default=None,
        help="Override simulated mass of welded M4A1 rifle in kg (defaults to rifle_config.yaml)",
    )
    parser.add_argument(
        "--no-foregrip-lock",
        action="store_true",
        help="Disable compliant left-hand-to-handguard MuJoCo weld constraint",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run MuJoCo physics loop without opening a GUI window (for testing/training)",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=0,
        help="If > 0 in --headless mode, run exact N physics steps and exit cleanly",
    )
    parser.add_argument(
        "--mover-seed",
        type=int,
        default=None,
        help="Training Complex: randomise moving-target phase/amplitude/speed with this seed (initial slider state only)",
    )
    parser.add_argument(
        "--telemetry-out",
        type=Path,
        default=None,
        help="Optional JSON path to write PhysicsTelemetryRecorder summary",
    )
    parser.add_argument(
        "--camera",
        default="third-person",
        choices=["third-person", "free"],
        help="Viewer camera mode (default: third-person over-the-shoulder follow; press 'v' to toggle)",
    )
    parser.add_argument(
        "--cam-dist",
        type=float,
        default=2.65,
        help="Initial third-person camera distance in meters (default: 2.65)",
    )
    parser.add_argument(
        "--fullscreen",
        action="store_true",
        help="Start the GLFW gameplay viewport in borderless fullscreen (toggle anytime with F11)",
    )
    parser.add_argument(
        "--classic-viewer",
        action="store_true",
        help="Use MuJoCo's built-in Simulate viewer instead of the fullscreen-ready GLFW gameplay viewport",
    )
    parser.add_argument(
        "--input-port",
        type=int,
        default=5557,
        help="Localhost UDP port for forwarding gameplay window WASD/Shift/Mouse input (default: 5557)",
    )
    parser.add_argument(
        "--stair-config",
        type=Path,
        default=REPO_ROOT / "sim" / "configs" / "stair_policy_config.yaml",
        help="Path to stair policy router YAML (default: sim/configs/stair_policy_config.yaml)",
    )
    parser.add_argument(
        "--no-rgbd",
        action="store_true",
        help="Disable head RGB-D depth sensor & PiP overlay in gameplay window",
    )
    parser.add_argument(
        "--fcs",
        action="store_true",
        help="Enable 500 Hz cascaded gyro-stabilized FCS + arm gravity compensation for teleop aiming",
    )
    args = parser.parse_args()

    enable_tel = (args.telemetry_out is not None) or (args.headless and args.max_steps > 0)
    rt = create_paintball_runtime(
        scene=args.scene,
        spawn=args.spawn,
        no_band=args.no_band,
        with_rifle=args.rifle,
        rifle_config=args.rifle_config,
        pose_path_override=args.pose,
        rifle_mass=args.rifle_mass,
        no_foregrip_lock=args.no_foregrip_lock,
        stair_config=args.stair_config,
        headless=args.headless,
        classic_viewer=args.classic_viewer,
        camera=args.camera,
        cam_dist=args.cam_dist,
        enable_telemetry=enable_tel,
        enable_fcs=args.fcs,
    )

    sim = rt["sim"]
    sim_env = rt["sim_env"]
    sim_cfg = rt["sim_cfg"]
    arena_xml = rt["arena_xml"]
    sx, sy, pelvis_z = rt["spawn_xyz"]
    floor_z = rt["floor_z"]
    syaw = rt["spawn_yaw"]
    rifle_cfg = rt["rifle_cfg"]
    pose_path = rt["pose_path"]
    eff_mass = rt["eff_mass"]
    use_gameplay_viewer = rt["use_gameplay_viewer"]
    stair_router = rt["stair_router"]
    offhand = rt["offhand"]
    bullets = rt["bullets"]
    lidar_3d = rt["lidar_3d"]
    telemetry = rt["telemetry"]

    if args.mover_seed is not None and sim_env is not None:
        from sim.training_complex_movers import randomize_moving_targets

        for rec in randomize_moving_targets(sim_env.mj_model, sim_env.mj_data, seed=args.mover_seed):
            print(f"[MOVERS] {rec['joint']}: amp={rec['amp_m']:.2f} m peak={rec['peak_speed_mps']:.2f} m/s "
                  f"T={rec['period_s']:.1f} s phase={rec['phase_rad']:.2f}")
        mujoco.mj_forward(sim_env.mj_model, sim_env.mj_data)

    print("=" * 68)
    print(" GNDM Paintball Arena + GR00T GEAR-SONIC MuJoCo Simulator")
    print(f"   Scene : {arena_xml.name}")
    print(f"   Spawn : {args.spawn} -> pos=({sx:.2f}, {sy:.2f}, z={floor_z:.2f}) yaw={np.rad2deg(syaw):.0f} deg")
    if args.rifle:
        print(
            f"   Loadout: {rifle_cfg['name']} (C-clamp) + 5-finger Inspire hands "
            f"(cfg={args.rifle_config.name}, pose={pose_path.name}, mass={eff_mass:.2f} kg)"
        )
        if use_gameplay_viewer:
            print("   Viewer : Fullscreen-ready GLFW Gameplay Window (ZERO MuJoCo rendering hotkeys!)")
            print("           - Click window (or press M) to lock FPS Mouse Aim, Esc to unlock, F11 Fullscreen")
            print("           - Press `]` to start policy, `9` to drop G1, then drive directly in the window:")
            print("             WASD move/strafe | Shift sprint | Mouse/Q,E aim | C/Space crouch | K kneel")
        elif args.headless:
            print("   Mode   : Headless Unified Policy + Physical Manipulation + Telemetry")
        else:
            print("   Next  : In Pane 2 run `just paintball-rifle-control`")
            print("           1. Press `]` in Pane 2 to enable policy + rifle hold")
            print("           2. Click MuJoCo viewer & press `9` to drop G1 to ground")
            print("           3. Back in Pane 2: WASD to move/strafe, Shift sprint, Q/E turn, C crouch, K kneel!")
    else:
        print("   Next  : In Pane 2 run `just paintball-control` (Arrow Keys!)")
        print("           1. Press `]` in Pane 2 to enable policy")
        print("           2. Click MuJoCo viewer & press `9` to drop G1 to ground")
        print("           3. Back in Pane 2, press `Enter` (Planner Mode), `2` (Walk), then Arrow Keys!")
    print("=" * 68, flush=True)

    if use_gameplay_viewer:
        runner_dir = str(Path(__file__).resolve().parent)
        if runner_dir not in sys.path:
            sys.path.insert(0, runner_dir)
        from gameplay_viewer import run_gameplay_viewer

        # Start MuJoCo physics loop in background thread; run clean GLFW gameplay window on main thread
        SimulatorFactory.start_simulator(
            sim,
            as_thread=True,
            enable_image_publish=False,
            mp_start_method=sim_cfg.mp_start_method,
            camera_port=sim_cfg.camera_port,
        )
        run_gameplay_viewer(
            sim.sim_env,
            spawn_xyz=(sx, sy, pelvis_z),
            spawn_yaw=syaw,
            camera_mode=args.camera,
            cam_dist=args.cam_dist,
            fullscreen=args.fullscreen,
            udp_port=args.input_port,
            rifle_cfg=rifle_cfg,
            enable_rgbd=not args.no_rgbd,
            stair_router=stair_router,
            offhand=offhand,
            bullets=bullets,
            lidar_3d=lidar_3d,
            on_fire=None,
            on_close=sim.close,
        )
        if telemetry is not None and args.telemetry_out is not None:
            telemetry.save_json(args.telemetry_out)
    elif args.headless and args.max_steps > 0:
        try:
            for _ in range(args.max_steps):
                sim_env.sim_step()
        finally:
            if telemetry is not None:
                if args.telemetry_out is not None:
                    telemetry.save_json(args.telemetry_out)
                telemetry.assert_zero_cheat_forces()
            sim.close()
    else:
        try:
            SimulatorFactory.start_simulator(
                sim,
                as_thread=False,
                enable_image_publish=False,
                mp_start_method=sim_cfg.mp_start_method,
                camera_port=sim_cfg.camera_port,
            )
        finally:
            if telemetry is not None and args.telemetry_out is not None:
                telemetry.save_json(args.telemetry_out)


if __name__ == "__main__":
    main()

