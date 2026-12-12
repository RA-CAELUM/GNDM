#!/usr/bin/env python3
"""Launch the GR00T GEAR-SONIC MuJoCo simulator inside a GNDM paintball arena.

Dynamically merges GR00T's Unitree G1 (43-DOF) robot XML with one of the
procedurally generated paintball arenas in `sim/mjcf/scenes/` without modifying
anything inside `thirdparty/GR00T-WholeBodyControl`.

Usage:
    python sim/runners/run_paintball_sim.py --scene flat
    python sim/runners/run_paintball_sim.py --scene two-level --spawn ramp
    python sim/runners/run_paintball_sim.py --scene two-level --spawn stairs
    python sim/runners/run_paintball_sim.py --scene two-level --spawn upper
"""

from __future__ import annotations

import argparse
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET

import numpy as np

from gear_sonic.data.robot_model.instantiation.g1 import instantiate_g1_robot_model
from gear_sonic.utils.mujoco_sim.configs import SimLoopConfig
from gear_sonic.utils.mujoco_sim.simulator_factory import SimulatorFactory, init_channel


REPO_ROOT = Path(__file__).resolve().parents[2]
GROOT_ROOT = REPO_ROOT / "thirdparty" / "GR00T-WholeBodyControl"
G1_MODEL_DIR = GROOT_ROOT / "gear_sonic" / "data" / "robot_model" / "model_data" / "g1"
G1_ROBOT_XML = G1_MODEL_DIR / "g1_29dof_with_hand.xml"
G1_MESH_DIR = G1_MODEL_DIR / "meshes"
SCENES_DIR = REPO_ROOT / "sim" / "mjcf" / "scenes"

SCENE_FILES = {
    "flat": SCENES_DIR / "paintball_flat.xml",
    "two-level": SCENES_DIR / "paintball_two_level.xml",
    "two_level": SCENES_DIR / "paintball_two_level.xml",
}

# Spawn presets: (x, y, floor_z, yaw_rad) — pelvis starts at floor_z + 0.80 m
SPAWN_PRESETS: dict[str, dict[str, tuple[float, float, float, float]]] = {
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


def compose_g1_arena_xml(
    arena_xml_path: Path,
    spawn_xyz: tuple[float, float, float],
    spawn_yaw: float,
    out_xml_path: Path,
) -> Path:
    """Merge the paintball arena MJCF and G1 robot MJCF into a standalone XML file."""
    arena_tree = ET.parse(arena_xml_path)
    arena_root = arena_tree.getroot()

    g1_tree = ET.parse(G1_ROBOT_XML)
    g1_root = g1_tree.getroot()

    merged = ET.Element("mujoco", model=f"g1_{arena_xml_path.stem}")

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

    # Merge <worldbody>: arena geometry + G1 robot positioned at spawn_xyz/yaw + com_marker
    world_el = ET.SubElement(merged, "worldbody")
    arena_world = arena_root.find("worldbody")
    if arena_world is not None:
        for child in arena_world:
            world_el.append(child)

    g1_world = g1_root.find("worldbody")
    if g1_world is not None:
        sx, sy, sz = spawn_xyz
        qw = float(np.cos(spawn_yaw * 0.5))
        qz = float(np.sin(spawn_yaw * 0.5))
        for child in g1_world:
            if child.tag == "body" and child.attrib.get("name") == "pelvis":
                child.attrib["pos"] = f"{sx:.4f} {sy:.4f} {sz:.4f}"
                child.attrib["quat"] = f"{qw:.6f} 0 0 {qz:.6f}"
            world_el.append(child)

    ET.SubElement(
        world_el,
        "site",
        name="com_marker",
        pos=f"{spawn_xyz[0] + 0.1:.4f} {spawn_xyz[1]:.4f} {spawn_xyz[2]:.4f}",
        size="0.05",
        rgba="1 0 0 1",
        type="sphere",
    )

    # Copy G1 actuators, sensors, contact, equality, tendons, keyframes (if any)
    for tag in ("contact", "equality", "tendon", "actuator", "sensor"):
        for src in (arena_root, g1_root):
            elem = src.find(tag)
            if elem is not None:
                merged.append(elem)

    out_xml_path.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(merged).write(out_xml_path, encoding="utf-8", xml_declaration=True)
    return out_xml_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GR00T GEAR-SONIC MuJoCo simulator in a paintball arena.")
    parser.add_argument(
        "--scene",
        default="flat",
        choices=["flat", "two-level", "two_level"],
        help="Which paintball arena to load (default: flat)",
    )
    parser.add_argument(
        "--spawn",
        default="red",
        help="Spawn preset (flat: red/blue/center/open; two-level: red/blue/center/stairs/ramp/upper)",
    )
    parser.add_argument(
        "--no-band",
        action="store_true",
        help="Start with the virtual support elastic band disabled (robot stands directly on ground)",
    )
    args = parser.parse_args()

    scene_key = "two-level" if args.scene in ("two-level", "two_level") else "flat"
    arena_xml = SCENE_FILES[scene_key]
    if not arena_xml.exists():
        raise FileNotFoundError(f"Arena XML not found: {arena_xml}. Run `just generate-scenes` first.")

    presets = SPAWN_PRESETS[scene_key]
    if args.spawn not in presets:
        raise ValueError(f"Unknown spawn '{args.spawn}' for '{scene_key}'. Choose from: {', '.join(presets)}")

    sx, sy, floor_z, syaw = presets[args.spawn]
    pelvis_z = floor_z + 0.90

    tmp_xml = Path(tempfile.gettempdir()) / f"gndm_g1_{scene_key}_{args.spawn}.xml"
    compose_g1_arena_xml(arena_xml, (sx, sy, pelvis_z), syaw, tmp_xml)

    sim_cfg = SimLoopConfig()
    wbc_config = sim_cfg.load_wbc_yaml()
    wbc_config["ENV_NAME"] = sim_cfg.env_name
    wbc_config["ROBOT_SCENE"] = str(tmp_xml)

    init_channel(config=wbc_config)
    _ = instantiate_g1_robot_model()

    sim = SimulatorFactory.create_simulator(
        config=wbc_config,
        env_name=sim_cfg.env_name,
        onscreen=True,
        offscreen=False,
        enable_image_publish=False,
    )

    # Anchor the elastic band at our paintball spawn position AND target yaw so
    # it holds G1 steadily at any spawn orientation without snapping back to (0, 0, yaw=0).
    band = getattr(getattr(sim, "sim_env", None), "elastic_band", None)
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
        if args.no_band:
            band.enable = False

    print("=" * 66)
    print(f" GNDM Paintball Arena + GR00T GEAR-SONIC MuJoCo Simulator")
    print(f"   Scene : {arena_xml.name}")
    print(f"   Spawn : {args.spawn} -> pos=({sx:.2f}, {sy:.2f}, z={floor_z:.2f}) yaw={np.rad2deg(syaw):.0f} deg")
    print("   Next  : In Pane 2 run `just paintball-control` (Arrow Keys!)")
    print("           1. Press `]` in Pane 2 to enable policy")
    print("           2. Click MuJoCo viewer & press `9` to drop G1 to ground")
    print("           3. Back in Pane 2, press `Enter` (Planner Mode), `2` (Walk), then Arrow Keys!")
    print("=" * 66)

    SimulatorFactory.start_simulator(
        sim,
        as_thread=False,
        enable_image_publish=False,
        mp_start_method=sim_cfg.mp_start_method,
        camera_port=sim_cfg.camera_port,
    )


if __name__ == "__main__":
    main()
