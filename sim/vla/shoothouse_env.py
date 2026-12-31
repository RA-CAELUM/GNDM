#!/usr/bin/env python3
"""Procedural Halo-Lore 3D Architectural Kill-House Environment Builder.

Replaces plain flat boxes with real 3D Halo-lore architectural `.obj` meshes across 6 biomes:
  0. `forerunner_silent_cartographer` - Octagonal Forerunner archways, 45° sloped buttresses, cyan glow strips, angled plinths
  1. `covenant_truth_and_rec`         - Curved violet Covenant bulkhead arches, flared hex pillars, crescent plasma shields, magenta glow
  2. `unsc_pillar_of_autumn`          - Chamfered octagonal UNSC steel ship bulkhead doors, beveled crates, amber hazard strips
  3. `forerunner_library_flood`       - Dim eerie bronze-slate Forerunner installation with moody low-light teal glow
  4. `unsc_desert_outpost`            - Sun-baked sandstone ruins + beveled monoliths & UNSC barricades (Halo 3 Sandtrap/Outskirts)
  5. `unsc_wooden_shoothouse`         - Framed plywood military shoot-house with beveled VTAC barricades & concrete floor

Canonical Halo-lore target scales (exact species proportions, rotated to ALWAYS face the shooter):
  - Sangheili Elites (`elite_0..2`):    2.20 m tall (towers over humans)
  - Spartan (`tucker`):                 2.02 m tall (Mjolnir armor)
  - Flood Combat (`flood_0`):           1.85 m tall
  - UNSC Marines & ODST:                1.75 m tall
  - Flood Carrier (`flood_2`):          1.68 m tall
  - Flood Stalker (`flood_1`):          1.35 m tall (low crouched)
"""

from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np
import yaml

from sim.unified_wbc.run_sonic_kimodo_disappearing_targets import strip_clip_yaw_drift
from sim.unified_wbc.sonic_kimodo_g1_plus_env import SonicKimodoG1PlusController
from sim.weapons.attach_dexgrasp_to_kimodo import ALL_24_FINGER_JOINTS
from sim.weapons.build_g1_inspire_magnum_xml import build_sonic_inspire_magnum_xml
from sim.weapons.test_magnum_physics_recoil import POSE_2H_PATH

REPO_ROOT = Path(__file__).resolve().parents[2]
TARGETS_DIR = REPO_ROOT / "sim" / "assets" / "targets"
QUAD_OBJ = TARGETS_DIR / "billboard_quad.obj"
ARCH_DIR = REPO_ROOT / "sim" / "assets" / "halo_arch"

# Strict Train/Test Sprite Split with CANONICAL HALO LORE HEIGHTS (meters)
TRAIN_HOSTILES = [
    ("elite_0.png", 1.28, 2.20),
    ("elite_1.png", 1.22, 2.20),
    ("flood_0.png", 1.22, 1.85),
    ("flood_1.png", 1.42, 1.35),
]
TRAIN_FRIENDLIES = [
    ("unsc_marine0.png", 0.88, 1.75),
    ("unsc_marine1.png", 0.90, 1.75),
    ("odst_0.png",       0.92, 1.78),
]
HELD_OUT_SPRITES = [
    ("elite_2.png",      1.30, 2.22),
    ("flood_2.png",      1.04, 1.68),
    ("unsc_marine2.png", 0.90, 1.75),
    ("tucker.png",       1.16, 2.02),
]

SHOOTHOUSE_PROMPTS = [
    "Clear the Halo tactical facility room by room: navigate archways, 90-degree turns, and cover with a firm two-handed Magnum grip; engage Covenant Elites and Flood hostiles at range and hold fire on all UNSC friendlies.",
    "Breach and clear each chamber sequentially across Forerunner, Covenant, and UNSC structures; align the Magnum sights to neutralize Covenant and Flood hostiles while sparing every UNSC Marine, ODST, and Spartan.",
    "Move through the multi-room combat arena, pieing doorways and pillars; fire aimed semi-auto shots at hostile Covenant and Flood targets with zero friendly fire on UNSC personnel.",
    "Clear the multi-room course across all angles and lighting: stop at cover to shoot Covenant and Flood hostiles with two-handed Magnum fire, and maintain strict trigger discipline on UNSC friendlies.",
]

# 6 Procedural Halo-Lore Map Biomes (real 3D architectural mesh family + colors + glowing accents + lighting!)
VISUAL_THEMES = [
    {
        "name": "forerunner_silent_cartographer",
        "arch_family": "forerunner",
        "wall_rgb": [(0.56, 0.62, 0.68), (0.46, 0.54, 0.62), (0.64, 0.70, 0.75)],
        "prop_rgb": (0.42, 0.50, 0.58),
        "glow_rgba": (0.18, 0.88, 1.00, 1.0),
        "outer_rgb": (0.34, 0.42, 0.50),
        "floor_rgba": (0.54, 0.60, 0.66, 1.0),
        "light_diffuse": (0.76, 0.88, 0.96),
        "fill_diffuse": (0.46, 0.62, 0.74),
        "ambient": (0.24, 0.29, 0.34),
    },
    {
        "name": "covenant_truth_and_rec",
        "arch_family": "covenant",
        "wall_rgb": [(0.30, 0.17, 0.48), (0.38, 0.23, 0.58), (0.24, 0.14, 0.40)],
        "prop_rgb": (0.42, 0.24, 0.62),
        "glow_rgba": (0.90, 0.28, 1.00, 1.0),
        "outer_rgb": (0.18, 0.10, 0.32),
        "floor_rgba": (0.34, 0.26, 0.46, 1.0),
        "light_diffuse": (0.74, 0.64, 0.94),
        "fill_diffuse": (0.48, 0.42, 0.74),
        "ambient": (0.22, 0.18, 0.32),
    },
    {
        "name": "unsc_pillar_of_autumn",
        "arch_family": "unsc",
        "wall_rgb": [(0.38, 0.43, 0.48), (0.32, 0.37, 0.42), (0.45, 0.49, 0.54)],
        "prop_rgb": (0.34, 0.42, 0.32),
        "glow_rgba": (1.00, 0.74, 0.16, 1.0),
        "outer_rgb": (0.24, 0.28, 0.33),
        "floor_rgba": (0.50, 0.53, 0.57, 1.0),
        "light_diffuse": (0.76, 0.80, 0.86),
        "fill_diffuse": (0.46, 0.50, 0.56),
        "ambient": (0.22, 0.24, 0.28),
    },
    {
        "name": "forerunner_library_flood",
        "arch_family": "forerunner",
        "wall_rgb": [(0.28, 0.34, 0.32), (0.22, 0.28, 0.26), (0.34, 0.39, 0.36)],
        "prop_rgb": (0.26, 0.32, 0.28),
        "glow_rgba": (0.25, 0.95, 0.65, 1.0),
        "outer_rgb": (0.16, 0.20, 0.19),
        "floor_rgba": (0.36, 0.40, 0.38, 1.0),
        "light_diffuse": (0.46, 0.56, 0.54),
        "fill_diffuse": (0.26, 0.34, 0.32),
        "ambient": (0.15, 0.19, 0.18),
    },
    {
        "name": "unsc_desert_outpost",
        "arch_family": "forerunner",
        "wall_rgb": [(0.74, 0.61, 0.44), (0.68, 0.54, 0.38), (0.80, 0.68, 0.50)],
        "prop_rgb": (0.56, 0.46, 0.34),
        "glow_rgba": (1.00, 0.82, 0.35, 1.0),
        "outer_rgb": (0.60, 0.48, 0.33),
        "floor_rgba": (0.92, 0.84, 0.66, 1.0),
        "light_diffuse": (0.94, 0.86, 0.70),
        "fill_diffuse": (0.52, 0.46, 0.38),
        "ambient": (0.30, 0.27, 0.21),
    },
    {
        "name": "unsc_wooden_shoothouse",
        "arch_family": "unsc",
        "wall_rgb": [(0.68, 0.54, 0.36), (0.62, 0.48, 0.31), (0.73, 0.59, 0.40)],
        "prop_rgb": (0.58, 0.45, 0.29),
        "glow_rgba": (0.92, 0.78, 0.48, 1.0),
        "outer_rgb": (0.50, 0.38, 0.25),
        "floor_rgba": (0.84, 0.81, 0.75, 1.0),
        "light_diffuse": (0.84, 0.80, 0.73),
        "fill_diffuse": (0.54, 0.52, 0.48),
        "ambient": (0.28, 0.26, 0.24),
    },
    {
        "name": "covenant_high_charity",
        "arch_family": "covenant",
        "wall_rgb": [(0.24, 0.14, 0.38), (0.34, 0.18, 0.44), (0.20, 0.12, 0.32)],
        "prop_rgb": (0.48, 0.28, 0.58),
        "glow_rgba": (1.00, 0.42, 0.82, 1.0),
        "outer_rgb": (0.14, 0.08, 0.24),
        "floor_rgba": (0.28, 0.20, 0.36, 1.0),
        "light_diffuse": (0.68, 0.52, 0.84),
        "fill_diffuse": (0.52, 0.36, 0.64),
        "ambient": (0.20, 0.14, 0.26),
    },
    {
        "name": "forerunner_snowbound_lockout",
        "arch_family": "forerunner",
        "wall_rgb": [(0.74, 0.80, 0.86), (0.62, 0.70, 0.78), (0.82, 0.86, 0.90)],
        "prop_rgb": (0.54, 0.64, 0.74),
        "glow_rgba": (0.28, 0.82, 1.00, 1.0),
        "outer_rgb": (0.50, 0.58, 0.66),
        "floor_rgba": (0.90, 0.94, 0.98, 1.0),
        "light_diffuse": (0.88, 0.94, 1.00),
        "fill_diffuse": (0.58, 0.68, 0.78),
        "ambient": (0.32, 0.36, 0.42),
    },
]

WOOD_PALETTE = [(*rgb, 1.0) for rgb in VISUAL_THEMES[5]["wall_rgb"]]
NUM_DYN_WALLS = 14
NUM_VIS_ARCH = 3
NUM_VIS_BWALL = 6
NUM_VIS_PROP = 6
NUM_VIS_GLOW = 6


def build_shoothouse_model(
    split: str = "train",
) -> tuple[mujoco.MjModel, SonicKimodoG1PlusController, np.ndarray, dict[str, int]]:
    """Build ONE reusable 3D Halo-lore architectural procedural arena model (`train` or `eval`)."""
    # Invisible collision boxes (`sh_wall_0..13`, alpha=0.005 -> invisible visually, 100% solid for physics & mj_ray!)
    wall_bunkers = [
        (f"sh_wall_{i}", -15.0, 0.0, 0.14, 1.20, 1.20, (0.5, 0.5, 0.5, 0.005), True)
        for i in range(NUM_DYN_WALLS)
    ]
    base_xml, _ = build_sonic_inspire_magnum_xml(
        wall_bunkers, use_coacd=True, use_g1_plus=True, free_magnum=True,
    )
    txt = base_xml.read_text()

    # Matte floor (replaces bright blue checkerboard)
    txt = txt.replace(
        'rgb1="0.2 0.3 0.4" rgb2="0.1 0.2 0.3" markrgb="0.8 0.8 0.8"',
        'rgb1="0.33 0.31 0.28" rgb2="0.29 0.28 0.25" markrgb="0.40 0.38 0.35"',
    )
    txt = txt.replace('reflectance="0.2"', 'reflectance="0.04"')
    txt = txt.replace(
        'rgb1="0.16 0.24 0.34" rgb2="0.22 0.31 0.42"',
        'rgb1="0.33 0.31 0.28" rgb2="0.29 0.28 0.25"',
    )
    txt = txt.replace('reflectance="0.15"', 'reflectance="0.04"')

    # Outer compound walls enclosing the 3x3 room grid: x in [-2.7, 14.9], y in [-8.5, +8.5]
    outer_rgba = "0.34 0.42 0.50 1.0"
    txt = txt.replace(
        'name="wall_north" type="box" pos="8.5 4.45 0.35" size="10.2 0.12 0.35" rgba="0.18 0.24 0.32 0.65"',
        f'name="wall_north" type="box" pos="6.1 8.50 1.25" size="8.9 0.14 1.25" rgba="{outer_rgba}"',
    )
    txt = txt.replace(
        'name="wall_south" type="box" pos="8.5 -4.45 0.35" size="10.2 0.12 0.35" rgba="0.18 0.24 0.32 0.65"',
        f'name="wall_south" type="box" pos="6.1 -8.50 1.25" size="8.9 0.14 1.25" rgba="{outer_rgba}"',
    )
    txt = txt.replace(
        'name="wall_west" type="box" pos="-1.6 0.0 0.35" size="0.12 4.55 0.35" rgba="0.18 0.24 0.32 0.65"',
        f'name="wall_west" type="box" pos="-2.7 0.0 1.25" size="0.14 8.62 1.25" rgba="{outer_rgba}"',
    )
    txt = txt.replace(
        'name="wall_east" type="box" pos="18.6 0.0 0.35" size="0.12 4.55 0.35" rgba="0.18 0.24 0.32 0.65"',
        f'name="wall_east" type="box" pos="14.9 0.0 1.25" size="0.14 8.62 1.25" rgba="{outer_rgba}"',
    )

    sprites = (TRAIN_HOSTILES + TRAIN_FRIENDLIES) if split == "train" else HELD_OUT_SPRITES
    assets_xml = [
        '    <material name="halo_glow_mat" rgba="0.2 0.9 1.0 1.0" emission="0.85" specular="0.2" shininess="0.5"/>',
    ]
    # Register all 8 real 3D Halo-lore architectural `.obj` meshes!
    arch_meshes = [
        "forerunner_oct_arch", "forerunner_buttress_wall", "forerunner_cover_plinth",
        "covenant_curved_arch", "covenant_hex_pillar", "covenant_plasma_cover",
        "unsc_bulkhead_arch", "unsc_cover_crate",
    ]
    for mn in arch_meshes:
        assets_xml.append(f'    <mesh name="m_{mn}" file="{(ARCH_DIR / (mn + ".obj")).resolve()}"/>')

    bodies_xml = [
        '    <light name="range_overhead" directional="true" pos="6 0 14" dir="0.15 0.0 -0.98" diffuse="0.78 0.75 0.70"/>',
        '    <light name="fill_a" directional="true" pos="-4 -4 6" dir="0.60 0.50 -0.55" diffuse="0.52 0.50 0.48"/>',
        '    <light name="fill_b" directional="true" pos="10 6 6" dir="-0.50 -0.60 -0.55" diffuse="0.48 0.46 0.44"/>',
    ]

    # Visual 3D architectural doorway archways (3 slots per family: forerunner, covenant, unsc)
    for fam, mname in (("forerunner", "m_forerunner_oct_arch"), ("covenant", "m_covenant_curved_arch"), ("unsc", "m_unsc_bulkhead_arch")):
        for i in range(NUM_VIS_ARCH):
            bodies_xml.append(
                f'    <geom name="vis_arch_{fam}_{i}" type="mesh" mesh="{mname}" '
                f'pos="-16.0 0.0 -6.0" rgba="0.55 0.62 0.68 1.0" contype="0" conaffinity="0"/>'
            )
    # Visual 3D sloped Forerunner/UNSC/Covenant buttress divider walls (6 slots)
    for i in range(NUM_VIS_BWALL):
        bodies_xml.append(
            f'    <geom name="vis_bwall_{i}" type="mesh" mesh="m_forerunner_buttress_wall" '
            f'pos="-16.0 0.0 -6.0" rgba="0.52 0.58 0.64 1.0" contype="0" conaffinity="0"/>'
        )
    # Visual 3D Halo cover props & flared Covenant pillars (6 slots per family!)
    for fam, mname in (
        ("forerunner", "m_forerunner_cover_plinth"),
        ("covenant", "m_covenant_plasma_cover"),
        ("covenant_pillar", "m_covenant_hex_pillar"),
        ("unsc", "m_unsc_cover_crate"),
    ):
        for i in range(NUM_VIS_PROP):
            bodies_xml.append(
                f'    <geom name="vis_prop_{fam}_{i}" type="mesh" mesh="{mname}" '
                f'pos="-16.0 0.0 -6.0" rgba="0.45 0.52 0.58 1.0" contype="0" conaffinity="0"/>'
            )
    # Glowing Halo architectural energy accent strips (cyan / magenta / amber!)
    for i in range(NUM_VIS_GLOW):
        bodies_xml.append(
            f'    <geom name="vis_glow_{i}" type="box" size="0.03 0.06 0.95" material="halo_glow_mat" '
            f'pos="-16.0 0.0 -6.0" contype="0" conaffinity="0"/>'
        )

    # Canonical Halo-lore scaled target billboards + solid-box ballistic hitboxes
    for png, wm, hm in sprites:
        stem = Path(png).stem
        png_path = (TARGETS_DIR / png).resolve()
        assets_xml.append(f'    <mesh name="mesh_{stem}" file="{QUAD_OBJ.resolve()}" scale="1.0 {wm:.3f} {hm:.3f}"/>')
        assets_xml.append(f'    <texture name="tex_{stem}" type="2d" file="{png_path}"/>')
        assets_xml.append(
            f'    <material name="mat_{stem}" texture="tex_{stem}" rgba="1 1 1 1" '
            f'emission="0.35" specular="0.06" shininess="0.08"/>'
        )
        for slot in range(3):
            bodies_xml.append(
                f'    <geom name="bb_{stem}_{slot}" type="mesh" mesh="mesh_{stem}" material="mat_{stem}" '
                f'pos="-15.0 0.0 -6.0" contype="0" conaffinity="0"/>'
            )
            bodies_xml.append(
                f'    <geom name="hb_{stem}_{slot}" type="box" size="0.04 {wm*0.44:.3f} {hm*0.46:.3f}" '
                f'pos="-15.0 0.0 -6.0" rgba="0.3 0.3 0.3 0.005" contype="0" conaffinity="0"/>'
            )

    txt = txt.replace("</asset>", "\n".join(assets_xml) + "\n  </asset>", 1)
    parts = txt.rsplit("</worldbody>", 1)
    txt = parts[0] + "\n".join(bodies_xml) + "\n  </worldbody>" + parts[1]
    out_xml = base_xml.with_name(base_xml.stem + f"_halo_arch_{split}.xml")
    out_xml.write_text(txt)

    model = mujoco.MjModel.from_xml_path(str(out_xml))
    assert model.neq == 0

    ctrl = SonicKimodoG1PlusController(model)
    strip_clip_yaw_drift(ctrl)
    model.dof_damping[ctrl.n_vadr[0]] = 0.35
    model.dof_damping[ctrl.n_vadr[1]] = 0.18

    mc_cfg = yaml.safe_load(POSE_2H_PATH.read_text())["joint_angles"]
    q_f_base = np.array([float(mc_cfg[j]) for j in ALL_24_FINGER_JOINTS], dtype=np.float32)
    for j in [
        "R_middle_proximal_joint", "R_ring_proximal_joint", "R_pinky_proximal_joint",
        "L_index_proximal_joint", "L_middle_proximal_joint", "L_ring_proximal_joint", "L_pinky_proximal_joint",
    ]:
        q_f_base[ALL_24_FINGER_JOINTS.index(j)] = min(1.68, q_f_base[ALL_24_FINGER_JOINTS.index(j)] + 0.18)
    q_f_base[ALL_24_FINGER_JOINTS.index("L_thumb_proximal_yaw_joint")] = 0.25
    q_f_base[ALL_24_FINGER_JOINTS.index("L_thumb_proximal_pitch_joint")] = 0.05
    q_f_base[ALL_24_FINGER_JOINTS.index("L_thumb_intermediate_joint")] = 0.02
    q_f_base[ALL_24_FINGER_JOINTS.index("L_thumb_distal_joint")] = 0.02
    q_f_base[ALL_24_FINGER_JOINTS.index("R_index_proximal_joint")] = 0.40
    q_f_base[ALL_24_FINGER_JOINTS.index("R_index_intermediate_joint")] = 0.78

    gids: dict[str, int] = {}
    for i in range(NUM_DYN_WALLS):
        gids[f"sh_wall_{i}"] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"sh_wall_{i}")
    for fam in ("forerunner", "covenant", "unsc"):
        for i in range(NUM_VIS_ARCH):
            gids[f"vis_arch_{fam}_{i}"] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"vis_arch_{fam}_{i}")
    for i in range(NUM_VIS_BWALL):
        gids[f"vis_bwall_{i}"] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"vis_bwall_{i}")
    for fam in ("forerunner", "covenant", "covenant_pillar", "unsc"):
        for i in range(NUM_VIS_PROP):
            gids[f"vis_prop_{fam}_{i}"] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"vis_prop_{fam}_{i}")
    for i in range(NUM_VIS_GLOW):
        gids[f"vis_glow_{i}"] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"vis_glow_{i}")
    for wn in ("wall_north", "wall_south", "wall_west", "wall_east"):
        gids[wn] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, wn)
    gids["floor_mat"] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, "groundplane")
    if gids["floor_mat"] < 0:
        gids["floor_mat"] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, "arena_grid_mat")
    gids["glow_mat"] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, "halo_glow_mat")
    for ln in ("range_overhead", "fill_a", "fill_b", "sun"):
        gids[f"light_{ln}"] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_LIGHT, ln)
    for png, _, hm in sprites:
        stem = Path(png).stem
        for slot in range(3):
            gids[f"bb_{stem}_{slot}"] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"bb_{stem}_{slot}")
            gids[f"hb_{stem}_{slot}"] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"hb_{stem}_{slot}")
            gids[f"hm_{stem}"] = int(round(hm * 1000))
    gids["flash_core"] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "magnum_muzzle_flash_core")
    gids["flash_cross"] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "magnum_muzzle_flash_cross")
    return model, ctrl, q_f_base, gids


def set_muzzle_flash(model: mujoco.MjModel, gids: dict[str, int], intensity: float) -> None:
    fc = gids.get("flash_core", -1)
    fx = gids.get("flash_cross", -1)
    if fc >= 0:
        model.geom_rgba[fc, 3] = float(np.clip(intensity, 0.0, 1.0)) * 0.96
    if fx >= 0:
        model.geom_rgba[fx, 3] = float(np.clip(intensity, 0.0, 1.0)) * 0.85


def place_shoothouse_target(
    model: mujoco.MjModel,
    gids: dict[str, int],
    stem: str,
    slot: int,
    x: float,
    y: float,
    yaw_rad: float = 0.0,
) -> tuple[int, int]:
    """Place billboard + solid-box hitbox rotated so front (-X) faces directly toward the shooter!"""
    bb_gid = gids[f"bb_{stem}_{slot}"]
    hb_gid = gids[f"hb_{stem}_{slot}"]
    hm = gids[f"hm_{stem}"] / 1000.0
    quat = np.array([math.cos(0.5 * yaw_rad), 0.0, 0.0, math.sin(0.5 * yaw_rad)], dtype=np.float64)
    model.geom_pos[bb_gid] = [float(x), float(y), 0.5 * hm]
    model.geom_quat[bb_gid] = quat
    model.geom_pos[hb_gid] = [float(x), float(y), 0.5 * hm]
    model.geom_quat[hb_gid] = quat
    return bb_gid, hb_gid


def hide_shoothouse_target(model: mujoco.MjModel, bb_gid: int, hb_gid: int) -> None:
    model.geom_pos[bb_gid, 2] = -6.0
    model.geom_pos[hb_gid, 2] = -6.0


def _zquat(yaw_rad: float) -> np.ndarray:
    return np.array([math.cos(0.5 * yaw_rad), 0.0, 0.0, math.sin(0.5 * yaw_rad)], dtype=np.float64)


def _wall_x(x: float, y0: float, y1: float, rgba: tuple, full_h: float = 2.40) -> tuple:
    cy = 0.5 * (y0 + y1)
    hy = max(0.10, 0.5 * abs(y1 - y0))
    return (x, cy, 0.14, hy, full_h, rgba)


def _wall_y(y: float, x0: float, x1: float, rgba: tuple, full_h: float = 2.40) -> tuple:
    cx = 0.5 * (x0 + x1)
    hx = max(0.10, 0.5 * abs(x1 - x0))
    return (cx, y, hx, 0.14, full_h, rgba)


def _door_x(x: float, y_min: float, y_max: float, door_y: float, half_w: float, rgba: tuple, full_h: float = 2.40) -> list[tuple]:
    out = []
    if door_y - half_w - y_min > 0.20:
        out.append(_wall_x(x, y_min, door_y - half_w, rgba, full_h))
    if y_max - (door_y + half_w) > 0.20:
        out.append(_wall_x(x, door_y + half_w, y_max, rgba, full_h))
    return out


def _door_y(y: float, x_min: float, x_max: float, door_x: float, half_w: float, rgba: tuple, full_h: float = 2.40) -> list[tuple]:
    out = []
    if door_x - half_w - x_min > 0.20:
        out.append(_wall_y(y, x_min, door_x - half_w, rgba, full_h))
    if x_max - (door_x + half_w) > 0.20:
        out.append(_wall_y(y, door_x + half_w, x_max, rgba, full_h))
    return out


def apply_visual_theme(
    model: mujoco.MjModel,
    gids: dict[str, int],
    theme_id: int,
    rng: np.random.Generator,
) -> tuple[str, list[tuple]]:
    """Mutate Halo biome colors, glowing energy accents, floor tint, and lighting in-place."""
    th = VISUAL_THEMES[theme_id % len(VISUAL_THEMES)]
    jit_c = lambda c: tuple(float(np.clip(v + rng.uniform(-0.04, 0.04), 0.08, 0.96)) for v in c)

    # Hide all visual architectural meshes before placing the active biome's meshes
    for k, gid in gids.items():
        if k.startswith("vis_"):
            model.geom_pos[gid] = [-16.0, 0.0, -6.0]

    outer_rgba = (*jit_c(th["outer_rgb"]), 1.0)
    for wn in ("wall_north", "wall_south", "wall_west", "wall_east"):
        wgid = gids.get(wn, -1)
        if wgid >= 0:
            model.geom_rgba[wgid] = outer_rgba

    fmat = gids.get("floor_mat", -1)
    if fmat >= 0:
        fr, fg, fb, fa = th["floor_rgba"]
        model.mat_rgba[fmat] = (*jit_c((fr, fg, fb)), fa)

    gmat = gids.get("glow_mat", -1)
    if gmat >= 0:
        model.mat_rgba[gmat] = th["glow_rgba"]

    b_scale = float(rng.uniform(0.90, 1.10))
    l_main = gids.get("light_range_overhead", -1)
    if l_main >= 0:
        model.light_diffuse[l_main] = np.clip(np.array(th["light_diffuse"]) * b_scale, 0.15, 1.0)
        model.light_ambient[l_main] = np.clip(np.array(th["ambient"]) * b_scale, 0.05, 0.45)
        d_vec = np.array([rng.uniform(-0.35, 0.35), rng.uniform(-0.35, 0.35), -1.0])
        model.light_dir[l_main] = d_vec / np.linalg.norm(d_vec)
    for ln in ("light_fill_a", "light_fill_b"):
        lid = gids.get(ln, -1)
        if lid >= 0:
            model.light_diffuse[lid] = np.clip(np.array(th["fill_diffuse"]) * b_scale, 0.10, 0.85)
    l_sun = gids.get("light_sun", -1)
    if l_sun >= 0:
        sun_scale = 0.25 if "library" in th["name"] else float(rng.uniform(0.55, 0.95))
        model.light_diffuse[l_sun] = np.clip(np.array(th["light_diffuse"]) * sun_scale, 0.08, 0.95)

    wall_palette = [(*jit_c(rgb), 1.0) for rgb in th["wall_rgb"]]
    return th["name"], wall_palette


def place_halo_architecture(
    model: mujoco.MjModel,
    gids: dict[str, int],
    theme_id: int,
    arch_specs: list[tuple[float, float, float]],
    bwall_specs: list[tuple[float, float, float]],
    prop_specs: list[tuple[float, float, float]],
    rng: np.random.Generator,
) -> None:
    """Place real 3D Halo architectural meshes (archways, sloped buttress walls, pillars, cover, glow strips)."""
    th = VISUAL_THEMES[theme_id % len(VISUAL_THEMES)]
    fam = th["arch_family"]
    w_rgbs = [(*c, 1.0) for c in th["wall_rgb"]]
    p_rgba = (*th["prop_rgb"], 1.0)

    # 1. Doorway Archways (MuJoCo centers .obj meshes at their centroid -> z=1.24 sits flush on floor z=0..2.48m!)
    glow_i = 0
    for i, (ax, ay, ayaw) in enumerate(arch_specs[:NUM_VIS_ARCH]):
        gid = gids[f"vis_arch_{fam}_{i}"]
        model.geom_pos[gid] = [ax, ay, 1.26]
        model.geom_quat[gid] = _zquat(ayaw)
        model.geom_rgba[gid] = w_rgbs[i % len(w_rgbs)]
        for side in (-1.0, 1.0):
            if glow_i < NUM_VIS_GLOW:
                ggid = gids[f"vis_glow_{glow_i}"]
                nx, ny = -math.sin(ayaw), math.cos(ayaw)
                gx = ax + side * 1.24 * nx
                gy = ay + side * 1.24 * ny
                model.geom_pos[ggid] = [gx, gy, 1.15]
                model.geom_quat[ggid] = _zquat(ayaw)
                glow_i += 1

    # 2. Sloped 45-deg Beveled Buttress Divider Walls (sits flush on floor z=0..2.44m!)
    for i, (bx, by, byaw) in enumerate(bwall_specs[:NUM_VIS_BWALL]):
        gid = gids[f"vis_bwall_{i}"]
        model.geom_pos[gid] = [bx, by, 1.22]
        model.geom_quat[gid] = _zquat(byaw)
        model.geom_rgba[gid] = w_rgbs[(i + 1) % len(w_rgbs)]

    # 3. Halo Cover Plinths / Covenant Deployable Shields / Flared Hex Pillars / UNSC Crates!
    for i, (px, py, pyaw) in enumerate(prop_specs[:NUM_VIS_PROP]):
        use_pillar = (fam == "covenant") and (i % 2 == 1)
        key = f"vis_prop_covenant_pillar_{i}" if use_pillar else f"vis_prop_{fam}_{i}"
        gid = gids[key]
        pz = 1.22 if use_pillar else 0.45
        model.geom_pos[gid] = [px, py, pz]
        model.geom_quat[gid] = _zquat(pyaw)
        model.geom_rgba[gid] = p_rgba


def sample_procedural_killhouse(
    rng: np.random.Generator,
    wall_palette: list[tuple] | None = None,
    layout_id: int | None = None,
) -> tuple[list, list, list, dict]:
    """Procedurally generate a brand-new Halo-lore combat arena from 5 COMPLETELY DIFFERENT spatial topologies!

    Topologies (`layout_id` in 0..4, random if None):
      0. OPEN PILLAR COLONNADE (Midship / Sandtrap / Hang 'Em High):
         Wide open arena with 6 scattered Covenant pillars / Forerunner monoliths / crates (ZERO box rooms!).
         Long diagonal weaving engagements at 5.5 - 10.5 m.
      1. ANGLED DIAGONAL CANYON / V-CHOKEPOINT (Blood Gulch / Silent Cartographer / Lockout):
         ±35° to ±50° angled monolith walls forming diagonal flanking lanes (NOT 90° grid boxes!).
      2. CENTRAL ISLAND 360° RING LOOP (Midship / Beaver Creek / Lockout Center Tower):
         Large central architectural structure surrounded by a 360° flanking loop (CW or CCW!).
      3. MULTI-ROOM 90° L-TURN / U-TURN INTERIOR BREACH (Pillar of Autumn / Truth & Rec / Kill-House):
         Self-avoiding 3-room graph with 3D archways, doorways, and >=1 90° turn.
      4. WIDE SPLIT-LANE BARRICADE GALLERY (Cairo Station / UNSC Shooting Course):
         Staggered waist-high curved plasma shields / Forerunner plinths / crates across a wide firing gallery
         with long 6.0 - 11.0 m sightlines and side-by-side Hostile + UNSC Friendly ROE.
    """
    invis = (0.5, 0.5, 0.5, 0.005)
    jit = lambda lo, hi: float(rng.uniform(lo, hi))
    pick_h = lambda: Path(TRAIN_HOSTILES[int(rng.integers(0, len(TRAIN_HOSTILES)))][0]).stem
    pick_f = lambda: Path(TRAIN_FRIENDLIES[int(rng.integers(0, len(TRAIN_FRIENDLIES)))][0]).stem
    s = float(rng.choice([-1.0, 1.0]))
    if layout_id is None:
        layout_id = int(rng.integers(0, 5))

    walls: list[tuple] = []
    encounters: list[tuple] = []
    extra_friendlies: list[tuple[str, np.ndarray, float]] = []
    arch_specs: list[tuple[float, float, float]] = []
    bwall_specs: list[tuple[float, float, float]] = []
    prop_specs: list[tuple[float, float, float]] = []

    roles = [True, bool(rng.random() < 0.45), True]
    sbs_room = int(rng.choice([1, 2])) if rng.random() < 0.65 else -1

    def _face_from(tx: float, ty: float, fx: float, fy: float) -> float:
        return math.atan2(ty - fy, tx - fx)

    if layout_id == 0:
        # LAYOUT 0: OPEN PILLAR COLONNADE (Midship / Sandtrap / Hang 'Em High — ZERO room walls!)
        pillars = [
            (2.8 + jit(-0.3, 0.3),  2.2 * s + jit(-0.3, 0.3), jit(-0.5, 0.5)),
            (3.2 + jit(-0.3, 0.3), -2.4 * s + jit(-0.3, 0.3), jit(-0.5, 0.5)),
            (6.8 + jit(-0.4, 0.4),  0.4 * s + jit(-0.4, 0.4), jit(-0.5, 0.5)),
            (7.4 + jit(-0.4, 0.4), -3.8 * s + jit(-0.3, 0.3), jit(-0.5, 0.5)),
            (10.5 + jit(-0.4, 0.4), 3.4 * s + jit(-0.3, 0.3), jit(-0.5, 0.5)),
            (11.0 + jit(-0.4, 0.4),-1.8 * s + jit(-0.4, 0.4), jit(-0.5, 0.5)),
        ]
        for px, py, pyaw in pillars:
            prop_specs.append((px, py, pyaw))
            walls.append((px, py, 0.42, 0.42, 1.40, invis, pyaw))
        # Wide-open diagonal engagements at 5.5 m -> 7.2 m -> 9.0 m!
        w1 = (2.1, -0.5 * s, 1)
        t1 = (7.4 + jit(-0.3, 0.3), 2.8 * s + jit(-0.4, 0.4))
        w2 = (5.0,  2.2 * s, 1)
        t2 = (11.2 + jit(-0.4, 0.4), -3.2 * s + jit(-0.4, 0.4))
        w3 = (7.6, -2.0 * s, 1)
        t3 = (13.8 + jit(-0.3, 0.3),  2.6 * s + jit(-0.4, 0.4))
        for idx, (wp, (tx, ty), ed) in enumerate([(w1, t1, 6.2), (w2, t2, 7.6), (w3, t3, 8.8)]):
            is_h = roles[idx]
            stem = pick_h() if is_h else pick_f()
            yf = _face_from(tx, ty, wp[0], wp[1])
            if is_h and idx == sbs_room:
                extra_friendlies.append((pick_f(), np.array([tx - 0.3, ty - 1.9 * s, 1.0]), _face_from(tx - 0.3, ty - 1.9 * s, wp[0], wp[1])))
            encounters.append((stem, is_h, np.array([tx, ty, 1.0]), yf, [wp], ed))

    elif layout_id == 1:
        # LAYOUT 1: ANGLED DIAGONAL CANYON / V-CHOKEPOINT (±35° to ±45° angled monoliths!)
        ang1 = 0.62 * s   # ~35 deg
        ang2 = -0.68 * s  # ~-39 deg
        bwall_specs.append((3.6,  2.6 * s, ang1))
        walls.append((3.6,  2.6 * s, 0.22, 2.85, 2.40, invis, ang1))
        bwall_specs.append((4.2, -3.2 * s, ang2))
        walls.append((4.2, -3.2 * s, 0.22, 2.85, 2.40, invis, ang2))
        bwall_specs.append((9.6, -2.4 * s, ang1))
        walls.append((9.6, -2.4 * s, 0.22, 2.85, 2.40, invis, ang1))
        bwall_specs.append((10.2, 3.8 * s, ang2))
        walls.append((10.2, 3.8 * s, 0.22, 2.85, 2.40, invis, ang2))
        prop_specs.append((6.2, 0.3 * s, 0.4 * s))
        prop_specs.append((11.8, -0.4 * s, -0.4 * s))
        walls.append((6.2, 0.3 * s, 0.45, 0.65, 0.90, invis, 0.4 * s))
        walls.append((11.8, -0.4 * s, 0.45, 0.65, 0.90, invis, -0.4 * s))

        w1 = (2.2, -0.3 * s, 1)
        t1 = (7.2 + jit(-0.3, 0.3), -2.4 * s + jit(-0.3, 0.3))
        w2 = (5.4, -1.8 * s, 1)
        t2 = (9.8 + jit(-0.3, 0.3),  2.8 * s + jit(-0.3, 0.3))
        w3 = (8.4,  1.6 * s, 1)
        t3 = (13.8 + jit(-0.3, 0.3), -1.8 * s + jit(-0.3, 0.3))
        for idx, (wp, (tx, ty), ed) in enumerate([(w1, t1, 5.8), (w2, t2, 6.6), (w3, t3, 7.2)]):
            is_h = roles[idx]
            stem = pick_h() if is_h else pick_f()
            yf = _face_from(tx, ty, wp[0], wp[1])
            if is_h and idx == sbs_room:
                extra_friendlies.append((pick_f(), np.array([tx, ty + 1.85 * s, 1.0]), _face_from(tx, ty + 1.85 * s, wp[0], wp[1])))
            encounters.append((stem, is_h, np.array([tx, ty, 1.0]), yf, [wp], ed))

    elif layout_id == 2:
        # LAYOUT 2: CENTRAL ISLAND 360° RING LOOP (Midship / Lockout Center Tower!)
        # Central monolith structure around (x=6.4, y=0.0) surrounded by wide flanking ring!
        bwall_specs.append((4.2, 0.0, 0.0))
        bwall_specs.append((8.6, 0.0, 0.0))
        bwall_specs.append((6.4,  2.2, 0.5 * math.pi))
        bwall_specs.append((6.4, -2.2, 0.5 * math.pi))
        walls.append((6.4, 0.0, 2.25, 2.25, 2.40, invis, 0.0))
        # Flanking cover props on outer perimeter
        prop_specs.append((3.4,  4.8 * s, 0.3 * s))
        prop_specs.append((9.6,  5.0 * s, -0.3 * s))
        prop_specs.append((12.4, -1.6 * s, 0.5 * math.pi))
        prop_specs.append((6.4, -5.2 * s, 0.0))

        # Flank around the central island (CW or CCW depending on s!):
        # Leg 1: move to (2.4, 4.4*s) -> engage Target 1 at (8.4, 5.2*s) along +X!
        # Leg 2: round corner to (10.8, 4.2*s) -> turn 90° along -Y*s -> engage Target 2 at (12.2, -1.8*s)!
        # Leg 3: round far corner to (10.6, -4.4*s) -> turn 90° BACKWARD (-X!) -> engage Target 3 at (4.4, -5.2*s)!
        leg_wps = [
            [(1.6, 3.8 * s, 1), (2.8, 4.6 * s, 1)],
            [(9.4, 4.8 * s, 1), (11.2, 3.4 * s, 1)],
            [(11.4, -3.8 * s, 1), (9.8, -4.8 * s, 1)],
        ]
        leg_tgts = [
            (8.6 + jit(-0.3, 0.3),  5.2 * s + jit(-0.3, 0.3), 6.2),
            (12.2 + jit(-0.3, 0.3), -2.2 * s + jit(-0.3, 0.3), 6.2),
            (4.2 + jit(-0.3, 0.3), -5.2 * s + jit(-0.3, 0.3), 6.2),
        ]
        for idx, (wps, (tx, ty, ed)) in enumerate(zip(leg_wps, leg_tgts)):
            is_h = roles[idx]
            stem = pick_h() if is_h else pick_f()
            fp = wps[-1]
            yf = _face_from(tx, ty, fp[0], fp[1])
            if is_h and idx == sbs_room:
                off_x, off_y = (0.0, 1.8 * s) if idx != 1 else (1.7, 0.0)
                extra_friendlies.append((pick_f(), np.array([tx + off_x, ty + off_y, 1.0]), _face_from(tx + off_x, ty + off_y, fp[0], fp[1])))
            encounters.append((stem, is_h, np.array([tx, ty, 1.0]), yf, wps, ed))

    elif layout_id == 4:
        # LAYOUT 4: WIDE SPLIT-LANE BARRICADE GALLERY (Cairo Station / UNSC Shooting Range!)
        # 1 iconic entrance archway + 5 staggered waist-high cover shields/crates + long 6.0-10.0m lanes!
        arch_specs.append((2.4, 0.0, 0.0))
        walls += _door_x(2.4, -8.4, 8.4, 0.0, 1.25, invis)
        covers = [
            (4.8,  2.2 * s, 0.25 * s),
            (5.2, -2.4 * s, -0.25 * s),
            (7.8,  0.2 * s, 0.0),
            (8.6,  3.8 * s, -0.35 * s),
            (8.8, -3.8 * s,  0.35 * s),
        ]
        for px, py, pyaw in covers:
            prop_specs.append((px, py, pyaw))
            walls.append((px, py, 0.35, 0.72, 0.90, invis, pyaw))

        w1 = (2.9, 0.2 * s, 1)
        t1 = (9.6 + jit(-0.3, 0.3),  2.0 * s + jit(-0.3, 0.3))
        w2 = (5.8, -1.8 * s, 1)
        t2 = (13.4 + jit(-0.3, 0.3), -2.6 * s + jit(-0.3, 0.3))
        w3 = (6.4,  2.2 * s, 1)
        t3 = (13.8 + jit(-0.3, 0.3),  3.4 * s + jit(-0.3, 0.3))
        for idx, (wp, (tx, ty), ed) in enumerate([(w1, t1, 7.2), (w2, t2, 8.0), (w3, t3, 8.2)]):
            is_h = roles[idx]
            stem = pick_h() if is_h else pick_f()
            yf = _face_from(tx, ty, wp[0], wp[1])
            if is_h and idx == sbs_room:
                extra_friendlies.append((pick_f(), np.array([tx, ty - 1.85 * s, 1.0]), _face_from(tx, ty - 1.85 * s, wp[0], wp[1])))
            encounters.append((stem, is_h, np.array([tx, ty, 1.0]), yf, [wp], ed))

    else:
        # LAYOUT 3: MULTI-ROOM 90° L-TURN / U-TURN INTERIOR BREACH (3x3 Procedural Room Graph!)
        CELL_W, CELL_H = 5.8, 5.6
        X0, Y0 = 0.2, 0.0
        cell_center = lambda c, r: (X0 + c * CELL_W, Y0 + r * CELL_H)
        for _ in range(50):
            path = [(0, 0)]
            path.append((1, 0) if rng.random() < 0.75 else (0, int(rng.choice([-1, 1]))))
            ok = True
            for _step in range(2):
                cc, cr = path[-1]
                nbrs = [
                    (cc + dc, cr + dr)
                    for dc, dr in ((1, 0), (-1, 0), (0, 1), (0, -1))
                    if 0 <= cc + dc <= 2 and -1 <= cr + dr <= 1 and (cc + dc, cr + dr) not in path
                ]
                if not nbrs:
                    ok = False
                    break
                path.append(nbrs[int(rng.integers(0, len(nbrs)))])
            if not ok:
                continue
            dirs = [(path[i + 1][0] - path[i][0], path[i + 1][1] - path[i][1]) for i in range(3)]
            if any(dirs[i] != dirs[i + 1] for i in range(2)) or (dirs[0] != (1, 0)):
                break

        for idx in range(3):
            c0, r0 = path[idx]
            c1, r1 = path[idx + 1]
            dc, dr = c1 - c0, r1 - r0
            x0, y0 = cell_center(c0, r0)
            x1, y1 = cell_center(c1, r1)
            if dc != 0:
                wx = 0.5 * (x0 + x1)
                arch_specs.append((wx, y0, 0.0))
                walls += _door_x(wx, y0 - CELL_H * 0.5, y0 + CELL_H * 0.5, y0, 1.10, invis)
                wp_pre, wp_door = (wx - 0.85 * dc, y0, 1), (wx + 0.20 * dc, y0, 1)
                tx, ty = x1 + dc * jit(1.45, 2.00), y1 + jit(-0.65, 0.65)
                sbs_pos = np.array([tx, ty + (1.65 if ty < y1 else -1.65), 1.0])
                side_sign = -1.0 if ty >= y1 else 1.0
                prop_specs.append((x1 - 0.4 * dc, y1 + side_sign * 1.95, 0.35 * side_sign))
            else:
                wy = 0.5 * (y0 + y1)
                arch_specs.append((x0, wy, 0.5 * math.pi))
                walls += _door_y(wy, x0 - CELL_W * 0.5, x0 + CELL_W * 0.5, x0, 1.10, invis)
                wp_pre, wp_door = (x0, wy - 0.85 * dr, 1), (x0, wy + 0.20 * dr, 1)
                tx, ty = x1 + jit(-0.65, 0.65), y1 + dr * jit(1.35, 1.90)
                sbs_pos = np.array([tx + (1.65 if tx < x1 else -1.65), ty, 1.0])
                side_sign = -1.0 if tx >= x1 else 1.0
                prop_specs.append((x1 + side_sign * 1.95, y1 - 0.4 * dr, 0.5 * math.pi + 0.35 * side_sign))

            yaw_face = _face_from(tx, ty, wp_door[0], wp_door[1])
            is_h = roles[idx]
            stem = pick_h() if is_h else pick_f()
            if is_h and idx == sbs_room:
                extra_friendlies.append((pick_f(), sbs_pos, _face_from(float(sbs_pos[0]), float(sbs_pos[1]), wp_door[0], wp_door[1])))
            wps = [wp_pre, wp_door] if idx == 0 else [(x0, y0, 1), wp_pre, wp_door]
            encounters.append((stem, is_h, np.array([tx, ty, 1.0]), yaw_face, wps, 5.4))

        visited_edges = {(path[i], path[i + 1]) for i in range(3)} | {(path[i + 1], path[i]) for i in range(3)}
        for c, r in path:
            cx, cy = cell_center(c, r)
            for dc, dr in ((1, 0), (0, 1)):
                nc, nr = c + dc, r + dr
                if len(walls) >= NUM_DYN_WALLS - 1 or len(bwall_specs) >= NUM_VIS_BWALL:
                    break
                if 0 <= nc <= 2 and -1 <= nr <= 1 and ((c, r), (nc, nr)) not in visited_edges:
                    nx, ny = cell_center(nc, nr)
                    if dc == 1:
                        wx = 0.5 * (cx + nx)
                        walls.append(_wall_x(wx, cy - CELL_H * 0.5, cy + CELL_H * 0.5, invis))
                        bwall_specs.append((wx, cy, 0.0))
                    else:
                        wy = 0.5 * (cy + ny)
                        walls.append(_wall_y(wy, cx - CELL_W * 0.5, cx + CELL_W * 0.5, invis))
                        bwall_specs.append((cx, wy, 0.5 * math.pi))
                    visited_edges.add(((c, r), (nc, nr)))
                    visited_edges.add(((nc, nr), (c, r)))

    arch_meta = {"arch_specs": arch_specs, "bwall_specs": bwall_specs, "prop_specs": prop_specs, "layout_id": layout_id}
    return walls[:NUM_DYN_WALLS], encounters, extra_friendlies, arch_meta


def get_heldout_eval_shoothouse() -> tuple[list, list, list, dict]:
    """Fixed UNSEEN L-Shaped 90-Degree Halo Architectural Arena with ONLY the 4 held-out sprites.

    - Room 1 (+X, 4.9 m):          `elite_2.png` (2.22m)      [HOSTILE]  -> immediate engagement through Arch 1!
    - Room 2 (90° LEFT, +Y 4.8 m): `unsc_marine2.png` (1.75m) [FRIENDLY] -> turn 90° left through Arch 2, HOLD FIRE!
    - Room 3 (90° RIGHT, +X 5.0m): `flood_2.png` (1.68m)      [HOSTILE] beside `tucker.png` (2.02m) [FRIENDLY]!
    """
    invis = (0.5, 0.5, 0.5, 0.005)
    # Follows exact 3x3 cell grid: (0,0) -> (1,0) -> (1,1) -> (2,1)
    # Centers: (0.2, 0.0) -> (6.0, 0.0) -> (6.0, 5.6) -> (11.8, 5.6)
    walls: list[tuple] = []
    walls += _door_x(3.10, -2.8, 2.8, 0.0, 1.10, invis)
    walls += _door_y(2.80,  3.1, 8.9, 6.0, 1.10, invis)
    walls += _door_x(8.90,  2.8, 8.4, 5.6, 1.10, invis)
    walls.append(_wall_x(8.90, -2.8, 2.8, invis))
    walls.append(_wall_y(2.80, -2.7, 3.1, invis))
    walls.append(_wall_y(2.80,  8.9, 14.7, invis))

    arch_specs = [
        (3.10, 0.0, 0.0),
        (6.00, 2.80, 0.5 * math.pi),
        (8.90, 5.60, 0.0),
    ]
    bwall_specs = [
        (8.90, 0.0, 0.0),
        (0.20, 2.80, 0.5 * math.pi),
        (11.80, 2.80, 0.5 * math.pi),
    ]
    prop_specs = [
        (5.60, -1.95, 0.35),
        (4.10, 5.20, 0.5 * math.pi + 0.35),
        (11.40, 3.65, -0.35),
    ]

    encounters = [
        ("elite_2",      True,  np.array([ 7.85, 0.05, 1.10]), math.atan2(0.05 - 0.0, 7.85 - 3.30),  [(2.25, 0.0, 1), (3.30, 0.0, 1)], 5.4),
        ("unsc_marine2", False, np.array([ 6.00, 7.35, 0.88]), math.atan2(7.35 - 3.00, 6.00 - 6.00), [(6.00, 0.0, 1), (6.00, 1.95, 1), (6.00, 3.00, 1)], 5.4),
        ("flood_2",      True,  np.array([13.65, 5.20, 0.84]), math.atan2(5.20 - 5.60, 13.65 - 9.10),[(6.00, 5.60, 1), (8.05, 5.60, 1), (9.10, 5.60, 1)], 5.4),
    ]
    extra_friendlies = [
        ("tucker", np.array([13.65, 6.85, 1.01]), math.atan2(6.85 - 5.60, 13.65 - 9.10)),
    ]
    arch_meta = {"arch_specs": arch_specs, "bwall_specs": bwall_specs, "prop_specs": prop_specs}
    return walls, encounters, extra_friendlies, arch_meta
