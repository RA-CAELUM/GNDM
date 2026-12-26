#!/usr/bin/env python3
"""Procedural Dense 3-Tier Free-For-All Gun-Fu Parkour Arena generator for Unitree G1.

Generates a dense 32 m x 32 m 3-tier vertical MuJoCo parkour labyrinth (`parkour_ffa.xml`) +
analytical obstacle SDF / bullseye / spawn metadata (`parkour_ffa_meta.json`) designed to
maximize mobility, break long sightlines, and challenge real-time 1-hand FCS target acquisition
across ground alleys (0.0 m), mid-tier decks (1.2 m), and overhead skybridges (2.4 m).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET


def _fmt(vals) -> str:
    return " ".join(f"{float(v):.4f}" for v in vals)


def generate_parkour_ffa(out_xml: Path, seed: int = 7) -> dict:
    out_xml.parent.mkdir(parents=True, exist_ok=True)
    meta: dict = {
        "seed": seed,
        "arena_half_m": 16.0,
        "tiers_m": [0.0, 1.2, 2.4],
        "obstacles": [],   # [cx, cy, cz, hx, hy, hz, kind]
        "bullseyes": [],   # {id, pos, normal, tier}
        "spawns_ffa": [],  # [x, y, z, yaw_rad]
        "speedrun_gates": [],
    }

    root = ET.Element("mujoco", model="gndm_parkour_ffa")
    ET.SubElement(root, "compiler", angle="radian", coordinate="local")
    ET.SubElement(root, "option", timestep="0.005", gravity="0 0 -9.81")
    dflt = ET.SubElement(root, "default")
    ET.SubElement(dflt, "geom", friction="0.9 0.005 0.0001", condim="3")

    vis = ET.SubElement(root, "visual")
    ET.SubElement(vis, "headlight", ambient="0.48 0.50 0.54", diffuse="0.68 0.68 0.65", specular="0.25 0.25 0.25")
    ET.SubElement(vis, "global", offwidth="1920", offheight="1080")
    ET.SubElement(vis, "quality", shadowsize="4096")
    ET.SubElement(vis, "map", znear="0.002", zfar="120.0")

    asset = ET.SubElement(root, "asset")
    ET.SubElement(asset, "texture", type="skybox", builtin="gradient", rgb1="0.52 0.70 0.88", rgb2="0.18 0.24 0.34", width="512", height="2048")
    ET.SubElement(asset, "texture", name="tex_floor", type="2d", builtin="checker", rgb1="0.33 0.35 0.38", rgb2="0.28 0.30 0.33", width="512", height="512")
    ET.SubElement(asset, "material", name="mat_floor", texture="tex_floor", texrepeat="32 32", reflectance="0.04")
    for name, rgba in {
        "mat_concrete": (0.64, 0.65, 0.63, 1.0),
        "mat_vault": (0.90, 0.42, 0.10, 1.0),       # high-vis Mirror's Edge orange vault lips
        "mat_platform": (0.24, 0.28, 0.34, 1.0),    # dark architectural slate decks
        "mat_skybridge": (0.20, 0.24, 0.30, 1.0),   # upper-tier catwalks
        "mat_wallrun": (0.18, 0.52, 0.62, 1.0),     # teal wall-run / hand-push panels
        "mat_pillar": (0.42, 0.45, 0.49, 1.0),
        "mat_ramp": (0.38, 0.42, 0.46, 1.0),
        "mat_step": (0.48, 0.50, 0.53, 1.0),
        "mat_wall": (0.46, 0.48, 0.47, 1.0),
        "mat_target_bg": (0.95, 0.95, 0.93, 1.0),
        "mat_target_ring": (0.14, 0.14, 0.16, 1.0),
        "mat_target_bull": (0.90, 0.14, 0.12, 1.0),
    }.items():
        ET.SubElement(asset, "material", name=name, rgba=_fmt(rgba), specular="0.22", shininess="0.22")

    wb = ET.SubElement(root, "worldbody")
    ET.SubElement(wb, "light", name="sun_main", directional="true", castshadow="true", pos="18 14 38", dir="-0.40 -0.30 -0.86", diffuse="1.08 1.05 0.98", ambient="0.34 0.36 0.38")
    ET.SubElement(wb, "light", name="sun_fill", directional="true", castshadow="false", pos="-20 -16 28", dir="0.45 0.35 -0.82", diffuse="0.48 0.50 0.54")
    ET.SubElement(wb, "geom", name="floor", type="plane", size="28 28 0.1", material="mat_floor")

    def add_box(name: str, pos, size, mat: str, kind: str = "solid", euler=None, record_sdf: bool = True) -> None:
        kw = {"name": name, "type": "box", "pos": _fmt(pos), "size": _fmt(size), "material": mat}
        if euler is not None:
            kw["euler"] = _fmt(euler)
        ET.SubElement(wb, "geom", **kw)
        if record_sdf:
            meta["obstacles"].append([
                round(float(pos[0]), 4), round(float(pos[1]), 4), round(float(pos[2]), 4),
                round(float(size[0]), 4), round(float(size[1]), 4), round(float(size[2]), 4),
                kind,
            ])

    def add_bullseye(bid: str, pos, yaw: float = 0.0, tier: int = 0, post_h: float = 0.65) -> None:
        body = ET.SubElement(wb, "body", name=f"target_{bid}", pos=_fmt(pos), euler=_fmt((0.0, 0.0, yaw)))
        ET.SubElement(body, "geom", name=f"tgt_{bid}_post", type="cylinder", pos=f"0 0 {-post_h:.3f}", size=f"0.032 {post_h:.3f}", material="mat_pillar")
        ET.SubElement(body, "geom", name=f"tgt_{bid}_outer", type="cylinder", pos="0 0 0", euler="0 1.5708 0", size="0.36 0.02", material="mat_target_bg")
        ET.SubElement(body, "geom", name=f"tgt_{bid}_mid", type="cylinder", pos="0.012 0 0", euler="0 1.5708 0", size="0.22 0.015", material="mat_target_ring")
        ET.SubElement(body, "geom", name=f"tgt_{bid}_bull", type="cylinder", pos="0.022 0 0", euler="0 1.5708 0", size="0.095 0.012", material="mat_target_bull")
        meta["bullseyes"].append({
            "id": bid,
            "pos": [round(float(pos[0]), 3), round(float(pos[1]), 3), round(float(pos[2]), 3)],
            "normal": [round(math.cos(yaw), 4), round(math.sin(yaw), 4), 0.0],
            "tier": tier,
        })

    # =========================================================================
    # 1. Outer 32m x 32m perimeter walls (3.6 m high)
    # =========================================================================
    for nm, p, sz in (
        ("wall_n", (0.0, 16.5, 1.8), (17.0, 0.5, 1.8)),
        ("wall_s", (0.0, -16.5, 1.8), (17.0, 0.5, 1.8)),
        ("wall_e", (16.5, 0.0, 1.8), (0.5, 17.0, 1.8)),
        ("wall_w", (-16.5, 0.0, 1.8), (0.5, 17.0, 1.8)),
    ):
        add_box(nm, p, sz, "mat_wall", kind="boundary", record_sdf=False)

    # =========================================================================
    # 2. TIER 2 (z = 2.40 m): Central Split Overwatch Citadel + 4 Skybridges
    #    1.45 m athletic gap-jump right across the center (x=-0.725 to +0.725)!
    # =========================================================================
    # Support columns under the Tier 2 split citadel (leaving ground run-through alleys!)
    for nm, cx, cy in (
        ("col_cw_n", -2.8,  1.6), ("col_cw_s", -2.8, -1.6),
        ("col_ce_n",  2.8,  1.6), ("col_ce_s",  2.8, -1.6),
    ):
        add_box(nm, (cx, cy, 1.12), (0.32, 0.32, 1.12), "mat_pillar", kind="pillar")

    # Tier 2 West & East Citadel Decks (top at z=2.40 m, slab 0.24 m thick)
    add_box("tier2_citadel_w", (-2.35, 0.0, 2.28), (1.60, 2.20, 0.12), "mat_skybridge", kind="platform_t2")
    add_box("tier2_citadel_e", ( 2.35, 0.0, 2.28), (1.60, 2.20, 0.12), "mat_skybridge", kind="platform_t2")
    # Orange speed-vault lips on the inner gap-jump edges of the Tier 2 citadel
    add_box("tier2_lip_w", (-0.85, 0.0, 2.44), (0.10, 2.15, 0.05), "mat_vault", kind="vault_lip")
    add_box("tier2_lip_e", ( 0.85, 0.0, 2.44), (0.10, 2.15, 0.05), "mat_vault", kind="vault_lip")
    # Half-height ballistic cover walls on Tier 2 citadel edges (force peek-and-shoot!)
    add_box("tier2_cover_w", (-3.80,  0.85, 2.82), (0.14, 1.15, 0.42), "mat_vault", kind="vault_wall")
    add_box("tier2_cover_e", ( 3.80, -0.85, 2.82), (0.14, 1.15, 0.42), "mat_vault", kind="vault_wall")

    # 4 Narrow High Skybridges (z=2.40 m, 1.30 m wide) radiating N, S, E, W
    add_box("skybridge_n", (0.0,  6.2, 2.28), (0.70, 3.60, 0.12), "mat_skybridge", kind="skybridge")
    add_box("skybridge_s", (0.0, -6.2, 2.28), (0.70, 3.60, 0.12), "mat_skybridge", kind="skybridge")
    add_box("skybridge_w", (-6.8, 0.0, 2.28), (2.50, 0.70, 0.12), "mat_skybridge", kind="skybridge")
    add_box("skybridge_e", ( 6.8, 0.0, 2.28), (2.50, 0.70, 0.12), "mat_skybridge", kind="skybridge")
    # Skybridge support columns
    for nm, cx, cy in (
        ("col_sbn",  0.0,  9.5), ("col_sbs",  0.0, -9.5),
        ("col_sbw", -9.0,  0.0), ("col_sbe",  9.0,  0.0),
    ):
        add_box(nm, (cx, cy, 1.12), (0.28, 0.28, 1.12), "mat_pillar", kind="pillar")

    # =========================================================================
    # 3. TIER 1 (z = 1.20 m): 4 Quadrant Parkour Decks + Gap-Jump Roofs + Steps
    # =========================================================================
    quads = [
        ("nw", -1.0,  1.0),
        ("ne",  1.0,  1.0),
        ("sw", -1.0, -1.0),
        ("se",  1.0, -1.0),
    ]
    for qname, sx, sy in quads:
        # Main Tier 1 deck (top at z = 1.20 m)
        add_box(f"deck_{qname}_main", (sx * 8.2, sy * 7.8, 0.60), (2.40, 2.20, 0.60), "mat_platform", kind="platform_t1")
        # Secondary Tier 1 jump-pad island separated by 1.45 m gap!
        add_box(f"deck_{qname}_pad", (sx * 3.8, sy * 8.8, 0.60), (1.25, 1.35, 0.60), "mat_platform", kind="gap_pad")
        # Orange waist-high vault parapet on deck outer edge (top at z = 2.02 m -> 0.82 m above deck)
        add_box(f"deck_{qname}_vault", (sx * 6.0, sy * 7.8, 1.61), (0.16, 1.80, 0.41), "mat_vault", kind="vault_wall")
        # Stepped climb blocks from Tier 0 -> Tier 1 (0.40 m, 0.80 m)
        add_box(f"step_{qname}_1", (sx * 11.4, sy * 6.4, 0.20), (0.65, 0.85, 0.20), "mat_step", kind="climb_step")
        add_box(f"step_{qname}_2", (sx * 11.4, sy * 8.1, 0.40), (0.65, 0.85, 0.40), "mat_step", kind="climb_step")
        # Stepped climb blocks from Tier 1 (1.20 m) -> Tier 2 skybridge (2.40 m)
        add_box(f"climb_{qname}_hi", (sx * 8.2, sy * 4.5, 0.90), (0.95, 0.95, 0.90), "mat_step", kind="mantle_block")
        # Sprint ramp leading up to Tier 1 deck
        pitch = -0.30 * sy
        add_box(f"ramp_{qname}", (sx * 8.2, sy * 11.6, 0.56), (1.15, 1.85, 0.10), "mat_ramp", kind="ramp", euler=(pitch, 0.0, 0.0))

    # =========================================================================
    # 4. TIER 0 (z = 0.0 m): Dense Sightline-Breaking Labyrinth Walls,
    #    Orange 0.82 m Speed-Vault Barriers, Wall-Run Panels, & Hurdles
    # =========================================================================
    # Sightline-breaking vertical monoliths (2.3 m tall, staggered to force peeking & strafing!)
    sightline_walls = [
        ("mono_n1", ( -3.5,  12.2, 1.15), (0.24, 1.90, 1.15)),
        ("mono_n2", (  3.5,  12.2, 1.15), (0.24, 1.90, 1.15)),
        ("mono_s1", ( -3.5, -12.2, 1.15), (0.24, 1.90, 1.15)),
        ("mono_s2", (  3.5, -12.2, 1.15), (0.24, 1.90, 1.15)),
        ("mono_w1", (-12.5,   3.0, 1.15), (1.70, 0.24, 1.15)),
        ("mono_w2", (-12.5,  -3.0, 1.15), (1.70, 0.24, 1.15)),
        ("mono_e1", ( 12.5,   3.0, 1.15), (1.70, 0.24, 1.15)),
        ("mono_e2", ( 12.5,  -3.0, 1.15), (1.70, 0.24, 1.15)),
    ]
    for nm, p, sz in sightline_walls:
        add_box(nm, p, sz, "mat_concrete", kind="sightline_wall")

    # Teal Wall-Run / Left-Hand Push-Off Panels (2.0 m high, angled along high-speed corridors)
    wallruns = [
        ("wallrun_nw", (-4.8,  4.8, 1.00), (1.50, 0.18, 1.00), (0.0, 0.0,  0.52)),
        ("wallrun_ne", ( 4.8,  4.8, 1.00), (1.50, 0.18, 1.00), (0.0, 0.0, -0.52)),
        ("wallrun_sw", (-4.8, -4.8, 1.00), (1.50, 0.18, 1.00), (0.0, 0.0, -0.52)),
        ("wallrun_se", ( 4.8, -4.8, 1.00), (1.50, 0.18, 1.00), (0.0, 0.0,  0.52)),
        ("wallrun_n",  ( 0.0, 13.8, 1.00), (2.10, 0.18, 1.00), None),
        ("wallrun_s",  ( 0.0,-13.8, 1.00), (2.10, 0.18, 1.00), None),
    ]
    for nm, p, sz, eu in wallruns:
        add_box(nm, p, sz, "mat_wallrun", kind="wallrun_panel", euler=eu)

    # Dense Ground-Level Orange 0.82 m One-Hand Speed-Vault Walls (8 walls!)
    ground_vaults = [
        ("gvault_c_n",  ( 0.0,  3.2, 0.41), (1.55, 0.22, 0.41)),
        ("gvault_c_s",  ( 0.0, -3.2, 0.41), (1.55, 0.22, 0.41)),
        ("gvault_w_m",  (-5.6,  0.0, 0.41), (0.22, 1.65, 0.41)),
        ("gvault_e_m",  ( 5.6,  0.0, 0.41), (0.22, 1.65, 0.41)),
        ("gvault_nw",   (-12.2, 10.5, 0.41), (1.60, 0.22, 0.41)),
        ("gvault_ne",   ( 12.2, 10.5, 0.41), (1.60, 0.22, 0.41)),
        ("gvault_sw",   (-12.2,-10.5, 0.41), (1.60, 0.22, 0.41)),
        ("gvault_se",   ( 12.2,-10.5, 0.41), (1.60, 0.22, 0.41)),
    ]
    for nm, p, sz in ground_vaults:
        add_box(nm, p, sz, "mat_vault", kind="vault_wall")

    # Low Hurdle Bars (0.46 m high) on outer sprint lanes
    hurdles = [
        ("hurdle_w1", (-13.5,  0.0, 0.23), (1.30, 0.16, 0.23)),
        ("hurdle_e1", ( 13.5,  0.0, 0.23), (1.30, 0.16, 0.23)),
        ("hurdle_n1", ( -7.2, 14.2, 0.23), (0.16, 1.30, 0.23)),
        ("hurdle_n2", (  7.2, 14.2, 0.23), (0.16, 1.30, 0.23)),
        ("hurdle_s1", ( -7.2,-14.2, 0.23), (0.16, 1.30, 0.23)),
        ("hurdle_s2", (  7.2,-14.2, 0.23), (0.16, 1.30, 0.23)),
    ]
    for nm, p, sz in hurdles:
        add_box(nm, p, sz, "mat_vault", kind="hurdle")

    # =========================================================================
    # 5. 24 Multi-Elevation Bullseye Targets across Tiers 0, 1, and 2
    #    (Forces rapid yaw + steep +/-28 deg pitch FCS snaps!)
    # =========================================================================
    # Tier 0 Ground Alley & Vault Peek Targets (z = 1.30 m)
    t0_targets = [
        ("T01", (-14.8,  -7.5, 1.30),  0.0),
        ("T02", (-14.8,   7.5, 1.30),  0.0),
        ("T03", ( 14.8,  -7.5, 1.30),  math.pi),
        ("T04", ( 14.8,   7.5, 1.30),  math.pi),
        ("T05", ( -6.5, -15.0, 1.30),  math.pi * 0.5),
        ("T06", (  6.5, -15.0, 1.30),  math.pi * 0.5),
        ("T07", ( -6.5,  15.0, 1.30), -math.pi * 0.5),
        ("T08", (  6.5,  15.0, 1.30), -math.pi * 0.5),
        ("T09", ( -2.0,  -4.2, 1.30),  0.0),
        ("T10", (  2.0,   4.2, 1.30),  math.pi),
    ]
    for bid, pos, yw in t0_targets:
        add_bullseye(bid, pos, yw, tier=0, post_h=0.65)

    # Tier 1 Mid-Deck Targets (z = 2.45 m, standing 1.25 m above Tier 1 decks)
    t1_targets = [
        ("T11", (-8.2,  7.8, 2.45), -0.6),
        ("T12", ( 8.2,  7.8, 2.45), -2.5),
        ("T13", (-8.2, -7.8, 2.45),  0.6),
        ("T14", ( 8.2, -7.8, 2.45),  2.5),
        ("T15", (-3.8,  8.8, 2.45), -math.pi * 0.5),
        ("T16", ( 3.8,  8.8, 2.45), -math.pi * 0.5),
        ("T17", (-3.8, -8.8, 2.45),  math.pi * 0.5),
        ("T18", ( 3.8, -8.8, 2.45),  math.pi * 0.5),
    ]
    for bid, pos, yw in t1_targets:
        add_bullseye(bid, pos, yw, tier=1, post_h=0.62)

    # Tier 2 Skybridge & Citadel Overwatch Targets (z = 3.55 m)
    t2_targets = [
        ("T19", (-2.35,  1.5, 3.55), -math.pi * 0.5),
        ("T20", ( 2.35, -1.5, 3.55),  math.pi * 0.5),
        ("T21", ( 0.0,   8.2, 3.55), -math.pi * 0.5),
        ("T22", ( 0.0,  -8.2, 3.55),  math.pi * 0.5),
        ("T23", (-7.8,   0.0, 3.55),  0.0),
        ("T24", ( 7.8,   0.0, 3.55),  math.pi),
    ]
    for bid, pos, yw in t2_targets:
        add_bullseye(bid, pos, yw, tier=2, post_h=0.58)

    # =========================================================================
    # 6. 8 Free-For-All Spawns across Tier 0 & Tier 1
    # =========================================================================
    ffa_spawns = [
        # 4 Ground-level corner/alley spawns (clear 2.0 m radius)
        (-14.0, -14.0, 0.0,  0.785),
        ( 14.0, -14.0, 0.0,  2.356),
        ( 14.0,  14.0, 0.0, -2.356),
        (-14.0,  14.0, 0.0, -0.785),
        # 4 Elevated Tier 1 deck spawns (z = 1.20 m, clear of deck bullseyes)
        ( -9.5,  -8.8, 1.20,  0.50),
        (  9.5,  -8.8, 1.20,  2.64),
        (  9.5,   8.8, 1.20, -2.64),
        ( -9.5,   8.8, 1.20, -0.50),
    ]
    for k, (sx, sy, sz, syaw) in enumerate(ffa_spawns):
        ET.SubElement(wb, "site", name=f"ffa_spawn_{k}", type="cylinder", pos=_fmt((sx, sy, sz + 0.01)), size="0.52 0.012", rgba="0.15 0.72 0.92 0.55")
        meta["spawns_ffa"].append([round(sx, 2), round(sy, 2), round(sz, 2), round(syaw, 4)])

    # =========================================================================
    # 7. High-Mobility Parkour + FCS Speedrun Loop Gates
    # =========================================================================
    meta["speedrun_gates"] = [
        {"name": "alley_sprint",    "xy": [-10.5, -13.5], "tier": 0, "skill": "sprint"},
        {"name": "hurdle_s1",       "xy": [ -7.2, -14.2], "tier": 0, "skill": "jump"},
        {"name": "ramp_se_up",      "xy": [  8.2, -11.6], "tier": 1, "skill": "climb"},
        {"name": "gap_se_pad",      "xy": [  3.8,  -8.8], "tier": 1, "skill": "gap_jump"},
        {"name": "citadel_gap_t2",  "xy": [  0.0,   0.0], "tier": 2, "skill": "gap_jump"},
        {"name": "wallrun_nw",      "xy": [ -4.8,   4.8], "tier": 0, "skill": "wall_push"},
        {"name": "vault_nw_finish", "xy": [-12.2,  10.5], "tier": 0, "skill": "vault_1h"},
    ]

    ET.indent(root, space="  ")
    ET.ElementTree(root).write(out_xml, encoding="utf-8", xml_declaration=True)
    meta_path = out_xml.with_name(out_xml.stem + "_meta.json")
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "scenes" / "parkour_ffa.xml")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    m = generate_parkour_ffa(args.out, seed=args.seed)
    print(f"Generated {args.out} ({len(m['obstacles'])} SDF obstacles, {len(m['bullseyes'])} bullseyes, {len(m['spawns_ffa'])} FFA spawns)")
