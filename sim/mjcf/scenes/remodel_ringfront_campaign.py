#!/usr/bin/env python3
"""Break all 6 `ringfront` maps OUT of their square boxes into 85-95 m 5-Zone Halo Campaign Levels!

Each map becomes a true multi-zone Halo campaign mission with distinct macro flow (L-turn, S-curve,
Z-offset, U-turn) and spatial pacing (Open Staging -> Tight Enclosed Corridor -> Main Open Landmark
Vista -> Outbound Transition Choke -> Climax Extraction Chamber/Arena):

  1. `hoarfrost`     (L: West -> Center -> North)  ~85 m Polar Relay Breach
  2. `kiln_quay`     (S: West -> Center -> East)   ~98 m Dockside Freight Gauntlet
  3. `meridian_wash` (Z: SW   -> Center -> NE)     ~96 m Forerunner Desert Excavation
  4. `reedwater`     (L: South-> Center -> East)   ~86 m Hydro-Facility Infiltration
  5. `umber_vault`   (U: West -> Center -> South)  ~82 m Flood Hive Quarantine
  6. `vesper_lens`   (L: West -> Center -> North)  ~86 m Covenant Spire Sanctuary

Automatically:
  - Expands `<geom name="floor">` to `size="80 80 1"` and `<statistic extent="95"/>`
  - Punches real 3.2 m architectural breach portals through the original perimeter border walls
  - Builds Zones A, B, D, E OUTSIDE the original square box using each map's native `<material>`s
  - Saves `sim/mjcf/scenes/ringfront/campaign_zones.json` for automated per-zone evaluation!
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco

RINGFRONT_DIR = Path(__file__).resolve().parent / "ringfront"

BIOME_MATS = {
    "hoarfrost":     ("alloy",  "iron",   "snow",    "orange", "teal",   "chalk"),
    "kiln_quay":     ("siding", "iron",   "seam",    "ochre",  "rust",   "enamel"),
    "meridian_wash": ("flint",  "shell",  "mesa",    "core",   "brass",  "strata"),
    "reedwater":     ("wall",   "shale",  "clay",    "lamp",   "bark",   "alloy"),
    "umber_vault":   ("husk",   "iron",   "ceramic", "cap",    "bone",   "rust"),
    "vesper_lens":   ("violet", "dark",   "shell",   "lamp",   "copper", "nacre"),
}

# Original box half-extents (hx, hy) and border wall material/height for clean portal splitting
ORIG_BOX = {
    "hoarfrost":     (21.0, 22.0, "glacier", 0.55),
    "kiln_quay":     (27.0, 16.0, "iron",    0.75),
    "meridian_wash": (26.0, 20.0, "strata",  0.50),
    "reedwater":     (23.0, 18.0, "shale",   0.625),
    "umber_vault":   (20.0, 20.0, "shell",   1.275),
    "vesper_lens":   (22.0, 19.0, "dark",    0.625),
}


def _box(
    parent: ET.Element,
    name: str,
    pos: tuple[float, float, float],
    size: tuple[float, float, float],
    mat: str,
    euler: tuple[float, float, float] = (0.0, 0.0, 0.0),
    collidable: bool = True,
) -> None:
    attr = {
        "name": name,
        "type": "box",
        "pos": f"{pos[0]:.3f} {pos[1]:.3f} {pos[2]:.3f}",
        "size": f"{size[0]:.3f} {size[1]:.3f} {size[2]:.3f}",
        "material": mat,
        "contype": "1" if collidable else "0",
        "conaffinity": "15" if collidable else "0",
    }
    if any(abs(a) > 1e-4 for a in euler):
        attr["euler"] = f"{euler[0]:.4f} {euler[1]:.4f} {euler[2]:.4f}"
    ET.SubElement(parent, "geom", **attr)


def _add_corridor(
    parent: ET.Element,
    tag: str,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    width: float,
    height: float,
    mats: tuple[str, ...],
    roofed: bool = True,
    open_left: bool = False,
    open_right: bool = False,
) -> None:
    w_main, w_trim, w_roof, w_glow, w_acc, _ = mats
    dx, dy = x1 - x0, y1 - y0
    length = math.hypot(dx, dy)
    yaw = math.atan2(dy, dx)
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    b = ET.SubElement(parent, "body", name=f"corr_{tag}", pos=f"{cx:.3f} {cy:.3f} 0.000", euler=f"0 0 {yaw:.4f}")
    hl, hw, hh, wt = 0.5 * length, 0.5 * width, 0.5 * height, 0.18

    if not open_left:
        _box(b, f"{tag}_wl", (0.0, hw + wt, hh), (hl + 0.1, wt, hh), w_main)
        _box(b, f"{tag}_wlb", (0.0, hw + 0.02, 0.30), (hl, 0.04, 0.30), w_trim, collidable=False)
        _box(b, f"{tag}_wlg", (0.0, hw + 0.01, height - 0.38), (hl * 0.90, 0.03, 0.05), w_glow, collidable=False)
    if not open_right:
        _box(b, f"{tag}_wr", (0.0, -hw - wt, hh), (hl + 0.1, wt, hh), w_main)
        _box(b, f"{tag}_wrb", (0.0, -hw - 0.02, 0.30), (hl, 0.04, 0.30), w_trim, collidable=False)
        _box(b, f"{tag}_wrg", (0.0, -hw - 0.01, height - 0.38), (hl * 0.90, 0.03, 0.05), w_glow, collidable=False)

    if roofed:
        _box(b, f"{tag}_roof", (0.0, 0.0, height + 0.14), (hl + 0.15, hw + 2 * wt, 0.14), w_roof)
        n_ribs = max(2, int(length / 2.6))
        for ri in range(n_ribs):
            rx = -hl + (ri + 0.5) * (length / n_ribs)
            _box(b, f"{tag}_rt_{ri}", (rx, 0.0, height - 0.08), (0.14, hw + wt, 0.10), w_trim, collidable=False)
            if not open_left:
                _box(b, f"{tag}_rl_{ri}", (rx, hw - 0.03, hh), (0.12, 0.08, hh), w_acc, collidable=False)
            if not open_right:
                _box(b, f"{tag}_rr_{ri}", (rx, -hw + 0.03, hh), (0.12, 0.08, hh), w_acc, collidable=False)
        _box(b, f"{tag}_clt", (0.0, 0.0, height - 0.02), (hl * 0.86, 0.16, 0.02), w_glow, collidable=False)


def _add_zone_room(
    parent: ET.Element,
    tag: str,
    cx: float,
    cy: float,
    sx: float,
    sy: float,
    height: float,
    mats: tuple[str, ...],
    doors: dict[str, tuple[float, float]],
    roofed: bool = True,
    low_wall_open_sky: bool = False,
) -> None:
    """Build an exterior staging yard (`roofed=False, low_wall_open_sky=True`) or enclosed bunker (`roofed=True`)."""
    w_main, w_trim, w_roof, w_glow, w_acc, w_cov = mats
    b = ET.SubElement(parent, "body", name=f"zone_{tag}", pos=f"{cx:.3f} {cy:.3f} 0.000")
    hx, hy = 0.5 * sx, 0.5 * sy
    wh = 1.65 if low_wall_open_sky else height
    hh, wt = 0.5 * wh, 0.20

    for side in ("N", "S", "E", "W"):
        d_spec = doors.get(side)
        if side in ("N", "S"):
            wy = hy if side == "N" else -hy
            if d_spec is None:
                _box(b, f"{tag}_w_{side}", (0.0, wy, hh), (hx + wt, wt, hh), w_main)
            else:
                doff, dhw = d_spec
                if (doff - dhw) - (-hx) > 0.25:
                    s0, s1 = -hx, doff - dhw
                    _box(b, f"{tag}_w_{side}0", (0.5 * (s0 + s1), wy, hh), (0.5 * (s1 - s0), wt, hh), w_main)
                if hx - (doff + dhw) > 0.25:
                    s0, s1 = doff + dhw, hx
                    _box(b, f"{tag}_w_{side}1", (0.5 * (s0 + s1), wy, hh), (0.5 * (s1 - s0), wt, hh), w_main)
                # Portal framing + overhead lintel
                _box(b, f"{tag}_p0_{side}", (doff - dhw - 0.10, wy, 0.5 * height), (0.10, wt + 0.08, 0.5 * height), w_acc)
                _box(b, f"{tag}_p1_{side}", (doff + dhw + 0.10, wy, 0.5 * height), (0.10, wt + 0.08, 0.5 * height), w_acc)
                _box(b, f"{tag}_lin_{side}", (doff, wy, height - 0.25), (dhw + 0.24, wt + 0.08, 0.25), w_trim)
                _box(b, f"{tag}_gl_{side}", (doff, wy, height - 0.52), (dhw * 0.88, wt + 0.09, 0.05), w_glow, collidable=False)
        else:
            wx = hx if side == "E" else -hx
            if d_spec is None:
                _box(b, f"{tag}_w_{side}", (wx, 0.0, hh), (wt, hy + wt, hh), w_main)
            else:
                doff, dhw = d_spec
                if (doff - dhw) - (-hy) > 0.25:
                    s0, s1 = -hy, doff - dhw
                    _box(b, f"{tag}_w_{side}0", (wx, 0.5 * (s0 + s1), hh), (wt, 0.5 * (s1 - s0), hh), w_main)
                if hy - (doff + dhw) > 0.25:
                    s0, s1 = doff + dhw, hy
                    _box(b, f"{tag}_w_{side}1", (wx, 0.5 * (s0 + s1), hh), (wt, 0.5 * (s1 - s0), hh), w_main)
                _box(b, f"{tag}_p0_{side}", (wx, doff - dhw - 0.10, 0.5 * height), (wt + 0.08, 0.10, 0.5 * height), w_acc)
                _box(b, f"{tag}_p1_{side}", (wx, doff + dhw + 0.10, 0.5 * height), (wt + 0.08, 0.10, 0.5 * height), w_acc)
                _box(b, f"{tag}_lin_{side}", (wx, doff, height - 0.25), (wt + 0.08, dhw + 0.24, 0.25), w_trim)
                _box(b, f"{tag}_gl_{side}", (wx, doff, height - 0.52), (wt + 0.09, dhw * 0.88, 0.05), w_glow, collidable=False)

    if roofed:
        _box(b, f"{tag}_roof", (0.0, 0.0, height + 0.15), (hx + wt, hy + wt, 0.15), w_roof)
        _box(b, f"{tag}_lt1", (0.0, -hy * 0.35, height - 0.02), (hx * 0.65, 0.16, 0.02), w_glow, collidable=False)
        _box(b, f"{tag}_lt2", (0.0,  hy * 0.35, height - 0.02), (hx * 0.65, 0.16, 0.02), w_glow, collidable=False)

    # Biome-matched G1+-scaled tactical cover inside the zone (waist-high 0.84m + flanking 1.50m shield!)
    _box(b, f"{tag}_c1", (-hx * 0.30, -hy * 0.22, 0.42), (0.32, 0.95, 0.42), w_cov, euler=(0, 0, 0.22))
    _box(b, f"{tag}_c1t", (-hx * 0.30, -hy * 0.22, 0.84), (0.34, 0.95, 0.03), w_glow, euler=(0, 0, 0.22), collidable=False)
    _box(b, f"{tag}_c2", ( hx * 0.28,  hy * 0.24, 0.42), (0.32, 0.95, 0.42), w_trim, euler=(0, 0, -0.25))
    _box(b, f"{tag}_c3", ( 0.0,       -hy * 0.48, 0.76), (0.24, 0.85, 0.76), w_acc, euler=(0, 0, 0.15))
    _box(b, f"{tag}_c4", ( hx * 0.35, -hy * 0.25, 0.40), (0.45, 0.55, 0.40), w_cov, euler=(0, 0, 0.12))


def _split_perimeter_wall(wb: ET.Element, side: str, box_hx: float, box_hy: float, mat: str, hz: float, portal_coord: float, portal_hw: float = 1.65) -> None:
    """Replace one full perimeter border wall geom with two split segments leaving a real walkable portal!"""
    target_pos = {
        "W": (-box_hx, 0.0),
        "E": ( box_hx, 0.0),
        "S": (0.0, -box_hy),
        "N": (0.0,  box_hy),
    }[side]
    # Remove matching original border geom (or previously split geoms with name prefix `perim_{side}`)
    for g in list(wb.findall("geom")):
        if g.attrib.get("name", "").startswith(f"perim_{side}_"):
            wb.remove(g)
            continue
        if g.attrib.get("type") == "box" and g.attrib.get("pos"):
            px, py, _ = [float(v) for v in g.attrib["pos"].split()]
            if abs(px - target_pos[0]) < 0.25 and abs(py - target_pos[1]) < 0.25:
                wb.remove(g)

    if side in ("W", "E"):
        wx = -box_hx if side == "W" else box_hx
        if (portal_coord - portal_hw) - (-box_hy) > 0.2:
            y0, y1 = -box_hy, portal_coord - portal_hw
            _box(wb, f"perim_{side}_0", (wx, 0.5 * (y0 + y1), hz), (0.175, 0.5 * (y1 - y0), hz), mat)
        if box_hy - (portal_coord + portal_hw) > 0.2:
            y0, y1 = portal_coord + portal_hw, box_hy
            _box(wb, f"perim_{side}_1", (wx, 0.5 * (y0 + y1), hz), (0.175, 0.5 * (y1 - y0), hz), mat)
    else:
        wy = -box_hy if side == "S" else box_hy
        if (portal_coord - portal_hw) - (-box_hx) > 0.2:
            x0, x1 = -box_hx, portal_coord - portal_hw
            _box(wb, f"perim_{side}_0", (0.5 * (x0 + x1), wy, hz), (0.5 * (x1 - x0), 0.175, hz), mat)
        if box_hx - (portal_coord + portal_hw) > 0.2:
            x0, x1 = portal_coord + portal_hw, box_hx
            _box(wb, f"perim_{side}_1", (0.5 * (x0 + x1), wy, hz), (0.5 * (x1 - x0), 0.175, hz), mat)


def build_out_of_box_campaign(biome: str, wb: ET.Element, parent: ET.Element) -> dict:
    """Extend `biome` outward across 5 distinct connected zones (~85-98 m total campaign length!)."""
    mats = BIOME_MATS[biome]
    hx, hy, pmat, phz = ORIG_BOX[biome]

    if biome == "hoarfrost":
        _split_perimeter_wall(wb, "W", hx, hy, pmat, phz, portal_coord=-6.0, portal_hw=1.65)
        _split_perimeter_wall(wb, "N", hx, hy, pmat, phz, portal_coord= 4.0, portal_hw=1.65)
        _add_zone_room(parent, "A_drop_pad", -38.5, -6.0, 14.0, 12.0, 3.3, mats, doors={"E": (0.0, 1.45)}, roofed=False, low_wall_open_sky=True)
        _add_corridor(parent, "B_polar_tun", -31.5, -6.0, -20.5, -6.0, 3.0, 3.2, mats, roofed=True)
        _add_corridor(parent, "D_glacier_tr", 4.0, 21.5, 4.0, 32.5, 3.0, 3.2, mats, roofed=True, open_left=True)
        _add_zone_room(parent, "E_relay_bnk", 4.0, 39.5, 15.0, 14.0, 3.6, mats, doors={"S": (0.0, 1.50)}, roofed=True)
        aabbs = [(-38.5, -6.0, 8.2, 7.2), (-26.0, -6.0, 6.2, 2.5), (4.0, 27.0, 2.5, 6.2), (4.0, 39.5, 8.6, 8.2)]
        return {"flow": "L (West->Center->North)", "spawn": [-43.0, -6.0, 0.0], "zones": {"A": [-38.5, -6.0], "B": [-26.0, -6.0], "C": [0.0, 0.0], "D": [4.0, 27.0], "E": [4.0, 39.5]}, "_aabbs": aabbs}

    elif biome == "kiln_quay":
        _split_perimeter_wall(wb, "W", hx, hy, pmat, phz, portal_coord=-5.0, portal_hw=1.65)
        _split_perimeter_wall(wb, "E", hx, hy, pmat, phz, portal_coord= 5.0, portal_hw=1.65)
        _add_zone_room(parent, "A_cargo_yd", -44.5, -5.0, 14.0, 13.0, 3.4, mats, doors={"E": (0.0, 1.50)}, roofed=False, low_wall_open_sky=True)
        _add_corridor(parent, "B_customs", -37.5, -5.0, -26.5, -5.0, 3.0, 3.3, mats, roofed=True)
        _add_corridor(parent, "D_dock_tun", 26.5, 5.0, 37.5, 5.0, 3.0, 3.3, mats, roofed=True)
        _add_zone_room(parent, "E_harbor_ctl", 45.0, 5.0, 15.0, 14.0, 3.6, mats, doors={"W": (0.0, 1.50)}, roofed=True)
        aabbs = [(-44.5, -5.0, 8.2, 7.6), (-32.0, -5.0, 6.2, 2.5), (32.0, 5.0, 6.2, 2.5), (45.0, 5.0, 8.6, 8.2)]
        return {"flow": "S (West->Center->East)", "spawn": [-49.0, -5.0, 0.0], "zones": {"A": [-44.5, -5.0], "B": [-32.0, -5.0], "C": [0.0, 0.0], "D": [32.0, 5.0], "E": [45.0, 5.0]}, "_aabbs": aabbs}

    elif biome == "meridian_wash":
        _split_perimeter_wall(wb, "W", hx, hy, pmat, phz, portal_coord=-8.0, portal_hw=1.70)
        _split_perimeter_wall(wb, "E", hx, hy, pmat, phz, portal_coord= 8.0, portal_hw=1.70)
        _add_zone_room(parent, "A_canyon", -43.5, -8.0, 14.0, 13.0, 3.5, mats, doors={"E": (0.0, 1.55)}, roofed=False, low_wall_open_sky=True)
        _add_corridor(parent, "B_ruin_tun", -36.5, -8.0, -25.5, -8.0, 3.1, 3.4, mats, roofed=True)
        _add_corridor(parent, "D_causeway", 25.5, 8.0, 36.5, 8.0, 3.1, 3.4, mats, roofed=True, open_right=True)
        _add_zone_room(parent, "E_sanctum", 44.0, 8.0, 15.0, 14.0, 3.8, mats, doors={"W": (0.0, 1.55)}, roofed=False, low_wall_open_sky=True)
        aabbs = [(-43.5, -8.0, 8.2, 7.6), (-31.0, -8.0, 6.2, 2.5), (31.0, 8.0, 6.2, 2.5), (44.0, 8.0, 8.6, 8.2)]
        return {"flow": "Z (SW->Center->NE)", "spawn": [-48.0, -8.0, 0.0], "zones": {"A": [-43.5, -8.0], "B": [-31.0, -8.0], "C": [0.0, 0.0], "D": [31.0, 8.0], "E": [44.0, 8.0]}, "_aabbs": aabbs}

    elif biome == "reedwater":
        _split_perimeter_wall(wb, "S", hx, hy, pmat, phz, portal_coord=-5.0, portal_hw=1.65)
        _split_perimeter_wall(wb, "E", hx, hy, pmat, phz, portal_coord= 4.0, portal_hw=1.65)
        _add_zone_room(parent, "A_beach", -5.0, -35.5, 14.0, 13.0, 3.3, mats, doors={"N": (0.0, 1.50)}, roofed=False, low_wall_open_sky=True)
        _add_corridor(parent, "B_culvert", -5.0, -29.0, -5.0, -17.5, 3.0, 3.2, mats, roofed=True)
        _add_corridor(parent, "D_canopy", 22.5, 4.0, 33.5, 4.0, 3.0, 3.2, mats, roofed=True, open_right=True)
        _add_zone_room(parent, "E_pump_hq", 41.0, 4.0, 15.0, 14.0, 3.5, mats, doors={"W": (0.0, 1.50)}, roofed=True)
        aabbs = [(-5.0, -35.5, 8.2, 7.6), (-5.0, -23.0, 2.5, 6.2), (28.0, 4.0, 6.2, 2.5), (41.0, 4.0, 8.6, 8.2)]
        return {"flow": "L (South->Center->East)", "spawn": [-5.0, -40.0, 1.5708], "zones": {"A": [-5.0, -35.5], "B": [-5.0, -23.0], "C": [0.0, 0.0], "D": [28.0, 4.0], "E": [41.0, 4.0]}, "_aabbs": aabbs}

    elif biome == "umber_vault":
        _split_perimeter_wall(wb, "W", hx, hy, pmat, phz, portal_coord= 6.0, portal_hw=1.55)
        _split_perimeter_wall(wb, "S", hx, hy, pmat, phz, portal_coord= 6.0, portal_hw=1.55)
        _add_zone_room(parent, "A_airlock", -36.5, 6.0, 13.0, 11.0, 3.1, mats, doors={"E": (0.0, 1.40)}, roofed=True)
        _add_corridor(parent, "B_quar_chk", -30.0, 6.0, -19.5, 6.0, 2.7, 3.0, mats, roofed=True)
        _add_corridor(parent, "D_bone_tun", 6.0, -19.5, 6.0, -30.0, 2.7, 3.0, mats, roofed=True)
        _add_zone_room(parent, "E_brood", 6.0, -37.0, 14.0, 14.0, 3.4, mats, doors={"N": (0.0, 1.45)}, roofed=True)
        aabbs = [(-36.5, 6.0, 7.6, 6.6), (-24.5, 6.0, 6.0, 2.4), (6.0, -24.5, 2.4, 6.0), (6.0, -37.0, 8.2, 8.2)]
        return {"flow": "U (West->Center->South)", "spawn": [-41.0, 6.0, 0.0], "zones": {"A": [-36.5, 6.0], "B": [-24.5, 6.0], "C": [0.0, 0.0], "D": [6.0, -24.5], "E": [6.0, -37.0]}, "_aabbs": aabbs}

    else:  # vesper_lens (Covenant Spire Sanctuary — L: West -> Center -> North)
        _split_perimeter_wall(wb, "W", hx, hy, pmat, phz, portal_coord=-6.0, portal_hw=1.70)
        _split_perimeter_wall(wb, "N", hx, hy, pmat, phz, portal_coord= 6.0, portal_hw=1.70)
        _add_zone_room(parent, "A_grav_pad", -39.5, -6.0, 14.0, 13.0, 3.5, mats, doors={"E": (0.0, 1.55)}, roofed=False, low_wall_open_sky=True)
        _add_corridor(parent, "B_board_gal", -32.5, -6.0, -21.5, -6.0, 3.1, 3.4, mats, roofed=True)
        _add_corridor(parent, "D_cloister", 6.0, 18.5, 6.0, 29.5, 3.1, 3.4, mats, roofed=True)
        _add_zone_room(parent, "E_sanctum", 6.0, 37.0, 16.0, 15.0, 3.8, mats, doors={"S": (0.0, 1.55)}, roofed=True)
        aabbs = [(-39.5, -6.0, 8.2, 7.6), (-27.0, -6.0, 6.2, 2.5), (6.0, 24.0, 2.5, 6.2), (6.0, 37.0, 9.0, 8.6)]
        return {"flow": "L (West->Center->North)", "spawn": [-44.0, -6.0, 0.0], "zones": {"A": [-39.5, -6.0], "B": [-27.0, -6.0], "C": [0.0, 0.0], "D": [6.0, 24.0], "E": [6.0, 37.0]}, "_aabbs": aabbs}


def _carve_overlapping_backdrop(root: ET.Element, aabbs: list[tuple[float, float, float, float]]) -> int:
    """Remove visual-only (`contype=0`) outer cliff/skirt mesh geoms that poke directly inside Zones A/B/D/E."""
    # Build mesh_name -> (min_x, max_x, min_y, max_y) lookup from <asset><mesh vertex="...">
    mesh_bounds: dict[str, tuple[float, float, float, float]] = {}
    asset = root.find("asset")
    if asset is not None:
        for me in asset.findall("mesh"):
            mn = me.attrib.get("name", "")
            vtxt = me.attrib.get("vertex", "")
            if mn and vtxt:
                vals = [float(x) for x in vtxt.split()]
                xs = vals[0::3]
                ys = vals[1::3]
                if xs and ys:
                    mesh_bounds[mn] = (min(xs), max(xs), min(ys), max(ys))

    wb = root.find("worldbody")
    removed = 0
    def _clean_elem(parent: ET.Element, ox: float, oy: float) -> None:
        nonlocal removed
        for child in list(parent):
            if child.tag == "body":
                if child.attrib.get("name") in ("campaign_progression", "tactical_cover"):
                    continue
                bp = [float(v) for v in child.attrib.get("pos", "0 0 0").split()]
                _clean_elem(child, ox + bp[0], oy + bp[1])
            elif child.tag == "geom" and child.attrib.get("contype") == "0":
                gp = [float(v) for v in child.attrib.get("pos", "0 0 0").split()]
                gx, gy = ox + gp[0], oy + gp[1]
                mn = child.attrib.get("mesh", "")
                if mn in mesh_bounds:
                    x0, x1, y0, y1 = mesh_bounds[mn]
                    bx0, bx1, by0, by1 = gx + x0, gx + x1, gy + y0, gy + y1
                else:
                    sz = [float(v) for v in child.attrib.get("size", "0.5 0.5 0.5").split()]
                    rx = sz[0]
                    ry = sz[1] if len(sz) > 1 else sz[0]
                    bx0, bx1, by0, by1 = gx - rx, gx + rx, gy - ry, gy + ry
                # Only prune backdrop geoms outside the inner landmark yard (so inner landmarks stay 100% untouched!)
                if any(bx1 > cx - hx and bx0 < cx + hx and by1 > cy - hy and by0 < cy + hy for cx, cy, hx, hy in aabbs):
                    parent.remove(child)
                    removed += 1
    _clean_elem(wb, 0.0, 0.0)
    return removed


def remodel_all() -> None:
    manifest = {}
    for biome in sorted(BIOME_MATS.keys()):
        xp = RINGFRONT_DIR / f"{biome}.xml"
        tree = ET.parse(xp)
        root = tree.getroot()
        wb = root.find("worldbody")

        stat = root.find("statistic")
        if stat is not None:
            stat.attrib["extent"] = "95"
        for g in wb.findall("geom"):
            if g.attrib.get("name") == "floor" and g.attrib.get("type") == "plane":
                g.attrib["size"] = "85 85 1"

        for b in list(wb.findall("body")):
            if b.attrib.get("name") == "campaign_progression":
                wb.remove(b)

        camp_body = ET.SubElement(wb, "body", name="campaign_progression", pos="0 0 0")
        info = build_out_of_box_campaign(biome, wb, camp_body)
        aabbs = info.pop("_aabbs")
        n_carved = _carve_overlapping_backdrop(root, aabbs)
        manifest[biome] = info

        ET.indent(tree, space="  ")
        tree.write(xp, encoding="unicode")
        m = mujoco.MjModel.from_xml_path(str(xp))
        print(f"  {biome:16s} | {info['flow']:24s} | carved {n_carved:2d} cliff overlaps | ngeom={m.ngeom}", flush=True)

    (RINGFRONT_DIR / "campaign_zones.json").write_text(json.dumps(manifest, indent=2))
    print(f"Saved campaign zone manifest -> {RINGFRONT_DIR / 'campaign_zones.json'}")


if __name__ == "__main__":
    remodel_all()
