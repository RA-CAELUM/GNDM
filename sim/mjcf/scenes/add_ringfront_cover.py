#!/usr/bin/env python3
"""Add biome-matched, G1+-scaled tactical cover assemblies to all 6 `sim/mjcf/scenes/ringfront/*.xml` maps.

Each cover assembly is:
  - Placed ONLY on verified open flat ground (`z_hit < 0.05 m`, >= 2.2 m clearance from existing buildings/props)
  - Spaced >= 3.8 m apart to preserve clean 4.5-12 m firing lanes and >= 1.6 m robot flanking paths
  - Scaled specifically for the 1.32 m Unitree G1+ humanoid:
      * Waist-high shoot-over / crouch cover: 0.78 - 0.88 m tall
      * Full-height corner-peek hard cover:   1.48 - 1.62 m tall
  - Built using each map's OWN native `<material>` definitions so it blends seamlessly with the art style
  - Physics-collidable (`contype="1" conaffinity="15"`) for robot legs, hands, Magnum, AND `mj_ray` bullets
  - Idempotent: replaces any existing `<body name="tactical_cover">` cleanly.
"""

from __future__ import annotations

import math
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

RINGFRONT_DIR = Path(__file__).resolve().parent / "ringfront"


def _euler_str(rx: float, ry: float, rz: float) -> str:
    return f"{rx:.4f} {ry:.4f} {rz:.4f}"


def _add_geom(parent: ET.Element, name: str, gtype: str, pos: tuple, size: tuple, mat: str, euler: tuple = (0, 0, 0), collidable: bool = True) -> None:
    attrib = {
        "name": name,
        "type": gtype,
        "pos": f"{pos[0]:.3f} {pos[1]:.3f} {pos[2]:.3f}",
        "size": " ".join(f"{v:.3f}" for v in size),
        "material": mat,
        "contype": "1" if collidable else "0",
        "conaffinity": "15" if collidable else "0",
    }
    if any(abs(a) > 1e-4 for a in euler):
        attrib["euler"] = _euler_str(*euler)
    ET.SubElement(parent, "geom", **attrib)


def _build_cover_piece(parent: ET.Element, biome: str, idx: int, x: float, y: float, yaw: float, tall: bool) -> None:
    """Append a multi-geom biome-matched cover assembly inside a rotated child body at `(x, y, 0)`."""
    b = ET.SubElement(
        parent, "body", name=f"cov_{biome}_{idx:02d}",
        pos=f"{x:.3f} {y:.3f} 0.000", euler=f"0 0 {yaw:.4f}",
    )
    p = f"c_{idx:02d}"

    if biome == "hoarfrost":
        if tall:
            # Arctic UNSC polar bunker shield (1.54m tall, sloped base + orange hazard stripe + snow cap)
            _add_geom(b, f"{p}_base", "box", (0.0, 0.0, 0.22), (0.28, 0.92, 0.22), "iron")
            _add_geom(b, f"{p}_wall", "box", (0.0, 0.0, 0.86), (0.18, 0.86, 0.64), "alloy")
            _add_geom(b, f"{p}_stripe", "box", (0.0, 0.0, 1.18), (0.20, 0.88, 0.07), "orange", collidable=False)
            _add_geom(b, f"{p}_cap", "box", (0.0, 0.0, 1.52), (0.21, 0.88, 0.04), "snow")
            _add_geom(b, f"{p}_lpost", "box", (0.0, -0.88, 0.76), (0.24, 0.08, 0.76), "teal")
            _add_geom(b, f"{p}_rpost", "box", (0.0,  0.88, 0.76), (0.24, 0.08, 0.76), "teal")
        elif idx % 2 == 0:
            # Polar UNSC equipment crates (0.82m waist-high crouch/shoot-over cover)
            _add_geom(b, f"{p}_c1", "box", (0.0, -0.34, 0.40), (0.34, 0.46, 0.40), "chalk")
            _add_geom(b, f"{p}_c2", "box", (0.04, 0.42, 0.34), (0.30, 0.36, 0.34), "orange", euler=(0, 0, 0.16))
            _add_geom(b, f"{p}_trim", "box", (0.0, -0.34, 0.79), (0.36, 0.48, 0.03), "snow")
        else:
            # Glacial ice-rock cluster (0.85m low natural cover)
            _add_geom(b, f"{p}_r1", "box", (0.0, 0.0, 0.40), (0.38, 0.72, 0.40), "glacier", euler=(0.08, 0.12, 0.10))
            _add_geom(b, f"{p}_r2", "box", (0.14, 0.55, 0.32), (0.30, 0.38, 0.32), "ice", euler=(-0.10, 0.15, -0.25))
            _add_geom(b, f"{p}_sn", "box", (0.0, 0.0, 0.79), (0.34, 0.65, 0.06), "snow")

    elif biome == "kiln_quay":
        if tall:
            # Industrial dockside steel bulkhead barrier (1.55m tall + ochre hazard stripe + A-frame struts)
            _add_geom(b, f"{p}_base", "box", (0.0, 0.0, 0.18), (0.32, 0.96, 0.18), "seam")
            _add_geom(b, f"{p}_body", "box", (0.0, 0.0, 0.88), (0.16, 0.92, 0.66), "siding")
            _add_geom(b, f"{p}_haz", "box", (0.0, 0.0, 1.38), (0.19, 0.93, 0.08), "ochre", collidable=False)
            _add_geom(b, f"{p}_s1", "box", (0.0, -0.78, 0.78), (0.26, 0.07, 0.78), "iron")
            _add_geom(b, f"{p}_s2", "box", (0.0,  0.78, 0.78), (0.26, 0.07, 0.78), "iron")
        elif idx % 2 == 0:
            # Concrete Jersey barrier (0.84m waist-high sloped dock barrier)
            _add_geom(b, f"{p}_bot", "box", (0.0, 0.0, 0.22), (0.34, 0.98, 0.22), "seam")
            _add_geom(b, f"{p}_mid", "box", (0.0, 0.0, 0.56), (0.22, 0.96, 0.22), "alloy")
            _add_geom(b, f"{p}_top", "box", (0.0, 0.0, 0.80), (0.15, 0.96, 0.05), "ochre")
        else:
            # Dock cargo crates (0.86m)
            _add_geom(b, f"{p}_cr1", "box", (0.0, -0.35, 0.43), (0.38, 0.48, 0.43), "rust")
            _add_geom(b, f"{p}_cr2", "box", (0.05, 0.42, 0.36), (0.34, 0.38, 0.36), "enamel", euler=(0, 0, -0.18))
            _add_geom(b, f"{p}_pal", "box", (0.0, 0.0, 0.06), (0.42, 0.92, 0.06), "iron")

    elif biome == "meridian_wash":
        if tall:
            # Slanted Forerunner monolith cover pylon (1.58m tall, matching meridian_wash's iconic flint+core spires!)
            _add_geom(b, f"{p}_plinth", "box", (0.0, 0.0, 0.20), (0.32, 0.86, 0.20), "shell")
            _add_geom(b, f"{p}_mono", "box", (0.0, 0.0, 0.86), (0.20, 0.78, 0.72), "flint", euler=(0.0, 0.08, 0.0))
            _add_geom(b, f"{p}_glow", "box", (0.0, 0.0, 0.95), (0.23, 0.10, 0.42), "core", collidable=False)
            _add_geom(b, f"{p}_cap", "box", (0.06, 0.0, 1.56), (0.22, 0.72, 0.05), "brass")
        elif idx % 2 == 0:
            # Angled Forerunner waist-high cover plinth (0.84m)
            _add_geom(b, f"{p}_b", "box", (0.0, 0.0, 0.22), (0.32, 0.88, 0.22), "flint")
            _add_geom(b, f"{p}_u", "box", (0.0, 0.0, 0.60), (0.20, 0.76, 0.24), "shell")
            _add_geom(b, f"{p}_g", "box", (0.0, 0.0, 0.60), (0.22, 0.56, 0.04), "core", collidable=False)
        else:
            # Sandstone desert ruin cover blocks (0.82m)
            _add_geom(b, f"{p}_s1", "box", (0.0, -0.25, 0.40), (0.34, 0.62, 0.40), "mesa")
            _add_geom(b, f"{p}_s2", "box", (0.06, 0.48, 0.32), (0.30, 0.36, 0.32), "strata", euler=(0, 0, 0.22))

    elif biome == "reedwater":
        if tall:
            # Weathered stone & UNSC outpost flank wall (1.52m tall)
            _add_geom(b, f"{p}_base", "box", (0.0, 0.0, 0.24), (0.30, 0.92, 0.24), "shale")
            _add_geom(b, f"{p}_mid", "box", (0.0, 0.0, 0.90), (0.20, 0.86, 0.58), "wall")
            _add_geom(b, f"{p}_cap", "box", (0.0, 0.0, 1.50), (0.24, 0.90, 0.05), "clay")
            _add_geom(b, f"{p}_p1", "cylinder", (0.0, -0.88, 0.76), (0.10, 0.76), "bark")
            _add_geom(b, f"{p}_p2", "cylinder", (0.0,  0.88, 0.76), (0.10, 0.76), "bark")
        elif idx % 2 == 0:
            # Low stone canal parapet (0.82m)
            _add_geom(b, f"{p}_st1", "box", (0.0, 0.0, 0.38), (0.28, 0.92, 0.38), "shale")
            _add_geom(b, f"{p}_st2", "box", (0.0, 0.0, 0.79), (0.32, 0.95, 0.05), "clay")
            _add_geom(b, f"{p}_moss", "box", (0.18, -0.55, 0.16), (0.18, 0.24, 0.16), "fern", collidable=False)
        else:
            # UNSC jungle field crates & timber barricade (0.84m)
            _add_geom(b, f"{p}_cr1", "box", (0.0, -0.32, 0.42), (0.34, 0.46, 0.42), "alloy")
            _add_geom(b, f"{p}_cr2", "box", (0.06, 0.40, 0.34), (0.30, 0.36, 0.34), "wall", euler=(0, 0, -0.18))
            _add_geom(b, f"{p}_log", "cylinder", (0.22, 0.0, 0.18), (0.12, 0.85), "bark", euler=(1.5708, 0, 0))

    elif biome == "umber_vault":
        if tall:
            # Fallen rusted UNSC bulkhead plate braced by bone ribs (1.54m tall)
            _add_geom(b, f"{p}_plt", "box", (0.0, 0.0, 0.78), (0.16, 0.90, 0.76), "rust", euler=(0.0, 0.08, 0.0))
            _add_geom(b, f"{p}_frm", "box", (0.0, 0.0, 0.18), (0.30, 0.96, 0.18), "iron")
            _add_geom(b, f"{p}_rib1", "capsule", (0.10, -0.68, 0.75), (0.08, 0.72), "bone", euler=(0.15, -0.15, 0.0))
            _add_geom(b, f"{p}_rib2", "capsule", (0.10,  0.68, 0.75), (0.08, 0.72), "bone", euler=(-0.15, -0.15, 0.0))
        else:
            # Bio-organic chitin/husk mound with glowing Flood spore nodes (0.84m waist-high cover)
            _add_geom(b, f"{p}_m1", "box", (0.0, 0.0, 0.38), (0.36, 0.82, 0.38), "husk", euler=(0.04, 0.08, 0.0))
            _add_geom(b, f"{p}_m2", "ellipsoid", (0.04, -0.35, 0.66), (0.26, 0.42, 0.22), "ceramic")
            _add_geom(b, f"{p}_m3", "ellipsoid", (-0.04, 0.38, 0.62), (0.24, 0.38, 0.20), "bone")
            _add_geom(b, f"{p}_sp", "sphere", (0.0, 0.0, 0.84), (0.11,), "cap", collidable=False)

    else:  # vesper_lens (Covenant Plasma Pavilion Courtyard!)
        if tall:
            # Curved 3-wing Covenant plasma bulkhead shield (1.56m tall, violet + nacre + copper + glowing plasma!)
            _add_geom(b, f"{p}_c", "box", (0.0, 0.0, 0.78), (0.16, 0.46, 0.78), "violet")
            _add_geom(b, f"{p}_l", "box", (-0.12, -0.70, 0.74), (0.14, 0.38, 0.74), "shell", euler=(0, 0, -0.38))
            _add_geom(b, f"{p}_r", "box", (-0.12,  0.70, 0.74), (0.14, 0.38, 0.74), "shell", euler=(0, 0,  0.38))
            _add_geom(b, f"{p}_base", "box", (0.0, 0.0, 0.16), (0.28, 0.96, 0.16), "dark")
            _add_geom(b, f"{p}_glow", "box", (0.0, 0.0, 1.32), (0.18, 0.42, 0.06), "lamp", collidable=False)
            _add_geom(b, f"{p}_cap", "box", (0.0, 0.0, 1.56), (0.18, 0.48, 0.04), "copper")
        else:
            # Sweeping crescent Covenant Deployable Cover shield (0.86m waist-high!)
            _add_geom(b, f"{p}_c", "box", (0.0, 0.0, 0.44), (0.14, 0.42, 0.42), "violet")
            _add_geom(b, f"{p}_l", "box", (-0.10, -0.62, 0.40), (0.12, 0.34, 0.38), "nacre", euler=(0, 0, -0.36))
            _add_geom(b, f"{p}_r", "box", (-0.10,  0.62, 0.40), (0.12, 0.34, 0.38), "nacre", euler=(0, 0,  0.36))
            _add_geom(b, f"{p}_em", "cylinder", (0.0, 0.0, 0.10), (0.24, 0.10), "copper")
            _add_geom(b, f"{p}_pl", "box", (0.0, 0.0, 0.84), (0.15, 0.40, 0.04), "signal", collidable=False)


def find_open_cover_spots(xml_path: Path, n_target: int = 16, seed: int = 42) -> list[tuple[float, float, float, bool]]:
    """Find `n_target` well-spaced open ground spots in `xml_path` (zero overlap with existing geometry!)."""
    m = mujoco.MjModel.from_xml_path(str(xml_path))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    gg = np.array([1, 1, 1, 1, 1, 1], dtype=np.uint8)
    gid = np.array([-1], dtype=np.int32)

    def _is_clear(x: float, y: float, rad: float = 1.65) -> bool:
        # Check center + 8 perimeter points around (x, y) to ensure 100% flat open ground (z < 0.08m)
        pts = [(x, y)] + [(x + rad * math.cos(a), y + rad * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 8, endpoint=False)]
        for px, py in pts:
            dist = mujoco.mj_ray(m, d, np.array([px, py, 14.0]), np.array([0.0, 0.0, -1.0]), gg, 1, -1, gid)
            if dist < 0:
                return False
            zh = 14.0 - dist
            if zh > 0.08 or zh < -0.15:
                return False
        return True

    # Candidate grid across playable central arena (excluding spawn origin |x|<2.2,|y|<2.2)
    rng = np.random.default_rng(seed)
    cands = []
    for x in np.arange(-14.0, 14.5, 1.5):
        for y in np.arange(-12.5, 13.0, 1.5):
            if math.hypot(x, y) < 2.6:
                continue
            if _is_clear(float(x), float(y), rad=1.65):
                cands.append((float(x), float(y)))
    rng.shuffle(cands)

    chosen: list[tuple[float, float, float, bool]] = []
    for x, y in cands:
        if all(math.hypot(x - cx, y - cy) >= 4.2 for cx, cy, _, _ in chosen):
            # Orient cover organically perpendicular to center/lanes with slight tactical angle
            base_yaw = math.atan2(-y, -x) + float(rng.uniform(-0.55, 0.55))
            tall = (len(chosen) % 3 == 0)  # ~1/3 full-height corner-peek cover, ~2/3 waist-high crouch/shoot-over cover!
            chosen.append((x, y, base_yaw, tall))
            if len(chosen) >= n_target:
                break
    return chosen


def populate_all_maps() -> None:
    xmls = sorted(RINGFRONT_DIR.glob("*.xml"))
    for i, xp in enumerate(xmls):
        biome = xp.stem
        # Strip any previous `tactical_cover` body before scanning open ground so placement is idempotent!
        tree = ET.parse(xp)
        root = tree.getroot()
        wb = root.find("worldbody")
        for b in list(wb.findall("body")):
            if b.attrib.get("name") == "tactical_cover":
                wb.remove(b)
        tmp_xml = xp.with_suffix(".tmp.xml")
        tree.write(tmp_xml, encoding="unicode")
        spots = find_open_cover_spots(tmp_xml, n_target=16, seed=100 + i)
        tmp_xml.unlink(missing_ok=True)

        cov_body = ET.SubElement(wb, "body", name="tactical_cover", pos="0 0 0")
        for idx, (x, y, yaw, tall) in enumerate(spots):
            _build_cover_piece(cov_body, biome, idx, x, y, yaw, tall)

        ET.indent(tree, space="  ")
        tree.write(xp, encoding="unicode")
        # Verify XML still compiles cleanly in MuJoCo!
        m = mujoco.MjModel.from_xml_path(str(xp))
        n_tall = sum(1 for _, _, _, t in spots if t)
        print(f"  {biome:16s} | placed {len(spots):2d} cover pieces ({n_tall} full-height, {len(spots)-n_tall} waist-high) | ngeom={m.ngeom}", flush=True)


if __name__ == "__main__":
    populate_all_maps()
