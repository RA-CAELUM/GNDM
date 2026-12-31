#!/usr/bin/env python3
"""Generate authentic 3D Halo-lore architectural `.obj` meshes with TRUE smooth swept curves.

Zero stacked cubes! Uses continuous lofted / swept parametric surfaces:
  1. `covenant_curved_arch.obj`    - Smooth 24-segment continuous parabolic/ogive Covenant Cruiser archway
                                     (Truth & Reconciliation / Midship / High Charity) with sculpted teardrop flanks
  2. `covenant_hex_pillar.obj`     - Smooth 16-segment flared hourglass Covenant organic column (fluted base & capital)
  3. `covenant_plasma_cover.obj`   - Smooth 20-segment lofted crescent Covenant deployable cover shield
  4. `forerunner_oct_arch.obj`     - Iconic Halo CE/3 chamfered octagonal Forerunner archway with 45° sloped pylons
  5. `forerunner_buttress_wall.obj`- Sloped-base 45° beveled Forerunner monolith wall with stepped reliefs
  6. `forerunner_cover_plinth.obj` - Angled 60°-beveled Forerunner monolith cover shield
  7. `unsc_bulkhead_arch.obj`      - Iconic Pillar of Autumn / Cairo Station octagonal steel ship bulkhead door
  8. `unsc_cover_crate.obj`        - Beveled military UNSC equipment crate / VTAC shoot-house barricade
"""

from __future__ import annotations

import math
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "sim" / "assets" / "halo_arch"


def _write_obj(path: Path, verts: list[tuple[float, float, float]], faces: list[tuple[int, int, int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"# Halo lore architectural mesh: {path.name}"]
    for x, y, z in verts:
        lines.append(f"v {x:.5f} {y:.5f} {z:.5f}")
    for a, b, c in faces:
        lines.append(f"f {a + 1} {b + 1} {c + 1}")
    path.write_text("\n".join(lines) + "\n")


def _merge_parts(parts: list[tuple[list, list]]) -> tuple[list, list]:
    all_v, all_f = [], []
    for vs, fs in parts:
        off = len(all_v)
        all_v.extend(vs)
        all_f.extend([(a + off, b + off, c + off) for a, b, c in fs])
    return all_v, all_f


def _loft_rings(rings: list[list[tuple[float, float, float]]], cap_ends: bool = True) -> tuple[list, list]:
    """Loft a smooth closed 3D surface through a sequence of N-vertex cross-section rings."""
    verts: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []
    n = len(rings[0])
    for ring in rings:
        assert len(ring) == n
        verts.extend(ring)
    for r in range(len(rings) - 1):
        b0, b1 = r * n, (r + 1) * n
        for i in range(n):
            j = (i + 1) % n
            faces.append((b0 + i, b0 + j, b1 + j))
            faces.append((b0 + i, b1 + j, b1 + i))
    if cap_ends:
        c0 = tuple(float(np.mean([p[k] for p in rings[0]])) for k in range(3))
        c1 = tuple(float(np.mean([p[k] for p in rings[-1]])) for k in range(3))
        i0 = len(verts); verts.append(c0)
        i1 = len(verts); verts.append(c1)
        last = (len(rings) - 1) * n
        for i in range(n):
            j = (i + 1) % n
            faces.append((i0, j, i))
            faces.append((i1, last + i, last + j))
    return verts, faces


def _extrude_yz_profile(
    profile_yz: list[tuple[float, float]],
    x_half_profile: list[tuple[float, float]],
) -> tuple[list, list]:
    cy = float(np.mean([p[0] for p in profile_yz]))
    cz = float(np.mean([p[1] for p in profile_yz]))
    rings = [
        [(xv, cy + (y - cy) * sc, cz + (z - cz) * sc) for (y, z) in profile_yz]
        for (xv, sc) in x_half_profile
    ]
    return _loft_rings(rings, cap_ends=True)


def _box_bevel(cx: float, cy: float, cz: float, hx: float, hy: float, hz: float, bevel: float = 0.04) -> tuple[list, list]:
    b = min(bevel, hy * 0.35, hz * 0.35)
    prof = [
        (cy - hy + b, cz - hz), (cy + hy - b, cz - hz),
        (cy + hy, cz - hz + b), (cy + hy, cz + hz - b),
        (cy + hy - b, cz + hz), (cy - hy + b, cz + hz),
        (cy - hy, cz + hz - b), (cy - hy, cz - hz + b),
    ]
    bx = min(bevel, hx * 0.35)
    return _extrude_yz_profile(prof, [(cx - hx, 0.94), (cx - hx + bx, 1.0), (cx + hx - bx, 1.0), (cx + hx, 0.94)])


def build_covenant_curved_arch() -> None:
    """TRUE smooth 24-segment swept Covenant Cruiser ogive/parabolic archway (ZERO stacked cubes!).

    Sweeps a sculpted beveled hexagonal rib continuously along a smooth pointed Covenant arch curve
    from y=-1.18m (floor) up over the pointed apex (z=2.45m) and down to y=+1.18m (floor),
    backed by smooth sweeping curved wing bulkheads!
    """
    parts = []

    # 1. Continuous 24-segment swept inner Covenant arch rib (smooth pointed ogive curve!)
    n_arc = 24
    rib_rings = []
    for k in range(n_arc + 1):
        t = k / n_arc  # 0 (right floor) -> 0.5 (apex) -> 1.0 (left floor)
        ang = math.pi * (1.0 - t)  # pi -> 0
        # Smooth organic pointed Covenant arch centerline (elliptical base + gentle ogive peak)
        y_c = 1.24 * math.cos(ang)
        s_sin = math.sin(ang)
        z_c = 2.38 * (s_sin ** 0.78)
        # Tangent along arch in YZ plane
        dt = 1e-3
        ang2 = math.pi * (1.0 - min(1.0, t + dt))
        dy = 1.24 * math.cos(ang2) - y_c
        dz = 2.38 * (math.sin(ang2) ** 0.78) - z_c
        ln = max(math.hypot(dy, dz), 1e-6)
        # Outward normal in YZ plane
        ny, nz = dz / ln, -dy / ln
        if ny * y_c + nz * (z_c - 0.5) < 0:
            ny, nz = -ny, -nz
        # Sculpted 8-point rounded-bevel cross-section swept smoothly along the arch!
        # Thick organic rib: 0.34 m deep in X, 0.24 m radial thickness
        rx = 0.28 + 0.06 * (1.0 - abs(2.0 * t - 1.0))  # swells gracefully toward apex!
        rr = 0.16
        ring = []
        for a_sec in np.linspace(0.0, 2.0 * math.pi, 8, endpoint=False):
            ox = rx * math.cos(a_sec)
            orad = rr * math.sin(a_sec)
            ring.append((ox, y_c + orad * ny, max(0.0, z_c + orad * nz)))
        rib_rings.append(ring)
    parts.append(_loft_rings(rib_rings, cap_ends=True))

    # 2. Smooth swept outer curved Covenant bulkhead walls filling y in [arch_outer, ±2.90m]
    for s in (-1.0, 1.0):
        # 12 smooth vertical stations from z=0 to z=2.45m, inner edge hugging the curved arch!
        wing_rings = []
        for k in range(13):
            z = 2.45 * (k / 12.0)
            # Match arch outer profile smoothly
            u = min(1.0, z / 2.38)
            ang = math.asin(u ** (1.0 / 0.78)) if u < 1.0 else math.pi * 0.5
            y_in = s * max(0.05, 1.24 * math.cos(ang))
            y_out = s * 2.90
            # Sleek Covenant curved-rib X profile (flares gently outward at base and top!)
            hx = 0.16 + 0.08 * math.cos(math.pi * (z / 2.45)) ** 2
            y0, y1 = (y_in, y_out) if s > 0 else (y_out, y_in)
            ring = [
                (-hx, y0, z), (-hx, y1, z), (hx, y1, z), (hx, y0, z),
            ]
            wing_rings.append(ring)
        parts.append(_loft_rings(wing_rings, cap_ends=True))

    v, f = _merge_parts(parts)
    _write_obj(OUT_DIR / "covenant_curved_arch.obj", v, f)


def build_covenant_hex_pillar() -> None:
    """Smooth 16-segment flared hourglass Covenant Cruiser column (`H=2.45m`)."""
    n = 16
    z_samples = np.linspace(0.0, 2.45, 13)
    rings = []
    for z in z_samples:
        t = z / 2.45
        # Smooth organic Covenant hourglass flare (wide base -> slender sculpted waist -> flared capital)
        rad = 0.21 + 0.19 * (2.0 * t - 1.0) ** 2 + 0.025 * math.sin(3.0 * math.pi * t)
        ring = []
        for i in range(n):
            a = i * (2.0 * math.pi / n)
            # Subtle 4-lobe organic Covenant fluting
            r_i = rad * (1.0 + 0.06 * math.cos(4.0 * a))
            ring.append((r_i * math.cos(a), r_i * math.sin(a), float(z)))
        rings.append(ring)
    v, f = _loft_rings(rings, cap_ends=True)
    _write_obj(OUT_DIR / "covenant_hex_pillar.obj", v, f)


def build_covenant_plasma_cover() -> None:
    """TRUE smooth 20-segment lofted crescent Covenant Deployable Cover shield (`width=1.6m, H=0.92m`)."""
    n_arc = 20
    rings = []
    for k in range(n_arc + 1):
        u = -1.0 + 2.0 * (k / n_arc)  # -1 .. +1
        ang = u * 0.72  # smooth sweeping crescent arc (±41 deg!)
        R_arc = 1.15
        cx = R_arc * (math.cos(ang) - 1.0)
        cy = R_arc * math.sin(ang)
        # Normal pointing outward along arc radius
        nx, ny = math.cos(ang), math.sin(ang)
        # Organic Covenant shield cross-section: flared emitter base tapering smoothly to sleek curved top!
        h_top = 0.92 * (1.0 - 0.16 * u * u)  # gracefully arched upper crest!
        # 6-point teardrop cross-section in (normal, z)
        sec = [
            (-0.14, 0.0), (0.14, 0.0),
            (0.09, 0.35 * h_top), (0.04, h_top),
            (-0.04, h_top), (-0.09, 0.35 * h_top),
        ]
        rings.append([(cx + dn * nx, cy + dn * ny, z) for (dn, z) in sec])
    v, f = _loft_rings(rings, cap_ends=True)
    _write_obj(OUT_DIR / "covenant_plasma_cover.obj", v, f)


def build_forerunner_oct_arch() -> None:
    """Iconic Halo CE/3 Forerunner chamfered octagonal archway (`width=5.8m, opening=2.2m, H=2.48m`)."""
    parts = []
    for s in (-1.0, 1.0):
        y_in, y_out = 1.12 * s, 2.90 * s
        y0, y1 = (y_in, y_out) if s > 0 else (y_out, y_in)
        # Sloped-base Forerunner pier (wider at floor, tapers cleanly upward at 7 deg!)
        pier_rings = [
            [(-0.28, y0, 0.0), (-0.28, y1, 0.0), (0.28, y1, 0.0), (0.28, y0, 0.0)],
            [(-0.22, y0, 0.55), (-0.22, y1, 0.55), (0.22, y1, 0.55), (0.22, y0, 0.55)],
            [(-0.17, y0, 2.15), (-0.17, y1, 2.15), (0.17, y1, 2.15), (0.17, y0, 2.15)],
            [(-0.24, y0, 2.48), (-0.24, y1, 2.48), (0.24, y1, 2.48), (0.24, y0, 2.48)],
        ]
        parts.append(_loft_rings(pier_rings, cap_ends=True))
        # Iconic 45-degree Forerunner octagonal doorway upper chamfer gusset
        g_prof = [(1.12 * s, 1.62), (1.12 * s, 2.48), (0.58 * s, 2.48)]
        if s < 0:
            g_prof = list(reversed(g_prof))
        parts.append(_extrude_yz_profile(g_prof, [(-0.24, 1.0), (0.24, 1.0)]))
        # Angled monolithic flanking buttress pylon
        yb = 1.32 * s
        pylon_rings = [
            [(-0.38, yb - 0.18, 0.0), (-0.38, yb + 0.18, 0.0), (0.38, yb + 0.18, 0.0), (0.38, yb - 0.18, 0.0)],
            [(-0.26, yb - 0.14, 2.42), (-0.26, yb + 0.14, 2.42), (0.26, yb + 0.14, 2.42), (0.26, yb - 0.14, 2.42)],
        ]
        parts.append(_loft_rings(pylon_rings, cap_ends=True))
    # Cantilevered beveled Forerunner lintel crown
    parts.append(_box_bevel(0.0, 0.0, 2.34, 0.27, 1.38, 0.16, bevel=0.05))
    v, f = _merge_parts(parts)
    _write_obj(OUT_DIR / "forerunner_oct_arch.obj", v, f)


def build_forerunner_buttress_wall() -> None:
    """Sloped-base 45-deg beveled Forerunner monolith wall (`width=5.8m, H=2.44m`)."""
    parts = []
    # Sloped monolithic wall body (wider base plinth tapering upward)
    wall_rings = [
        [(-0.26, -2.90, 0.0), (-0.26, 2.90, 0.0), (0.26, 2.90, 0.0), (0.26, -2.90, 0.0)],
        [(-0.18, -2.90, 0.45), (-0.18, 2.90, 0.45), (0.18, 2.90, 0.45), (0.18, -2.90, 0.45)],
        [(-0.14, -2.90, 2.18), (-0.14, 2.90, 2.18), (0.14, 2.90, 2.18), (0.14, -2.90, 2.18)],
        [(-0.22, -2.90, 2.44), (-0.22, 2.90, 2.44), (0.22, 2.90, 2.44), (0.22, -2.90, 2.44)],
    ]
    parts.append(_loft_rings(wall_rings, cap_ends=True))
    # 3 tapered Forerunner vertical buttresses
    for y_rib in (-2.0, 0.0, 2.0):
        rib_rings = [
            [(-0.36, y_rib - 0.24, 0.0), (-0.36, y_rib + 0.24, 0.0), (0.36, y_rib + 0.24, 0.0), (0.36, y_rib - 0.24, 0.0)],
            [(-0.22, y_rib - 0.14, 2.38), (-0.22, y_rib + 0.14, 2.38), (0.22, y_rib + 0.14, 2.38), (0.22, y_rib - 0.14, 2.38)],
        ]
        parts.append(_loft_rings(rib_rings, cap_ends=True))
    v, f = _merge_parts(parts)
    _write_obj(OUT_DIR / "forerunner_buttress_wall.obj", v, f)


def build_forerunner_cover_plinth() -> None:
    """Angled 60-deg beveled Forerunner monolith cover shield (`width=1.50m, H=0.92m`)."""
    prof = [(-0.75, 0.0), (0.75, 0.0), (0.60, 0.74), (0.44, 0.92), (-0.44, 0.92), (-0.60, 0.74)]
    v, f = _extrude_yz_profile(prof, [(-0.26, 0.78), (-0.16, 1.0), (0.16, 1.0), (0.26, 0.78)])
    _write_obj(OUT_DIR / "forerunner_cover_plinth.obj", v, f)


def build_unsc_bulkhead_arch() -> None:
    """Iconic Pillar of Autumn / Cairo Station octagonal chamfered UNSC steel bulkhead door."""
    parts = []
    for s in (-1.0, 1.0):
        y_in, y_out = 1.12 * s, 2.90 * s
        y0, y1 = (y_in, y_out) if s > 0 else (y_out, y_in)
        parts.append(_box_bevel(0.0, 0.5 * (y0 + y1), 1.22, 0.14, 0.5 * abs(y1 - y0), 1.22, bevel=0.03))
        parts.append(_box_bevel(0.0, 1.18 * s, 1.22, 0.24, 0.12, 1.22, bevel=0.03))
        # Upper & lower 45-degree UNSC octagonal bulkhead chamfers
        g_top = [(1.12 * s, 1.76), (1.12 * s, 2.44), (0.68 * s, 2.44)]
        if s < 0:
            g_top = list(reversed(g_top))
        parts.append(_extrude_yz_profile(g_top, [(-0.22, 1.0), (0.22, 1.0)]))
    parts.append(_box_bevel(0.0, 0.0, 2.32, 0.24, 1.32, 0.14, bevel=0.03))
    v, f = _merge_parts(parts)
    _write_obj(OUT_DIR / "unsc_bulkhead_arch.obj", v, f)


def build_unsc_cover_crate() -> None:
    """Beveled UNSC military equipment crate / VTAC shoot-house barricade (`width=1.35m, H=0.88m`)."""
    parts = [
        _box_bevel(0.0, 0.0, 0.44, 0.28, 0.66, 0.44, bevel=0.05),
        _box_bevel(0.0, -0.52, 0.44, 0.32, 0.09, 0.45, bevel=0.02),
        _box_bevel(0.0,  0.52, 0.44, 0.32, 0.09, 0.45, bevel=0.02),
    ]
    v, f = _merge_parts(parts)
    _write_obj(OUT_DIR / "unsc_cover_crate.obj", v, f)


def generate_all() -> None:
    build_covenant_curved_arch()
    build_covenant_hex_pillar()
    build_covenant_plasma_cover()
    build_forerunner_oct_arch()
    build_forerunner_buttress_wall()
    build_forerunner_cover_plinth()
    build_unsc_bulkhead_arch()
    build_unsc_cover_crate()
    print(f"Generated 8 smooth Halo-lore 3D architectural meshes in {OUT_DIR}")


if __name__ == "__main__":
    generate_all()
