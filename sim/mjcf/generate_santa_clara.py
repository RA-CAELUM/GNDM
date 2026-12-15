#!/usr/bin/env python3
"""Generate `siege_of_santa_clara.xml`: NVIDIA Santa Clara HQ (Endeavor + Voyager) siege map with Levolution.

SOURCES AND ATTRIBUTION
=======================
Exterior geometry comes from the researched spec in `sim/mjcf/data/`:
  * `nvidia_hq_exterior_spec.json` / `.md` (machine-readable + human summary)
  * `osm_nvidia_hq.json` (raw Overpass extract)
Map data (c) OpenStreetMap contributors, available under the Open Database License (ODbL 1.0),
https://www.openstreetmap.org/copyright. Snapshot: Overpass osm_base 2026-12-15T04:04Z.

Frame: local ENU metres (x = east, y = north, z = up), origin = midpoint of the Endeavor and
Voyager vertex-mean centroids (lat 37.3717874, lon -121.9672148). Every polygon below is read from
the spec at generation time, so the map follows the spec exactly.

What is MEASURED (OSM geometry), SOURCED (published figure) or ESTIMATED/INFERRED:
  MEASURED  Endeavor outline (way 543998399, 16 vertices), Voyager enclosure (way 1053138344, 10 vertices),
            Voyager roof outline (way 788287633, 20 vertices), trellis canopy (way 1041619428, 6 vertices),
            footbridge polyline, entrances, park footpath, grass islands, site landuse, west parking strip,
            road / creek / trail centrelines, older NVIDIA buildings + neighbours (footprints only).
  SOURCED   Endeavor 2 storeys, 72 ft (21.9 m) max height, 245 triangular skylights, sloped curtainwall + soffit;
            Voyager 3 storeys + mezzanines, 68 ft (20.7 m) max, 30 ft roof undulation, 260 skylights,
            central terraced "mountain" with labs; trellis 70 ft (21.3 m) high, PV-clad, 3 columns (weak
            source); 2 round 40 ft "tree houses"; 70/72 ft triangle roof modules; 4-acre park.
  ESTIMATED Endeavor wall inset (the OSM outline is the roof/soffit edge: walls are inset so the enclosed
            plate equals the published 250,000 ft2 floor plate), eave heights (12.0 m / 11.6 m), roof
            undulation shape, 15 deg curtainwall slope, floor-to-floor heights, trellis column and
            tree-house positions, context building heights, lane widths (3.6 m / lane).
  INFERRED  (no public floor plans) ALL interiors: Endeavor opaque core + orbiting labs + L2 platform ring,
            Voyager L2 ring + terraced mountain tiers/labs/summit bar, and the two DATA CENTERS (no public
            source places a data centre in either building - they are a gameplay invention), NOC rooms,
            desks, partitions, doors.
  OMITTED   The two underground parking levels of each building (the ground is a collision plane); the
            garage entrances are drawn as dark portals only.

Levolution / destructibles (consumed by `sim/levolution.py`; ZERO qfrc/xfrc forces):
  * `lev_glass_*` (static geoms): ground-storey curtain-wall glass, meeting/lab/NOC glass, hot/cold-aisle
    containment doors. Break -> collision removed, pane hidden (bullets then fly through).
  * `lev_wallbase_*` (static) + `lev_wall_*` (welded): drywall lab partitions. Base vanishes, slab topples.
  * `lev_desk_*`, `lev_rack_*` (welded free bodies): desks and data-center server racks.
  * `lev_column_trellis_*` (welded, canted 8 deg) + `lev_tile_trellis_*` (welded PV tiles): the trellis canopy.
    Destroy >= 2 of its 3 columns and all tiles are released -> the canopy crashes into the park.
  Every weld is named `<body>_weld`.

Geom groups: 0 = default; 2 = overhead (roofs, skylights, core/podium ceiling slabs) so renders can hide
them for interior shots; 5 = destroyed (set at runtime by Levolution).

Spawn sites (`spawn_<name>`, pos = floor point, euler yaw) are read by run_paintball_sim.py.

Usage:
    python sim/mjcf/generate_santa_clara.py [--seed 42] [--out sim/mjcf/scenes/siege_of_santa_clara.xml]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_scenes import ArenaBuilder, _fmt  # noqa: E402

HERE = Path(__file__).resolve().parent
SCENES_DIR = HERE / "scenes"
DEFAULT_OUT = SCENES_DIR / "siege_of_santa_clara.xml"
SPEC_PATH = HERE / "data" / "nvidia_hq_exterior_spec.json"

Vec2 = tuple[float, float]

# ---------------------------------------------------------------------------
# Heights / dimensions (metres). Provenance in comments.
# ---------------------------------------------------------------------------
FT = 0.3048
END_FLOOR_PLATE_M2 = 250_000 * FT * FT    # SOURCED (Gensler / Architect): one floor plate -> wall inset
END_L2 = 6.1                              # ESTIMATED floor-to-floor (spec)
END_EAVE = 12.0                           # ESTIMATED roof low / eave (spec)
END_PEAK = 72 * FT                        # SOURCED 72 ft (Enclos)
END_MODULE = 72 * FT                      # SOURCED (ambiguous) 72-ft triangle module
END_SKYLIGHTS = 245                       # SOURCED (Archpaper)

VOY_L2 = 5.2                              # ESTIMATED floor-to-floor 5.2 m (spec)
VOY_MEZZ = 7.8                            # INFERRED mezzanine (half level)
VOY_L3 = 10.4                             # ESTIMATED L3
VOY_EAVE = 38 * FT                        # ESTIMATED 68 ft max - 30 ft undulation
VOY_PEAK = 68 * FT                        # SOURCED 68 ft (Enclos)
VOY_MODULE = 70 * FT                      # SOURCED (AISC snippet) 70-ft module
VOY_SKYLIGHTS = 260                       # SOURCED (IMEG)

CANOPY_TOP = 70 * FT                      # SOURCED 70 ft (Metropolis)
CANOPY_T = 0.40
COLUMN_R = 0.9
COLUMN_CANT_DEG = 8.0
TREEHOUSE_R = 40 * FT / 2.0               # SOURCED 40 ft diameter

ROOF_T = 0.40
GLASS_H = 4.6                             # vertical ground-storey storefront glazing height (INFERRED)
CW_TILT_DEG = 15.0                        # ESTIMATED curtainwall slope (spec: no published angle)
CASSETTE = 12 * FT                        # SOURCED 12 ft wide cassettes (Enclos, Endeavor)
SLAB_T = 0.35
RAISED_FLOOR = 0.15                       # data-center raised floor (one stair rise)
PROP_GAP = 0.005                          # welded props sit this far above their support (no resting contacts,
                                          # which keeps the Levolution contact scan cheap)


# ---------------------------------------------------------------------------
# 2D geometry helpers
# ---------------------------------------------------------------------------
def _add(a: Vec2, b: Vec2) -> Vec2:
    return (a[0] + b[0], a[1] + b[1])


def _sub(a: Vec2, b: Vec2) -> Vec2:
    return (a[0] - b[0], a[1] - b[1])


def _mul(a: Vec2, s: float) -> Vec2:
    return (a[0] * s, a[1] * s)


def _dot(a: Vec2, b: Vec2) -> float:
    return a[0] * b[0] + a[1] * b[1]


def _cross(a: Vec2, b: Vec2) -> float:
    return a[0] * b[1] - a[1] * b[0]


def _norm(a: Vec2) -> float:
    return math.hypot(a[0], a[1])


def _unit(a: Vec2) -> Vec2:
    n = _norm(a)
    return (a[0] / n, a[1] / n)


def _lerp(a: Vec2, b: Vec2, t: float) -> Vec2:
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)


def _left(u: Vec2) -> Vec2:
    return (-u[1], u[0])


def _yaw(u: Vec2) -> float:
    return math.atan2(u[1], u[0])


def poly_area(p: list[Vec2]) -> float:
    return 0.5 * sum(_cross(p[i], p[(i + 1) % len(p)]) for i in range(len(p)))


def poly_centroid(p: list[Vec2]) -> Vec2:
    a = poly_area(p)
    cx = cy = 0.0
    for i in range(len(p)):
        x0, y0 = p[i]
        x1, y1 = p[(i + 1) % len(p)]
        c = x0 * y1 - x1 * y0
        cx += (x0 + x1) * c
        cy += (y0 + y1) * c
    return (cx / (6 * a), cy / (6 * a))


def offset_poly(poly: list[Vec2], d: float) -> list[Vec2]:
    """Miter offset of a CCW polygon; d > 0 moves edges inward."""
    n = len(poly)
    out = []
    for i in range(n):
        a, b, c = poly[i - 1], poly[i], poly[(i + 1) % n]
        n1 = _left(_unit(_sub(b, a)))
        n2 = _left(_unit(_sub(c, b)))
        k = d / (1.0 + _dot(n1, n2))
        out.append(_add(b, _mul(_add(n1, n2), k)))
    return out


def point_in_poly(p: Vec2, poly: list[Vec2]) -> bool:
    inside = False
    n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        if (a[1] > p[1]) != (b[1] > p[1]):
            x = a[0] + (p[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
            if x > p[0]:
                inside = not inside
    return inside


def dist_to_segment(p: Vec2, a: Vec2, b: Vec2) -> float:
    ab = _sub(b, a)
    t = max(0.0, min(1.0, _dot(_sub(p, a), ab) / max(1e-12, _dot(ab, ab))))
    return _norm(_sub(p, _add(a, _mul(ab, t))))


def dist_to_boundary(p: Vec2, poly: list[Vec2]) -> float:
    return min(dist_to_segment(p, poly[i], poly[(i + 1) % len(poly)]) for i in range(len(poly)))


def signed_inside_dist(p: Vec2, poly: list[Vec2]) -> float:
    d = dist_to_boundary(p, poly)
    return d if point_in_poly(p, poly) else -d


def clip_convex(subject: list[Vec2], clip: list[Vec2]) -> list[Vec2]:
    """Sutherland-Hodgman: clip `subject` by a convex CCW polygon."""
    out = list(subject)
    for i in range(len(clip)):
        a, b = clip[i], clip[(i + 1) % len(clip)]
        inp, out = out, []
        if not inp:
            break

        def inside(p: Vec2) -> bool:
            return _cross(_sub(b, a), _sub(p, a)) >= -1e-9

        def inter(p: Vec2, q: Vec2) -> Vec2:
            d1 = _cross(_sub(b, a), _sub(p, a))
            d2 = _cross(_sub(b, a), _sub(q, a))
            t = d1 / (d1 - d2)
            return _lerp(p, q, t)

        for j in range(len(inp)):
            p, q = inp[j], inp[(j + 1) % len(inp)]
            if inside(q):
                if not inside(p):
                    out.append(inter(p, q))
                out.append(q)
            elif inside(p):
                out.append(inter(p, q))
    return out


def ear_clip(poly: list[Vec2]) -> list[tuple[int, int, int]]:
    """Triangulate a simple CCW polygon (indices)."""
    idx = list(range(len(poly)))
    if poly_area(poly) < 0:
        idx.reverse()
    tris = []
    guard = 0
    while len(idx) > 3 and guard < 10000:
        guard += 1
        n = len(idx)
        for k in range(n):
            i0, i1, i2 = idx[k - 1], idx[k], idx[(k + 1) % n]
            a, b, c = poly[i0], poly[i1], poly[i2]
            if _cross(_sub(b, a), _sub(c, b)) <= 1e-9:
                continue
            ok = True
            for j in idx:
                if j in (i0, i1, i2):
                    continue
                p = poly[j]
                if (_cross(_sub(b, a), _sub(p, a)) > 0 and _cross(_sub(c, b), _sub(p, b)) > 0
                        and _cross(_sub(a, c), _sub(p, c)) > 0):
                    ok = False
                    break
            if ok:
                tris.append((i0, i1, i2))
                idx.pop(k)
                break
        else:
            # degenerate remainder: fan it
            for k in range(1, len(idx) - 1):
                tris.append((idx[0], idx[k], idx[k + 1]))
            return tris
    if len(idx) == 3:
        tris.append((idx[0], idx[1], idx[2]))
    return tris


def fan_pieces(poly: list[Vec2], c: Vec2) -> list[list[Vec2]]:
    """Convex (triangular) pieces of a star-shaped polygon, fanned from c."""
    return [[c, poly[i], poly[(i + 1) % len(poly)]] for i in range(len(poly))]


def line_intersect(p: Vec2, u: Vec2, q: Vec2, v: Vec2) -> Vec2:
    t = _cross(_sub(q, p), v) / _cross(u, v)
    return _add(p, _mul(u, t))


def ray_hit(poly: list[Vec2], o: Vec2, d: Vec2) -> float:
    """Smallest positive distance from o along unit d to the polygon boundary."""
    best = 1e9
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        e = _sub(b, a)
        den = _cross(d, e)
        if abs(den) < 1e-12:
            continue
        t = _cross(_sub(a, o), e) / den
        s = _cross(_sub(a, o), d) / den
        if t > 1e-6 and -1e-9 <= s <= 1 + 1e-9:
            best = min(best, t)
    return best


def locate_on_poly(poly: list[Vec2], p: Vec2) -> tuple[int, float]:
    """Nearest edge index and distance along it for point p."""
    best = (1e9, 0, 0.0)
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        ab = _sub(b, a)
        L = _norm(ab)
        t = max(0.0, min(L, _dot(_sub(p, a), ab) / L))
        d = _norm(_sub(p, _add(a, _mul(ab, t / L))))
        if d < best[0]:
            best = (d, i, t)
    return best[1], best[2]


def full_triangle(lines: list[tuple[Vec2, Vec2]]) -> list[Vec2]:
    """Triangle from three (point, point) long-side lines (CCW order of the sides)."""
    out = []
    for i in range(3):
        p0, p1 = lines[i - 1]
        q0, q1 = lines[i]
        out.append(line_intersect(p0, _sub(p1, p0), q0, _sub(q1, q0)))
    return out


def scaled_triangle(full: list[Vec2], center: Vec2, side: float) -> list[Vec2]:
    """Equilateral triangle of `side` at `center`, corners pointing at the full triangle's corners."""
    fc = ((full[0][0] + full[1][0] + full[2][0]) / 3.0, (full[0][1] + full[1][1] + full[2][1]) / 3.0)
    r = side / math.sqrt(3.0)
    tri = [_add(center, _mul(_unit(_sub(v, fc)), r)) for v in full]
    if poly_area(tri) < 0:
        tri.reverse()
    return tri


def bearing_vec(b_deg: float) -> Vec2:
    b = math.radians(b_deg)
    return (math.sin(b), math.cos(b))


def smoothstep(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x * x * (3 - 2 * x)


# ---------------------------------------------------------------------------
# Quaternions
# ---------------------------------------------------------------------------
def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return (w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2)


def yaw_quat(yaw: float):
    return (math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0))


def roll_quat(a: float):
    return (math.cos(a / 2.0), math.sin(a / 2.0), 0.0, 0.0)


# ---------------------------------------------------------------------------
# Visual mesh accumulator (one MuJoCo mesh with explicit faces; non-colliding)
# ---------------------------------------------------------------------------
class MeshAcc:
    def __init__(self) -> None:
        self.v: list[tuple[float, float, float]] = []
        self.f: list[tuple[int, int, int]] = []

    def tri(self, a, b, c) -> None:
        i = len(self.v)
        self.v += [a, b, c]
        self.f.append((i, i + 1, i + 2))

    def quad(self, a, b, c, d) -> None:
        self.tri(a, b, c)
        self.tri(a, c, d)

    def flat(self, poly: list[Vec2], z: float, up: bool = True) -> None:
        if poly_area(poly) < 0:
            poly = poly[::-1]
        for i0, i1, i2 in ear_clip(poly):
            a, b, c = ((*poly[i], z) for i in (i0, i1, i2))
            if up:
                self.tri(a, b, c)
            else:
                self.tri(a, c, b)

    def extrude(self, poly: list[Vec2], z0: float, z1: float, top: bool = True) -> None:
        if poly_area(poly) < 0:
            poly = poly[::-1]
        for i in range(len(poly)):
            a, b = poly[i], poly[(i + 1) % len(poly)]
            self.quad((*a, z0), (*b, z0), (*b, z1), (*a, z1))
        if top:
            self.flat(poly, z1)

    def strip(self, pts: list[Vec2], width: float, z: float, closed: bool = False) -> None:
        n = len(pts)
        rng = range(n if closed else n - 1)
        for i in rng:
            a, b = pts[i], pts[(i + 1) % n]
            if _norm(_sub(b, a)) < 1e-3:
                continue
            u = _unit(_sub(b, a))
            l = _mul(_left(u), width / 2.0)
            # extend a bit so segments overlap at joints
            a2, b2 = _sub(a, _mul(u, width * 0.25)), _add(b, _mul(u, width * 0.25))
            p = [_sub(a2, l), _sub(b2, l), _add(b2, l), _add(a2, l)]
            self.quad(*((*q, z) for q in p))


# ---------------------------------------------------------------------------
# Builder
# ---------------------------------------------------------------------------
class SiegeBuilder(ArenaBuilder):
    def __init__(self, seed: int) -> None:
        super().__init__("siege_of_santa_clara", seed=seed)
        self.equality = ET.SubElement(self.root, "equality")
        self.spawns: dict[str, tuple[float, float, float, float]] = {}
        self.counts: dict[str, int] = {}
        self.reserved: list[tuple[list[Vec2], float]] = []   # (convex poly, margin) keep-out for columns/desks
        self.column_pts: list[Vec2] = []
        vis = self.root.find("visual")
        vis.find("map").attrib.update(znear="0.0005", zfar="8")   # relative to extent (~320 m)
        vis.find("global").set("elevation", "-35")
        for name, attrs in [
            ("mat_nv_facade", {"rgba": "0.20 0.22 0.24 1", "specular": "0.4", "shininess": "0.6"}),
            ("mat_nv_frame", {"rgba": "0.78 0.80 0.82 1", "specular": "0.5"}),
            ("mat_nv_cw", {"rgba": "0.36 0.52 0.62 0.55", "specular": "0.9", "shininess": "0.9", "reflectance": "0.12"}),
            ("mat_nv_glass", {"rgba": "0.55 0.75 0.85 0.35", "specular": "1.0", "shininess": "1.0"}),
            ("mat_nv_glass_smoke", {"rgba": "0.20 0.26 0.30 0.55", "specular": "1.0", "shininess": "1.0"}),
            ("mat_nv_roof", {"rgba": "0.70 0.71 0.72 1", "specular": "0.1", "shininess": "0.1"}),
            ("mat_nv_skylight", {"rgba": "0.30 0.55 0.78 0.9", "specular": "1.0", "shininess": "1.0"}),
            ("mat_nv_floor", {"rgba": "0.62 0.60 0.56 1"}),
            ("mat_nv_slab", {"rgba": "0.50 0.51 0.52 1"}),
            ("mat_nv_core", {"rgba": "0.30 0.31 0.32 1"}),
            ("mat_nv_accent", {"rgba": "0.46 0.73 0.0 1", "emission": "0.25"}),
            ("mat_nv_drywall", {"rgba": "0.90 0.89 0.86 1"}),
            ("mat_nv_desk", {"rgba": "0.85 0.84 0.80 1"}),
            ("mat_nv_monitor", {"rgba": "0.06 0.06 0.07 1", "specular": "0.6"}),
            ("mat_nv_rack", {"rgba": "0.10 0.11 0.12 1", "specular": "0.5"}),
            ("mat_nv_crah", {"rgba": "0.82 0.84 0.86 1"}),
            ("mat_nv_pdu", {"rgba": "0.20 0.22 0.25 1"}),
            ("mat_nv_tile", {"texture": "tex_dctile", "texuniform": "true", "texrepeat": "1.667 1.667", "rgba": "0.85 0.86 0.88 1"}),
            ("mat_nv_cold", {"rgba": "0.35 0.60 0.95 0.35"}),
            ("mat_nv_hot", {"rgba": "0.95 0.35 0.20 0.45"}),
            ("mat_nv_tray", {"rgba": "0.95 0.75 0.10 1"}),
            ("mat_nv_videowall", {"rgba": "0.10 0.45 0.20 1", "emission": "0.6"}),
            ("mat_nv_solar", {"rgba": "0.10 0.16 0.30 1", "specular": "0.8", "shininess": "0.9"}),
            ("mat_nv_column", {"rgba": "0.88 0.88 0.86 1"}),
            ("mat_nv_paving", {"texture": "tex_concrete", "texuniform": "true", "texrepeat": "0.25 0.25", "rgba": "0.86 0.85 0.82 1"}),
            ("mat_nv_road", {"rgba": "0.17 0.17 0.18 1"}),
            ("mat_nv_trail", {"rgba": "0.62 0.55 0.42 1"}),
            ("mat_nv_water", {"rgba": "0.20 0.36 0.45 1", "specular": "0.8", "reflectance": "0.2"}),
            ("mat_nv_grass", {"rgba": "0.36 0.52 0.25 1"}),
            ("mat_nv_grass2", {"rgba": "0.30 0.47 0.21 1"}),
            ("mat_nv_path", {"rgba": "0.82 0.79 0.72 1"}),
            ("mat_nv_context", {"rgba": "0.66 0.66 0.64 1"}),
            ("mat_nv_context_dc", {"rgba": "0.55 0.56 0.58 1"}),
            ("mat_nv_mountain", {"rgba": "0.62 0.58 0.52 1"}),
            ("mat_nv_wood", {"rgba": "0.62 0.46 0.30 1"}),
            ("mat_nv_planter", {"rgba": "0.32 0.47 0.22 1"}),
            ("mat_nv_crown", {"rgba": "0.22 0.40 0.18 1"}),
            ("mat_nv_trunk", {"rgba": "0.36 0.26 0.17 1"}),
            ("mat_nv_garage", {"rgba": "0.05 0.05 0.06 1"}),
        ]:
            ET.SubElement(self.asset, "material", name=name, **attrs)
        ET.SubElement(self.asset, "texture", type="2d", name="tex_dctile", builtin="checker", mark="edge",
                      rgb1="0.86 0.87 0.89", rgb2="0.80 0.81 0.83", markrgb="0.45 0.47 0.50", width="64", height="64")

    def _count(self, kind: str, n: int = 1) -> None:
        self.counts[kind] = self.counts.get(kind, 0) + n

    # -- meshes ------------------------------------------------------------
    def emit_mesh(self, name: str, acc: MeshAcc, material: str, group: int = 0) -> None:
        if not acc.f:
            return
        verts = [c for v in acc.v for c in v]
        faces = [i for f in acc.f for i in f]
        ET.SubElement(self.asset, "mesh", name=f"mesh_{name}", inertia="shell", vertex=_fmt(verts),
                      face=" ".join(str(i) for i in faces))
        ET.SubElement(self.worldbody, "geom", name=name, type="mesh", mesh=f"mesh_{name}", material=material,
                      contype="0", conaffinity="0", group=str(group))
        self._count("visual_mesh")

    def add_prism(self, name: str, poly: list[Vec2], z0: float, z1: float, material: str, collide: bool = True,
                  parent: ET.Element | None = None, group: int | None = None, shell: bool = True) -> ET.Element:
        """Convex polygonal prism (collision = convex hull)."""
        verts = []
        for z in (z0, z1):
            for p in poly:
                verts.extend((p[0], p[1], z))
        attrs_m = {"name": f"mesh_{name}", "vertex": _fmt(verts)}
        if shell:
            attrs_m["inertia"] = "shell"
        ET.SubElement(self.asset, "mesh", **attrs_m)
        attrs = {"name": name, "type": "mesh", "mesh": f"mesh_{name}", "material": material}
        if not collide:
            attrs.update(contype="0", conaffinity="0")
        if group is not None:
            attrs["group"] = str(group)
        return ET.SubElement(parent if parent is not None else self.worldbody, "geom", **attrs)

    def vbox(self, name, pos, size, material, quat=None, euler=None, group: int = 0) -> ET.Element:
        g = self.add_box(name, pos, size, material, quat=quat, euler=euler)
        g.attrib.update(contype="0", conaffinity="0")
        if group:
            g.set("group", str(group))
        return g

    def seg_box(self, name: str, a: Vec2, b: Vec2, z0: float, z1: float, thick: float, material: str,
                collide: bool = True, group: int = 0) -> ET.Element:
        m = _lerp(a, b, 0.5)
        L = _norm(_sub(b, a))
        g = self.add_box(self._next_id(name), (m[0], m[1], 0.5 * (z0 + z1)), (L / 2.0, thick / 2.0, 0.5 * (z1 - z0)),
                         material, euler=(0.0, 0.0, _yaw(_sub(b, a))))
        if not collide:
            g.attrib.update(contype="0", conaffinity="0")
        if group:
            g.set("group", str(group))
        return g

    # -- keep-out bookkeeping -------------------------------------------------
    def reserve(self, poly: list[Vec2], margin: float = 1.0) -> None:
        if poly_area(poly) < 0:
            poly = poly[::-1]
        self.reserved.append((poly, margin))

    def reserve_rect(self, c: Vec2, ux: Vec2, hx: float, hy: float, margin: float = 1.0) -> None:
        uy = _left(ux)
        pts = [_add(c, _add(_mul(ux, sx * hx), _mul(uy, sy * hy))) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        self.reserve(pts, margin)

    def is_free(self, p: Vec2, extra: float = 0.0) -> bool:
        for poly, m in self.reserved:
            if signed_inside_dist(p, poly) > -(m + extra):
                return False
        return True

    # -- spawns ------------------------------------------------------------
    def add_spawn(self, name: str, xy: Vec2, floor_z: float, yaw: float) -> None:
        self.spawns[name] = (xy[0], xy[1], floor_z, yaw)
        ET.SubElement(self.worldbody, "site", name=f"spawn_{name}", type="cylinder", pos=_fmt((xy[0], xy[1], floor_z)),
                      euler=_fmt((0.0, 0.0, yaw)), size="0.45 0.01", rgba="0.46 0.73 0.0 0.55")
        self.reserve_rect(xy, (1.0, 0.0), 0.6, 0.6, margin=1.0)

    # -- destructibles -------------------------------------------------------
    def add_glass_pane(self, center, half, yaw: float, material: str = "mat_nv_glass") -> str:
        name = self._next_id("lev_glass")
        self.add_box(name, center, half, material, euler=(0.0, 0.0, yaw))
        self._count("glass")
        return name

    def _welded_body(self, name: str, pos, quat=None, solref: str = "0.01 1") -> ET.Element:
        attrs = {"name": name, "pos": _fmt(pos)}
        if quat is not None:
            attrs["quat"] = _fmt(quat)
        body = ET.SubElement(self.worldbody, "body", **attrs)
        ET.SubElement(body, "freejoint", name=f"{name}_free")
        # relpose omitted -> weld holds the qpos0 (as-built) pose. The anchor (relative to body2 = world) is put at
        # the body itself: with the default world-origin anchor the weld has a 100+ m lever arm on this campus-scale
        # map, which makes it ill-conditioned (props sagged under gravity instead of staying bolted).
        ET.SubElement(self.equality, "weld", name=f"{name}_weld", body1=name, anchor=_fmt(pos), solref=solref,
                      solimp="0.998 0.9995 0.0005 0.5 2")
        self._count("welded")
        return body

    def add_partition(self, p0: Vec2, p1: Vec2, z0: float = 0.0, height: float = 2.7, thick: float = 0.12,
                      chunk: float = 2.5) -> None:
        """Breakable drywall partition: static lower part + welded upper slab per chunk."""
        d = _sub(p1, p0)
        length = _norm(d)
        u = _unit(d)
        yaw = _yaw(u)
        n = max(1, int(round(length / chunk)))
        cl = length / n
        split = 0.95
        for i in range(n):
            c = _add(p0, _mul(u, (i + 0.5) * cl))
            hw = cl / 2.0 - 0.004
            base = self._next_id("lev_wallbase")
            self.add_box(base, (c[0], c[1], z0 + split / 2.0), (hw, thick / 2.0, split / 2.0), "mat_nv_drywall",
                         euler=(0.0, 0.0, yaw))
            top_name = base.replace("lev_wallbase", "lev_wall")
            top_h = height - split - PROP_GAP
            body = self._welded_body(top_name, (c[0], c[1], z0 + split + PROP_GAP + top_h / 2.0), quat=yaw_quat(yaw))
            ET.SubElement(body, "geom", name=f"{top_name}_geom", type="box",
                          size=_fmt((hw, thick / 2.0, top_h / 2.0)), material="mat_nv_drywall", mass="45")
            # Off-centre baseboard foot: when the slab drops it lands on this first and gravity tips it over.
            side = 1.0 if self.rng.random() < 0.5 else -1.0
            ET.SubElement(body, "geom", name=f"{top_name}_foot", type="box",
                          pos=_fmt((0.0, side * (thick / 2.0 + 0.055), -top_h / 2.0 - 0.06)),
                          size=_fmt((hw * 0.9, 0.04, 0.10)), material="mat_steel", mass="2")
            self._count("partition")

    def add_desk(self, c: Vec2, yaw: float, z0: float = 0.0) -> None:
        name = self._next_id("lev_desk")
        body = self._welded_body(name, (c[0], c[1], z0 + PROP_GAP), quat=yaw_quat(yaw))
        ET.SubElement(body, "geom", name=f"{name}_top", type="box", pos="0 0 0.74", size="0.80 0.40 0.02",
                      material="mat_nv_desk", mass="20")
        for sx in (-0.76, 0.76):
            ET.SubElement(body, "geom", name=f"{name}_leg{'l' if sx < 0 else 'r'}", type="box",
                          pos=_fmt((sx, 0.0, 0.36)), size="0.03 0.38 0.36", material="mat_steel", mass="6")
        ET.SubElement(body, "geom", name=f"{name}_monitor", type="box", pos="0 0.22 1.02", size="0.34 0.02 0.22",
                      material="mat_nv_monitor", mass="4")
        self._count("desk")

    def add_rack(self, c: Vec2, yaw: float, z0: float) -> None:
        """42U AI server rack (0.6 m wide x 1.2 m deep x 2.0 m). Local +x = front (cold-aisle side)."""
        name = self._next_id("lev_rack")
        body = self._welded_body(name, (c[0], c[1], z0 + PROP_GAP + 1.0), quat=yaw_quat(yaw))
        ET.SubElement(body, "geom", name=f"{name}_geom", type="box", size="0.60 0.298 1.0", material="mat_nv_rack",
                      mass="450")
        ET.SubElement(body, "geom", name=f"{name}_leds", type="box", pos="0.602 0 0.25", size="0.002 0.24 0.6",
                      material="mat_nv_accent", contype="0", conaffinity="0", mass="0.01")
        self._count("rack")

    # -- architecture --------------------------------------------------------
    def add_rail(self, a: Vec2, b: Vec2, z: float, gaps: list[tuple[Vec2, float]] | None = None,
                 prefix: str = "rail") -> None:
        """Light guardrail (posts every ~3 m + 2 bars), split around gap points (point, half-width)."""
        L = _norm(_sub(b, a))
        if L < 0.3:
            return
        u = _unit(_sub(b, a))
        cuts = []
        for g, hw in gaps or []:
            s = _dot(_sub(g, a), u)
            off = abs(_cross(u, _sub(g, a)))
            if off < 1.5 and -hw < s < L + hw:
                cuts.append((max(0.0, s - hw), min(L, s + hw)))
        cuts.sort()
        spans, cur = [], 0.0
        for s0, s1 in cuts:
            if s0 > cur:
                spans.append((cur, s0))
            cur = max(cur, s1)
        if cur < L:
            spans.append((cur, L))
        for s0, s1 in spans:
            if s1 - s0 < 0.3:
                continue
            p0, p1 = _add(a, _mul(u, s0)), _add(a, _mul(u, s1))
            n_posts = max(2, int(round((s1 - s0) / 3.0)) + 1)
            for i in range(n_posts):
                p = _lerp(p0, p1, i / (n_posts - 1))
                self.add_box(self._next_id(f"{prefix}_post"), (p[0], p[1], z + 0.525), (0.04, 0.04, 0.525),
                             "mat_steel", euler=(0.0, 0.0, _yaw(u)))
            self.seg_box(f"{prefix}_top", p0, p1, z + 1.0, z + 1.07, 0.07, "mat_nv_frame")
            self.seg_box(f"{prefix}_mid", p0, p1, z + 0.48, z + 0.53, 0.04, "mat_steel")

    def add_door(self, a: Vec2, b: Vec2, z0: float, kind: str, height: float, prefix: str,
                 thick: float = 0.30, material: str = "mat_nv_facade") -> None:
        """Wall piece a->b with a centred doorway + physical door (validated obstacle-course geometry).

        kind: "hand" | "kick" | "portal" (open 3 m) | "garage" (dark visual portal, open)."""
        w = _norm(_sub(b, a))
        u = _unit(_sub(b, a))
        yaw = _yaw(u)
        if kind in ("hand", "kick"):
            op = {"center_dist": w / 2.0, "width": 1.6, "z_bottom": 0.0, "z_top": 2.15, "kind": "door", "hinged": False}
        else:
            ow = min(w - 0.6, 3.2)
            op = {"center_dist": w / 2.0, "width": ow, "z_bottom": 0.0, "z_top": 3.2, "kind": "door", "hinged": False}
        self.add_wall_segment(a, b, z0=z0, height=height, thickness=thick, material=material, prefix=prefix,
                              openings=[op])
        if kind in ("hand", "kick"):
            s0 = max(0.2, w / 2.0 - 0.8)
            hinge = _add(a, _mul(u, s0 + 0.06))   # same doorway/hinge geometry as the course doors
            if kind == "kick":
                self.add_kick_door(hinge_pos=(hinge[0], hinge[1], z0), yaw=yaw, width=1.44, height=2.04)
                self._count("kick_door")
            else:
                self.add_hinged_door(hinge_pos=(hinge[0], hinge[1], z0), yaw=yaw, width=1.50, height=2.06,
                                     prefix="door_hand")
                self._count("hand_door")
        elif kind == "garage":
            m = _lerp(a, b, 0.5)
            out = _mul(_left(u), -1.0)
            c = _add(m, _mul(out, 0.6))
            self.vbox(self._next_id("garage_portal"), (c[0], c[1], 1.6), (op["width"] / 2.0, 0.05, 1.6), "mat_nv_garage",
                      euler=(0.0, 0.0, yaw))
            self._count("portal")
        else:
            self._count("portal")

    def add_facade(self, tag: str, poly: list[Vec2], roof_under, doors: list[tuple[Vec2, str]]) -> None:
        """Curtain wall on a CCW wall polygon.

        Ground storey (0..GLASS_H): 12-ft mullion grid, each bay a breakable `lev_glass` pane or a door portal.
        Above: sloped glazed curtain wall leaning outward by CW_TILT_DEG up to the roof underside.
        """
        n = len(poly)
        slots: dict[tuple[int, int], str] = {}
        for pt, kind in doors:
            e, s = locate_on_poly(poly, pt)
            L = _norm(_sub(poly[(e + 1) % n], poly[e]))
            ns = max(1, int(round(L / CASSETTE)))
            k = min(ns - 1, int(s / (L / ns)))
            while (e, k) in slots and k < ns - 1:
                k += 1
            slots[(e, k)] = kind
        tilt = math.radians(CW_TILT_DEG)
        for e in range(n):
            a, b = poly[e], poly[(e + 1) % n]
            L = _norm(_sub(b, a))
            u = _unit(_sub(b, a))
            yaw = _yaw(u)
            out = _mul(_left(u), -1.0)
            ns = max(1, int(round(L / CASSETTE)))
            w = L / ns
            for k in range(ns):
                p0 = _add(a, _mul(u, k * w))
                p1 = _add(a, _mul(u, (k + 1) * w))
                self.add_box(self._next_id(f"{tag}_mullion"), (p0[0], p0[1], GLASS_H / 2.0), (0.06, 0.16, GLASS_H / 2.0),
                             "mat_nv_frame", euler=(0.0, 0.0, yaw))
                kind = slots.get((e, k))
                if kind is not None and w >= 2.3:
                    self.add_door(_add(p0, _mul(u, 0.06)), _sub(p1, _mul(u, 0.06)), 0.0, kind, GLASS_H, f"{tag}_portal")
                else:
                    c = _lerp(p0, p1, 0.5)
                    self.add_glass_pane((c[0], c[1], GLASS_H / 2.0 - 0.05), (w / 2.0 - 0.07, 0.02, GLASS_H / 2.0 - 0.07),
                                        yaw)
            # transom / base of the sloped wall
            self.seg_box(f"{tag}_transom", a, b, GLASS_H - 0.12, GLASS_H + 0.12, 0.32, "mat_nv_frame")
            # sloped upper curtain wall, in 2-cassette chunks
            nc = max(1, int(round(L / (2 * CASSETTE))))
            cw = L / nc
            for k in range(nc):
                c = _add(a, _mul(u, (k + 0.5) * cw))
                zb = GLASS_H + 0.12
                zt = roof_under(_add(c, _mul(out, 2.0))) - 0.05
                for _ in range(2):
                    zt = roof_under(_add(c, _mul(out, (zt - zb) * math.tan(tilt)))) - 0.05
                H = zt - zb
                if H < 0.3:
                    continue
                off = H * math.tan(tilt) / 2.0
                cc = _add(c, _mul(out, off))
                q = qmul(yaw_quat(yaw), roll_quat(tilt))
                self.add_box(self._next_id(f"{tag}_cw"), (cc[0], cc[1], zb + H / 2.0),
                                 (cw / 2.0 - 0.04, 0.03, H / (2.0 * math.cos(tilt))), "mat_nv_cw", quat=q)
                self._count("curtainwall_panel")
                # sloped mullion at chunk start
                m0 = _add(a, _mul(u, k * cw))
                mc = _add(m0, _mul(out, off))
                self.vbox(self._next_id(f"{tag}_cwm"), (mc[0], mc[1], zb + H / 2.0), (0.05, 0.08, H / (2.0 * math.cos(tilt))),
                          "mat_nv_frame", quat=q)

    def add_roof(self, tag: str, outline: list[Vec2], center: Vec2, module: float, height_fn, n_skylights: int) -> dict:
        """Faceted roof on the campus equilateral-triangle grid (edges at bearings 0/60/120 deg), clipped to
        `outline`; one visual mesh for the facets and one for `n_skylights` small triangular skylights."""
        a1 = _mul(bearing_vec(0.0), module)
        a2 = _mul(bearing_vec(60.0), module)
        pieces = fan_pieces(outline, poly_centroid(outline))
        xs = [p[0] for p in outline]
        ys = [p[1] for p in outline]
        R = max(_norm(_sub(p, center)) for p in outline) / module + 3
        rng_n = int(R * 2)
        roof = MeshAcc()
        fascia = MeshAcc()
        sky = MeshAcc()
        candidates = []     # (module triangle verts3d) fully inside the outline
        n_modules = 0

        def P(i: int, j: int) -> Vec2:
            return _add(center, _add(_mul(a1, i), _mul(a2, j)))

        for i in range(-rng_n, rng_n):
            for j in range(-rng_n, rng_n):
                for tri in ([P(i, j), P(i + 1, j), P(i, j + 1)], [P(i + 1, j), P(i + 1, j + 1), P(i, j + 1)]):
                    if max(t[0] for t in tri) < min(xs) or min(t[0] for t in tri) > max(xs):
                        continue
                    if max(t[1] for t in tri) < min(ys) or min(t[1] for t in tri) > max(ys):
                        continue
                    if poly_area(tri) < 0:
                        tri = tri[::-1]
                    zs = [height_fn(t) for t in tri]

                    def zat(p: Vec2, tri=tri, zs=zs) -> float:
                        d = _cross(_sub(tri[1], tri[0]), _sub(tri[2], tri[0]))
                        l1 = _cross(_sub(tri[1], p), _sub(tri[2], p)) / d
                        l2 = _cross(_sub(tri[2], p), _sub(tri[0], p)) / d
                        return l1 * zs[0] + l2 * zs[1] + (1 - l1 - l2) * zs[2]

                    full_inside = all(point_in_poly(t, outline) for t in tri)
                    any_piece = False
                    for pc in pieces:
                        cp = clip_convex(tri, pc)
                        if len(cp) < 3 or abs(poly_area(cp)) < 0.05:
                            continue
                        any_piece = True
                        for k in range(1, len(cp) - 1):
                            a, b, c = cp[0], cp[k], cp[k + 1]
                            roof.tri((*a, zat(a)), (*b, zat(b)), (*c, zat(c)))
                            roof.tri((*a, zat(a) - ROOF_T), (*c, zat(c) - ROOF_T), (*b, zat(b) - ROOF_T))
                        for k in range(len(cp)):
                            p, q = cp[k], cp[(k + 1) % len(cp)]
                            on_edge = any(dist_to_segment(p, outline[m], outline[(m + 1) % len(outline)]) < 0.05 and
                                          dist_to_segment(q, outline[m], outline[(m + 1) % len(outline)]) < 0.05
                                          for m in range(len(outline)))
                            if on_edge:
                                fascia.quad((*p, zat(p) - ROOF_T), (*q, zat(q) - ROOF_T), (*q, zat(q)), (*p, zat(p)))
                    if any_piece:
                        n_modules += 1
                    if full_inside:
                        # 4 midpoint sub-triangles are skylight candidates
                        m01, m12, m20 = _lerp(tri[0], tri[1], .5), _lerp(tri[1], tri[2], .5), _lerp(tri[2], tri[0], .5)
                        for sub in ([tri[0], m01, m20], [m01, tri[1], m12], [m20, m12, tri[2]], [m01, m12, m20]):
                            candidates.append((sub, zat))
        # choose exactly n_skylights among the candidates (seeded, so the pattern is deterministic)
        chosen = self.rng.sample(candidates, n_skylights) if len(candidates) >= n_skylights else candidates
        for sub, zat in chosen:
            cen = ((sub[0][0] + sub[1][0] + sub[2][0]) / 3.0, (sub[0][1] + sub[1][1] + sub[2][1]) / 3.0)
            s = [_lerp(cen, p, 0.55) for p in sub]
            if poly_area(s) < 0:
                s = s[::-1]
            sky.tri(*((*p, zat(p) + 0.04) for p in s))
        self.emit_mesh(f"{tag}_roof", roof, "mat_nv_roof", group=2)
        self.emit_mesh(f"{tag}_roof_fascia", fascia, "mat_nv_frame", group=2)
        self.emit_mesh(f"{tag}_skylights", sky, "mat_nv_skylight", group=2)
        self._count(f"{tag}_skylights", len(chosen))
        self._count(f"{tag}_roof_modules", n_modules)
        return {"skylights": len(chosen), "modules": n_modules}

    def add_columns(self, tag: str, region: list[Vec2], center: Vec2, module: float, roof_under, min_wall: float = 3.0) -> None:
        """Structural columns at the triangle-grid vertices (SOURCED: columns at triangle vertices)."""
        a1 = _mul(bearing_vec(0.0), module)
        a2 = _mul(bearing_vec(60.0), module)
        n = 16
        for i in range(-n, n):
            for j in range(-n, n):
                p = _add(center, _add(_mul(a1, i), _mul(a2, j)))
                if not point_in_poly(p, region) or dist_to_boundary(p, region) < min_wall:
                    continue
                if not self.is_free(p, 0.4):
                    continue
                top = roof_under(p)
                self.add_cylinder(self._next_id(f"{tag}_col"), (p[0], p[1], top / 2.0), 0.32, top / 2.0, "mat_nv_column")
                self.column_pts.append(p)
                self._count("structural_column")

    def near_column(self, p: Vec2, r: float) -> bool:
        return any(_norm(_sub(p, c)) < r for c in self.column_pts)

    def add_ring_floor(self, tag: str, wall_poly: list[Vec2], depth: float, z: float) -> list[Vec2]:
        """Upper-floor ring slab between the sloped glass and an inner edge.

        The outer edge follows the outward-leaning curtainwall: at the slab underside (z - SLAB_T) the glass has
        leaned out by (z - SLAB_T - GLASS_H - 0.12) * tan(CW_TILT_DEG); the edge stops 4 cm short of it."""
        lean = (z - SLAB_T - (GLASS_H + 0.12)) * math.tan(math.radians(CW_TILT_DEG)) - 0.04
        outer = offset_poly(wall_poly, -max(0.0, lean))
        inner = offset_poly(wall_poly, depth)
        n = len(wall_poly)
        for i in range(n):
            quad = [outer[i], outer[(i + 1) % n], inner[(i + 1) % n], inner[i]]
            self.add_prism(f"{tag}_l2slab_{i:02d}", quad, z - SLAB_T, z, "mat_nv_slab")
        return inner

    def add_glass_room(self, c: Vec2, w: float, d: float, yaw: float, door_side: int = 0, z0: float = 0.0,
                       h: float = 2.7) -> None:
        """Glass meeting/lab room: posts + breakable panes, one open doorway."""
        cy, sy = math.cos(yaw), math.sin(yaw)

        def w2(lx: float, ly: float) -> Vec2:
            return (c[0] + lx * cy - ly * sy, c[1] + lx * sy + ly * cy)

        corners = [w2(-w / 2, -d / 2), w2(w / 2, -d / 2), w2(w / 2, d / 2), w2(-w / 2, d / 2)]
        self.reserve(corners, 0.8)
        for s in range(4):
            a, b = corners[s], corners[(s + 1) % 4]
            L = _norm(_sub(a, b))
            u = _unit(_sub(b, a))
            syaw = _yaw(u)
            n = max(1, int(round(L / 2.4)))
            pl = L / n
            for k in range(n + 1):
                p = _add(a, _mul(u, k * pl))
                self.add_box(self._next_id("room_post"), (p[0], p[1], z0 + h / 2.0), (0.045, 0.045, h / 2.0), "mat_steel",
                             euler=(0.0, 0.0, syaw))
            for k in range(n):
                if s == door_side and k == n // 2:
                    continue  # doorway
                p = _add(a, _mul(u, (k + 0.5) * pl))
                self.add_glass_pane((p[0], p[1], z0 + h / 2.0 - 0.02), (pl / 2.0 - 0.06, 0.012, h / 2.0 - 0.04), syaw)
            self.seg_box("room_header", a, b, z0 + h - 0.04, z0 + h + 0.04, 0.1, "mat_steel")

    def add_desk_cluster(self, c: Vec2, yaw: float, z0: float = 0.0, max_desks: int = 4) -> int:
        """2x2 bench of desks facing each other (skips desks that would hit columns/keep-outs)."""
        ux = (math.cos(yaw), math.sin(yaw))
        uy = _left(ux)
        placed = 0
        for sx in (-0.85, 0.85):
            for sy, dyaw in ((-0.45, math.pi), (0.45, 0.0)):
                if placed >= max_desks:
                    break
                p = _add(c, _add(_mul(ux, sx), _mul(uy, sy)))
                if self.near_column(p, 1.4):
                    continue
                self.add_desk(p, yaw + dyaw, z0)
                placed += 1
        self.reserve_rect(c, ux, 1.7, 1.0, margin=0.6)
        return placed

    def add_lounge(self, c: Vec2, yaw: float, z0: float = 0.0) -> None:
        """Static lounge island: planter box + two sofas (INFERRED furnishing, cheap static cover)."""
        ux = (math.cos(yaw), math.sin(yaw))
        uy = _left(ux)
        self.add_box(self._next_id("lounge_planter"), (c[0], c[1], z0 + 0.35), (1.6, 0.5, 0.35), "mat_nv_planter",
                     euler=(0.0, 0.0, yaw))
        for sy in (-1.6, 1.6):
            p = _add(c, _mul(uy, sy))
            self.add_box(self._next_id("lounge_sofa"), (p[0], p[1], z0 + 0.3), (1.2, 0.45, 0.3), "mat_nv_core",
                         euler=(0.0, 0.0, yaw))
        self.reserve_rect(c, ux, 1.7, 2.1, margin=0.6)

    def add_dining(self, c: Vec2, yaw: float, rows: int = 4, z0: float = 0.0) -> None:
        """Static dining-hall tables with benches (Endeavor: 800-seat dining hall, SOURCED Enclos; layout INFERRED)."""
        ux = (math.cos(yaw), math.sin(yaw))
        uy = _left(ux)
        for r in range(rows):
            p = _add(c, _mul(uy, (r - (rows - 1) / 2.0) * 3.2))
            self.add_box(self._next_id("dining_table"), (p[0], p[1], z0 + 0.37), (4.0, 0.45, 0.37), "mat_nv_wood",
                         euler=(0.0, 0.0, yaw))
            for sy in (-0.85, 0.85):
                q = _add(p, _mul(uy, sy))
                self.add_box(self._next_id("dining_bench"), (q[0], q[1], z0 + 0.22), (4.0, 0.18, 0.22), "mat_nv_wood",
                             euler=(0.0, 0.0, yaw))
        self.reserve_rect(c, ux, 4.2, rows * 1.6 + 0.4, margin=0.8)

    # -- data center ---------------------------------------------------------
    def add_data_center(self, tag: str, origin: Vec2, ux: Vec2, wall_h: float, liquid: bool = False) -> dict:
        """INFERRED data hall behind a secured kick door (the door is built by the host wall).

        Local frame: origin = door point on the host wall line, +y inward, +x along the host wall
        (host wall direction +x so that the kick door swings inward).
        Layout (local y): wall 0 | vestibule 0..2.2 | ramp 2.2..3.4 | raised floor 3.4..21.85 |
        rack rows A..D 5.7..14.1 with 1.2 m cold / hot / cold aisles | NOC glass wall 17.5 |
        NOC 17.5..21.85 | back wall 22.0. CRAH units line both side walls; PDUs cap every row.
        """
        uy = _left(ux)

        def L(x: float, y: float) -> Vec2:
            return _add(origin, _add(_mul(ux, x), _mul(uy, y)))

        yaw = _yaw(ux)
        HX, Y1 = 8.5, 22.0
        self.reserve([L(-HX, 0.0), L(HX, 0.0), L(HX, Y1), L(-HX, Y1)], 1.0)
        # enclosure walls (side + back); front wall is the host wall
        self.seg_box(f"{tag}_dcwall", L(-HX, 0.0), L(-HX, Y1), 0.0, wall_h, 0.3, "mat_nv_core")
        self.seg_box(f"{tag}_dcwall", L(HX, 0.0), L(HX, Y1), 0.0, wall_h, 0.3, "mat_nv_core")
        self.seg_box(f"{tag}_dcwall", L(-HX, Y1), L(HX, Y1), 0.0, wall_h, 0.3, "mat_nv_core")
        # raised floor (perforated-tile look) + ramp from the vestibule
        y0f = 3.4
        fc = L(0.0, 0.5 * (y0f + Y1 - 0.15))
        self.add_box(f"{tag}_raised_floor", (fc[0], fc[1], RAISED_FLOOR / 2.0), (HX - 0.15, (Y1 - 0.15 - y0f) / 2.0,
                     RAISED_FLOOR / 2.0), "mat_nv_tile", euler=(0.0, 0.0, yaw))
        self.add_ramp(L(0.0, 2.2), L(0.0, y0f + 0.02), 0.0, RAISED_FLOOR, width=2.0, thickness=0.12,
                      prefix=f"{tag}_dc_ramp", with_curbs=False)
        z0 = RAISED_FLOOR
        # rack rows: A (front +y... faces cold aisle 1), B, C, D
        rows = [(6.3, +1), (8.7, -1), (11.1, +1), (13.5, -1)]   # (row centre y, front direction in local y)
        rack_pitch = 0.61
        n_racks = 8
        for ry, fdir in rows:
            for k in range(n_racks):
                x = (k - (n_racks - 1) / 2.0) * rack_pitch
                p = L(x, ry)
                ryaw = _yaw(_mul(uy, fdir))
                self.add_rack(p, ryaw, z0)
            # PDUs at both row ends
            for sx in (-1, 1):
                p = L(sx * (n_racks * rack_pitch / 2.0 + 0.55), ry)
                self.add_box(self._next_id(f"{tag}_pdu"), (p[0], p[1], z0 + 0.95), (0.3, 0.55, 0.95), "mat_nv_pdu",
                             euler=(0.0, 0.0, yaw))
                self.vbox(self._next_id(f"{tag}_pdu_lamp"), (p[0], p[1], z0 + 1.92), (0.25, 0.4, 0.03), "mat_nv_tray",
                          euler=(0.0, 0.0, yaw))
        # aisles: cold (rows A-B: y 6.9..8.1), hot (B-C: 9.3..10.5), cold (C-D: 11.7..12.9)
        row_hx = n_racks * rack_pitch / 2.0
        for (ya, yb), kind in (((6.9, 8.1), "cold"), ((9.3, 10.5), "hot"), ((11.7, 12.9), "cold")):
            c = L(0.0, 0.5 * (ya + yb))
            mat = "mat_nv_cold" if kind == "cold" else "mat_nv_hot"
            # containment roof over the aisle (visual); the +x end is open (walk-in), the -x end is a breakable
            # glass sliding door
            self.vbox(self._next_id(f"{tag}_{kind}_roof"), (c[0], c[1], z0 + 2.06), (row_hx, (yb - ya) / 2.0 + 0.05, 0.02),
                      mat, euler=(0.0, 0.0, yaw))
            if kind == "hot":   # hot-aisle chimney to the ceiling plenum
                self.vbox(self._next_id(f"{tag}_chimney"), (c[0], c[1], z0 + 2.06 + (wall_h - 2.4) / 2.0),
                          (row_hx * 0.9, (yb - ya) / 2.0, (wall_h - 2.4) / 2.0), "mat_nv_hot", euler=(0.0, 0.0, yaw))
            for sx in (-1,):
                p = L(sx * (row_hx + 0.04), 0.5 * (ya + yb))
                self.add_glass_pane((p[0], p[1], z0 + 1.0), ((yb - ya) / 2.0 - 0.02, 0.015, 0.99), yaw + math.pi / 2.0,
                                    material="mat_nv_glass_smoke" if kind == "hot" else "mat_nv_glass")
        # overhead cable trays above each row
        for ry, _ in rows:
            c = L(0.0, ry)
            self.vbox(self._next_id(f"{tag}_tray"), (c[0], c[1], z0 + 2.75), (row_hx + 0.3, 0.2, 0.04), "mat_nv_tray",
                      euler=(0.0, 0.0, yaw))
        if liquid:   # INFERRED variant: direct-to-chip liquid cooling loops + coolant distribution units
            for ry, _ in rows:
                for dy in (-0.25, 0.25):
                    a, c2 = L(-row_hx - 0.4, ry + dy), L(row_hx + 0.4, ry + dy)
                    m = _lerp(a, c2, 0.5)
                    g = self.vbox(self._next_id(f"{tag}_coolant"), (m[0], m[1], z0 + 2.45), (row_hx + 0.4, 0.06, 0.06),
                                  "mat_nv_cold", euler=(0.0, 0.0, yaw))
                    g.set("material", "mat_bunker_blue")
            for x in (-5.0, 5.0):
                p = L(x, 16.0)
                self.add_box(self._next_id(f"{tag}_cdu"), (p[0], p[1], z0 + 0.95), (0.6, 0.4, 0.95), "mat_bunker_blue",
                             euler=(0.0, 0.0, yaw))
        # CRAH units along both side walls
        for sx in (-1, 1):
            for yy in (6.0, 9.9, 13.8):
                p = L(sx * (HX - 0.75), yy)
                self.add_box(self._next_id(f"{tag}_crah"), (p[0], p[1], z0 + 0.95), (0.45, 1.2, 0.95), "mat_nv_crah",
                             euler=(0.0, 0.0, yaw))
                q = L(sx * (HX - 1.21), yy)
                self.vbox(self._next_id(f"{tag}_crah_grille"), (q[0], q[1], z0 + 1.3), (0.01, 1.0, 0.45), "mat_steel",
                          euler=(0.0, 0.0, yaw))
        # NOC: glass observation wall (breakable) at y = 17.5 with a hand door, video wall, desks
        yn = 17.5
        xs = [-HX + 0.15, -6.0, -3.5, -1.0, 1.5, 4.0]
        for x0, x1 in zip(xs[:-1], xs[1:]):
            m = L(0.5 * (x0 + x1), yn)
            self.add_glass_pane((m[0], m[1], z0 + 1.45), ((x1 - x0) / 2.0 - 0.05, 0.015, 1.42), yaw)
            pp = L(x1, yn)
            self.add_box(self._next_id(f"{tag}_noc_post"), (pp[0], pp[1], z0 + 1.45), (0.05, 0.05, 1.45), "mat_steel",
                         euler=(0.0, 0.0, yaw))
        self.seg_box(f"{tag}_noc_head", L(-HX, yn), L(4.0, yn), z0 + 2.9, wall_h, 0.2, "mat_nv_core")
        self.add_door(L(4.0, yn), L(HX - 0.15, yn), z0, "hand", wall_h - z0, f"{tag}_noc", thick=0.2,
                      material="mat_nv_core")
        vw = L(0.0, Y1 - 0.2)
        self.vbox(self._next_id(f"{tag}_videowall"), (vw[0], vw[1], z0 + 2.2), (6.0, 0.04, 1.2), "mat_nv_videowall",
                  euler=(0.0, 0.0, yaw))
        for x in (-4.5, -1.5, 1.5):
            self.add_desk(L(x, 19.8), yaw + math.pi, z0)
        return {"spawn": L(-5.6, 9.9), "spawn_yaw": _yaw(uy), "floor_z": z0}


# ---------------------------------------------------------------------------
# Scene assembly
# ---------------------------------------------------------------------------
def _load_spec() -> dict:
    return json.loads(SPEC_PATH.read_text())


def _P(lst) -> list[Vec2]:
    return [(float(p[0]), float(p[1])) for p in lst]


def make_height_fn(outline: list[Vec2], z_low: float, z_peak: float, hills: list[tuple[Vec2, float, float]],
                   ramp: float):
    """Undulating roof: z_low at the outline rising to z_peak (max over hills), ESTIMATED shape."""
    def raw(p: Vec2) -> float:
        h = 0.0
        for c, amp, sig in hills:
            h = max(h, amp * math.exp(-_dot(_sub(p, c), _sub(p, c)) / (2 * sig * sig)))
        d = signed_inside_dist(p, outline)
        return h * smoothstep(d / ramp) if d > 0 else 0.0

    # normalise so the max over a dense sample = 1
    xs = [p[0] for p in outline]
    ys = [p[1] for p in outline]
    mx = 1e-6
    for i in range(41):
        for j in range(41):
            p = (min(xs) + (max(xs) - min(xs)) * i / 40, min(ys) + (max(ys) - min(ys)) * j / 40)
            mx = max(mx, raw(p))

    def fn(p: Vec2) -> float:
        return z_low + (z_peak - z_low) * raw(p) / mx

    return fn


def generate_siege_of_santa_clara(out_path: Path, seed: int = 42) -> dict:
    spec = _load_spec()
    B = spec["buildings"]
    C = spec["context"]
    b = SiegeBuilder(seed)
    b.add_lighting(extent=320.0)
    for lt in b.worldbody.iter("light"):      # tone down for the large bright (white roof) campus
        if lt.get("name") == "sun_key":
            lt.set("diffuse", "0.62 0.60 0.56")
    b.root.find("visual").find("headlight").attrib.update(diffuse="0.32 0.32 0.32", ambient="0.26 0.26 0.26")
    b.root.find("statistic").set("center", "0 -10 6")
    ET.SubElement(b.worldbody, "geom", name="floor", type="plane", size="700 700 0.1", material="mat_nv_paving",
                  friction="1.0 0.005 0.0001")

    # ======================= footprints (MEASURED) =======================
    end_osm = _P(B["endeavor"]["footprint"]["polygon_ccw_m"])
    voy_wall = _P(B["voyager"]["footprint"]["polygon_ccw_m"])
    voy_roof = _P(B["voyager"]["roof_outline"]["polygon_ccw_m"])
    canopy = _P(spec["trellis_canopy"]["polygon_ccw_m"])
    end_c = tuple(B["endeavor"]["footprint"]["area_centroid_m"])
    voy_c = tuple(B["voyager"]["mountain"]["position_xy_m"])

    # Endeavor: OSM outline = roof/soffit edge -> walls inset so the plate = 250,000 ft2 (ESTIMATED)
    lo, hi = 0.0, 15.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if poly_area(offset_poly(end_osm, mid)) > END_FLOOR_PLATE_M2:
            lo = mid
        else:
            hi = mid
    end_inset = 0.5 * (lo + hi)
    end_wall = offset_poly(end_osm, end_inset)

    # Full (unchamfered) triangles from the long sides -> orientation of core / mountain
    end_full = full_triangle([(end_osm[0], end_osm[2]), (end_osm[5], end_osm[10]), (end_osm[12], end_osm[13])])
    voy_full = full_triangle([(voy_wall[9], voy_wall[0]), (voy_wall[2], voy_wall[3]), (voy_wall[6], voy_wall[7])])

    end_h = make_height_fn(end_osm, END_EAVE, END_PEAK,
                           [(end_c, 1.0, 34.0)] + [(_lerp(end_c, v, 0.45), 0.75, 22.0) for v in end_full], ramp=26.0)
    voy_h = make_height_fn(voy_roof, VOY_EAVE, VOY_PEAK,
                           [(voy_c, 1.0, 40.0)] + [(_lerp(voy_c, v, 0.5), 0.6, 22.0) for v in voy_full], ramp=24.0)

    def end_under(p: Vec2) -> float:
        return end_h(p) - ROOF_T

    def voy_under(p: Vec2) -> float:
        return voy_h(p) - ROOF_T

    info: dict = {"endeavor_wall_inset_m": round(end_inset, 2), "endeavor_wall_area_m2": round(poly_area(end_wall), 1)}

    # ======================= ground decals (visual) =======================
    park = MeshAcc()
    park.flat(_P(C["park_between_buildings"]["polygon_ccw_m"]), 0.012)
    b.emit_mesh("park_lawn", park, "mat_nv_grass")
    isl = MeshAcc()
    for g in C["grass_islands"]:
        isl.flat(_P(g["polygon_ccw_m"]), 0.02)
    b.emit_mesh("grass_islands", isl, "mat_nv_grass2")
    lot = MeshAcc()
    lot.flat(_P(C["surface_parking_west_strip"]["polygon_ccw_m"]), 0.01)
    b.emit_mesh("parking_west", lot, "mat_nv_road")
    site = MeshAcc()
    site.strip(_P(C["nvidia_site_landuse"]["polygon_ccw_m"]), 0.5, 0.025, closed=True)
    b.emit_mesh("site_curb", site, "mat_nv_frame")
    path = MeshAcc()
    path.strip(_P(C["park_footpath"]["polyline_m"]), 3.0, 0.028)
    path.strip(_P(B["voyager"]["perimeter_drive"]["polyline_m"]), 6.0, 0.014)
    b.emit_mesh("paths", path, "mat_nv_path")
    roads = MeshAcc()
    trail = MeshAcc()
    for name, ways in C["roads_centerlines"]["by_name"].items():
        for w in ways:
            pts = _P(w["polyline_m"])
            if w["highway"] == "cycleway":
                trail.strip(pts, 3.0, 0.02)
            elif name == "San Tomas Aquino Creek":
                continue
            else:
                lanes = int(w["lanes"]) if w.get("lanes") else 2
                roads.strip(pts, lanes * 3.6, 0.018)
    for name, ways in C["roads_centerlines"]["by_name"].items():
        if name == "San Tomas Aquino Creek":
            water = MeshAcc()
            for w in ways:
                water.strip(_P(w["polyline_m"]), 9.0, 0.016)
            b.emit_mesh("creek", water, "mat_nv_water")
    b.emit_mesh("roads", roads, "mat_nv_road")
    b.emit_mesh("creek_trail", trail, "mat_nv_trail")
    # building floor finishes
    fl = MeshAcc()
    fl.flat(end_wall, 0.008)
    fl.flat(voy_wall, 0.008)
    b.emit_mesh("floor_finish", fl, "mat_nv_floor")

    # ======================= context massing (MEASURED footprints, ESTIMATED heights) =======================
    ctx = MeshAcc()
    ctx_dc = MeshAcc()
    for nb in C["nearby_buildings"].values():
        poly = _P(nb["polygon_ccw_m"])
        tags = nb.get("tags", {})
        if tags.get("building") == "roof":
            ctx.extrude(poly, 5.5, 6.2)
        elif tags.get("telecom") == "data_center" or tags.get("building") == "data_center":
            ctx_dc.extrude(poly, 0.0, 11.0)
        else:
            ctx.extrude(poly, 0.0, 12.0)
    ctx.extrude(_P(C["garages"]["nvidia_multistorey_garage_east"]["polygon_ccw_m"]), 0.0, 15.0)
    b.emit_mesh("context_buildings", ctx, "mat_nv_context")
    b.emit_mesh("context_datacenters", ctx_dc, "mat_nv_context_dc")
    # footbridge over San Tomas Expressway (MEASURED polyline, layer 1; deck height ESTIMATED)
    fb = _P(B["endeavor"]["entrances"][1]["polyline_m"])
    br = MeshAcc()
    for i in range(len(fb) - 1):
        a, c2 = fb[i], fb[i + 1]
        u = _unit(_sub(c2, a))
        l = _mul(_left(u), 2.0)
        q = [_sub(a, l), _sub(c2, l), _add(c2, l), _add(a, l)]
        br.extrude(q, 6.2, 6.6)
        for side in (-1, 1):
            r0, r1 = _add(a, _mul(l, side * 0.95)), _add(c2, _mul(l, side * 0.95))
            ru = _mul(_left(u), 0.05)
            br.extrude([_sub(r0, ru), _sub(r1, ru), _add(r1, ru), _add(r0, ru)], 6.6, 7.7)
        for t in (0.25, 0.75):
            pc = _lerp(a, c2, t)
            br.extrude([_add(pc, d) for d in ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5))], 0.0, 6.2)
    b.emit_mesh("footbridge", br, "mat_nv_frame")

    # ======================= ENDEAVOR =======================
    # spawn / layout anchors first (keep-outs), then structure
    core = scaled_triangle(end_full, end_c, 56.0)          # INFERRED opaque core
    core_faces = []
    for i in range(3):
        a, c2 = core[i], core[(i + 1) % 3]
        u = _unit(_sub(c2, a))
        core_faces.append({"a": a, "b": c2, "mid": _lerp(a, c2, .5), "u": u, "n": _mul(_left(u), -1.0)})

    def face_toward(faces, bearing):
        v = bearing_vec(bearing)
        return max(faces, key=lambda f: _dot(f["n"], v))

    e_ne = face_toward(core_faces, 30.0)
    e_w = face_toward(core_faces, 270.0)
    e_se = face_toward(core_faces, 150.0)
    b.reserve(core, 1.2)

    # L2 platform ring (INFERRED) + stairs + bridge to the core roof
    ring_depth = 20.0
    end_ring_inner = offset_poly(end_wall, ring_depth)
    end_gaps: list[tuple[Vec2, float]] = []
    stair_tops = []
    run = round(END_L2 / 0.15) * 0.32
    for face, shift in ((e_w, 26.0), (e_se, 0.0), (e_ne, -24.0)):
        o = _add(end_c, _mul(face["u"], shift))
        top = _add(o, _mul(face["n"], ray_hit(end_ring_inner, o, face["n"])))
        start = _sub(top, _mul(face["n"], run))
        b.add_stairs(start, face["n"], 0.0, END_L2, width=3.0, prefix="endeavor_grandstair")
        b.reserve_rect(_lerp(start, top, 0.5), face["n"], run / 2.0 + 1.5, 1.7, margin=0.8)
        end_gaps.append((top, 1.65))
        stair_tops.append((top, face["n"]))
    # bridge from the W ring to the core roof platform
    o = e_w["mid"]
    br_a = _add(o, _mul(e_w["n"], ray_hit(end_ring_inner, o, e_w["n"])))
    br_b = o
    b.seg_box("endeavor_bridge", _add(br_a, _mul(e_w["n"], 0.3)), br_b, END_L2 - SLAB_T, END_L2, 3.0, "mat_nv_slab")
    for side in (-1, 1):
        off = _mul(e_w["u"], side * 1.45)
        b.add_rail(_add(br_a, off), _add(br_b, off), END_L2, prefix="endeavor_bridge_rail")
    b.reserve_rect(_lerp(br_a, br_b, 0.5), e_w["n"], _norm(_sub(br_a, br_b)) / 2.0, 1.6, margin=0.5)
    end_gaps.append((br_a, 1.6))
    # ring slab + inner rail
    b.add_ring_floor("endeavor", end_wall, ring_depth, END_L2)
    for i in range(len(end_ring_inner)):
        b.add_rail(end_ring_inner[i], end_ring_inner[(i + 1) % len(end_ring_inner)], END_L2, end_gaps,
                   prefix="endeavor_ring_rail")
    # core: opaque walls (kick door to the data center on the NE face, hand door on the SE face), roof platform
    dc_origin = e_ne["mid"]
    for face in core_faces:
        a, c2, u = face["a"], face["b"], face["u"]
        Lf = _norm(_sub(c2, a))
        if face is e_ne:
            d0 = _dot(_sub(dc_origin, a), u)
            b.seg_box("endeavor_core_wall", a, _add(a, _mul(u, d0 - 1.4)), 0.0, END_L2 - SLAB_T, 0.4, "mat_nv_core")
            b.add_door(_add(a, _mul(u, d0 - 1.4)), _add(a, _mul(u, d0 + 1.4)), 0.0, "kick", END_L2 - SLAB_T,
                       "endeavor_core_door", thick=0.4, material="mat_nv_core")
            b.seg_box("endeavor_core_wall", _add(a, _mul(u, d0 + 1.4)), c2, 0.0, END_L2 - SLAB_T, 0.4, "mat_nv_core")
        elif face is e_se:
            d0 = Lf * 0.5
            b.seg_box("endeavor_core_wall", a, _add(a, _mul(u, d0 - 1.4)), 0.0, END_L2 - SLAB_T, 0.4, "mat_nv_core")
            b.add_door(_add(a, _mul(u, d0 - 1.4)), _add(a, _mul(u, d0 + 1.4)), 0.0, "hand", END_L2 - SLAB_T,
                       "endeavor_core_door", thick=0.4, material="mat_nv_core")
            b.seg_box("endeavor_core_wall", _add(a, _mul(u, d0 + 1.4)), c2, 0.0, END_L2 - SLAB_T, 0.4, "mat_nv_core")
        else:
            b.seg_box("endeavor_core_wall", a, c2, 0.0, END_L2 - SLAB_T, 0.4, "mat_nv_core")
        # green accent band at the core top
        b.seg_box("endeavor_core_accent", a, c2, END_L2 - 1.0, END_L2 - 0.8, 0.44, "mat_nv_accent", collide=False)
    b.add_prism("endeavor_core_roof", core, END_L2 - SLAB_T, END_L2, "mat_nv_slab", group=2)
    for i in range(3):
        b.add_rail(core[i], core[(i + 1) % 3], END_L2, [(br_b, 1.6)], prefix="endeavor_core_rail")
    # data center inside the core (INFERRED)
    dc_e = b.add_data_center("endeavor", dc_origin, _mul(e_ne["u"], 1.0), END_L2 - SLAB_T)
    # core lab benches (behind the SE hand door)
    lab_o = _add(e_se["mid"], _mul(e_se["n"], -6.0))
    for k in (-1, 1):
        p = _add(lab_o, _mul(e_se["u"], 4.0 * k))
        b.add_box(b._next_id("endeavor_corelab_bench"), (p[0], p[1], 0.45), (1.8, 0.45, 0.45), "mat_nv_desk",
                  euler=(0.0, 0.0, _yaw(e_se["u"])))
    # labs orbiting the core (INFERRED, Archpaper: "lab spaces orbit the opaque core") on the W and SE faces
    for face in (e_w, e_se):
        pc = _add(face["mid"], _mul(face["n"], 3.0 + 4.0))
        ux, uy = face["u"], face["n"]

        def LL(x: float, y: float, pc=pc, ux=ux, uy=uy) -> Vec2:
            return _add(pc, _add(_mul(ux, x), _mul(uy, y)))

        b.reserve([LL(-9, -4), LL(9, -4), LL(9, 4), LL(-9, 4)], 1.0)
        b.add_partition(LL(-9, -4), LL(9, -4))           # back wall (core side)
        b.add_partition(LL(-9, -3.9), LL(-9, 3.85))
        b.add_partition(LL(9, -3.9), LL(9, 3.85))
        b.add_partition(LL(0, -3.9), LL(0, 3.85))
        # glass front with two doorways
        for x0, x1 in ((-9, -6.6), (-5.0, -2.5), (-2.5, 0.0), (0.0, 2.5), (4.1, 6.6), (6.6, 9.0)):
            m = LL(0.5 * (x0 + x1), 4.0)
            b.add_glass_pane((m[0], m[1], 1.33), ((x1 - x0) / 2.0 - 0.06, 0.012, 1.3), _yaw(ux))
        b.seg_box("endeavor_lab_header", LL(-9, 4), LL(9, 4), 2.74, 2.82, 0.1, "mat_steel")
        for x in (-4.5, 4.5):
            p = LL(x, -1.0)
            b.add_box(b._next_id("endeavor_lab_bench"), (p[0], p[1], 0.45), (2.6, 0.5, 0.45), "mat_nv_desk",
                      euler=(0.0, 0.0, _yaw(ux)))
            p = LL(x, -3.2)
            b.vbox(b._next_id("endeavor_lab_equip"), (p[0], p[1], 1.2), (2.0, 0.25, 0.7), "mat_nv_pdu",
                   euler=(0.0, 0.0, _yaw(ux)))
    # glass meeting rooms
    for f, s, d in ((e_ne, 20.0, 40.0), (e_w, -22.0, 34.0), (e_se, 24.0, 36.0)):
        c = _add(_add(end_c, _mul(f["n"], d)), _mul(f["u"], s))
        b.add_glass_room(c, 9.0, 6.0, _yaw(f["u"]), door_side=2)

    # spawns (registered before desks/columns so they stay clear)
    park_door = tuple(B["endeavor"]["entrances"][3]["xy_m"])
    e_edge, e_s = locate_on_poly(end_wall, park_door)
    pa, pb = end_wall[e_edge], end_wall[(e_edge + 1) % len(end_wall)]
    pdoor = _add(pa, _mul(_unit(_sub(pb, pa)), e_s))
    inward = _left(_unit(_sub(pb, pa)))
    sp = _add(pdoor, _mul(inward, 7.0))
    b.add_spawn("endeavor", sp, 0.0, _yaw(inward))
    dpos = _add(end_c, _add(_mul(e_w["n"], 44.0), _mul(e_w["u"], -14.0)))
    b.add_spawn("defenders", dpos, 0.0, _yaw(_mul(e_w["n"], -1.0)))
    top, n_ = stair_tops[2]
    b.add_spawn("endeavor-upper", _add(top, _mul(n_, 4.0)), END_L2, _yaw(_mul(n_, -1.0)))
    b.add_spawn("endeavor-datacenter", dc_e["spawn"], dc_e["floor_z"], dc_e["spawn_yaw"])

    # exterior facade + doors (MEASURED / ESTIMATED entrance positions projected onto the wall line)
    end_doors = [
        (park_door, "hand"),
        (_add(park_door, _mul(_unit(_sub(pb, pa)), 8.0)), "portal"),
        (_lerp(end_wall[13], end_wall[12], 0.35), "hand"),
        (_lerp(end_wall[13], end_wall[12], 0.70), "kick"),
        (_lerp(end_wall[0], end_wall[2], 0.40), "hand"),
        (_lerp(end_wall[0], end_wall[2], 0.75), "kick"),
        (tuple(B["endeavor"]["entrances"][0]["xy_m"]), "garage"),       # north-chamfer garage entrance
        (_lerp(end_wall[4], end_wall[5], 0.5), "kick"),                  # east corner (footbridge / service)
    ]
    b.add_facade("endeavor", end_wall, end_under, end_doors)
    info["endeavor_roof"] = b.add_roof("endeavor", end_osm, end_c, END_MODULE, end_h, END_SKYLIGHTS)

    # ======================= VOYAGER =======================
    tierA = scaled_triangle(voy_full, voy_c, 80.0)      # INFERRED mountain podium (labs + data center inside)
    tierB = scaled_triangle(voy_full, voy_c, 52.0)      # mezzanine terrace
    tierC = scaled_triangle(voy_full, voy_c, 28.0)      # summit (Shannon's bar)

    def faces_of(tri):
        out = []
        for i in range(3):
            a, c2 = tri[i], tri[(i + 1) % 3]
            u = _unit(_sub(c2, a))
            out.append({"a": a, "b": c2, "mid": _lerp(a, c2, .5), "u": u, "n": _mul(_left(u), -1.0)})
        return out

    fA, fB, fC = faces_of(tierA), faces_of(tierB), faces_of(tierC)
    vA_w, vA_se, vA_ne = face_toward(fA, 270.0), face_toward(fA, 150.0), face_toward(fA, 30.0)
    vB_w = face_toward(fB, 270.0)
    vC_ne = face_toward(fC, 30.0)
    b.reserve(tierA, 1.5)
    run_a = round(VOY_L2 / 0.15) * 0.32
    run_b = round((VOY_MEZZ - VOY_L2) / 0.15) * 0.32
    # stairs: SE face (to the main entrance), amphitheatre on the NE (back) face
    s1_top = vA_se["mid"]
    s1_start = _add(s1_top, _mul(vA_se["n"], run_a))
    b.add_stairs(s1_start, _mul(vA_se["n"], -1.0), 0.0, VOY_L2, width=3.0, prefix="voyager_mtn_stair")
    b.reserve_rect(_lerp(s1_start, s1_top, 0.5), vA_se["n"], run_a / 2.0 + 1.5, 1.7)
    amp_top = vA_ne["mid"]
    amp_start = _add(amp_top, _mul(vA_ne["n"], run_a))
    b.add_stairs(amp_start, _mul(vA_ne["n"], -1.0), 0.0, VOY_L2, width=16.0, prefix="voyager_amphitheatre")
    b.reserve_rect(_lerp(amp_start, amp_top, 0.5), vA_ne["n"], run_a / 2.0 + 1.5, 8.5)
    # mezzanine stair (on the tier-A terrace, W side) and summit stair (on tier-B terrace, NE side)
    s2_top = vB_w["mid"]
    s2_start = _add(s2_top, _mul(vB_w["n"], run_b))
    b.add_stairs(s2_start, _mul(vB_w["n"], -1.0), VOY_L2, VOY_MEZZ, width=2.6, prefix="voyager_mezz_stair")
    s3_top = vC_ne["mid"]
    s3_start = _add(s3_top, _mul(vC_ne["n"], run_b))
    b.add_stairs(s3_start, _mul(vC_ne["n"], -1.0), VOY_MEZZ, VOY_L3, width=2.6, prefix="voyager_summit_stair")
    # podium walls (kick door W face -> data center; hand door SE face -> chip-test lab)
    vdc_origin = vA_w["mid"]
    lab_door = _add(vA_se["mid"], _mul(vA_se["u"], -16.0))
    for face in fA:
        a, c2, u = face["a"], face["b"], face["u"]
        door = None
        if face is vA_w:
            door = (vdc_origin, "kick")
        elif face is vA_se:
            door = (lab_door, "hand")
        if door:
            d0 = _dot(_sub(door[0], a), u)
            b.seg_box("voyager_mtn_wall", a, _add(a, _mul(u, d0 - 1.4)), 0.0, VOY_L2 - SLAB_T, 0.4, "mat_nv_mountain")
            b.add_door(_add(a, _mul(u, d0 - 1.4)), _add(a, _mul(u, d0 + 1.4)), 0.0, door[1], VOY_L2 - SLAB_T,
                       "voyager_mtn_door", thick=0.4, material="mat_nv_mountain")
            b.seg_box("voyager_mtn_wall", _add(a, _mul(u, d0 + 1.4)), c2, 0.0, VOY_L2 - SLAB_T, 0.4, "mat_nv_mountain")
        else:
            b.seg_box("voyager_mtn_wall", a, c2, 0.0, VOY_L2 - SLAB_T, 0.4, "mat_nv_mountain")
    b.add_prism("voyager_mtn_slab", tierA, VOY_L2 - SLAB_T, VOY_L2, "mat_nv_mountain", group=2)
    b.add_prism("voyager_mtn_tierB", tierB, VOY_L2 - 0.01, VOY_MEZZ, "mat_nv_mountain")
    b.add_prism("voyager_mtn_tierC", tierC, VOY_MEZZ - 0.01, VOY_L3, "mat_nv_mountain")
    # planter edging on the terraces (visual)
    for tri, z in ((tierA, VOY_L2), (tierB, VOY_MEZZ)):
        for i in range(3):
            b.seg_box("voyager_mtn_planter", tri[i], tri[(i + 1) % 3], z, z + 0.05, 0.9, "mat_nv_planter", collide=False)
    # bridge from the W L2 ring onto the tier-A terrace
    voy_ring_depth = 16.0
    voy_ring_inner = offset_poly(voy_wall, voy_ring_depth)
    o = vA_w["mid"]
    vbr_b = o
    vbr_a = _add(o, _mul(vA_w["n"], ray_hit(voy_ring_inner, o, vA_w["n"])))
    b.seg_box("voyager_bridge", _add(vbr_a, _mul(vA_w["n"], 0.3)), vbr_b, VOY_L2 - SLAB_T, VOY_L2, 3.0, "mat_nv_slab")
    for side in (-1, 1):
        off = _mul(vA_w["u"], side * 1.45)
        b.add_rail(_add(vbr_a, off), _add(vbr_b, off), VOY_L2, prefix="voyager_bridge_rail")
    b.reserve_rect(_lerp(vbr_a, vbr_b, 0.5), vA_w["n"], _norm(_sub(vbr_a, vbr_b)) / 2.0, 1.6, margin=0.5)
    # terrace rails with gaps at stair tops / bridge landing
    for i in range(3):
        b.add_rail(tierA[i], tierA[(i + 1) % 3], VOY_L2, [(s1_top, 1.65), (amp_top, 8.1), (vbr_b, 1.6)],
                   prefix="voyager_terrace_rail")
        b.add_rail(tierB[i], tierB[(i + 1) % 3], VOY_MEZZ, [(s2_top, 1.45)], prefix="voyager_mezz_rail")
        b.add_rail(tierC[i], tierC[(i + 1) % 3], VOY_L3, [(s3_top, 1.45)], prefix="voyager_summit_rail")
    # mid-level labs: glass lab pods on the tier-A terrace (INFERRED: "labs on the levels above")
    for face, s in ((vA_se, -22.0), (vA_ne, 20.0)):
        c = _add(_add(face["mid"], _mul(face["u"], s)), _mul(face["n"], -4.2))
        b.add_glass_room(c, 8.0, 4.4, _yaw(face["u"]), door_side=2, z0=VOY_L2)
    # Shannon's bar at the summit (SOURCED: bar at the summit; layout INFERRED)
    bar_c = _add(voy_c, _mul(vC_ne["n"], -3.0))
    b.add_box(b._next_id("voyager_bar_counter"), (bar_c[0], bar_c[1], VOY_L3 + 0.55), (4.0, 0.4, 0.55), "mat_nv_wood",
              euler=(0.0, 0.0, _yaw(vC_ne["u"])))
    bb = _add(bar_c, _mul(vC_ne["n"], -1.6))
    b.add_box(b._next_id("voyager_bar_shelf"), (bb[0], bb[1], VOY_L3 + 1.0), (4.0, 0.3, 1.0), "mat_nv_core",
              euler=(0.0, 0.0, _yaw(vC_ne["u"])))
    for k in range(-3, 4):
        p = _add(_add(bar_c, _mul(vC_ne["n"], 1.0)), _mul(vC_ne["u"], k * 1.1))
        b.add_cylinder(b._next_id("voyager_bar_stool"), (p[0], p[1], VOY_L3 + 0.37), 0.2, 0.37, "mat_steel")
    # data center inside the podium (INFERRED)
    dc_v = b.add_data_center("voyager", vdc_origin, vA_w["u"], VOY_L2 - SLAB_T, liquid=True)
    # chip-test lab benches inside the podium (behind the SE hand door)
    lab_in = _add(lab_door, _mul(vA_se["n"], -7.0))
    for k in range(3):
        p = _add(lab_in, _mul(vA_se["u"], -4.0 + 4.0 * k))
        b.add_box(b._next_id("voyager_chiplab_bench"), (p[0], p[1], 0.45), (1.6, 0.5, 0.45), "mat_nv_desk",
                  euler=(0.0, 0.0, _yaw(vA_se["u"])))
    p0 = _add(lab_in, _mul(vA_se["n"], -4.0))
    b.add_partition(_add(p0, _mul(vA_se["u"], -8.0)), _add(p0, _mul(vA_se["u"], 8.0)))

    # L2 ring (INFERRED) + 2 stairs
    voy_gaps: list[tuple[Vec2, float]] = [(vbr_a, 1.6)]
    voy_stair_tops = []
    for bearing, shift in ((270.0, 30.0), (30.0, 0.0)):
        f = face_toward(fA, bearing)
        o = _add(voy_c, _mul(f["u"], shift))
        top = _add(o, _mul(f["n"], ray_hit(voy_ring_inner, o, f["n"])))
        start = _sub(top, _mul(f["n"], run_a))
        b.add_stairs(start, f["n"], 0.0, VOY_L2, width=3.0, prefix="voyager_ring_stair")
        b.reserve_rect(_lerp(start, top, 0.5), f["n"], run_a / 2.0 + 1.5, 1.7, margin=0.8)
        voy_gaps.append((top, 1.65))
        voy_stair_tops.append((top, f["n"]))
    b.add_ring_floor("voyager", voy_wall, voy_ring_depth, VOY_L2)
    for i in range(len(voy_ring_inner)):
        b.add_rail(voy_ring_inner[i], voy_ring_inner[(i + 1) % len(voy_ring_inner)], VOY_L2, voy_gaps,
                   prefix="voyager_ring_rail")
    # spawns
    v_main = tuple(B["voyager"]["entrances"][0]["xy_m"])
    ve, vs = locate_on_poly(voy_wall, v_main)
    va, vb = voy_wall[ve], voy_wall[(ve + 1) % len(voy_wall)]
    vdoor = _add(va, _mul(_unit(_sub(vb, va)), vs))
    vin = _left(_unit(_sub(vb, va)))
    b.add_spawn("voyager", _add(vdoor, _mul(vin, 8.0)), 0.0, _yaw(vin))
    b.add_spawn("summit", _add(voy_c, _mul(vC_ne["n"], 3.5)), VOY_L3, _yaw(_mul(vC_ne["n"], -1.0)))
    b.add_spawn("voyager-datacenter", dc_v["spawn"], dc_v["floor_z"], dc_v["spawn_yaw"])
    # basecamp cafe (L1, in front of the SE stair; INFERRED)
    for k in range(-2, 3):
        p = _add(_add(s1_start, _mul(vA_se["n"], 5.0)), _mul(vA_se["u"], 5.0 * k + (2.5 if k == 0 else 0.0)))
        if b.is_free(p, 0.0):
            b.add_cylinder(b._next_id("voyager_cafe_table"), (p[0], p[1], 0.37), 0.55, 0.37, "mat_nv_wood")
            b.reserve_rect(p, (1.0, 0.0), 0.6, 0.6, 0.5)
    for f, s, d in ((face_toward(fA, 270.0), -30.0, 48.0), (face_toward(fA, 150.0), 30.0, 44.0)):
        c = _add(_add(voy_c, _mul(f["n"], d)), _mul(f["u"], s))
        b.add_glass_room(c, 9.0, 6.0, _yaw(f["u"]), door_side=2)
    # exterior facade + doors
    v_doors = [
        (v_main, "hand"),
        (_add(vdoor, _mul(_unit(_sub(vb, va)), 6.0)), "portal"),
        (_add(vdoor, _mul(_unit(_sub(vb, va)), -6.0)), "hand"),
        (tuple(B["voyager"]["entrances"][1]["xy_m"]), "garage"),
        (tuple(B["voyager"]["entrances"][2]["xy_m"]), "garage"),
        (tuple(B["voyager"]["entrances"][3]["xy_m"]), "garage"),
        (_lerp(voy_wall[0], voy_wall[1], 0.4), "kick"),
        (_lerp(voy_wall[6], voy_wall[7], 0.35), "hand"),
        (_lerp(voy_wall[6], voy_wall[7], 0.75), "kick"),
        (_lerp(voy_wall[2], voy_wall[3], 0.45), "hand"),
        (_lerp(voy_wall[9], voy_wall[0], 0.55), "kick"),
    ]
    b.add_facade("voyager", voy_wall, voy_under, v_doors)
    info["voyager_roof"] = b.add_roof("voyager", voy_roof, voy_c, VOY_MODULE, voy_h, VOY_SKYLIGHTS)

    # ======================= TRELLIS CANOPY (Levolution centrepiece) =======================
    can_c = tuple(spec["trellis_canopy"]["area_centroid_m"])
    can_full = full_triangle([(canopy[0], canopy[1]), (canopy[2], canopy[3]), (canopy[4], canopy[5])])
    group = "trellis"
    col_pts = _P(spec["trellis_canopy"]["columns"]["estimated_positions_xy_m"])
    cant = math.radians(COLUMN_CANT_DEG)
    canopy_z = CANOPY_TOP - CANOPY_T
    for k, base in enumerate(col_pts):
        out_dir = _unit(_sub(base, can_c))
        dip = COLUMN_R * math.sin(cant)
        h = canopy_z - 0.25 - 2.0 * dip
        Lc = h / math.cos(cant)
        axis = (-out_dir[1], out_dir[0])
        tilt = (math.cos(cant / 2.0), axis[0] * math.sin(cant / 2.0), axis[1] * math.sin(cant / 2.0), 0.0)
        mid = _add(base, _mul(out_dir, 0.5 * Lc * math.sin(cant)))
        name = f"lev_column_{group}_{k}"
        body = b._welded_body(name, (mid[0], mid[1], 0.02 + dip + 0.5 * h), quat=tilt, solref="0.005 1")
        ET.SubElement(body, "geom", name=f"{name}_geom", type="cylinder", size=_fmt((COLUMN_R, Lc / 2.0)),
                      material="mat_nv_column", mass="9000")
        b._count("column")
        b.reserve_rect(base, (1.0, 0.0), 1.5, 1.5, 1.0)
    # PV tiles on the 70-ft triangle grid of the full triangle, clipped to the OSM polygon
    n = 5
    v0, v1, v2 = can_full

    def cb(i: int, j: int) -> Vec2:
        return _add(v0, _add(_mul(_sub(v1, v0), i / n), _mul(_sub(v2, v0), j / n)))

    tiles = []
    for i in range(n):
        for j in range(n - i):
            tiles.append([cb(i, j), cb(i + 1, j), cb(i, j + 1)])
            if i + j < n - 1:
                tiles.append([cb(i + 1, j), cb(i + 1, j + 1), cb(i, j + 1)])
    full_area = abs(poly_area(tiles[0]))
    t_i = 0
    for t in tiles:
        if poly_area(t) < 0:
            t = t[::-1]
        cp = clip_convex(t, canopy)
        if len(cp) < 3 or abs(poly_area(cp)) < 0.3 * full_area:
            continue
        c = poly_centroid(cp)
        local = [_sub(p, c) for p in [_lerp(c, q, 0.985) for q in cp]]
        name = f"lev_tile_{group}_{t_i:02d}"
        body = b._welded_body(name, (c[0], c[1], canopy_z + CANOPY_T / 2.0), solref="0.005 1")
        g = b.add_prism(f"{name}_geom", local, -CANOPY_T / 2.0, CANOPY_T / 2.0, "mat_nv_solar", parent=body, shell=False)
        g.set("mass", "1800")
        b._count("tile")
        t_i += 1
    # tree houses: two 40-ft round pods under the trellis (positions ESTIMATED)
    for brg in (270.0, 150.0):
        p = _add(can_c, _mul(bearing_vec(brg), 16.0))
        b.add_cylinder(b._next_id("treehouse_stem"), (p[0], p[1], 2.2), 1.0, 2.2, "mat_nv_wood")
        b.add_cylinder(b._next_id("treehouse_pod"), (p[0], p[1], 5.9), TREEHOUSE_R, 1.5, "mat_nv_wood")
        b.add_cylinder(b._next_id("treehouse_band"), (p[0], p[1], 5.9), TREEHOUSE_R + 0.03, 0.6, "mat_nv_cw").attrib.update(
            contype="0", conaffinity="0")
        b.add_cylinder(b._next_id("treehouse_cap"), (p[0], p[1], 7.5), TREEHOUSE_R * 0.8, 0.12, "mat_nv_planter")
        b.reserve_rect(p, (1.0, 0.0), 1.5, 1.5, 1.0)

    # ======================= PARK (trees, cover) =======================
    b.add_spawn("plaza", (can_c[0] - 4.0, can_c[1] + 2.0), 0.0, _yaw(_sub(voy_c, can_c)))
    att = (100.0, -60.0)
    b.add_spawn("attackers", att, 0.0, _yaw(_sub(can_c, att)))
    park_poly = _P(C["park_between_buildings"]["polygon_ccw_m"])
    path_pts = _P(C["park_footpath"]["polyline_m"])
    rng = b.rng
    trees = 0
    for gx in range(-90, 112, 13):
        for gy in range(-110, 70, 13):
            p = (gx + rng.uniform(-4, 4), gy + rng.uniform(-4, 4))
            if not point_in_poly(p, park_poly) or dist_to_boundary(p, park_poly) < 4.0:
                continue
            if point_in_poly(p, canopy) or signed_inside_dist(p, end_osm) > -3 or signed_inside_dist(p, voy_roof) > -3:
                continue
            if min(dist_to_segment(p, path_pts[i], path_pts[i + 1]) for i in range(len(path_pts) - 1)) < 3.5:
                continue
            if not b.is_free(p, 2.0):
                continue
            b.add_cylinder(b._next_id("park_tree"), (p[0], p[1], 2.0), 0.25, 2.0, "mat_nv_trunk")
            cr = b.add_box(b._next_id("park_crown"), (p[0], p[1], 5.2), (2.6, 2.6, 2.2), "mat_nv_crown")
            cr.attrib.update(type="ellipsoid", contype="0", conaffinity="0")
            b.reserve_rect(p, (1.0, 0.0), 0.3, 0.3, 1.0)
            trees += 1
    b._count("tree", trees)
    for p, yaw in (((30.0, -38.0), 0.5), ((62.0, 8.0), -1.0), ((20.0, 0.0), 1.0), ((80.0, -20.0), 1.57)):
        if b.is_free(p, 0.5):
            b.add_cover_obstacle("jersey_barrier", p, yaw=yaw)
            b.reserve_rect(p, (1.0, 0.0), 1.3, 1.3, 0.5)
    for p in ((40.0, -2.0), (54.0, -24.0), (60.0, -6.0)):
        if b.is_free(p, 0.5):
            b.add_movable_crate(p, prefix="movable_crate_plaza")
            b.reserve_rect(p, (1.0, 0.0), 4.0, 4.0, 0.5)

    # ======================= desks, then columns =======================
    def place_desks(wall: list[Vec2], center: Vec2, n_target: int, z0: float, band: tuple[float, float], tag: str) -> int:
        placed = 0
        cands = []
        for gx in range(-90, 91, 9):
            for gy in range(-90, 91, 9):
                p = (center[0] + gx, center[1] + gy)
                d = signed_inside_dist(p, wall)
                if band[0] <= d <= band[1]:
                    cands.append(p)
        rng.shuffle(cands)
        for p in cands:
            if placed >= n_target:
                break
            if not b.is_free(p, 2.0):
                continue
            e, _ = locate_on_poly(wall, p)
            u = _unit(_sub(wall[(e + 1) % len(wall)], wall[e]))
            placed += b.add_desk_cluster(p, _yaw(u), z0, max_desks=min(4, n_target - placed))
        b._count(f"{tag}_desks", placed)
        return placed

    # columns go in before desks so desks avoid them; ring/bridge/stairs/rooms are already reserved
    b.add_columns("endeavor", end_wall, end_c, END_MODULE, end_under)
    b.add_columns("voyager", voy_wall, voy_c, VOY_MODULE, voy_under)
    # dining hall in Endeavor's SW lobe, lounges + extra meeting rooms (all INFERRED)
    sw_corner = max(end_full, key=lambda v: _dot(_unit(_sub(v, end_c)), bearing_vec(225.0)))
    sw = _unit(_sub(sw_corner, end_c))
    for off in (-12.0, 0.0, 12.0):
        p = _add(_add(end_c, _mul(sw, 52.0)), _mul(_left(sw), off))
        if b.is_free(p, 4.0):
            b.add_dining(p, _yaw(_left(sw)), rows=4)

    def place_static(wall, center, band, n_target, fn, z0, spacing=11, extra=2.5) -> int:
        cands = []
        for gx in range(-96, 97, spacing):
            for gy in range(-96, 97, spacing):
                p = (center[0] + gx + rng.uniform(-2, 2), center[1] + gy + rng.uniform(-2, 2))
                dd = signed_inside_dist(p, wall)
                if band[0] <= dd <= band[1]:
                    cands.append(p)
        rng.shuffle(cands)
        placed = 0
        for p in cands:
            if placed >= n_target:
                break
            if not b.is_free(p, extra) or b.near_column(p, 3.0):
                continue
            e, _ = locate_on_poly(wall, p)
            u = _unit(_sub(wall[(e + 1) % len(wall)], wall[e]))
            fn(p, _yaw(u), z0)
            placed += 1
        return placed

    def room(p, yaw, z0):
        b.add_glass_room(p, 8.0, 5.5, yaw, door_side=2, z0=z0)

    b._count("meeting_rooms_extra", place_static(end_wall, end_c, (8.0, 42.0), 5, room, 0.0, extra=4.5)
             + place_static(end_wall, end_c, (4.0, 15.0), 3, room, END_L2, extra=4.5)
             + place_static(voy_wall, voy_c, (8.0, 36.0), 5, room, 0.0, extra=4.5)
             + place_static(voy_wall, voy_c, (4.0, 12.0), 3, room, VOY_L2, extra=4.5))
    b._count("lounges", place_static(end_wall, end_c, (6.0, 44.0), 10, b.add_lounge, 0.0)
             + place_static(voy_wall, voy_c, (6.0, 38.0), 10, b.add_lounge, 0.0)
             + place_static(end_wall, end_c, (4.0, 16.0), 4, b.add_lounge, END_L2)
             + place_static(voy_wall, voy_c, (4.0, 13.0), 4, b.add_lounge, VOY_L2))
    place_desks(end_wall, end_c, 28, 0.0, (10.0, 44.0), "endeavor_l1")
    place_desks(end_wall, end_c, 8, END_L2, (5.0, 16.0), "endeavor_l2")
    place_desks(voy_wall, voy_c, 24, 0.0, (10.0, 38.0), "voyager_l1")
    place_desks(voy_wall, voy_c, 8, VOY_L2, (4.0, 13.0), "voyager_l2")

    b.write(out_path)
    hdr = out_path.read_text()
    out_path.write_text(hdr.replace("generate_scenes.py", "generate_santa_clara.py", 1))
    info.update({"counts": b.counts, "spawns": b.spawns})
    return info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    info = generate_siege_of_santa_clara(args.out, seed=args.seed)
    print(f"[OK] Wrote {args.out}")
    print(f"     Endeavor wall inset from OSM roof outline: {info['endeavor_wall_inset_m']} m "
          f"(plate {info['endeavor_wall_area_m2']} m2)")
    print(f"     roofs: endeavor {info['endeavor_roof']}  voyager {info['voyager_roof']}")
    print(f"     counts: {info['counts']}")
    for k, v in info["spawns"].items():
        print(f"     spawn_{k}: x={v[0]:.2f} y={v[1]:.2f} floor_z={v[2]:.2f} yaw={v[3]:.3f}")


if __name__ == "__main__":
    main()
