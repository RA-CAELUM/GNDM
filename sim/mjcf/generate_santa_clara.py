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
import random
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

    def index_vertices(self) -> None:
        """Reuse exact vertex matches within a decorative material batch."""
        indices = {v: i for i, v in enumerate(dict.fromkeys(self.v))}
        self.f = [tuple(indices[self.v[i]] for i in face) for face in self.f]
        self.v = list(indices)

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
        self.studio_sets: list[tuple[Vec2, float, float]] = []
        vis = self.root.find("visual")
        vis.find("map").attrib.update(znear="0.0005", zfar="8")   # relative to extent (~320 m)
        vis.find("global").set("elevation", "-35")
        for name, attrs in [
            ("mat_nv_facade", {"rgba": "0.20 0.22 0.24 1", "specular": "0.4", "shininess": "0.6"}),
            ("mat_nv_frame", {"rgba": "0.78 0.80 0.82 1", "specular": "0.5"}),
            ("mat_nv_trellis", {"rgba": "0.91 0.89 0.85 1", "emission": "0.33"}),
            ("mat_nv_mullion", {"rgba": "0.095 0.11 0.11 1"}),
            ("mat_nv_cw", {"rgba": "0.18 0.29 0.28 0.68", "specular": "0.9", "shininess": "0.9", "reflectance": "0.12"}),
            ("mat_nv_glass", {"rgba": "0.55 0.75 0.85 0.35", "specular": "1.0", "shininess": "1.0"}),
            ("mat_nv_glass_smoke", {"rgba": "0.20 0.26 0.30 0.55", "specular": "1.0", "shininess": "1.0"}),
            ("mat_nv_roof", {"rgba": "0.70 0.71 0.72 1", "specular": "0.1", "shininess": "0.1"}),
            ("mat_nv_skylight", {"rgba": "0.38 0.46 0.50 0.94", "specular": "1.0", "shininess": "1.0"}),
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
            ("mat_trellis_clear", {"rgba": "0 0 0 0"}),
            ("mat_nv_solar", {"rgba": "0.12 0.17 0.22 1", "specular": "0.8", "shininess": "0.9"}),
            ("mat_nv_column", {"rgba": "0.88 0.88 0.86 1"}),
            ("mat_nv_paving", {"texture": "tex_concrete", "texuniform": "true", "texrepeat": "0.25 0.25", "rgba": "0.86 0.85 0.82 1"}),
            ("mat_nv_road", {"rgba": "0.17 0.17 0.18 1"}),
            ("mat_nv_trail", {"rgba": "0.62 0.55 0.42 1"}),
            ("mat_nv_water", {"rgba": "0.20 0.36 0.45 1", "specular": "0.8", "reflectance": "0.2"}),
            ("mat_nv_grass", {"rgba": "0.35 0.44 0.20 1"}),
            ("mat_nv_grass2", {"rgba": "0.30 0.47 0.21 1"}),
            ("mat_nv_path", {"rgba": "0.82 0.79 0.72 1"}),
            ("mat_nv_context", {"rgba": "0.66 0.66 0.64 1"}),
            ("mat_nv_context_dc", {"rgba": "0.55 0.56 0.58 1"}),
            ("mat_nv_mountain", {"rgba": "0.62 0.58 0.52 1"}),
            ("mat_nv_wood", {"rgba": "0.62 0.46 0.30 1"}),
            ("mat_nv_planter", {"rgba": "0.32 0.47 0.22 1"}),
            ("mat_nv_crown", {"rgba": "0.22 0.40 0.18 1"}),
            ("mat_nv_new_leaves", {"rgba": "0.37 0.54 0.20 1"}),
            ("mat_nv_straw", {"rgba": "0.64 0.57 0.32 1"}),
            ("mat_nv_sage", {"rgba": "0.27 0.48 0.29 1"}),
            ("mat_nv_mulch", {"rgba": "0.31 0.22 0.15 1"}),
            ("mat_nv_trunk", {"rgba": "0.36 0.26 0.17 1"}),
            ("mat_nv_garage", {"rgba": "0.05 0.05 0.06 1"}),
        ]:
            ET.SubElement(self.asset, "material", name=name, **attrs)
        ET.SubElement(self.asset, "texture", type="2d", name="tex_dctile", builtin="checker", mark="edge",
                      rgb1="0.86 0.87 0.89", rgb2="0.80 0.81 0.83", markrgb="0.45 0.47 0.50", width="64", height="64")

    def _count(self, kind: str, n: int = 1) -> None:
        self.counts[kind] = self.counts.get(kind, 0) + n

    # -- meshes ------------------------------------------------------------
    def mesh_asset(self, name: str, acc: MeshAcc) -> None:
        """Index shared vertices for decorative mesh assets used by one or more geoms."""
        indices = dict.fromkeys(acc.v)
        lookup = {pt: i for i, pt in enumerate(indices)}
        ET.SubElement(self.asset, "mesh", name=name, inertia="shell",
                      vertex=_fmt(c for v in indices for c in v),
                      face=" ".join(str(lookup[acc.v[i]]) for f in acc.f for i in f))

    def emit_mesh(self, name: str, acc: MeshAcc, material: str, group: int = 0,
                  parent: ET.Element | None = None) -> None:
        if not acc.f:
            return
        verts = [c for v in acc.v for c in v]
        faces = [i for f in acc.f for i in f]
        ET.SubElement(self.asset, "mesh", name=f"mesh_{name}", inertia="shell", vertex=_fmt(verts),
                      face=" ".join(str(i) for i in faces))
        ET.SubElement(self.worldbody if parent is None else parent, "geom", name=name, type="mesh",
                      mesh=f"mesh_{name}", material=material, mass="0",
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
        grid = MeshAcc()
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
                             "mat_nv_mullion", euler=(0.0, 0.0, yaw))
                kind = slots.get((e, k))
                if kind is not None and w >= 2.3:
                    self.add_door(_add(p0, _mul(u, 0.06)), _sub(p1, _mul(u, 0.06)), 0.0, kind, GLASS_H, f"{tag}_portal")
                else:
                    c = _lerp(p0, p1, 0.5)
                    self.add_glass_pane((c[0], c[1], GLASS_H / 2.0 - 0.05), (w / 2.0 - 0.07, 0.02, GLASS_H / 2.0 - 0.07),
                                        yaw)
            # transom / base of the sloped wall
            self.seg_box(f"{tag}_transom", a, b, GLASS_H - 0.12, GLASS_H + 0.12, 0.32, "mat_nv_mullion")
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
                          "mat_nv_mullion", quat=q)


                # Dark intermediate glazing bars follow the tilt of each cassette.
                def surface(x, z):
                    xy = _add(_add(m0, _mul(u, x)), _mul(out, 0.065 + z * math.tan(tilt)))
                    return (*xy, zb + z)

                for x in (cw / 4, cw / 2, 3 * cw / 4):
                    grid.quad(surface(x - .035, 0), surface(x + .035, 0),
                              surface(x + .035, H), surface(x - .035, H))
                for row in range(1, math.ceil(H / 2.1)):
                    z = row * 2.1
                    grid.quad(surface(0, z - .04), surface(cw, z - .04),
                              surface(cw, z + .04), surface(0, z + .04))
        self.emit_mesh(f"{tag}_glazing_grid", grid, "mat_nv_mullion")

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
        frames = MeshAcc()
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
            # Bevel the dark frame down to the sloped roof around each pane.
            pane = [(*p, zat(p) + 0.14) for p in s]
            rim = [_lerp(cen, p, 1.10) for p in s]
            sky.tri(*pane)
            for i, p in enumerate(rim):
                q = rim[i - 1]
                frames.quad((*q, zat(q)), (*p, zat(p)), pane[i], pane[i - 1])
        self.emit_mesh(f"{tag}_roof", roof, "mat_nv_roof", group=2)
        self.emit_mesh(f"{tag}_roof_fascia", fascia, "mat_nv_frame", group=2)
        self.emit_mesh(f"{tag}_skylights", sky, "mat_nv_skylight", group=2)
        self.emit_mesh(f"{tag}_skylight_frames", frames, "mat_nv_facade", group=2)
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


def add_prnv_sign(b, body, center, edge, height):
    """NVIDIA eye mark and two lines of raised lettering on the trellis fascia."""
    alphabet = {
        "P": "1e11111e101010", "R": "1e11111e141211", "N": "11191515131111",
        "V": "111111110a0a04", "E": "1f10101e10101f", "O": "0e11111111110e",
        "L": "1010101010101f", "S": "0f10100e01011e", "U": "1111111111110e",
        "B": "1e11111e11111e", "I": "0e04040404040e", "C": "0f10101010100f",
        "F": "1f10101e101010", "D": "1e11111111111e", "A": "0e11111f111111",
    }
    u = _unit(_sub(edge[1], edge[0]))
    outward = _mul(_left(u), -1)
    middle = _lerp(*edge, .5)
    origin = _sub(middle, center)
    top = min(height(p) for p in edge) - .48
    face, lettering, emblem = MeshAcc(), MeshAcc(), MeshAcc()

    def plate(acc, points, depth, thickness):
        def pt(p, d):
            return (*_add(origin, _add(_mul(u, p[0]), _mul(outward, d))), top + p[1])
        front = [pt(p, depth + thickness) for p in points]
        rear = [pt(p, depth) for p in points]
        acc.quad(*front)
        acc.quad(*reversed(rear))
        for i in range(4):
            acc.quad(rear[i-1], rear[i], front[i], front[i-1])

    def rect(acc, x, z, w, h, d, t):
        plate(acc, [(x,z), (x+w,z), (x+w,z+h), (x,z+h)], d, t)

    rect(face, -9, -4.45, 18, 4.45, -.14, .36)
    for x in (-8., 0., 8.):
        rect(face, x-.09, -.1, .18, height(_add(middle, _mul(u, x))) - top + .1, -.14, .18)
    # Sampled SVG contours from https://github.com/simple-icons/simple-icons/blob/develop/icons/nvidia.svg
    # Keep the mark self-contained so scene generation needs no SVG parser or network.
    eye = (
        [
            (8.948, 8.798), (8.948, 7.368), (9.001, 7.364), (9.054, 7.361), (9.107, 7.358),
            (9.16, 7.356), (9.213, 7.354), (9.266, 7.352), (9.319, 7.351), (9.372, 7.35),
            (10.777, 7.459), (12.041, 7.825), (13.15, 8.363), (14.089, 8.991), (14.845, 9.624),
            (15.402, 10.179), (15.747, 10.574), (15.865, 10.724), (15.74, 10.889), (15.385, 11.326),
            (14.83, 11.942), (14.106, 12.649), (13.242, 13.357), (12.269, 13.973), (11.217, 14.41),
            (10.115, 14.575), (9.966, 14.572), (9.818, 14.563), (9.672, 14.549), (9.526, 14.529),
            (9.381, 14.503), (9.238, 14.471), (9.097, 14.433), (8.957, 14.39), (8.957, 10.044),
            (9.476, 10.137), (9.903, 10.28), (10.258, 10.477), (10.562, 10.733), (10.838, 11.052),
            (11.106, 11.438), (11.387, 11.895), (11.704, 12.429), (13.744, 10.715), (13.675, 10.631),
            (13.472, 10.41), (13.14, 10.097), (12.684, 9.739), (12.112, 9.381), (11.427, 9.068),
            (10.636, 8.847), (9.744, 8.763), (9.644, 8.762), (9.545, 8.762), (9.445, 8.764),
            (9.345, 8.767), (9.246, 8.773), (9.146, 8.779), (9.047, 8.788),
        ],
        [
            (8.948, 4.063), (8.948, 6.201), (9.372, 6.174), (11.324, 6.313), (13.079, 6.794),
            (14.618, 7.507), (15.921, 8.34), (16.968, 9.181), (17.741, 9.92), (18.218, 10.444),
            (18.382, 10.644), (18.198, 10.857), (17.678, 11.42), (16.867, 12.215), (15.811, 13.126),
            (14.555, 14.037), (13.147, 14.832), (11.63, 15.395), (10.052, 15.608), (9.914, 15.606),
            (9.776, 15.602), (9.638, 15.594), (9.501, 15.583), (9.365, 15.569), (9.229, 15.552),
            (9.093, 15.533), (8.957, 15.511), (8.957, 16.836), (9.07, 16.849), (9.184, 16.86),
            (9.298, 16.871), (9.412, 16.88), (9.526, 16.888), (9.64, 16.893), (9.754, 16.897),
            (9.867, 16.898), (11.302, 16.806), (12.645, 16.545), (13.91, 16.132), (15.107, 15.588),
            (16.249, 14.933), (17.348, 14.185), (18.414, 13.364), (19.46, 12.49), (19.693, 12.652),
            (20.025, 12.85), (20.423, 13.073), (20.851, 13.309), (21.276, 13.546), (21.663, 13.772),
            (21.98, 13.975), (22.19, 14.142), (21.05, 14.947), (19.654, 15.696), (18.074, 16.373),
            (16.381, 16.962), (14.649, 17.448), (12.95, 17.814), (11.355, 18.045), (9.937, 18.126),
            (9.812, 18.125), (9.689, 18.123), (9.566, 18.118), (9.445, 18.113), (9.325, 18.105),
            (9.205, 18.096), (9.085, 18.085), (8.966, 18.073), (8.966, 19.937), (24.0, 19.937),
            (24.0, 4.063),
        ],
        [
            (8.948, 14.389), (8.948, 15.52), (7.697, 15.141), (6.675, 14.547), (5.862, 13.821),
            (5.24, 13.045), (4.789, 12.299), (4.491, 11.665), (4.326, 11.225), (4.275, 11.06),
            (4.356, 10.976), (4.595, 10.751), (4.985, 10.428), (5.518, 10.048), (6.188, 9.653),
            (6.988, 9.286), (7.91, 8.986), (8.948, 8.798), (8.948, 10.035), (8.94, 10.035),
            (8.384, 10.035), (7.869, 10.151), (7.405, 10.347), (7.002, 10.588), (6.671, 10.837),
            (6.422, 11.059), (6.265, 11.219), (6.21, 11.28), (6.243, 11.385), (6.348, 11.668),
            (6.534, 12.08), (6.807, 12.573), (7.178, 13.099), (7.652, 13.61), (8.24, 14.056),
            (8.949, 14.39),
        ],
        [
            (2.456, 10.9), (2.557, 10.762), (2.862, 10.395), (3.369, 9.871), (4.08, 9.26),
            (4.994, 8.633), (6.111, 8.061), (7.432, 7.615), (8.956, 7.367), (8.956, 6.201),
            (7.192, 6.504), (5.53, 7.061), (4.012, 7.781), (2.677, 8.573), (1.567, 9.347),
            (0.724, 10.012), (0.188, 10.478), (0.0, 10.653), (0.114, 10.946), (0.47, 11.725),
            (1.091, 12.838), (2.0, 14.131), (3.217, 15.454), (4.766, 16.653), (6.669, 17.577),
            (8.948, 18.073), (8.948, 16.836), (7.279, 16.409), (5.892, 15.655), (4.767, 14.694),
            (3.887, 13.643), (3.234, 12.62), (2.79, 11.743), (2.536, 11.13),
        ],
    )
    for contour in eye:
        outline = [(-6.98 + x*.155, -1.64 + (12-y)*.155) for x, y in contour]
        emblem.extrude(outline, .221, .285)
        emblem.flat(outline, .221, up=False)
    emblem.v = [(*_add(origin, _add(_mul(u, x), _mul(outward, depth))), top + z)
                for x, z, depth in emblem.v]
    for text, size, left, baseline in (("PRNV", .345, -2.72, -2.87),
                                       ("PEOPLES REPUBLIC OF NVIDIA", .104, -8.06, -3.99)):
        for i, char in enumerate(text):
            if char == " ":
                continue
            for row, bits in enumerate(bytes.fromhex(alphabet[char])):
                for k in range(5):
                    if bits & (16 >> k):
                        rect(lettering, left+(i*6+k)*size, baseline+(6-row)*size,
                             size, size, .222, .036)
    for name, acc, rgb, glow in (("back", face, ".045 .065 .076", ".05"),
                                 ("eye", emblem, ".463 .725 0", ".23"),
                                 ("type", lettering, ".97 .98 .94", ".65")):
        mat = "prnv_" + name
        ET.SubElement(b.asset, "material", name=mat, rgba=rgb+" 1", emission=glow)
        acc.index_vertices()
        b.emit_mesh(mat, acc, mat, parent=body)


def make_height_fn(outline: list[Vec2], z_low: float, z_peak: float, hills: list[tuple[Vec2, float, float]],
                   ramp: float):
    """Undulating roof: z_low at the outline rising to z_peak (max over hills), ESTIMATED shape."""
    def raw(p: Vec2) -> float:
        h = 0.0
        for c, amp, sig in hills:
            # Six planar slopes meet at each crown, aligned with the triangular roof modules.
            delta = _sub(p, c)
            run = max(abs(_dot(delta, bearing_vec(a))) for a in (0, 60, 120))
            h = max(h, amp * max(0., 1 - run / (2.3 * sig)))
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


def add_tree_meshes(b: SiegeBuilder) -> None:
    """Build reusable, uneven crowns with forked trunks and sunlit leaf clusters."""
    for variety in range(5):
        rng = random.Random(381 + variety)
        wood = MeshAcc()
        foliage = [MeshAcc() for _ in range(3)]
        spread = rng.uniform(1.85, 2.8)
        height = rng.uniform(4.7, 5.7)

        def branch(start, end, thick):
            rings = []
            for center, radius in ((start, thick), (end, thick * .45)):
                rings.append([(*_add(center, _mul(bearing_vec(-60 * i), radius)), center[2]) for i in range(6)])
            lower, upper = rings
            for i in range(6):
                wood.quad(lower[i - 1], lower[i], upper[i], upper[i - 1])

        def tuft(center, radius, tone):
            # Stagger the lobes and vary each vertex to break up the silhouette.
            bottom = (*center[:2], center[2] - radius * .78)
            top = (*center[:2], center[2] + radius * .94)
            rings = []
            for level, scale in ((-.38, .88), (.17, 1), (.59, .7)):
                ring = []
                for i in range(8):
                    direction = bearing_vec(-45 * i + 33 * level)
                    xy = _add(center, _mul(direction, radius * scale * rng.uniform(.75, 1.25)))
                    ring.append((*xy, center[2] + radius * (level + rng.uniform(-.15, .15))))
                rings.append(ring)
            for i in range(8):
                foliage[max(0, tone - 1)].tri(bottom, rings[0][i], rings[0][i - 1])
                for row in range(2):
                    lo, hi = rings[row:row + 2]
                    foliage[tone].quad(lo[i - 1], lo[i], hi[i], hi[i - 1])
                foliage[min(2, tone + 1)].tri(top, rings[-1][i - 1], rings[-1][i])

        branch((0, 0, 3.5), (0, 0, height + 1), .15)
        for i in range(11):
            axis = bearing_vec(i * 137.508 + variety * 41)
            reach = spread * (.86 if i < 6 else .54)
            tip = (*_mul(axis, reach), height + .28 * i - 1.0 + rng.uniform(-.35, .35))
            elbow = (*_mul(axis, reach * .52), tip[2] - .94)
            branch((0, 0, 2.2 + i * .17), elbow, .11)
            branch(elbow, tip, .065)
            tuft(tip, rng.uniform(.93, 1.43), int(i >= 6))
            for side in (-1, 1):
                sprig = _add(tip, _mul(_left(axis), side * .82))
                tuft((*sprig, tip[2] + rng.uniform(-.4, .7)), rng.uniform(.54, .82), rng.randrange(2))
        tuft((0, 0, height + 1.7), 1.53, 1)
        for layer, acc in enumerate([wood] + foliage):
            b.mesh_asset(f"grove_{variety}_{layer}", acc)


def add_tree_crown(b: SiegeBuilder, p: Vec2, z: float, tree: int, name: str) -> None:
    for layer, material in enumerate(("trunk", "crown", "sage", "new_leaves")):
        ET.SubElement(b.worldbody, "geom", type="mesh", mesh=f"grove_{tree % 5}_{layer}",
                      name=name if layer == 0 else f"park_foliage_{tree}_{layer - 1}",
                      pos=_fmt((*p, z)), euler=_fmt((0, 0, tree * 2.39996)),
                      material=f"mat_nv_{material}", mass="0", contype="0", conaffinity="0")


def add_city(b, context, batch, bar, tuft, sapling):
    """Scenic office fronts and a fictional low-rise skyline. All geometry is decorative."""
    rng = random.Random(7482)
    for name, rgba, glow in (
        ("ridge", ".47 .56 .60 1", .29), ("hills", ".38 .48 .46 1", .26),
        ("bay", ".15 .24 .31 1", .19), ("sky", ".29 .42 .49 1", .25),
        ("amber", ".89 .71 .46 1", .36), ("brick", ".58 .38 .29 1", .1),
        ("render", ".76 .73 .66 1", .16), ("window", ".44 .62 .72 .21", .22),
    ):
        ET.SubElement(b.asset, "material", name="city_" + name, rgba=rgba, emission=str(glow))

    def edges(poly):
        return zip(poly, poly[1:] + poly[:1])

    def panel(mat, a, c, low, high):
        batch(mat).quad((*a, low), (*c, low), (*c, high), (*a, high))

    # Two desaturated, irregular ridgelines soften the edge of the ground plane.
    terrain = random.Random(187)
    for name, radius, height in (("city_ridge", 910, 46), ("city_hills", 770, 22)):
        rim = []
        for k in range(180):
            angle = k * math.pi / 90
            h = height * (1 + .31 * math.sin(7 * angle) + .17 * math.sin(13 * angle)
                          + terrain.uniform(-.12, .12))
            rim.append((*_mul(bearing_vec(2 * k), radius + terrain.uniform(-7, 7)), h))
        for a, c in edges(rim):
            batch(name).quad((*_mul(a[:2], .81), -3), (*_mul(c[:2], .81), -3), c, a)

    def office(poly, skin):
        # Continuous spandrels frame recessed, furnished display bays on the first floor.
        for level in range(3):
            z = level * 4
            batch(skin).extrude(poly, z, z + .32)
            batch(skin).extrude(poly, z + 3.3, z + 4, top=False)
        batch("photo_slate").extrude(poly, 12., 12.32)
        for a, c in edges(poly):
            length = _norm(_sub(c, a))
            u = _unit(_sub(c, a))
            normal = _left(u)

            def at(x, depth=0):
                return _add(a, _add(_mul(u, x), _mul(normal, depth)))

            if length > 12:
                batch("photo_silver").strip([at(0, -1.48), at(length, -1.48)], 2.92, .055)
                batch("mat_nv_grass2").strip([at(1, -4.7), at(length - 1, -4.7)], 3.3, .041)
                for t in range(5, int(length) - 2, 11):
                    sapling(at(t, -4.7), .05, 1.28 + .32 * math.sin(t))
            n = max(1, round(length / 6.4))
            w = length / n
            for i in range(n):
                x = (i + .5) * w
                left, right = at(i * w), at((i + 1) * w)
                display = (n >= 4 and i % 3 == 1 and i < n - 1 and
                           all(point_in_poly(at(x + k, 4), poly) for k in (-w / 2, 0, w / 2)))
                for level in range(3):
                    z = level * 4
                    mat = rng.choice(("city_bay", "city_sky", "city_bay", "city_sky", "city_amber"))
                    if display and not level:
                        mat = "city_window"
                    panel(mat, left, right, z + .32, z + 3.3)
                    if w > 2:
                        if level and (level + i) % 3:
                            panel("photo_silver", at(i * w, -.015), at((i + 1) * w, -.015),
                                  z + 2.95 - .4 * (i % 2), z + 3.3)
                        panel("photo_steel", at(x - .05, -.03), at(x + .05, -.03), z + .32, z + 3.3)
                if w > 2:
                    bar(skin, at(i * w, -.05), at(i * w + .29, -.05), .24, 0, 12.2)
                if not display:
                    continue
                b._count("scenic_rooms")
                rear_l, rear_r = at(i * w, 4), at((i + 1) * w, 4)
                panel("city_render", rear_l, rear_r, .32, 3.3)
                panel("photo_silver", left, rear_l, .32, 3.3)
                panel("photo_silver", rear_r, right, .32, 3.3)
                batch("photo_carpet").flat([left, right, rear_r, rear_l], .33)
                batch("city_render").flat([left, right, rear_r, rear_l], 3.3, up=False)

                def furnishing(mat, dx, d, width, depth, base, height):
                    bar(mat, at(x + dx - width / 2, d), at(x + dx + width / 2, d),
                        depth, .33 + base, .33 + base + height)

                furnishing("finish_warm", 0, 2, 3.6, .23, 2.81, .12)
                # A potted plant, skirting and timber ceiling battens frame the glazing.
                furnishing("finish_oak", 0, 3.95, w - .05, .09, 0, .16)
                for dx in (-1.8, -.92, 0, .92, 1.8):
                    furnishing("finish_oak", dx, 2, .08, 3.93, 2.90, .07)
                px = w / 2 - .45
                furnishing("photo_silver", px, .72, .55, .55, 0, .57)
                for j in range(5):
                    tuft(at(x + px + .14 * math.sin(3*j), .72 + .15 * math.cos(3*j)),
                         .98, .21, .5 + .32 * math.cos(j), "mat_nv_crown" if j % 2 else "mat_nv_sage")
                if rng.random() < .5:
                    # Lounge with abstract wall art, sofa, cushions and a low table.
                    furnishing("finish_felt", 0, 2.89, 3.2, .97, 0, .43)
                    furnishing("city_brick", 0, 3.24, 3.2, .29, .43, .61)
                    for dx in (-1.34, 1.34):
                        furnishing("city_amber", dx, 2.84, .45, .56, .43, .37)
                    furnishing("finish_oak", 0, 1.37, 1.74, .71, .32, .11)
                    furnishing("photo_slate", 0, 1.37, .69, .33, 0, .32)
                    for j in range(3):
                        furnishing(("photo_pearl", "city_brick", "photo_steel")[j],
                                   -.3 + j*.05, 1.36, .47, .28, .43 + j*.045, .044)
                    for j, mat in enumerate(("city_bay", "city_amber", "city_brick")):
                        furnishing(mat, j - 1, 3.91, .88, .08, 1.24, 1.19)
                else:
                    for dx in (-1.33, 1.33):
                        furnishing("finish_oak", dx, 1.79, 2.21, .86, .7, .09)
                        furnishing("photo_slate", dx, 1.79, .62, .63, 0, .7)
                        furnishing("mat_nv_mullion", dx, 1.69, .95, .12, .79, .64)
                        furnishing("city_sky", dx, 1.61, .84, .04, .91, .47)
                        for j in range(4):
                            furnishing("photo_silver", dx - .12 + .03 * j, 1.58,
                                       .4 + .06*j, .018, 1.24 - .07*j, .026)
                        furnishing("finish_felt", dx, 2.61, .56, .51, 0, 1.1)
                    furnishing("city_amber", 0, 3.91, 3.8, .11, 1.18, 1.23)

    garage = context["garages"]["nvidia_multistorey_garage_east"]
    reserved = [_P(context["nvidia_site_landuse"]["polygon_ccw_m"])]
    for nb in [*context["nearby_buildings"].values(), garage]:
        poly = _P(nb["polygon_ccw_m"])
        reserved.append(poly)
        kind = nb.get("tags", {}).get("building")
        if kind == "roof":
            for p in poly:
                bar("photo_steel", p, _add(p, (.24, 0)), .24, 0, 5.5)
        elif nb is garage or kind == "data_center":
            for a, c in edges(poly):
                u = _unit(_sub(c, a))
                offset = _mul(_left(u), -.09)
                for z in ([1, 4, 7, 10, 13] if nb is garage else [8.5]):
                    panel("city_bay", _add(a, offset), _add(c, offset), z, z + 1.53)
                for j in range(1, int(_norm(_sub(c, a))), 6):
                    p = _add(a, _mul(u, j))
                    bar("photo_silver", p, _add(p, _mul(u, .34)), .4, 0, 15 if nb is garage else 11)
        else:
            office(poly, rng.choice(("city_render", "photo_silver", "city_brick")))

    # Fill distant empty lots with fictional blocks, leaving clearance around existing features.
    streets = [(p, q) for ways in context["roads_centerlines"]["by_name"].values()
               for way in ways for line in [_P(way["polyline_m"])] for p, q in zip(line, line[1:])]
    for i in range(-7, 8):
        for j in range(-8, 9):
            center = (i * 76 + rng.uniform(-5, 5), j * 66 + rng.uniform(-5, 5))
            if not 215 < _norm(center) < 555:
                continue
            w, d = rng.uniform(16, 27), rng.uniform(11, 19)
            radius = math.hypot(w, d)
            if any(signed_inside_dist(center, poly) > -radius - 8 for poly in reserved):
                continue
            if any(dist_to_segment(center, a, c) < radius + 12 for a, c in streets):
                continue
            b._count("skyline_blocks")
            poly = [_add(center, p) for p in [(-w, -d), (w, -d), (w, d), (-w, d)]]
            bar("mat_nv_grass2", _add(center, (-w-4, 0)), _add(center, (w+4, 0)),
                2*d + 10, .001, .028)
            batch("photo_silver").strip(poly, 3.5, .035, closed=True)
            height = 4 * rng.choice([2, 2, 3, 3, 4, 5, 7])
            skin = rng.choice(("city_render", "photo_silver", "city_brick", "photo_steel"))
            batch(skin).extrude(poly, 0, height)
            batch("photo_slate").extrude(poly, height, height + .38)
            bar(skin, center, _add(center, (w * .58, 0)), 7, height + .38, height + 2.2)
            for a, c in edges(poly):
                u = _unit(_sub(c, a))
                delta = _mul(_left(u), -.07)
                for z in range(0, height, 4):
                    panel(rng.choice(("city_bay", "city_sky")), _add(a, delta), _add(c, delta),
                          z + .94, z + 3.27)
                for k in range(2, int(_norm(_sub(c, a))), 5):
                    p = _add(_add(a, _mul(u, k)), _mul(delta, 2))
                    panel(skin, p, _add(p, _mul(u, .46)), 0, height)
            for t in (-.76, 0, .76):
                sapling(_add(center, (t * w, -d - 4)), .02, rng.uniform(1.4, 2.1))


def add_streets(b, context, batch, bar, tuft, sapling):
    """Fictional street furniture and parked cars for the photographic backdrop."""
    rng = random.Random(7382)

    def lamp(p, inward):
        a = _add(p, _mul(inward, -.08))
        c = _add(p, _mul(inward, .08))
        tip = _add(p, _mul(inward, 1.6))
        bar("mat_nv_pdu", a, c, .16, .04, 6.45)
        bar("photo_steel", a, tip, .16, 6.33, 6.48)
        bar("finish_warm", _add(p, inward), tip, .32, 6.25, 6.33)

    def parked(x, y, direction):
        paint = rng.choice(("photo_silver", "photo_pearl", "photo_slate", "photo_rust",
                            "mat_nv_pdu", "mat_nv_column", "mat_nv_water"))
        # Bevelled body sections taper to a painted crown above smoked glazing.
        tall = rng.random() < .35
        roof = 1.66 if tall else 1.41
        back = -1.66 if tall else -1.09

        def xy(s, t):
            return x + direction * s, y + direction * t

        def section(l, r, half, z, bevel):
            return [(*xy(s, t), z) for s, t in (
                (l + bevel, -half), (r - bevel, -half), (r, bevel - half),
                (r, half - bevel), (r - bevel, half), (l + bevel, half),
                (l, half - bevel), (l, bevel - half))]

        base = section(-2.17, 2.19, .86, .22, .21)
        belt = section(-2.24, 2.23, .91, .77, .18)
        sill = section(-1.94, 1.38, .85, .93, .14)
        crown = section(back, .59, .71, roof, .14)
        for lower, upper, mat in ((base, belt, paint), (belt, sill, paint),
                                  (sill, crown, "mat_nv_solar")):
            for k in range(8):
                batch(mat).quad(lower[k - 1], lower[k], upper[k], upper[k - 1])
        batch(paint).flat([v[:2] for v in crown], roof)
        for sign in (-1, 1):
            bar("finish_warm", xy(2.235, sign * .32), xy(2.235, sign * .69), .04, .62, .76)
            bar("photo_rust", xy(-2.24, sign * .32), xy(-2.24, sign * .69), .04, .61, .78)
            for s in (-1.41, 1.41):
                ring = [(*xy(s + .33 * math.cos(i * math.pi / 4), sign * .925),
                         .35 + .33 * math.sin(i * math.pi / 4)) for i in range(8)]
                if sign > 0:
                    ring.reverse()
                def _wheel_inner(v):
                    return v[0], v[1] - direction * sign * .2, v[2]

                hub = (*xy(s, sign * .93), .35)
                for i in range(8):
                    batch("mat_nv_monitor").tri(hub, ring[i - 1], ring[i])
                    batch("mat_nv_monitor").quad(ring[i], ring[i - 1],
                        _wheel_inner(ring[i - 1]), _wheel_inner(ring[i]))

    # Reserve every tenth bay for a planted bulb-out.
    lot = _P(context["surface_parking_west_strip"]["polygon_ccw_m"])
    edge = min(p[0] for p in lot)
    bar("mat_nv_path", (edge - 1.15, -213), (edge - 1.15, 185), 2.25, .02, .13)
    for i in range(140):
        y = -210 + i * 2.8
        batch("photo_pearl").strip([(edge + .15, y), (edge + 5.3, y)], .09, .047)
        x = edge + 2.7
        if i % 10 == 0:
            bar("mat_nv_grass", (x - 2.44, y + 1.4), (x + 2.44, y + 1.4), 2.54, .02, .18)
            sapling((x, y + 1.4), .18, rng.uniform(1.12, 1.54))
            lamp((x + 2, y + 1.4), (1., 0.))
        elif rng.random() < .46:
            parked(x, y + 1.4 + rng.uniform(-.14, .14), rng.choice((-1, 1)))

    # Landscaped parking courts between the office façades and boulevard.
    for y0, rows in ((-139, 30), (67, 23)):
        end = y0 + 2.85 * rows
        bar("mat_nv_road", (179, y0), (179, end), 18, .005, .032)
        for x in (173, 185):
            for k in range(rows):
                y = y0 + k * 2.85
                batch("photo_pearl").strip([(x-2.6, y), (x+2.6, y)], .1, .047)
                if k % 8 == 0:
                    bar("mat_nv_grass", (x-2.6, y+1.42), (x+2.6, y+1.42), 2.7, .04, .18)
                    sapling((x, y+1.42), .18, 1.58)
                elif rng.random() < .51:
                    parked(x, y+1.42, 1 if x > 179 else -1)
        bar("mat_nv_grass2", (165, y0), (165, end), 9.2, .01, .05)
        for y in range(y0+4, int(end), 8):
            sapling((164, y), .05, rng.uniform(1.44, 2.3))
            for j in range(15):
                tuft((rng.uniform(161, 169), y + rng.uniform(-3, 3)), .34, .7,
                     rng.uniform(.32, .82), "mat_nv_straw" if j % 3 else "mat_nv_sage")

    # Outer sidewalks follow each carriageway. Leave the intersections clear.
    for way in context["roads_centerlines"]["by_name"]["San Tomas Expressway"]:
        pts = _P(way["polyline_m"])
        for a, c in zip(pts, pts[1:]):
            d = _norm(_sub(c, a))
            if d < 12 or min(a[1], c[1]) < -240 or max(a[1], c[1]) > 275:
                continue
            u = _unit(_sub(c, a))
            out = _mul(_left(u), -1)

            def point(s, t):
                return _add(a, _add(_mul(u, s), _mul(out, t)))

            bar("mat_nv_path", point(0, 8.56), point(d, 8.56), 2.7, .02, .135)
            bar("photo_silver", point(0, 7.29), point(d, 7.29), .16, .13, .18)
            bar("mat_nv_grass2", point(0, 11.55), point(d, 11.55), 3.24, .02, .08)
            for s in range(7, int(d) - 5, 14):
                sapling(point(s, 11.6), .08, rng.uniform(1.12, 1.8))
                if (s - 7) % 42 == 0:
                    lamp(point(s - 3, 7.68), _mul(out, -1))
            for j in range(int(d / 1.5)):
                tuft(point(rng.uniform(0, d), rng.uniform(10.4, 12.6)), .21, .53,
                     rng.uniform(.28, .62), "mat_nv_straw" if j % 3 else "mat_nv_sage")




def add_photo_details(b: SiegeBuilder, buildings, context) -> None:
    """Decorative layers inferred from the street, bridge and café reference views."""
    for name, rgb, emission in (
        ("pearl", ".76 .75 .71", .22), ("silver", ".63 .66 .68", .20),
        ("bronze", ".42 .28 .18", .12), ("slate", ".23 .30 .37", .12),
        ("steel", ".44 .49 .52", .14), ("carpet", ".25 .26 .26", .12),
        ("rust", ".55 .16 .095", .15),
    ):
        ET.SubElement(b.asset, "material", name="photo_" + name, rgba=rgb + " 1", emission=str(emission))
    b.asset.find("texture[@name='tex_concrete']").attrib.update(
        rgb1=".62 .62 .61", rgb2=".61 .61 .60", mark="random", random=".18", markrgb=".53 .53 .51")
    batches = {}
    rng = random.Random(348)

    def batch(mat):
        if mat not in batches:
            batches[mat] = MeshAcc()
        return batches[mat]

    def bar(mat, a, c, width, lo, hi):
        side = _mul(_left(_unit(_sub(c, a))), width / 2)
        poly = [_sub(a, side), _sub(c, side), _add(c, side), _add(a, side)]
        batch(mat).extrude(poly, lo, hi)
        batch(mat).flat(poly, lo, up=False)

    def tuft(p, z, radius, height, mat):
        # Irregular rings keep the planted verge and balcony foliage from looking uniform.
        acc = batch(mat)
        base = (*p, z - height * .64)
        top = (*p, z + height)
        ring = [(*_add(p, _mul(bearing_vec(-45 * i), radius * rng.uniform(.76, 1.15))),
                 z + height * rng.uniform(-.17, .28)) for i in range(8)]
        for i in range(8):
            acc.tri(base, ring[i], ring[i - 1])
            acc.tri(top, ring[i - 1], ring[i])

    def sapling(p, z, scale):
        bar("mat_nv_trunk", _add(p, (-.08, 0)), _add(p, (.08, 0)), .15, z, z + 2.4 * scale)
        for j in range(7):
            q = _add(p, _mul(bearing_vec(j * 137.5), .78 * scale))
            tuft(q, z + scale * (2.15 + .15 * j), scale * .98, scale * 1.12,
                 ("mat_nv_crown", "mat_nv_sage", "mat_nv_new_leaves")[j % 3])

    # Glazed clerestory above alternating pale folded screens on street-facing bays.
    for g in b.worldbody.findall("geom"):
        name = g.get("name", "")
        if not name.startswith(("endeavor_transom_", "voyager_transom_")):
            continue
        x, y, _ = map(float, g.get("pos").split())
        half = float(g.get("size").split()[0])
        yaw = float(g.get("euler").split()[-1])
        u = (math.cos(yaw), math.sin(yaw))
        outward = _mul(_left(u), -1)
        if half < 16 or (y > 0 and outward[1] < -.35) or (y < 0 and outward[1] > .35):
            continue

        def at(t, d):
            return _add((x, y), _add(_mul(u, t), _mul(outward, d)))

        n = max(2, round(half / 10))
        for i in range(n):
            left = -half + i * 2 * half / n
            right = left + 2 * half / n
            # Projected lower spandrel and recessed metal shadow line.
            bar("photo_slate", at(left, .19), at(right, .19), .18, 4.25, 4.67)
            bar("photo_steel", at(left, .30), at(right, .30), .08, 4.18, 4.26)
            # Keep selected bays glazed. The opaque pleats use a fine metal panel grid.
            if i % 4 != 2:
                def panel(s, t):
                    offset = .23 + 1.15 * t + .45 * (1 - abs(2 * s - 1))
                    return (*at(left + (right - left) * s, offset), 4.65 + 4.32 * t)

                for col in range(10):
                    for row in range(4):
                        a, c = col / 10, (col + 1) / 10
                        lo, hi = row / 4, (row + 1) / 4
                        mat = "photo_pearl" if (col < 5) == (i % 2 == 0) else "photo_silver"
                        batch(mat).quad(panel(a, lo), panel(c - .002, lo),
                                        panel(c - .002, hi - .007), panel(a, hi - .005))
                for j in range(2):
                    a, c = panel(j / 2, 1), panel((j + 1) / 2, 1)
                    bar("photo_steel", a[:2], c[:2], .15, 8.95, 9.06)
            # Planter boxes and groups of crowns behind the upper glass.
            z = VOY_L2 if y > 0 else END_L2
            mid = (left + right) / 2
            bar("photo_slate", at(mid - 2.8, -.86), at(mid + 2.8, -.86), 1.16, z, z + .75)
            for t in (-1.65, .2, 1.84):
                sapling(at(mid + t, -.86), z + .75, rng.uniform(.96, 1.16))
            bar("mat_nv_grass", at(left, 4.25), at(right, 4.25), 3.1, .011, .043)
            bar("mat_nv_path", at(left, 5.88), at(right, 5.88), .17, .011, .111)
            for t in (-4., 4.):
                sapling(at(mid + t, 4.1), .02, rng.uniform(1.18, 1.48))
            for j in range(25):
                q = at(rng.uniform(left, right), rng.uniform(3., 5.55))
                tuft(q, .16, rng.uniform(.22, .55), rng.uniform(.14, .48),
                     "mat_nv_sage" if j % 3 else "mat_nv_crown")

    # Approach paving, dark parapets with a continuous bright metal coping.
    path = _P(buildings["endeavor"]["entrances"][1]["polyline_m"])
    for a, c in zip(path, path[1:]):
        u = _unit(_sub(c, a))
        for sign in (-1, 1):
            shift = _mul(_left(u), 1.9 * sign)
            p, q = _add(a, shift), _add(c, shift)
            bar("photo_slate", p, q, .135, 6.59, 7.70)
            bar("finish_porcelain", p, q, .16, 7.70, 7.74)
        count = round(_norm(_sub(c, a)) / .65)
        for j in range(count):
            p, q = _lerp(a, c, j / count), _lerp(a, c, (j + .98) / count)
            offset = _mul(_left(u), 1.82)
            batch("photo_steel").quad(*[(*pt, 6.623) for pt in
                                        (_sub(p, offset), _sub(q, offset), _add(q, offset), _add(p, offset))])

    roads = context["roads_centerlines"]["by_name"]
    for way in roads["San Tomas Expressway"]:
        pts = _P(way["polyline_m"])
        lanes = int(way["lanes"] or 2)
        for a, c in zip(pts, pts[1:]):
            length = _norm(_sub(c, a))
            if length < 1 or abs(a[1]) > 300:
                continue
            u = _unit(_sub(c, a))
            side = _left(u)
            for lane in range(lanes + 1):
                shift = _mul(side, (lane - lanes / 2) * 3.6)
                p, q = _add(a, shift), _add(c, shift)
                if lane in (0, lanes):
                    batch("photo_pearl").strip([p, q], .13, .038)
                else:
                    for j in range(0, int(length), 9):
                        batch("photo_pearl").strip([_add(p, _mul(u, j)),
                            _add(p, _mul(u, min(length, j + 3)))], .13, .041)

    # Graded turf shoulders and rushes alongside the existing creek water ribbon.
    for way in roads["San Tomas Aquino Creek"]:
        line = _P(way["polyline_m"])
        for a, c in zip(line, line[1:]):
            length = _norm(_sub(c, a))
            if length < .1 or min(a[1], c[1]) > 300 or max(a[1], c[1]) < -300:
                continue
            axis = _unit(_sub(c, a))
            for sign in (-1, 1):
                side = _mul(_left(axis), sign)
                for d0, d1, z0, z1 in ((4.4, 8.8, .024, .79), (8.8, 12., .79, .025)):
                    quad = [(*_add(pt, _mul(side, dist)), z) for pt, dist, z in
                            ((a, d0, z0), (c, d0, z0), (c, d1, z1), (a, d1, z1))]
                    batch("mat_nv_grass2").quad(*(quad if sign == 1 else reversed(quad)))
                for j in range(int(length * 1.3)):
                    dist = rng.uniform(4.65, 8.75)
                    q = _add(_lerp(a, c, rng.random()), _mul(side, dist))
                    tuft(q, .03 + (dist - 4.4) * .17, .5, rng.uniform(.29, .75),
                         "mat_nv_straw" if j % 5 == 0 else "mat_nv_sage")

    # Wine-coloured trailing foliage around the timber pavilion frames.
    for g in b.worldbody.findall("geom"):
        if not g.get("name", "").startswith("gallery_basket_") or "_kick_" not in g.get("name"):
            continue
        x, y, _ = map(float, g.get("pos").split())
        yaw = float(g.get("euler").split()[-1])
        u = math.cos(yaw), math.sin(yaw)
        for j in range(6):
            q = _add((x, y), _add(_mul(_left(u), .58), _mul(u, rng.uniform(-.52, .52))))
            tuft(q, 5.12 + .21 * math.sin(x) + rng.uniform(-.17, .2), .28, .29,
                 "photo_rust" if j % 3 else "mat_nv_crown")

    # Atrium café islands. Alternate slat directions across the folded roof petals.
    def round_piece(mat, p, radius, z0, z1, count=12):
        ring = [_add(p, _mul(bearing_vec(i * 360 / count), radius)) for i in range(count)]
        batch(mat).extrude(ring, z0, z1)
        batch(mat).flat(ring, z0, up=False)

    for side in (-1, 1):
        center = (12.1 + side * 9.4, 58.43 + side * 5.425)
        u = (math.cos(.523), math.sin(.523))
        v = _left(u)

        def cafe(x, y):
            return _add(center, _add(_mul(u, x), _mul(v, y)))

        # Silver joints around the charcoal carpet insets and across the tiled apron.
        for y in (-2.53, 2.53):
            batch("photo_silver").strip([cafe(-7.25, y), cafe(7.25, y)], .038, .013)
        for i in range(13):
            x = (i - 6) * 1.21
            batch("photo_steel").strip([cafe(x, -4.75), cafe(x, -2.53)], .015, .012)
        for y in (-3.64, -4.75):
            batch("photo_steel").strip([cafe(-7.26, y), cafe(7.26, y)], .015, .012)

        for bay in (-1, 1):
            cx = 3.6 * bay
            bar("photo_carpet", cafe(cx - 3.5, 0), cafe(cx + 3.5, 0), 4.82, -.015, .013)
            for sign in (-1, 1):
                x = cx + sign * 3.34
                bar("finish_walnut", cafe(x, -1.6), cafe(x, 1.6), .38, .01, .49)
                for j in range(14):
                    tuft(cafe(x, -1.3 + j * .2), .56, .24, rng.uniform(.19, .47),
                         "mat_nv_new_leaves" if j % 3 else "mat_nv_sage")
            for x in (-3.36, 3.36):
                for y in (-2.4, 2.4):
                    bar("mat_nv_mullion", cafe(cx + x - .055, y), cafe(cx + x + .055, y), .11, .01, 3.18)
            for wing in (-1, 1):
                for j in range(28):
                    def slat(f, k):
                        if wing == bay:
                            f, k = k / 28, f * 28
                        return (*cafe(cx + wing * 3.6 * f, -2.65 + k * 5.3 / 28), 3.69 - .55 * f)
                    quad = [slat(0, j), slat(1, j), slat(1, j + .75), slat(0, j + .75)]
                    acc = batch("finish_oak" if j % 4 else "photo_bronze")
                    acc.quad(*quad)
                    acc.quad(*reversed(quad))
                bar("mat_nv_mullion", cafe(cx + wing * 3.54, -2.68), cafe(cx + wing * 3.54, 2.68),
                    .14, 3.06, 3.21)
            bar("mat_nv_mullion", cafe(cx, -2.65), cafe(cx, 2.65), .13, 3.61, 3.725)
            for y in (-2.4, 2.4):
                bar("mat_nv_mullion", cafe(cx - 3.55, y), cafe(cx + 3.55, y), .11, 3.06, 3.17)
                bar("finish_warm", cafe(cx - 2.72, y), cafe(cx + 2.72, y), .045, 3.035, 3.06)
            for dx in (-1.66, 1.66):
                x = cx + dx
                # Suspended copper shades, opal diffusers and planted centerpieces.
                p = cafe(x, 0)
                bar("mat_nv_mullion", cafe(x, -2.45), cafe(x, 2.45), .055, 3.15, 3.43)
                bar("mat_nv_mullion", cafe(x - .012, 0), cafe(x + .012, 0), .024, 2.28, 3.18)
                round_piece("photo_bronze", p, .26, 2.17, 2.32)
                round_piece("finish_warm", p, .24, 2.135, 2.17)
                bar("finish_porcelain", cafe(x - .78, 0), cafe(x + .78, 0), 1., .73, .79)
                round_piece("finish_clay", p, .096, .79, .93, 8)
                tuft(p, .96, .14, .19, "finish_fern")
                for sign in (-1, 1):
                    bar("mat_nv_mullion", cafe(x + .6 * sign, -.4), cafe(x + .6 * sign, .4), .055, 0, .73)
                    for y in (-.96, .96):
                        p = x + sign * .45
                        bar("photo_slate", cafe(p - .24, y * .29), cafe(p + .24, y * .29), .32, .79, .796)
                        if sign * y > 0:
                            round_piece("finish_porcelain", cafe(p, y * .29), .115, .796, .812)
                            round_piece("photo_bronze", cafe(p + .18, y * .22), .041, .796, .89, 8)
                        bar("finish_felt", cafe(p - .24, y), cafe(p + .24, y), .48, .42, .49)
                        bar("finish_oak", cafe(p - .23, y * 1.22), cafe(p + .23, y * 1.22), .06, .48, .86)
                        bar("mat_nv_mullion", cafe(p - .04, y), cafe(p + .04, y), .08, 0, .42)
                        round_piece("finish_graphite", cafe(p, y), .21, .014, .046, 8)

        def curve(t):
            return cafe(t * 6, -6.0 + .92 * math.sin(t * 3.2))

        for k in range(48):
            a, c = curve(k / 24 - 1), curve((k + 1) / 24 - 1)
            bar("finish_walnut", a, c, .24, .01, 1.05)
            normal = _mul(_left(_unit(_sub(c, a))), -1)
            off = _mul(normal, .36)
            bar("finish_oak", _add(a, off), _add(c, off), .56, .06, .46)
            bar("finish_maple", a, c, .27, 1.05, 1.08)
            inset = _mul(normal, .125)
            bar("finish_clay" if k // 8 % 2 else "finish_felt",
                _add(a, inset), _add(c, inset), .08, .49, .91)
            trim = _mul(normal, .645)
            bar("finish_warm", _add(a, trim), _add(c, trim), .02, .09, .115)
            if k % 8 == 4:
                # Small pedestal tables with a movable stool opposite the banquette.
                p = _add(a, _mul(normal, 1.02))
                q = _add(a, _mul(normal, 1.79))
                for pt, z, radius, mat in ((p, .74, .38, "finish_maple"), (q, .44, .235, "finish_felt")):
                    round_piece("finish_graphite", pt, .21, .012, .048)
                    round_piece("mat_nv_mullion", pt, .042, .048, z, 6)
                    round_piece(mat, pt, radius, z, z + .052)

    add_city(b, context, batch, bar, tuft, sapling)
    add_streets(b, context, batch, bar, tuft, sapling)
    for mat, acc in batches.items():
        acc.index_vertices()
        b.emit_mesh("reference_" + mat, acc, mat)


def add_exterior_finishes(b: SiegeBuilder) -> None:
    """Window bracing, pavilion soffits and wood decking, inferred from exterior photos."""
    # Soft daylight and low-contrast paving joints. Inline textures keep the scene portable.
    b.asset.find("texture[@type='skybox']").attrib.update(rgb1=".42 .62 .85", rgb2=".88 .91 .93")
    b.root.find("visual/rgba").set("haze", ".78 .83 .90 1")
    b.root.find("visual/headlight").attrib.update(ambient=".32 .32 .32", diffuse=".28 .28 .28")
    b.worldbody.find("light[@name='sky_fill']").set("diffuse", ".32 .35 .39")
    b.root.find("visual/map").set("shadowclip", ".85")
    for name, color, mark, tone, repeat, size in [
        ("floor", ".69 .68 .65", "edge", ".69 .68 .65", ".81 .81", 64),
        ("grass", ".36 .46 .22", "random", ".64 .68 .51", ".33 .33", 128),
        ("grass2", ".34 .44 .20", "random", ".71 .74 .41", ".33 .33", 128),
        ("path", ".77 .75 .71", "random", ".72 .73 .68", ".7 .7", 128),
    ]:
        texture = "tex_campus_" + name
        ET.SubElement(b.asset, "texture", name=texture, type="2d", builtin="flat", rgb1="1 1 1",
                      mark=mark, markrgb=tone, random=".19", width=str(size), height=str(size))
        b.asset.find(f"material[@name='mat_nv_{name}']").attrib.update(
            rgba=color + " 1", texture=texture, texuniform="true", texrepeat=repeat)
    # The compiler rotates mesh axes to their inertia frame. Explicit world XY
    # coordinates prevent the paving and turf grain from turning into streaks.
    for name in ("park_lawn", "grass_islands", "paths", "park_paving", "floor_finish"):
        surface = b.asset.find(f"mesh[@name='mesh_{name}']")
        xyz = surface.get("vertex").split()
        repeat = 1.05 if name == "floor_finish" else .35
        surface.set("texcoord", _fmt(float(v) * repeat for i, v in enumerate(xyz) if i % 3 != 2))
    b.asset.find("material[@name='mat_nv_cw']").attrib.update(rgba=".22 .31 .30 .49", emission=".09")
    b.asset.find("material[@name='mat_nv_glass']").set("rgba", ".37 .49 .51 .41")
    b.asset.find("material[@name='mat_nv_trunk']").set("rgba", ".29 .23 .18 1")
    b.asset.find("material[@name='mat_nv_sage']").set("rgba", ".28 .40 .20 1")
    b.asset.find("material[@name='mat_nv_crown']").set("rgba", ".18 .31 .13 1")
    b.asset.find("material[@name='mat_nv_new_leaves']").set("rgba", ".38 .51 .19 1")
    steel, battens, deck, lamps = MeshAcc(), MeshAcc(), MeshAcc(), MeshAcc()
    for g in b.worldbody.findall("geom"):
        name = g.get("name", "")
        if name.startswith(("voyager_cw_", "endeavor_cw_")):
            # Distributed diagonal braces behind the glass follow the tilted cassette frame.
            x, y, z = map(float, g.get("pos").split())
            width, _, height = map(float, g.get("size").split())
            qw, _, _, qz = map(float, g.get("quat").split())
            yaw = 2 * math.atan2(qz, qw)
            u = math.cos(yaw), math.sin(yaw)
            tilt = math.radians(CW_TILT_DEG)

            def panel(along, up, inset):
                pt = _add((x, y), _add(_mul(u, along), _mul(_left(u), inset - up * math.sin(tilt))))
                return (*pt, z + up * math.cos(tilt))

            # Interior perimeter lighting and dark head channel just below the roof.
            for acc, h, t, offset in ((steel, height - .22, .14, .11), (lamps, height - .5, .045, .42)):
                quad = [panel(dx, h + dz, offset) for dx, dz in
                        ((-width, -t), (width, -t), (width, t), (-width, t))]
                acc.quad(*quad)
                acc.quad(*reversed(quad))
            if width > 2 and int(name.rsplit("_", 1)[1]) // 2 % 5 in (0, 1):
                sign = 1 if int(name.rsplit("_", 1)[1]) // 2 % 5 == 0 else -1
                brace = [panel(sign * dx, dz, .16) for dx, dz in
                         ((-width, -height), (-width + .22, -height), (width, height), (width - .22, height))]
                steel.quad(*brace)
                steel.quad(*reversed(brace))
        elif name.startswith("gallery_basket_") and name.endswith("_floor"):
            x, y, _ = map(float, g.get("pos").split())
            for i in range(24):
                u = bearing_vec(15 * i)
                v = _left(u)

                def rib(r, side, z):
                    return (*_add((x, y), _add(_mul(u, r), _mul(v, side))), z)

                # White radial beams taper to the rim of each timber basket.
                a, c, d, e = rib(.96, -.08, 3.68), rib(.96, .08, 3.68), rib(6, .08, 4.24), rib(6, -.08, 4.24)
                battens.quad(a, c, d, e)
                battens.quad(a, e, rib(6, -.08, 4.4), rib(.96, -.08, 4.4))
                battens.quad(d, c, rib(.96, .08, 4.4), rib(6, .08, 4.4))
                if i % 3 == 0:
                    lamps.quad(rib(3, -.04, 3.89), rib(3, .04, 3.89), rib(5.5, .04, 4.17), rib(5.5, -.04, 4.17))
        elif name == "park_deck":
            center = tuple(map(float, g.get("pos").split()))
            half, depth, h = map(float, g.get("size").split())
            yaw = float(g.get("euler").split()[-1])
            u = math.cos(yaw), math.sin(yaw)
            for sign in (-1, 1):
                edge = _add(center, _mul(_left(u), 1.48 * sign))
                b.vbox(f"walkway_oak_cap_{sign}", (*edge, 5.59), (half, .068, .04), "mat_nv_wood",
                       euler=(0., 0., yaw))
            for i in range(100):
                c = _add(center, _mul(u, half * ((2 * i + 1) / 100 - 1)))
                deck.strip([_sub(c, _mul(_left(u), depth)), _add(c, _mul(_left(u), depth))],
                           half * .019, center[2] + h + .012)
    b.emit_mesh("window_braces", steel, "mat_nv_mullion")
    b.emit_mesh("pod_soffits", battens, "mat_nv_column")
    b.emit_mesh("garden_boardwalk", deck, "mat_nv_wood")
    b.emit_mesh("perimeter_lights", lamps, "finish_warm")


def add_interior_finishes(b: SiegeBuilder) -> None:
    """Photo-inspired finishes on the existing fictional layout. All meshes are visual only."""
    for name, color, glow in [
        ("ceiling", ".82 .82 .80", .48), ("porcelain", ".88 .89 .87", .44), ("daylight", ".88 .95 1", .87),
        ("maple", ".64 .39 .21", .14), ("walnut", ".55 .32 .17", .13),
        ("warm", "1 .79 .48", .85), ("oak", ".62 .36 .18", .13),
        ("felt", ".16 .25 .28", .12), ("clay", ".72 .32 .16", .12),
        ("fern", ".19 .40 .095", .21), ("moss", ".45 .62 .13", .24),
        ("ivy", ".075 .23 .085", .17), ("graphite", ".21 .22 .24", .14),
    ]:
        ET.SubElement(b.asset, "material", name="finish_" + name, rgba=color + " 1", emission=str(glow))

    # Batch static decoration by material. Ceiling details follow the overhead visibility toggle.
    batches = {}
    rng = random.Random(871)

    def mesh(color, group=0):
        key = (color, group)
        if key not in batches:
            batches[key] = MeshAcc()
        return batches[key]

    def points(asset):
        xyz = iter(map(float, asset.get("vertex").split()))
        return list(zip(xyz, xyz, xyz))

    # Fine parallel seams across the metal deck. Use an edge-marked texture rather
    # than thousands of narrow strips, so distant views can use texture mipmaps.
    ET.SubElement(b.asset, "texture", type="2d", name="tex_ribbed_deck", builtin="flat",
                  mark="edge", rgb1="1 1 1", markrgb=".79 .80 .81", width="1024", height="16")
    b.asset.find("material[@name='finish_ceiling']").attrib.update(
        texture="tex_ribbed_deck", texuniform="true", texrepeat=".002 3.2")

    beam = mesh("porcelain", 2)

    def girder(p, q, width, depth):
        if math.dist(p, q) < .01:
            return
        side = _mul(_left(_unit(_sub(q, p))), width * .5)
        u, v = (*_sub(p, side), p[2]), (*_sub(q, side), q[2])
        w, t = (*_add(q, side), q[2]), (*_add(p, side), p[2])
        bottom = [(*pt[:2], pt[2] - depth) for pt in (u, v, w, t)]
        beam.quad(*reversed(bottom))
        beam.quad(v, u, bottom[0], bottom[1])
        beam.quad(t, w, bottom[2], bottom[3])

    def interpolate(a, c, fraction):
        return tuple(x + fraction * (y - x) for x, y in zip(a, c))

    for tag, module in (("endeavor", END_MODULE), ("voyager", VOY_MODULE)):
        # Keep bright joist ends behind the slim eaves. Each fascia quad
        # starts with its lower edge, following the existing clipped outline.
        fascia = points(b.asset.find(f"mesh[@name='mesh_{tag}_roof_fascia']"))
        apron = MeshAcc()
        edges = []
        for k in range(0, len(fascia), 6):
            p, q = fascia[k:k + 2]
            edges.append((p, q))
            apron.quad((*p[:2], p[2] - .7), (*q[:2], q[2] - .7), q, p)
        b.emit_mesh(f"interior_{tag}_apron", apron, "mat_nv_frame", group=2)

        def roof_beam(p, q, width, depth):
            # Inset beam ends where the rectangular cross-section would pierce
            # the fascia, especially on a near-parallel rake.
            length = math.dist(p, q)
            if length < .01:
                return
            pad = width * .55
            start, end = 0., 1.
            for a, c in edges:
                if dist_to_segment(p, a, c) < pad or dist_to_segment(q, a, c) < pad:
                    normal = _left(_unit(_sub(c, a)))
                    lo = _dot(normal, _sub(p, a))
                    hi = _dot(normal, _sub(q, a))
                    if max(lo, hi) < pad:
                        return
                    if lo < pad:
                        start = max(start, (pad - lo) / (hi - lo))
                    if hi < pad:
                        end = min(end, (lo - pad) / (lo - hi))
            if start < end:
                girder(interpolate(p, q, start), interpolate(p, q, end), width, depth)

        # Splayed recesses and a narrow glazing bar below each existing roof light.
        sky = points(b.asset.find(f"mesh[@name='mesh_{tag}_skylights']"))
        for j in range(0, len(sky), 3):
            tri = [(x, y, z - ROOF_T - .19) for x, y, z in sky[j:j + 3]]
            center = tuple(sum(coords) / 3 for coords in zip(*tri))
            rim = [interpolate(center, pt, 1.11) for pt in tri]
            rim = [(x, y, z - .26) for x, y, z in rim]
            mesh("daylight", 2).tri(*reversed(tri))
            for k, p in enumerate(tri):
                beam.quad(tri[k - 1], p, rim[k], rim[k - 1])
            girder(interpolate(tri[0], tri[1], .5), interpolate(tri[0], tri[2], .5), .08, .075)

        # All columns lie on module vertices. Interior secondary beams bisect
        # each module, interpolating z from the clipped, inclined roof faces.
        columns = [g for g in b.worldbody.findall("geom") if g.get("name", "").startswith(tag + "_col_")]
        collars = MeshAcc()
        for column in columns:
            column.set("material", "finish_porcelain")
            if tag != "voyager":
                continue
            # Uplight collars visible below the atrium roof in NVIDIA's gallery.
            x, y, z = map(float, column.get("pos").split())
            height = 1.43 * z  # estimated 71.5% of column height
            for angle in range(0, 360, 45):
                axis = bearing_vec(angle)
                side = _left(axis)

                def fixture(r, offset, dz):
                    return (*_add((x, y), _add(_mul(axis, r), _mul(side, offset))), height + dz)

                a, c = fixture(.29, -.09, 0), fixture(.29, .09, 0)
                d, e = fixture(1.16, .34, .18), fixture(1.16, -.34, .18)
                collars.quad(a, c, d, e)
                f, g = fixture(1.16, .34, .30), fixture(1.16, -.34, .30)
                beam.quad(e, d, f, g)
                beam.quad(a, e, g, fixture(.29, -.09, .09))
                beam.quad(d, c, fixture(.29, .09, .09), f)
                mesh("daylight", 2).quad(fixture(.29, -.09, .09), g, f, fixture(.29, .09, .09))
        b.emit_mesh(f"interior_{tag}_fixtures", collars, "mat_nv_frame", group=2)
        origin = tuple(map(float, columns[0].get("pos").split()[:2]))
        pitch = module * math.sqrt(3) / 2
        normals = [_left(bearing_vec(angle)) for angle in (0, 60, 120)]
        roof = points(b.asset.find(f"mesh[@name='mesh_{tag}_roof']"))
        seen = set()
        for j in range(3, len(roof), 6):
            tri = roof[j:j + 3]
            mesh("ceiling", 2).tri(*[(*pt[:2], pt[2] - .008) for pt in tri])
            for k, p in enumerate(tri):
                q = tri[k - 1]
                # Exclude diagonals created by clipping roof facets against the outline.
                if abs(math.cos(3 * _yaw(_sub(q, p)))) > .002:
                    continue
                edge = tuple(sorted((p, q)))
                if edge not in seen:
                    seen.add(edge)
                    roof_beam(p, q, .34, .68)
            for normal in normals:
                offsets = [_dot(normal, _sub(pt, origin)) / pitch for pt in tri]
                line = math.floor(min(offsets) + .5) + .5
                if max(offsets) <= line:
                    continue
                ends = []
                for k, val in enumerate(offsets):
                    prev = offsets[k - 1]
                    if (prev < line) != (val < line):
                        ends.append(interpolate(tri[k - 1], tri[k], (line - prev) / (val - prev)))
                roof_beam(*ends, .21, .45)

    def local(x, y, z):
        return (*_add(origin, _add(_mul(axis, x), _mul(normal, y))), floor + z)

    def box(color, x, y, z, length, depth, height):
        dx, dy = length / 2, depth / 2
        poly = [local(x + i, y + j, 0)[:2] for i, j in ((-dx, -dy), (dx, -dy), (dx, dy), (-dx, dy))]
        acc = mesh(color)
        acc.extrude(poly, floor + z, floor + z + height)
        acc.flat(poly, floor + z, up=False)

    def upholstered(color, x, y, z, width, depth, height, lean=0.0):
        """Softened cushion edges with the top shifted slightly for reclining backs."""
        acc = mesh(color)
        a, d = width / 2, depth / 2
        bevel = min(.035, height * .22, depth * .16)
        radius = min(.075, a * .5, d * .55)
        rings = []
        for dz, inset in ((0, bevel), (bevel, 0), (height - bevel, 0), (height, bevel)):
            cy = y + lean * dz / height
            ring = []
            for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1)):
                corner = [(a - inset, d - radius), (a - radius, d - inset)]
                if sx != sy:
                    corner.reverse()
                for u, v in corner:
                    ring.append(local(x + sx * u, cy + sy * v, z + dz))
            if rings:
                prev = rings[-1]
                for k, pt in enumerate(ring):
                    acc.quad(prev[k - 1], prev[k], pt, ring[k - 1])
            rings.append(ring)
        for cap in (rings[0][::-1], rings[-1]):
            for k in range(2, len(cap)):
                acc.tri(cap[0], cap[k - 1], cap[k])

    def round_piece(color, x, y, z, radius, height):
        ring = [local(x + radius * math.cos(i * math.pi / 12),
                      y + radius * math.sin(i * math.pi / 12), 0)[:2] for i in range(24)]
        acc = mesh(color)
        acc.extrude(ring, floor + z, floor + z + height)
        acc.flat(ring, floor + z, up=False)

    ET.SubElement(b.asset, "texture", type="2d", name="tex_lounge_wool", builtin="checker",
                  mark="random", random=".32", rgb1=".46 .48 .49", rgb2=".45 .47 .48",
                  markrgb=".37 .39 .40", width="128", height="128")
    ET.SubElement(b.asset, "material", name="finish_wool", texture="tex_lounge_wool",
                  texrepeat="1 1", emission=".08", specular="0")

    def fronds(x, y, z, size):
        for i in range(6):
            angle = i * math.pi / 3 + rng.uniform(-.3, .3)
            dx, dy = math.cos(angle) * size, math.sin(angle) * size
            tip = local(x + dx, y + dy, z + rng.uniform(.4, 1.9) * size)
            a = local(x - dy * .33, y + dx * .33, z)
            c = local(x + dy * .33, y - dx * .33, z)
            leaf = mesh(rng.choice(("ivy", "fern", "moss")))
            leaf.tri(a, c, tip)
            leaf.tri(c, a, tip)

    # The solid stool cylinders remain the contact envelope for the upholstered seats.
    ET.SubElement(b.asset, "material", name="finish_proxy", rgba="0 0 0 0")
    panels = 0
    lounge = 0
    for geom in b.worldbody.findall("geom"):
        name = geom.get("name", "")
        if name.startswith("gallery_atrium_chair_"):
            geom.set("material", "finish_proxy")
            if name.startswith("gallery_atrium_chair_seat_"):
                x, y, z = map(float, geom.get("pos").split())
                origin, floor = (x, y), 0.
                yaw = float(geom.get("euler").split()[-1])
                sign = int(name.split("_")[-1])
                axis = (math.sin(yaw) * sign, -math.cos(yaw) * sign)
                normal = _left(axis)
                color = "clay" if int(name.split("_")[-2]) % 2 == 0 else "felt"
                upholstered(color, 0, 0, .37, .67, .61, .14)
                upholstered(color, 0, .255, .50, .64, .13, .43, .065)
                for side in (-1, 1):
                    upholstered(color, side * .29, .035, .49, .11, .48, .18)
                    for y in (-.19, .19):
                        box("graphite", side * .23, y, 0, .038, .038, .37)
            continue
        if name.startswith("gallery_bistro_") and name.endswith("_top"):
            x, y, z = map(float, geom.get("pos").split())
            origin, floor = (x, y), z + .035
            axis, normal = (1., 0.), (0., 1.)
            round_piece("porcelain", 0, 0, 0, .095, .15)
            fronds(0, 0, .15, .15)
        if name.startswith("voyager_bar_stool_"):
            geom.set("material", "finish_proxy")
            x, y, z = map(float, geom.get("pos").split())
            origin, floor = (x, y), z - .37
            axis, normal = _unit((-1.73, 1.0)), _unit((-1.0, -1.73))
            upholstered("felt", 0, 0, .68, .46, .44, .085)
            upholstered("clay", 0, -.19, .755, .45, .075, .24, -.04)
            for sign in (-1, 1):
                for side in (-1, 1):
                    box("graphite", .17 * sign, .16 * side, 0, .029, .029, .69)
                box("oak", 0, sign * .16, .24, .35, .035, .034)
                box("graphite", sign * .17, 0, .16, .028, .32, .03)
            continue
        if name.startswith("voyager_mtn_tier"):
            geom.set("material", "finish_graphite")
        if not name.startswith(("endeavor_core_wall_", "voyager_mtn_wall_", "voyager_mtn_planter_",
                                "lounge_planter_", "dining_table_", "voyager_bar_counter_")):
            continue
        x, y, z = map(float, geom.get("pos").split())
        origin = (x, y)
        half, depth, h = map(float, geom.get("size").split())
        floor = z - h
        yaw = float(geom.get("euler").split()[-1])
        axis = math.cos(yaw), math.sin(yaw)
        normal = _left(axis)

        if name.startswith(("endeavor_core_wall_", "voyager_mtn_wall_")):
            voyager = name.startswith("voyager")
            if voyager:
                geom.set("material", "finish_graphite")
            elif panels >= 2:
                continue
            else:
                panels += 1
            # A framed planting panel and warm wall washer, facing out from each CCW edge.
            width = min(half * 1.55, 16)
            if voyager and axis[0] < -.7:
                # The recessed counter occupies the centre of the north-facing wall.
                width = 8.5
            base = 1.05 if voyager else 1.6
            height = 2 * h - base - .67
            box("porcelain", 0, -depth - .04, base - .1, width + .22, .08, height + .2)
            box("ivy", 0, -depth - .10, base, width, .05, height)
            box("warm", 0, -depth - .19, base + height + .11, width, .09, .045)
            # Draping leaves break up the planting pockets. Rows are staggered to
            # keep sight lines along the panel from showing a regular tile pattern.
            nx, nz = int(width / .28), int(height / .23)
            for i in range(nx):
                for j in range(nz):
                    u = width * ((i + .36 + .28 * (j % 2)) / nx - .5) + rng.uniform(-.06, .06)
                    v = base + height * (j + .57) / nz + rng.uniform(-.06, .06)
                    shade = math.sin(u * 1.35 + v) + math.cos(v * 3 - u) + rng.uniform(-.8, .8)
                    color = "moss" if shade > 1 else "fern" if shade > -.5 else "ivy"
                    for k in range(4):
                        theta = 1.57 * k + rng.uniform(-.65, .65)
                        dx, dz = .29 * math.cos(theta), .23 * math.sin(theta) - .06
                        offset = -depth - rng.uniform(.19, .33)
                        tip = local(u + dx, offset, v + dz)
                        stem = local(u, -depth - .13, v)
                        a = local(u + .56 * dx - .46 * dz, offset - .04, v + .56 * dz + .46 * dx)
                        c = local(u + .56 * dx + .46 * dz, offset - .04, v + .56 * dz - .46 * dx)
                        leaf = mesh(color if k != 2 else rng.choice(("ivy", "fern")))
                        leaf.tri(stem, c, tip)
                        leaf.tri(stem, tip, a)
            for i in range(15):
                box("warm", (i - 7) * width / 15, -depth - .29, base + height + .14, .11, .17, .06)
        elif name.startswith("voyager_mtn_planter_"):
            # Stop the fascia at stair landings rather than bridging openings.
            for i in range(int(half * 2)):
                x = -half + .5 + i
                if abs(x) < (8.3 if floor < 6 and axis[0] < -.7 else 1.8):
                    continue
                box("graphite", x, -.36, -.28, 1., .20, .35)
                box("warm", x, -.46, -.35, 1., .09, .072)
                for j in range(4):
                    fronds(x + .25 * j - .375, rng.uniform(-.24, .16), .05, rng.uniform(.29, .54))
        elif name.startswith("lounge_planter_"):
            lounge += 1
            # Fictional open-front rooms around the existing upstairs and downstairs lounges.
            # Alternate planted panels, reading shelves and acoustic felt artwork.
            tone = ("oak", "felt", "clay")[lounge % 3]
            box("graphite", 0, 0, 2.98, 4.64, 5.58, .14)
            box("ceiling", 0, 0, 2.93, 4.49, 5.39, .05)
            for sy in (-1, 1):
                box("warm", 0, 1.57*sy, 2.90, 3.66, .095, .03)
                box("walnut", 0, 2.7*sy, .02, 4.54, .105, 1.15)
                box(tone, 0, 2.7*sy, 1.17, 4.54, .105, .22)
                for k in range(16):
                    box("maple", -2.17 + k*.29, 2.7*sy, 1.39, .084, .15, 1.59)
                box("graphite", 2.18, 2.65*sy, .02, .13, .19, 2.96)
            box(tone, -2.18, 0, .02, .16, 5.42, 2.96)
            for k in range(7):
                box("oak", -2.06, (k-3)*.72, .27, .11, .67, 2.41)
            box("graphite", -1.99, 0, 1.32, .08, 2.81, 1.25)
            if lounge % 3 == 0:
                for row in range(3):
                    z = 1.34 + row*.395
                    box("maple", -1.88, 0, z, .25, 2.8, .04)
                    for j in range(20):
                        color = ("clay", "felt", "porcelain", "oak", "ivy")[(j*3+row)%5]
                        box(color, -1.91, (j-9.5)*.132, z+.04, .17, .122, .25+.03*(j%3))
            elif lounge % 3 == 2:
                for j in range(19):
                    color = ("clay", "porcelain", "maple", "felt")[j//5]
                    box(color, -1.93, (j-9)*.14, 1.93+.24*math.sin(.52*j), .09, .125,
                        .26+.23*math.cos(.64*j))
            else:
                for k in range(13):
                    box(("fern", "moss", "ivy")[k%3], -1.93, (k-6)*.2, 1.41, .07, .19, .98)
                    for j in range(4):
                        fronds(-1.88, (k-6)*.2, 1.46+j*.22, .17)
            box("warm", -1.89, 0, 2.56, .11, 2.75, .035)
            b._count("lounge_rooms")
            # The rug stays within the reserved lounge footprint, with a bound edge.
            box("graphite", 0, 0, .013, 4.25, 5.16, .008)
            box("wool", 0, 0, .021, 4.15, 5.06, .009)
            box("graphite", 0, 0, .03, 3.24, 1.04, .65)
            box("oak", 0, 0, .68, 3.28, 1.08, .045)
            for i in range(10):
                fronds(-1.35 + .3 * i, rng.uniform(-.2, .2), .725, .43)
            for side in (-1, 1):
                # Oak plinth and vertical veneer joints below three upholstered seats.
                color = "clay" if (lounge + side) % 3 == 0 else "felt"
                box("oak", 0, 1.6 * side, .065, 2.425, .925, .42)
                box(color, 0, 1.6 * side, .485, 2.423, .921, .12)
                for j in range(-8, 9):
                    box("graphite", j * .14, 2.065 * side, .066, .009, .008, .417)
                for i in (-.81, 0, .81):
                    upholstered(color, i, 1.6 * side, .48, .803, .97, .165)
                    upholstered(color, i, 1.30 * side, .643, .803, .25, .52, -.092 * side)
                for i in (-1.15, 1.15):
                    upholstered(color, i, 1.67 * side, .645, .15, .78, .205)
                # A small cantilever tray is fixed to the outer end of each banquette.
                tx, ty = 1.49 * side, 1.72 * side
                box("graphite", tx * .9, ty, .31, .34, .075, .049)
                round_piece("graphite", tx, ty, .31, .029, .36)
                round_piece("graphite", tx, ty, .656, .282, .047)
                round_piece("oak", tx, ty, .703, .27, .022)
                round_piece("porcelain", tx-.14, ty, .725, .085, .014)
                round_piece("clay", tx-.14, ty, .739, .056, .102)
                round_piece("walnut", tx-.14, ty, .841, .047, .002)
                box("felt", tx+.075, ty, .725, .17, .23, .025)
                box("porcelain", tx+.075, ty, .75, .16, .22, .019)
                box("clay", tx+.075, ty, .769, .17, .23, .006)
        elif name.startswith("dining_table_"):
            # The original solid box keeps its contact envelope. Split the visible
            # trestles on either side of any structural column crossing the table.
            geom.set("material", "finish_proxy")
            columns = []
            for column in b.worldbody.findall("geom"):
                if not column.get("name", "").startswith("endeavor_col_"):
                    continue
                offset = _sub(tuple(map(float, column.get("pos").split())), origin)
                u, v = _dot(offset, axis), _dot(offset, normal)
                radius = float(column.get("size").split()[0])
                if abs(u) > half + radius or abs(v) > depth + radius:
                    continue
                columns.append((u, radius + .17))
                round_piece("graphite", u, v, 0, radius + .054, .11)
                round_piece("oak", u, v, .11, radius + .025, .57)
                round_piece("graphite", u, v, .68, radius + .05, .09)
            spans = []
            start = -half
            for u, gap in sorted(columns):
                spans.append((start, u - gap))
                start = u + gap
            spans.append((start, half))
            for left, right in spans:
                length, mid = right - left, (right + left) * .5
                if length < .5:
                    continue
                box("graphite", mid, 0, .68, length - .10, .85, .04)
                box("oak", mid, 0, .72, length, .97, .065)
                for end in (-1, 1):
                    leg = mid + end * (length / 2 - .22)
                    for side in (-1, 1):
                        box("graphite", leg, .35 * side, 0, .065, .065, .68)
                    box("graphite", leg, 0, 0, .065, .765, .05)
            for side in (-1, 1):
                for i in (-3, -1, 1, 3):
                    upholstered("felt", i, .85 * side, .44, 1.986, .404, .074)
            for i in (-2.6, 0, 2.6):
                if any(abs(i - u) < gap + .18 for u, gap in columns):
                    continue
                box("graphite", i, 0, .785, .34, .22, .15)
                fronds(i, 0, .935, .16)
            for i in (-1.3, 1.3):
                if any(abs(i - u) < gap + .19 for u, gap in columns):
                    continue
                box("graphite", i, 0, .785, .36, .12, .008)
                for port in (-.09, .09):
                    box("ceiling", i + port, 0, .793, .055, .057, .006)
        else:
            # Folded timber canopy over the summit cafe, with charcoal posts and light strips.
            box("porcelain", 0, 0, 1.1, 8.2, .96, .06)
            # Lit display shelves, ribbed oak base and a few ceramic coffee cups.
            for z in (1.19, 1.56, 1.93):
                box("oak", 0, 1.21, z, 7.98, .27, .045)
                box("warm", 0, 1.11, z - .02, 7.92, .045, .018)
            for x in (-3.91, -2, 0, 2, 3.91):
                box("oak", x, 1.22, 1.17, .075, .25, .8)
            for x in (-3.45, -1.5, 1.27, 2.65):
                for k in range(4):
                    box("porcelain", x + k * .16, 1.17, 1.605, .102, .11, .13)
            for i in range(64):
                box("oak", -3.94 + .125 * i, -.415, .08, .086, .043, .99)
            box("warm", 0, -.43, 1.04, 8, .025, .035)
            for i in (-3.1, 3.1):
                box("felt", i, 0, 1.16, .45, .36, .26)
                fronds(i, 0, 1.42, .38)
            for i in (-3.9, 0, 3.9):
                for side in (-1.35, 1.35):
                    box("graphite", i, side, 0, .075, .075, 2.46)
            for i in range(4):
                x0 = -3.9 + i * 1.95
                z0, z1 = (2.45, 3.07) if i % 2 == 0 else (3.07, 2.45)
                for j in range(24):
                    y0 = -1.44 + j * .12
                    a, c = local(x0, y0, z0), local(x0 + 1.95, y0, z1)
                    d, e = local(x0 + 1.95, y0 + .10, z1), local(x0, y0 + .10, z0)
                    slat = mesh("warm" if j in (1, 22) else "oak")
                    slat.quad(a, c, d, e)
                    slat.quad(e, d, c, a)

    # Each glass enclosure has four perimeter headers, in winding order.
    headers = [g for g in b.worldbody.findall("geom") if g.get("name", "").startswith("room_header_")]
    for i in range(0, len(headers), 4):
        first, opposite = headers[i], headers[i + 2]
        a, c = [tuple(map(float, g.get("pos").split())) for g in (first, opposite)]
        origin = _lerp(a, c, .5)
        floor = a[2] - 2.7
        yaw = float(first.get("euler").split()[-1])
        axis = math.cos(yaw), math.sin(yaw)
        normal = _left(axis)
        box("felt", 0, 0, .012, 5.2, 3.55, .012)
        box("oak", 0, 0, .72, 3.6, 1.16, .055)
        box("graphite", 0, 0, .665, 3.36, 1.02, .055)
        for x in (-1.32, 1.32):
            # Open steel frames with a recessed power strip along the table centre.
            for y in (-.44, .44):
                box("graphite", x, y, .024, .05, .05, .641)
            box("graphite", x, 0, .024, .05, .93, .05)
        for x in (-1.15, 0, 1.15):
            box("graphite", x, 0, .775, .37, .12, .009)
            for port in (-.085, .085):
                box("ceiling", x + port, 0, .784, .058, .055, .006)
        for side in (-1, 1):
            for x in (-1.15, 0, 1.15):
                for sx in (-1, 1):
                    # Bent steel sleds leave the space under each seat open.
                    for sy in (-1, 1):
                        box("graphite", x + sx * .212, side + sy * .19, .024, .026, .026, .406)
                    box("graphite", x + sx * .212, side, .024, .026, .406, .026)
                upholstered("felt", x, side, .43, .55, .52, .081)
                upholstered("felt", x, side * 1.221, .505, .53, .088, .411, .078 * side)
        box("graphite", 0, 0, 2.58, 3.9, .21, .1)
        box("warm", 0, 0, 2.565, 3.8, .17, .02)
        for y in (-1, 1):
            box("graphite", 0, y * math.dist(a, c) / 4, 2.66, .05, math.dist(a, c) / 2, .045)

        # Freestanding furniture inside the existing meeting room. All accessories
        # share the finish meshes so adding place settings creates no new bodies.
        end = float(first.get("size").split()[0]) - .46
        theme = ("felt", "clay", "ivy")[(i // 4) % 3]
        box("walnut", -end, 0, .025, .68, 3.48, .81)
        box("maple", -end, 0, .835, .73, 3.55, .055)
        for k in range(5):
            y = (k-2)*.68
            box("oak", -end+.35, y, .10, .026, .655, .68)
            box("graphite", -end+.38, y, .61, .045, .19, .025)
        for y in (-1.35, 1.35):
            round_piece("porcelain", -end, y, .89, .175, .24)
            fronds(-end, y, 1.13, .29)
        # Presentation panel with a small abstract skyline and a timber surround.
        box("graphite", -end, 0, .89, .1, .15, .39)
        box("graphite", -end, 0, 1.23, .105, 2.05, 1.17)
        box(theme, -end+.06, 0, 1.28, .018, 1.95, 1.06)
        if (i//4) % 3 == 0:
            # A presentation slide with a title, short lines of text and a colour swatch.
            box("daylight", -end+.075, .35, 1.96, .012, .87, .066)
            for j in range(5):
                box("porcelain", -end+.075, .385+.035*j, 1.83-j*.085, .012, .8-.07*j, .026)
            for j in range(4):
                box(("clay", "maple", "fern", "moss")[j], -end+.075, -.32-j*.16, 1.43,
                    .012, .142, .61)
        else:
            for j in range(11):
                height = .18 + .39 * (.5 + .5 * math.sin(j*2.4 + i))
                box("porcelain", -end+.075, -.8+j*.16, 1.43, .012, .116, height)
        box("warm", -end+.075, 0, 2.16, .015, 1.73, .029)
        if (i//4) % 3 == 1:
            # Pinboard with framed prints and material samples.
            box("graphite", end, 0, .03, .14, 3.16, 2.3)
            box("maple", end-.08, 0, .09, .05, 3.04, 2.18)
            for col in range(4):
                y = (col-1.5)*.72
                box("porcelain", end-.12, y, 1.18, .025, .62, .87)
                for j in range(5):
                    box(("clay", "felt", "fern", "oak")[(j+col)%4],
                        end-.14, y+(j-2)*.103, 1.32, .02, .1, .32+.16*math.sin(j+col))
                for row in range(2):
                    box(("felt", "porcelain", "clay")[(row+col)%3],
                        end-.12, y, .34+.37*row, .028, .51, .29)
            box("oak", end-.24, 0, .18, .43, 3.22, .065)
        else:
            # Reference library with alternating stacks, ceramics and trailing leaves.
            box("walnut", end+.22, 0, .03, .055, 3.2, 2.25)
            for y in (-1.59, 0, 1.59):
                box("oak", end, y, .03, .48, .04, 2.25)
            for tier in range(5):
                z = .045 + tier*.54
                box("maple", end, 0, z, .49, 3.2, .044)
                if tier == 4:
                    break
                sign = -1 if tier % 2 else 1
                for k in range(9):
                    box(("felt", "clay", "porcelain", "ivy", "graphite")[(k+tier+i) % 5],
                        end, sign*(.15+k*.104), z+.044, .33, .096, .29+.045*(k % 4))
                if tier % 2:
                    for k in range(3):
                        box(("felt", "porcelain", "clay")[k], end, -.81*sign + .03*k,
                            z+.044+k*.07, .33, .55, .069)
                else:
                    round_piece("clay", end, -.83*sign, z+.044, .14, .16)
                    fronds(end, -.83*sign, z+.204, .145)
        for sign in (-1, 1):
            for j in range(3):
                x = (j-1)*1.15
                box(theme, x, .34*sign, .775, .56, .33, .013)
                if (i//4 + j + sign) % 2:
                    box("graphite", x, .34*sign, .788, .42, .26, .019)
                    box("graphite", x, .211*sign, .804, .42, .022, .27)
                    box("felt", x, .225*sign, .82, .394, .008, .232)
                    for k in range(4):
                        box("daylight", x-.045, .232*sign, .98-k*.029, .24-.028*k, .005, .008)
                else:
                    box("porcelain", x, .34*sign, .788, .29, .216, .018)
                    box("graphite", x+.18, .34*sign, .788, .012, .193, .012)
                round_piece("porcelain", x+.41, .36*sign, .775, .056, .116)
                round_piece("walnut", x+.41, .36*sign, .891, .047, .002)
        for k in range(13):
            box("maple", (k-6)*.38, 0, 2.69, .094, math.dist(a, c)-.16, .105)

    # Paired, open-front studio sets. Keep all of the scenic walls, furnishings
    # and lighting in the existing non-contact finish batches.
    for index, (origin, yaw, floor) in enumerate(b.studio_sets):
        axis = math.cos(yaw), math.sin(yaw)
        normal = _left(axis)
        height = 3.28 if floor else 3.76
        box("graphite", 0, 0, height, 10.64, 6.22, .16)
        box("ceiling", 0, 0, height-.06, 10.4, 6.03, .06)
        box("oak", 0, -2.95, .02, 10.44, .15, height)
        box("maple", 0, 3.02, height-.27, 10.57, .18, .29)
        for x in (-5.15, 0., 5.15):
            box("porcelain", x, -.62, .02, .15, 4.7, height)
            box("graphite", x, 2.96, .02, .16, .16, height)
            for k in range(5):
                box("oak", x, 1.8+k*.23, .02, .12, .085, height)
        for bay, cx in enumerate((-2.57, 2.57)):
            theme = (2*index + bay) % 3
            palette = (("felt", "clay", "ivy"), ("ivy", "walnut", "felt"),
                       ("clay", "felt", "oak"))[(index//3) % 3]
            accent = palette[theme]
            # Stagger the timber screens and inset planters along the shared frontage.
            side = -1 if bay == 0 else 1
            if (index//3 + bay) % 2:
                side = -side
            sx = cx + side*1.82
            box("graphite", sx, 2.79, .04, 1.37, .49, .57)
            box("oak", sx, 2.79, .61, 1.41, .51, .07)
            for k in range(6):
                fronds(sx-.51+k*.204, 2.8, .68, .23)
            if (index+bay) % 3:
                for k in range(7):
                    box("maple", sx-.6+k*.2, 2.58, .68, .073, .105, height-.68)
            else:
                box(accent, sx, 2.8, height-.92, 1.37, .19, .65)
                for k in range(5):
                    box("warm", sx-.43+.21*k, 2.91, height-.75, .055, .045, .16+.055*k)
            # Give the exterior of the back wall its own relief and lighting.
            box(accent, cx, -3.04, .26, 4.79, .07, height-.52)
            box("warm", cx, -3.1, height-.38, 4.37, .05, .048)
            for k in range(12):
                box("maple", cx-2.2+k*.4, -3.11, .34, .075, .09, height-.84)
            box("wool", cx, 0, .014, 4.94, 5.74, .012)
            box(accent, cx, -2.85, .04, 4.94, .08, height-.15)
            box(accent, cx, 3.13, height-.25, 4.99, .04, .23)
            for sx in (-1, 1):
                box("warm", cx+sx*1.62, 0, height-.1, .085, 5.2, .045)
            for j in range(9):
                box("maple", cx+(j-4)*.51, -2.73, .12, .065, .12, height-.22)
            # Built-in storage and worktop.
            box("walnut", cx, -2.31, .04, 4.44, .82, .84)
            box("porcelain", cx, -2.31, .88, 4.56, .92, .075)
            for j in range(6):
                x = cx+(j-2.5)*.73
                box("oak", x, -1.88, .12, .71, .055, .72)
                box("graphite", x, -1.84, .71, .26, .036, .036)
            if theme == 0:
                # Reading room with three bookcase bays and a bench.
                for row in range(4):
                    z = .96 + row*.45
                    box("maple", cx, -2.46, z, 4.36, .49, .045)
                    for j in range(24):
                        x = cx+(j-11.5)*.169
                        color = ("clay", "porcelain", "graphite", "ivy", "felt")[(j+row)%5]
                        box(color, x, -2.45, z+.046, .147, .35, .29+.05*(j%3))
                for j in range(4):
                    box("maple", cx+(j-1.5)*1.43, -2.45, .96, .06, .5, 1.84)
                box("oak", cx, -.79, .04, 3.62, .83, .38)
                for j in (-1, 0, 1):
                    upholstered("felt", cx+j*1.19, -.79, .42, 1.17, .82, .16)
                    upholstered("felt", cx+j*1.19, -1.12, .56, 1.17, .19, .64, -.06)
                for sx in (-1, 1):
                    round_piece("graphite", cx+sx, .48, .03, .075, .57)
                    round_piece("oak", cx+sx, .48, .60, .48, .06)
            elif theme == 1:
                # Tea kitchen with wall cabinets, espresso machine and serving island.
                for j in range(4):
                    box("ceiling", cx+(j-1.5)*1.06, -2.46, 1.92, 1.035, .49, .84)
                box("warm", cx, -2.33, 1.89, 4.18, .10, .03)
                box("graphite", cx+.88, -2.36, .96, .78, .55, .63)
                box("porcelain", cx+.88, -2.05, 1.39, .8, .13, .17)
                for j in range(4):
                    round_piece("clay", cx-1.56+j*.3, -2.31, .96, .102, .29)
                box("clay", cx, .28, .04, 3.2, .88, .93)
                box("maple", cx, .28, .97, 3.48, 1.18, .085)
                for j in (-1, 0, 1):
                    round_piece("graphite", cx+j, 1.43, .03, .082, .62)
                    round_piece("felt", cx+j, 1.43, .65, .31, .11)
                    round_piece("porcelain", cx+j, .54, 1.055, .074, .13)
                    round_piece("graphite", cx+j, .28, 2.18, .022, height-2.24)
                    round_piece("clay", cx+j, .28, 2.13, .245, .15)
                    round_piece("warm", cx+j, .28, 2.1, .21, .03)
            else:
                # Design studio with framed material samples and a communal drawing bench.
                for j in (-1, 0, 1):
                    x = cx+j*1.38
                    box("porcelain", x, -2.58, 1.14, 1.22, .13, 1.58)
                    for k in range(7):
                        color = ("clay", "maple", "felt", "moss")[(k+j)%4]
                        box(color, x+(k-3)*.139, -2.49, 1.42, .128, .055, .72+.34*math.sin(k+j))
                    box("graphite", cx+j, .1, .03, .11, 1.22, .74)
                box("oak", cx, .1, .77, 3.85, 1.52, .084)
                for j in (-1, 0, 1):
                    box("porcelain", cx+j, .13, .855, .83, 1.02, .02)
                    for k in range(4):
                        box(("clay","felt","moss","oak")[k], cx+j-.24+k*.16, .21, .88, .145, .44, .015)
                for sx in (-1, 1):
                    round_piece("clay", cx+sx*1.56, -2.26, .96, .22, .25)
                    fronds(cx+sx*1.56, -2.26, 1.21, .32)

    for (color, group), acc in batches.items():
        # Share identical vertices within a finish to keep the inline MJCF compact.
        acc.index_vertices()
        b.emit_mesh(f"interior_{color}_{group}", acc, "finish_" + color, group=group)
        if color == "wool":
            # The combined rugs span several levels, so project the weave on world XY.
            rug = b.asset.find(f"mesh[@name='mesh_interior_{color}_{group}']")
            rug.set("texcoord", _fmt(c * .55 for pt in acc.v for c in pt[:2]))


def gallery_span(b: SiegeBuilder, label, a, c, width, bottom, top, material, collide=True):
    """Horizontal strip with world-space endpoints and a named contact surface."""
    center = _lerp(a, c, .5)
    delta = _sub(c, a)
    create = b.add_box if collide else b.vbox
    return create("gallery_" + label, (*center, (bottom + top) / 2),
                  (_norm(delta) / 2, width / 2, (top - bottom) / 2), material,
                  euler=(0, 0, _yaw(delta)))


def gallery_balustrade(b, label, a, c, z, indoor=False):
    """Continuous guard with an oak cap and individually spaced uprights."""
    finish = "finish_graphite" if indoor else "mat_nv_column"
    gallery_span(b, label + "_rail", a, c, .09, z + 1.02, z + 1.10, finish)
    gallery_span(b, label + "_cap", a, c, .13, z + 1.10, z + 1.15, "mat_nv_wood", False)
    count = math.ceil(_norm(_sub(c, a)) / 1.55)
    for i in range(count + 1):
        p = _lerp(a, c, i / count)
        b.vbox(f"gallery_{label}_post_{i}", (*p, z + .52), (.034, .034, .52), finish)
    if indoor:
        gallery_span(b, label + "_glass", a, c, .025, z + .05, z + 1.02, "mat_nv_glass")
    else:
        for i in range(1, 8):
            gallery_span(b, f"{label}_wire_{i}", a, c, .018, z + .126 * i, z + .126 * i + .018,
                         "mat_nv_frame", False)


def gallery_flight(b, label, top, outward, width, low, high, count, tread, indoor=False):
    """Step down from a landing with solid risers and timber handrails."""
    side = _left(outward)
    rise = (high - low) / count
    run = count * tread
    for i in range(count):
        a = _add(top, _mul(outward, tread * i))
        c = _add(a, _mul(outward, tread))
        z = high - rise * i
        gallery_span(b, f"{label}_tread_{i}", a, c, width, low, z,
                     "finish_oak" if indoor else "mat_nv_path")
        gallery_span(b, f"{label}_nose_{i}", _add(c, _mul(outward, -.038)), c,
                     width - .10, z, z + .005, "finish_walnut" if indoor else "mat_nv_slab", False)
    for sign in (-1, 1):
        edge = _add(top, _mul(side, sign * width / 2))
        bottom = _add(edge, _mul(outward, run))
        finish = "finish_graphite" if indoor else "mat_nv_column"
        for j, (dz, radius) in enumerate(((1.05, .047), (.53, .02), (.14, .025))):
            ET.SubElement(b.worldbody, "geom", name=f"gallery_{label}_rail_{sign}_{j}", type="capsule",
                          fromto=_fmt((*edge, high + dz, *bottom, low + dz)), size=str(radius),
                          material="mat_nv_wood" if j == 0 else finish)
        for i in range(0, count + 1, 3):
            xy = _lerp(edge, bottom, i / count)
            b.vbox(f"gallery_{label}_post_{sign}_{i}", (*xy, high - i * rise + .52),
                   (.033, .033, .52), finish)
        if indoor:
            glass = MeshAcc()
            a, c = (*edge, high + .12), (*bottom, low + .12)
            d, e = (*bottom, low + 1.04), (*edge, high + 1.04)
            glass.quad(a, c, d, e)
            glass.quad(e, d, c, a)
            b.emit_mesh(f"gallery_{label}_balustrade_{sign}", glass, "mat_nv_glass")


def add_pavilion_gardens(b, pods, pads):
    """Estimated open baskets with two elevated approaches and planted retaining terraces."""
    ribs, timber, leaves, highlights = MeshAcc(), MeshAcc(), MeshAcc(), MeshAcc()
    rng = random.Random(427)
    for index, p in enumerate(pods):
        label = f"basket_{index}"
        sign = 2 * index - 1
        axis = (sign, 0.)
        link = _unit(_sub(pods[1 - index], p))
        b.add_cylinder(f"gallery_{label}_stem", (*p, 2.08), .94, 2.08, "mat_nv_column")
        b.add_cylinder(f"gallery_{label}_floor", (*p, 4.27), TREEHOUSE_R, .13, "mat_nv_wood")
        b.reserve_rect(p, (1., 0.), 1.5, 1.5, 1.)

        def ring(angle, z, offset=0.):
            radius = TREEHOUSE_R - .15 + .59 * (1 - ((z - 5.85) / 1.45) ** 2) + offset
            return (*_add(p, _mul(bearing_vec(angle), radius)), z)

        def arc(acc, start, end, low, high, offset=0.):
            quad = (ring(end, low, offset), ring(start, low, offset),
                    ring(start, high, offset), ring(end, high, offset))
            acc.quad(*quad)
            acc.quad(*reversed(quad))

        # Two openings in the perimeter, one onto each connecting walk.
        for direction in (axis, link):
            heading = math.degrees(math.atan2(*direction))
            for sign_side in (-1, 1):
                angle = heading + sign_side * 20
                for k in range(10):
                    lo = 4.4 + .29 * k
                    arc(timber, angle - 1.45, angle + 1.45, lo, lo + .29, .032)
                    arc(ribs, angle - .67, angle + .67, lo, lo + .29, .047)
                # Bridge the short return from the bowed screen to the straight handrail.
                end = _add(_add(p, _mul(direction, 5.9)), _mul(_left(direction), -sign_side * 1.49))
                a = ring(angle, 4.4)
                gallery_span(b, f"{label}_return_{heading}_{sign_side}", a[:2], end, .09,
                             4.4, 5.5, "mat_nv_column")
        for k in range(36):
            angle = k * 10
            radial = bearing_vec(angle + 5)
            if max(_dot(radial, u) for u in (axis, link)) > math.cos(math.radians(19)):
                continue
            a, c = ring(angle, 4.4), ring(angle + 10, 4.4)
            gallery_span(b, f"{label}_kick_{k}", a[:2], c[:2], .15, 4.4, 5.47, "mat_nv_wood")
            for j in range(10):
                lo = 4.4 + .29 * j
                arc(ribs, angle - .52, angle + .52, lo, lo + .29)
            for j in range(10):
                lo = 4.48 + .29 * j
                arc(timber, angle, angle + 10, lo, lo + (.18 if j < 4 else .085), -.055)
            for z in (4.43, 5.47, 6.44, 7.18):
                arc(ribs, angle, angle + 10, z, z + .09, .018)
            # Curved bench sections line the interior, keeping the central deck open.
            if k % 3 != 2:
                inner = [_add(p, _mul(bearing_vec(t), TREEHOUSE_R - .64)) for t in (angle, angle + 10)]
                gallery_span(b, f"{label}_seat_{k}", *inner, .58, 4.4, 4.86, "finish_oak")
                gallery_span(b, f"{label}_pad_{k}", *inner, .55, 4.86, 4.92, "finish_felt", False)
        for i in range(-28, 29):
            x = .21 * i
            dy = math.sqrt(TREEHOUSE_R ** 2 - x ** 2)
            timber.strip([(p[0] + x, p[1] - dy), (p[0] + x, p[1] + dy)], .014, 4.408)

        def local(dist, y):
            return _add(p, (sign * dist, y))

        # The walks extend beyond the baskets to a landing above each stepped bank.
        gallery_span(b, label + "_walk", local(5.78, 0), local(13, 0), 3.1, 4.14, 4.4, "mat_nv_path")
        for side in (-1, 1):
            gallery_balustrade(b, f"{label}_walk_{side}", local(5.85, side * 1.49), local(13, side * 1.49), 4.4)
        for x in (8.6, 12.4):
            b.add_cylinder(f"gallery_{label}_pier_{x}", (*local(x, 0), 2.07), .16, 2.07, "mat_nv_column")
        gallery_span(b, label + "_landing", local(13, 0), local(17, 0), 4.4, 0, 4.4, "mat_nv_slab")
        gallery_balustrade(b, label + "_outer", local(16.94, -2.2), local(16.94, 2.14), 4.4)
        gallery_balustrade(b, label + "_back", local(16.94, 2.14), local(13, 2.14), 4.4)
        for flight, (y, low, high) in enumerate(((-2.2, 2.2, 4.4), (-9., 0., 2.2))):
            gallery_flight(b, f"{label}_{flight}", local(15, y), (0., -1.), 3., low, high, 15, .32)
        gallery_span(b, label + "_rest", local(15, -7), local(15, -9), 3., 0, 2.2, "mat_nv_path")
        for x in (13.5, 16.5):
            gallery_balustrade(b, f"{label}_rest_{x}", local(x, -7), local(x, -9), 2.2)
        for y in range(-16, 4, 2):
            pads.append((local(15, y), 3.15))

        # Concrete retaining walls step outward in section. Stagger ends and
        # keep every planting surface supported by the corresponding solid.
        for j, (x, high, start, end) in enumerate(((18.2, 3.75, -5., 3.), (20.6, 2.5, -8., 4.),
                                                  (23., 1.3, -10., 5.), (11.8, 2.25, -8., -2.3),
                                                  (9.4, 1.18, -10., -3.3))):
            tag = f"{label}_bed_{j}"
            width = 2.4
            if index == 1 and j < 3:
                width = 2.
                x = 18. + 2. * j
            a, c = local(x, start), local(x, end)
            gallery_span(b, tag, a, c, width, 0, high, "mat_nv_slab")
            gallery_span(b, tag + "_rim", a, c, width + .06, high, high + .09, "mat_nv_path")
            gallery_span(b, tag + "_soil", local(x, start + .14), local(x, end - .14),
                         width - .25, high + .09, high + .13, "mat_nv_mulch")
            # Narrow casting joints and a recessed light along the outboard face.
            edge = x + (width / 2 if j < 3 else -width / 2)
            for course in range(1, math.ceil(high / .68)):
                level = course * .68
                gallery_span(b, f"{tag}_reveal_{course}", local(edge, start), local(edge, end),
                             .012, level, level + .014, "finish_graphite", False)
            gallery_span(b, tag + "_light", local(edge, start + .17), local(edge, end - .17),
                         .024, high - .115, high - .07, "finish_warm", False)
            for y in range(math.ceil(start), math.floor(end) + 1, 2):
                pads.append((local(x, y), 1.7))
            for k in range(int((end - start) * 7)):
                pt = local(x + rng.uniform(-.39, .39) * width, rng.uniform(start + .18, end - .18))
                size = rng.uniform(.26, .69)
                for t in range(7):
                    direction = bearing_vec(t * 51.43)
                    d = _mul(_left(direction), .12)
                    tip = (*_add(pt, _mul(direction, size * .66)), high + .13 + rng.uniform(.45, 1.2) * size)
                    left, right = (*_sub(pt, d), high + .12), (*_add(pt, d), high + .12)
                    acc = highlights if t % 3 == 0 else leaves
                    acc.tri(left, right, tip)
                    acc.tri(right, left, tip)
    for tag, acc, mat in (("ribs", ribs, "mat_nv_column"), ("bands", timber, "finish_oak"),
                          ("beds", leaves, "mat_nv_crown"), ("tips", highlights, "mat_nv_new_leaves")):
        b.emit_mesh("gallery_" + tag, acc, mat)


def add_planted_setbacks(b, faces, floor, level):
    """Staggered seat walls and planted ledges along the upper two atrium tiers."""
    foliage = [MeshAcc(), MeshAcc()]
    rng = random.Random(119 + level)
    for side, face in enumerate(faces):
        def xy(x, d):
            return _add(face["mid"], _add(_mul(face["u"], x), _mul(face["n"], d)))

        # Leave the centre open for the existing circulation on both levels.
        for sign in (-1, 1):
            label = f"gallery_setback_{level}_{side}_{sign}"
            length = 10.2 if level == 2 else 5.9
            start = 3.1 + (side + sign) % 3 * 1.25
            depth = (1.8, 2.55, 2.1)[(side + level + sign) % 3]
            # The rear of the timber alcoves is close to this edge.
            if side == 1 and level == 2:
                depth = 1.4
            end = start + length
            for tier, (scale, z, material) in enumerate(((1., .46, "finish_oak"), (.69, .98, "finish_graphite"),
                                                        (.39, 1.57, "mat_nv_planter"))):
                x0, x1 = start + tier * .33, end - tier * .27
                corners = [xy(sign * x, d) for x, d in ((x0, 0), (x0 + .7, depth * scale),
                           (x1 - .52, depth * scale * .72), (x1, 0))]
                b.add_prism(f"{label}_{tier}", corners, floor, floor + z, material)
                if tier == 1:
                    gallery_span(b, label + "_led", corners[1], corners[2], .045, floor + .83,
                                 floor + .87, "finish_warm", False)
            for j in range(int(length * 7)):
                x = rng.uniform(start + 1.4, end - 1.2)
                p = xy(sign * x, rng.uniform(.11, .28) * depth)
                for k in range(7):
                    axis = bearing_vec(51.43 * k + 17 * j)
                    wide = _mul(_left(axis), .10)
                    tip = (*_add(p, _mul(axis, .27)), floor + rng.uniform(1.72, 2.08))
                    a, c = (*_add(p, wide), floor + 1.56), (*_sub(p, wide), floor + 1.56)
                    acc = foliage[(j + k) % 2]
                    acc.tri(a, c, tip)
                    acc.tri(c, a, tip)
    for i, material in enumerate(("mat_nv_new_leaves", "mat_nv_sage")):
        b.emit_mesh(f"gallery_ledge_{level}_{i}", foliage[i], material)


def add_voyager_galleries(b, face):
    """A split stair, folded observation balcony and timber lounge below the podium."""
    center, along, outward = face["mid"], face["u"], face["n"]
    yaw = _yaw(along)

    def pt(x, y):
        return _add(center, _add(_mul(along, x), _mul(outward, y)))

    def block(tag, x, y, z, length, width, height, mat, physical=True):
        gallery_span(b, "atrium_" + tag, pt(x - length / 2, y), pt(x + length / 2, y),
                     width, z, z + height, mat, physical)

    high = VOY_L2
    edge = [(-4.49, 0), (-4.49, 2.75), (-1.2, 4.15), (4.49, 3.36), (4.49, 0)]
    b.add_prism("gallery_brow", [pt(x, y) for x, y in edge], high - .55, high, "finish_graphite")
    for k, ((x, y), (u, v)) in enumerate(zip(edge, edge[1:])):
        a, c = pt(x, y), pt(u, v)
        gallery_balustrade(b, f"brow_{k}", a, c, high, True)
        gallery_span(b, f"brow_led_{k}", a, c, .09, high - .58, high - .51, "finish_warm", False)
    for sign in (-1, 1):
        gallery_flight(b, f"atrium_{sign}", pt(sign * 6.26, 0), outward, 3.48, 0, high, 35, .32, True)
        # The timber-lined meeting alcoves are set back from the balcony rail.
        x = sign * 11.4
        block(f"alcove_{sign}", x, -4.45, high, 5.9, .18, 3.17, "finish_walnut")
        block(f"alcove_roof_{sign}", x, -2.78, high + 3.12, 6.35, 3.87, .18, "finish_graphite")
        block(f"alcove_light_{sign}", x, -1.05, high + 3.04, 6., .09, .08, "finish_warm", False)
        block(f"alcove_seat_{sign}", x, -3.82, high, 5.8, .84, .48, "finish_felt")
        for end in (-1, 1):
            block(f"return_{sign}_{end}", x + 2.87 * end, -2.85, high, .16, 3.2, 3.12, "finish_oak")
        for i in range(20):
            block(f"batten_{sign}_{i}", x - 2.66 + i * .28, -4.32, high + .55, .105, .09,
                  2.52, "finish_oak", False)
        # Zigzag planted wings step out from the stair stringers. Each solid is a
        # separate convex prism, avoiding an invisible hull across the stair.
        for j in range(4):
            start, end = .04 + j * 2.79, 2.83 + j * 2.79
            width = (3.6, 2.4, 3.1, 1.85)[j]
            corners = [pt(sign * x0, y0) for x0, y0 in
                       ((8.08, start), (8.08 + width, start), (8.08 + width - .65, end), (8.08, end))]
            z = (4 - j) * 1.22
            name = f"gallery_wing_{sign}_{j}"
            b.add_prism(name, corners, 0, z, "finish_graphite")
            gallery_span(b, name + "_lip", corners[2], corners[3], .1, z - .19, z - .14, "finish_warm", False)
            for i in range(3):
                q = pt(sign * (8.52 + i * (width - 1.35) / 2), start + .56 + .73 * i)
                g = b.add_box(f"{name}_shrub_{i}", (*q, z + .15), (.43, .63, .33),
                              ("mat_nv_sage", "mat_nv_crown", "mat_nv_new_leaves")[i], euler=(0, 0, yaw))
                g.attrib.update(type="ellipsoid", contype="0", conaffinity="0")
    # Timber-lined recessed coffee counter with a lit ceiling and open seating.
    block("counter", 0, 1.68, 0, 6.3, .82, 1., "finish_walnut")
    block("countertop", 0, 1.68, 1., 6.48, .98, .075, "finish_porcelain")
    block("soffit", 0, 1.3, 3.65, 8.9, 2.6, .19, "finish_oak")
    block("valance", 0, 2.6, 3.64, 8.94, .12, .84, "finish_graphite")
    block("wash", 0, 2.51, 3.59, 8.68, .10, .06, "finish_warm", False)
    for i in range(5):
        q = pt((i - 2) * 1.24, 1.68)
        for part, z, radius, halfheight, material in (
            ("cord", 3.08, .012, .57, "finish_graphite"), ("shade", 2.50, .23, .075, "finish_graphite"),
            ("diffuser", 2.414, .21, .018, "finish_warm")):
            fixture = b.add_cylinder(f"gallery_pendant_{part}_{i}", (*q, z), radius, halfheight, material)
            fixture.attrib.update(contype="0", conaffinity="0")
    for i in range(44):
        block(f"counter_fin_{i}", -3.04 + i * .141, 2.1, .04, .062, .05, .94, "finish_oak", False)
    for sign in (-1, 1):
        for i in range(16):
            y = .45 + i * .655
            h = (11.2 - y) * high / 11.2
            block(f"lining_{sign}_{i}", sign * 4.495, y, 0, .063, .65, h, "finish_graphite", False)
    for i, (x, y) in enumerate(((-2.95, 5.45), (2.82, 6.12), (-2.3, 9.05), (2.1, 10.31))):
        q = pt(x, y)
        b.add_cylinder(f"gallery_bistro_{i}_leg", (*q, .36), .073, .72 / 2, "finish_graphite")
        b.add_cylinder(f"gallery_bistro_{i}_top", (*q, .74), .58, .035, "finish_oak")
        for k in (-1, 1):
            mat = "finish_clay" if (i + k) % 2 else "finish_felt"
            block(f"chair_base_{i}_{k}", x + k * .92, y, 0, .36, .36, .37, "finish_graphite")
            block(f"chair_seat_{i}_{k}", x + k * .92, y, .37, .61, .66, .13, mat)
            block(f"chair_back_{i}_{k}", x + k * 1.18, y, .48, .10, .66, .43, mat)


def add_garden_walk(b: SiegeBuilder, pods: list[Vec2]) -> list[Vec2]:
    """Inferred plaza paving and low stepped stone surrounds beneath the timber pods."""
    for i, center in enumerate(pods):
        for j, (radius, finish) in enumerate(((2.35, "mat_nv_slab"), (2.02, "mat_nv_path"),
                                              (1.68, "mat_nv_planter"))):
            b.add_cylinder(f"park_terrace_{i}_{j}", (*center, .16 * j + .08), radius, .08, finish)

    # The gallery photos show a white-railed elevated walk between wooden pavilions.
    # Both decks meet the walkway at the same finished elevation.
    a, c = pods
    axis = _unit(_sub(c, a))
    normal = _left(axis)
    yaw = _yaw(axis)
    center = _lerp(a, c, .5)
    span = _norm(_sub(c, a)) - 2 * TREEHOUSE_R + .5
    b.add_box("park_deck", (*center, 4.27), (span / 2, 1.55, .13), "mat_nv_path", euler=(0, 0, yaw))
    for side in (-1, 1):
        edge = _add(center, _mul(normal, side * 1.48))
        b.add_box(f"park_deck_rail_{side}", (*edge, 5.52), (span / 2, .045, .045),
                  "mat_nv_column", euler=(0, 0, yaw))
        for i in range(9):
            post = _add(edge, _mul(axis, span * (i / 8 - .5)))
            b.vbox(f"park_deck_post_{side}_{i}", (*post, 4.96), (.035, .035, .56),
                   "mat_nv_column", euler=(0, 0, yaw))
        for i in range(1, 8):
            b.vbox(f"park_deck_cable_{side}_{i}", (*edge, 4.4 + .135 * i), (span / 2, .012, .012),
                   "mat_nv_frame", euler=(0, 0, yaw))

    # Round the corners of the loop before offsetting the contrasting paving bands.
    loop = [(14.5, -31), (24, -24), (34, -24), (42, -25), (54, -39),
            (65, -34), (66, -21), (54, -14), (46, -15),
            (43, -5), (28, -3), (18, -11)]
    for _ in range(3):
        loop = [_lerp(a, c, t) for a, c in zip(loop, loop[1:] + loop[:1]) for t in (.25, .75)]
    normals = [_left(_unit(_sub(loop[(i + 1) % len(loop)], loop[i - 1]))) for i in range(len(loop))]
    paving, stone, seams = MeshAcc(), MeshAcc(), MeshAcc()
    spur = [(14.5, -37.1), (20, -26)]
    east = [_add(pods[1], offset) for offset in ((15, -13.7), (15, -16), (11, -16), (6, -8))]
    for acc, width, z in ((stone, 4.2, .027), (paving, 3.65, .033)):
        offsets = [_mul(n, width / 2) for n in normals]
        for i, p in enumerate(loop):
            prev = loop[i - 1]
            acc.quad((*_sub(prev, offsets[i - 1]), z), (*_sub(p, offsets[i]), z),
                     (*_add(p, offsets[i]), z), (*_add(prev, offsets[i - 1]), z))
        acc.strip(spur, width, z)
        acc.strip(east, width, z)
    for p, n in zip(loop, normals):
        side = _mul(n, 1.83)
        seams.strip([_sub(p, side), _add(p, side)], .028, .039)
    b.emit_mesh("park_paving", paving, "mat_nv_path")
    b.emit_mesh("park_edging", stone, "mat_nv_slab")
    b.emit_mesh("park_joints", seams, "mat_nv_core")
    return [loop + loop[:1], spur, east]


def add_park_grade(b: SiegeBuilder, park, path, drive, pads, walk):
    """Photo-inferred planted banks. Keep surveyed outlines and paved edges at grade."""
    # (centre x/y, longitudinal and transverse radii, bearing, rise), in metres.
    banks = [
        (-64, -9, 32, 16, 12, 2.7), (-48, 5, 19, 10, 32, 1.5),
        (-14, -9, 16, 10, 55, 1.25), (-3, -21, 14, 10, 24, 1.8),
        (17, -15, 19, 10, 10, 2.15), (29, -34, 17, 8, 58, 1.5),
        (51, -47, 26, 12, 58, 3.1), (74, -60, 27, 13, 33, 2.85),
        (87, -34, 31, 13, 9, 3.25), (91, 1, 26, 10, -8, 2.4),
        (51, 13, 24, 10, 65, 2.35), (69, 24, 21, 8, 29, 1.65),
        (42, -22, 10, 7, 48, 1.15), (62, -1, 13, 6, 72, 1.35),
    ]
    lobes = [((x, y), bearing_vec(angle), a, r, rise) for x, y, a, r, angle, rise in banks]

    routes = []
    for route, width in [(path, 2.4), (drive, 4.0)] + [(line, 2.9) for line in walk]:
        xs, ys = zip(*route)
        margin = width + 8
        bounds = (min(xs) - margin, min(ys) - margin, max(xs) + margin, max(ys) + margin)
        routes.append((route, width, bounds))

    def grade(p):
        h = 0.0
        for center, axis, a, r, rise in lobes:
            d = _sub(p, center)
            t = 1 - (_dot(d, axis) / a) ** 2 - (_cross(d, axis) / r) ** 2
            if t > 0:
                h += rise * t * t
        if not h or not point_in_poly(p, park):
            return 0.0
        clearance = dist_to_boundary(p, park) - 2.0
        for route, width, (x0, y0, x1, y1) in routes:
            if x0 <= p[0] <= x1 and y0 <= p[1] <= y1:
                distance = min(dist_to_segment(p, a, c) for a, c in zip(route, route[1:]))
                clearance = min(clearance, distance - width)
        for center, radius in pads:
            clearance = min(clearance, _norm(_sub(center, p)) - radius)
        return h * smoothstep(clearance / 8.0)

    # One-metre cells. MJCF reads north first and normalizes the samples to [0,1].
    rows = [[grade((x, y)) for x in range(-85, 106)] for y in range(55, -96, -1)]
    peak = max(map(max, rows))
    ET.SubElement(b.asset, "hfield", name="park_grade", ncol="191", nrow="151",
                  size=_fmt((95, 75, peak, .1)), elevation=_fmt(v for row in rows for v in row))
    ET.SubElement(b.worldbody, "geom", name="park_banks", type="hfield", hfield="park_grade",
                  pos="10 -20 -0.035", material="mat_nv_grass2")

    def surface(p):
        # Interpolate the same SW-to-NE triangles as MuJoCo.
        x, y = p
        if not (-85 <= x < 105 and -95 <= y < 55):
            return .012
        i, j = math.floor(x), math.floor(y)
        u, v = x - i, y - j
        south, north = rows[55 - j], rows[54 - j]
        k = i + 85
        z = ((1 - max(u, v)) * south[k] + min(u, v) * north[k + 1]
             + max(0, u - v) * south[k + 1] + max(0, v - u) * north[k])
        return max(.012, z - .035)

    # Drifts of ornamental grasses on bank shoulders, in two muted foliage tones.
    rng = random.Random(716)
    beds = [MeshAcc(), MeshAcc()]
    for center, axis, a, r, _ in lobes:
        for _ in range(90):
            t = rng.uniform(-.72, .72)
            p = _add(center, _add(_mul(axis, t * a), _mul(_left(axis), r * rng.uniform(.25, .68))))
            z = surface(p)
            if z < .28:
                continue
            tuft = rng.choice(beds)
            height = rng.uniform(.26, .76)
            for blade in range(6):
                d = bearing_vec(60 * blade + rng.uniform(-16, 16))
                base = _add(p, _mul(d, .08))
                tip = _add(p, _mul(d, rng.uniform(.18, .44)))
                w = _mul(_left(d), .09)
                left, right = (*_add(base, w), z - .09), (*_sub(base, w), z - .09)
                top = (*tip, z + height * rng.uniform(.65, 1.15))
                tuft.tri(left, right, top)
                tuft.tri(right, left, top)
    # Low evergreen clusters form an irregular planted edge around the walk.
    shrubs = [MeshAcc(), MeshAcc()]
    loop, spur, east = walk

    def near_path(p):
        return min(dist_to_segment(p, a, c) for route in (spur, east) for a, c in zip(route, route[1:]))

    for a, c in zip(loop, loop[1:]):
        if rng.random() < .33:
            continue
        normal = _left(_unit(_sub(c, a)))
        for step in range(4):
            p = _add(_lerp(a, c, step / 4), _mul(normal, rng.uniform(3.1, 4.4)))
            if near_path(p) < 3.2 or any(_norm(_sub(p, q)) < r for q, r in pads):
                continue
            if min(dist_to_segment(p, u, v) for u, v in zip(loop, loop[1:])) < 3.0:
                continue
            base = surface(p) - .09
            h, radius = rng.uniform(.45, 1.05), rng.uniform(.52, .92)
            bush = rng.choice(shrubs)
            for angle in range(0, 360, 45):
                d0, d1 = bearing_vec(angle), bearing_vec(angle + 45)
                l, r = (_add(p, _mul(d, radius)) for d in (d0, d1))
                u, v = (_add(p, _mul(d, radius * .72)) for d in (d0, d1))
                z = base + h * .72
                bush.quad((*r, base), (*l, base), (*u, z), (*v, z))
                bush.tri((*v, z), (*u, z), (*p, base + h))
    # Low segmented concrete edging follows planted arcs in the plaza, stopping
    # at the entry spur. Keep the strips just outside the stone paving band.
    curb, markers = MeshAcc(), MeshAcc()
    normals = [_left(_unit(_sub(loop[(i + 1) % (len(loop) - 1)], loop[i - 1 if i else -2])))
               for i in range(len(loop) - 1)]
    for i, p in enumerate(loop[:-1]):
        j = (i + 1) % len(normals)
        a, c = _add(p, _mul(normals[i], 2.25)), _add(loop[i + 1], _mul(normals[j], 2.25))
        if min(near_path(a), near_path(c)) < 2.85:
            continue
        if min(dist_to_segment(a, u, v) for u, v in zip(loop, loop[1:])) < 2.15:
            continue
        if _norm(_sub(a, c)) < .24:
            continue
        side = _mul(_left(_unit(_sub(c, a))), .11)
        u, v = _lerp(a, c, .012), _lerp(a, c, .988)
        curb.extrude([_sub(u, side), _sub(v, side), _add(v, side), _add(u, side)], 0, .18)
        if i % 3 == 0:
            start, end = _lerp(a, c, .31), _lerp(a, c, .69)
            markers.strip([start, end], .065, .19)
    b.emit_mesh("park_curbs", curb, "mat_nv_slab")
    b.emit_mesh("park_markers", markers, "mat_nv_trellis")
    b.emit_mesh("park_myrtle", shrubs[0], "mat_nv_crown")
    b.emit_mesh("park_sage", shrubs[1], "mat_nv_sage")
    b.emit_mesh("park_sedges", beds[0], "mat_nv_sage")
    b.emit_mesh("park_rushes", beds[1], "mat_nv_straw")
    return surface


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
        # Office façades and recessed display bays are generated together in add_city.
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
    # Retain the SE stairs and put split stairs on the NE face.
    s1_top = vA_se["mid"]
    s1_start = _add(s1_top, _mul(vA_se["n"], run_a))
    b.add_stairs(s1_start, _mul(vA_se["n"], -1.0), 0.0, VOY_L2, width=3.0, prefix="voyager_mtn_stair")
    b.reserve_rect(_lerp(s1_start, s1_top, 0.5), vA_se["n"], run_a / 2.0 + 1.5, 1.7)
    amp_top = vA_ne["mid"]
    amp_start = _add(amp_top, _mul(vA_ne["n"], run_a))
    add_voyager_galleries(b, vA_ne)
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
    add_planted_setbacks(b, fB, VOY_L2, 2)
    add_planted_setbacks(b, fC, VOY_MEZZ, 3)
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
    # Four subdivisions of each tile form the smaller triangular truss grid.
    n = 5
    v0, v1, v2 = can_full

    def cb(i: float, j: float) -> Vec2:
        return _add(v0, _add(_mul(_sub(v1, v0), i / n), _mul(_sub(v2, v0), j / n)))

    # Interpolate a shared height at each triangle corner. The alternating perimeter
    # ridges and central crown keep each solar bank planar across its entire width.
    def fold(p):
        a, d, r = _sub(v1, v0), _sub(v2, v0), _sub(p, v0)
        x = n * _cross(r, d) / _cross(a, d)
        y = n * _cross(a, r) / _cross(a, d)
        i, j = math.floor(x), math.floor(y)
        x, y = x-i, y-j

        def rise(i, j):
            triple = sorted((i, j, n-i-j))
            if triple[0] > 0:
                return (6.8 if (i, j) == (2, 2) else 4.25) if triple[2] == 2 else .12
            return 3.65 if triple[2] == 4 else .15

        if x + y <= 1:
            return (1-x-y)*rise(i,j) + x*rise(i+1,j) + y*rise(i,j+1)
        return (x+y-1)*rise(i+1,j+1) + (1-y)*rise(i+1,j) + (1-x)*rise(i,j+1)

    joints = [cb(i / 4, j / 4) for i in range(4 * n + 1) for j in range(4 * n + 1 - i)]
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
        # Splayed braces terminate at actual truss joints. Undo the column tilt
        # to express their tips in the moving column's local frame.
        top = _add(mid, _mul(out_dir, 0.5 * Lc * math.sin(cant)))
        # Extend the decorative mast to the underside of the folded bank.
        mast = Lc / 2
        ET.SubElement(body, "geom", name=f"canopy_cap_{k}", type="cylinder",
                      fromto=_fmt((0, 0, mast-.24, 0, 0, mast+fold(top)+.15)),
                      size=_fmt((COLUMN_R,)), material="mat_nv_column", mass="0",
                      contype="0", conaffinity="0")
        for arm in range(6):
            aim = _add(top, _mul(bearing_vec(arm * 60), 7.5))
            tip = min(joints, key=lambda p: _norm(_sub(p, aim)))
            delta = _sub(tip, mid)
            radial = _dot(delta, out_dir)
            dz = canopy_z + fold(tip) - 0.28 - (0.02 + dip + 0.5 * h)
            xy = _add(delta, _mul(out_dir, radial * (math.cos(cant) - 1) - dz * math.sin(cant)))
            z = radial * math.sin(cant) + dz * math.cos(cant)
            ET.SubElement(body, "geom", name=f"canopy_arm_{k}_{arm}", type="cylinder",
                          fromto=_fmt((0, 0, Lc / 2 - 8, *xy, z)),
                          size="0.19", material="mat_nv_trellis", mass="0", contype="0", conaffinity="0")
        b._count("column")
        b.reserve_rect(base, (1.0, 0.0), 1.5, 1.5, 1.0)
    # PV tiles on the 70-ft triangle grid of the full triangle, clipped to the OSM polygon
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
        # Retain the full collision prism and inertia, but let daylight through the slats.
        g = b.add_prism(f"{name}_geom", local, -CANOPY_T / 2.0, CANOPY_T / 2.0,
                        "mat_trellis_clear", parent=body, shell=False)
        g.set("mass", "1800")
        lattice, panels = MeshAcc(), MeshAcc()

        def beam(mesh: MeshAcc, foot: list[Vec2], bottom: float, height: float) -> None:
            mesh.extrude(foot, bottom, bottom + height)
            mesh.flat(foot, bottom, up=False)

        # Keep a continuous fascia even along clipped edges at the three corners.
        for j, a in enumerate(local):
            d = local[j - 1]
            if _norm(_sub(d, a)) > 0.05:
                side = _mul(_left(_unit(_sub(d, a))), 0.25)
                beam(lattice, [_sub(a, side), _sub(d, side), _add(d, side), _add(a, side)], -0.78, 0.94)

        # Clip the original triangle's grid to the truncated corners of the canopy.
        for j, vertex in enumerate(t):
            for f in (0.25, 0.5, 0.75):
                a = _sub(_lerp(vertex, t[j - 1], f), c)
                d = _sub(_lerp(vertex, t[(j + 1) % 3], f), c)
                side = _mul(_left(_unit(_sub(d, a))), 0.13)
                foot = clip_convex([_sub(a, side), _sub(d, side), _add(d, side), _add(a, side)], local)
                if len(foot) >= 3 and abs(poly_area(foot)) > 0.01:
                    beam(lattice, foot, -0.42, 0.42)

        # Parallel PV strips share a common pitch across adjacent moving tiles.
        for row in range(math.floor(min(p[0] for p in cp) / 2), math.ceil(max(p[0] for p in cp) / 2)):
            x = row * 2 + 1 - c[0]
            for mesh, width, bottom, height in ((lattice, 0.56, 0.0, 0.13), (panels, 0.48, -0.025, 0.18)):
                foot = clip_convex([(x - width, -25), (x + width, -25),
                                    (x + width, 25), (x - width, 25)], local)
                if len(foot) >= 3 and abs(poly_area(foot)) > 0.03:
                    beam(mesh, foot, bottom, height)
        for acc in (lattice, panels):
            acc.v = [(x, y, z + fold(_add(c, (x, y)))) for x, y, z in acc.v]
            acc.index_vertices()
        if t_i == 3:
            edge = max(zip(cp, cp[1:] + cp[:1]), key=lambda ab: ab[0][0]+ab[1][0])
            add_prnv_sign(b, body, c, edge, fold)
        b.emit_mesh(f"canopy_lattice_{t_i}", lattice, "mat_nv_trellis", parent=body)
        b.emit_mesh(f"canopy_pv_{t_i}", panels, "mat_nv_solar", parent=body)
        b._count("tile")
        t_i += 1
    pods = [_add(can_c, _mul(bearing_vec(brg), 16.0)) for brg in (270.0, 150.0)]

    # ======================= PARK (trees, cover) =======================
    b.add_spawn("plaza", (can_c[0] - 4.0, can_c[1] + 2.0), 0.0, _yaw(_sub(voy_c, can_c)))
    att = (100.0, -60.0)
    b.add_spawn("attackers", att, 0.0, _yaw(_sub(can_c, att)))
    park_poly = _P(C["park_between_buildings"]["polygon_ccw_m"])
    path_pts = _P(C["park_footpath"]["polyline_m"])
    barriers = (((30.0, -38.0), 0.5), ((62.0, 8.0), -1.0), ((20.0, 0.0), 1.0), ((80.0, -20.0), 1.57))
    crates = ((40.0, -2.0), (54.0, -24.0), (60.0, -6.0))
    pads = [(p, 3.0) for p in col_pts + list(crates) + [pt for pt, _ in barriers]]
    pads.extend([(att, 4.0), ((can_c[0] - 4, can_c[1] + 2), 4.0)])
    pads.extend((p, 3.0) for p in pods)
    add_pavilion_gardens(b, pods, pads)
    walk = add_garden_walk(b, pods)
    surface = add_park_grade(b, park_poly, path_pts, _P(B["voyager"]["perimeter_drive"]["polyline_m"]), pads, walk)
    rng = b.rng
    add_tree_meshes(b)
    mulch = MeshAcc()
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
            z = surface(p)
            b.add_cylinder(b._next_id("park_tree"), (*p, z + 1.9), .19, 2.1, "mat_nv_trunk")
            add_tree_crown(b, p, z, trees, b._next_id("park_crown"))
            # A conforming mulch ring follows the grade under each trunk.
            for angle in range(0, 360, 24):
                q, r = (_add(p, _mul(bearing_vec(a), 1.1)) for a in (angle, angle + 24))
                mulch.tri((*p, z + .06), (*r, surface(r) + .04), (*q, surface(q) + .04))
            b.reserve_rect(p, (1.0, 0.0), 0.3, 0.3, 1.0)
            trees += 1
    b.emit_mesh("park_mulch", mulch, "mat_nv_mulch")
    b._count("tree", trees)
    for p, yaw in barriers:
        if b.is_free(p, 0.5):
            b.add_cover_obstacle("jersey_barrier", p, yaw=yaw)
            b.reserve_rect(p, (1.0, 0.0), 1.3, 1.3, 0.5)
    for p in crates:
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

    def place_static(wall, center, band, n_target, fn, z0, spacing=11, extra=2.5, column_clearance=3.0) -> int:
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
            if not b.is_free(p, extra) or b.near_column(p, column_clearance):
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

    # Dress remaining space after the physical scene is complete. Each pair fits a
    # 6.25 m radius. Use a separate RNG so new scenery never reshuffles existing rooms.
    rng = random.Random(45231)

    def studio(p, yaw, z0):
        b.studio_sets.append((p, yaw, z0))
        b.reserve_rect(p, (math.cos(yaw), math.sin(yaw)), 5.35, 3.18, margin=1.0)

    for wall, center, level, depth in ((end_wall, end_c, END_L2, ring_depth),
                                        (voy_wall, voy_c, VOY_L2, voy_ring_depth)):
        for floor, band, count in ((level, (6.5, depth-6.5), 5), (0., (8., 44.), 10)):
            placed = place_static(wall, center, band, count, studio, floor, spacing=7,
                                  extra=6.25, column_clearance=6.9)
            b._count("studio_rooms", 2 * placed)

    add_interior_finishes(b)
    add_exterior_finishes(b)
    add_photo_details(b, B, C)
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
