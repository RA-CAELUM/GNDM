"""Generate the Ops Compound: a fictional walled compound for humanoid + drone teaming experiments.

Design goals (driven by the hierarchical command paper, not by looks):
  - Every vertical route uses the stair geometry the locomotion policies trained on: 0.15 m risers, 0.30 m treads,
    switchback stairwells (10 risers -> landing -> 180 deg turn -> 10 risers) per 3.0 m storey.
  - Doors the existing skills open: hand-pushed hinged doors and foot-kicked latched doors.
  - Windows on every storey: lines of sight for drone RGB / thermal and for infantry overwatch.
  - Rooftop and ground drone pads (landing + recharge sites).
  - A roofed underpass the drones cannot see into (tagged comms/ISR-denied), and an overwatch tower.
  - Open ground with cover (courtyard, motor pool, road) between buildings.
  - A semantic map (sim/mjcf/data/ops_compound_semantic.json): buildings, floors, rooms, doors, stairwells, windows,
    pads, named outdoor regions, objectives and spawns, plus a traversal graph. This is what a commander's common
    operating picture is built from, and the vocabulary orders are written in ("Bravo, clear building B floor 2 north").

Geometry is primitive boxes / cylinders only (fast contacts, cheap rendering). Seeded: the seed varies door types,
interior doorway positions, cover placement and parked vehicles, so layouts can be randomised for generalisation tests.

  python sim/mjcf/generate_ops_compound.py [--seed 7] [--out sim/mjcf/scenes/ops_compound.xml]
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

MJCF_DIR = Path(__file__).resolve().parent
FLOOR_H = 3.0            # storey height (slab top to slab top)
SLAB = 0.20
WALL_H = FLOOR_H - SLAB  # wall from slab top to the next slab's underside
WALL_T = 0.22
RISER, TREAD = 0.15, 0.30
N_FLIGHT = 10            # 10 x 0.15 = 1.5 m per flight, two flights per storey (as trained on the switchback)
LANE = 1.25              # flight width
LANDING = 1.5
WELL_L = N_FLIGHT * TREAD + LANDING   # 4.5 m
WELL_W = 2 * LANE + 0.10              # 2.6 m
ARRIVAL = 1.6            # clear floor between the inner wall and the stairwell's arrival edge


class Semantic:
  def __init__(self, seed: int):
    self.d = {"name": "ops_compound", "seed": seed, "units": "m", "frame": "x east, y north, z up",
              "floor_height_m": FLOOR_H, "stairs": {"riser_m": RISER, "tread_m": TREAD, "flight_risers": N_FLIGHT},
              "buildings": [], "regions": [], "pads": [], "objectives": [], "spawns": [], "denied_zones": [],
              "graph": {"nodes": [], "edges": []}}

  def node(self, nid: str, kind: str, pos, **kw):
    self.d["graph"]["nodes"].append({"id": nid, "kind": kind, "pos": [round(float(p), 3) for p in pos], **kw})

  def edge(self, a: str, b: str, via: str, **kw):
    self.d["graph"]["edges"].append({"a": a, "b": b, "via": via, **kw})


def _material(b: ArenaBuilder, name: str, rgba: tuple[float, float, float, float]) -> None:
  ET.SubElement(b.asset, "material", name=name, rgba=_fmt(rgba), specular="0.1", shininess="0.1")


def _slab_with_hole(b: ArenaBuilder, tag: str, x0, y0, x1, y1, z_top, hole=None, mat="mat_concrete"):
  """Slab over [x0,x1]x[y0,y1] (top at z_top) minus an axis-aligned hole (hx0, hy0, hx1, hy1)."""
  zc = z_top - SLAB / 2

  def box(name, ax0, ay0, ax1, ay1):
    if ax1 - ax0 > 0.05 and ay1 - ay0 > 0.05:
      b.add_box(name, ((ax0 + ax1) / 2, (ay0 + ay1) / 2, zc), ((ax1 - ax0) / 2, (ay1 - ay0) / 2, SLAB / 2), mat)

  if hole is None:
    box(f"{tag}_slab", x0, y0, x1, y1)
    return
  hx0, hy0, hx1, hy1 = hole
  box(f"{tag}_slab_w", x0, y0, hx0, y1)
  box(f"{tag}_slab_e", hx1, y0, x1, y1)
  box(f"{tag}_slab_s", hx0, y0, hx1, hy0)
  box(f"{tag}_slab_n", hx0, hy1, hx1, y1)


def _flight(b: ArenaBuilder, tag: str, x_start: float, y_c: float, dirx: int, z_base: float, z_floor: float,
            thick: float = 0.45) -> None:
  """N_FLIGHT treads along +-x from x_start rising from z_base; each tread block runs from its top down `thick` (not
  below z_floor), so consecutive blocks overlap into a solid sloped flight with open space beneath."""
  for i in range(N_FLIGHT):
    top = z_base + (i + 1) * RISER
    bot = max(z_floor, top - thick)
    cx = x_start + dirx * (i + 0.5) * TREAD
    b.add_box(f"{tag}_step{i:02d}", (cx, y_c, (top + bot) / 2), (TREAD / 2 + 0.005, LANE / 2, (top - bot) / 2),
              "mat_stair", friction="1.0 0.005 0.0001")


def _windows(length: float, z_bottom=0.95, z_top=1.85, spacing=3.0, width=1.0, skip=()):
  ops, n = [], int((length - 1.0) // spacing)
  for i in range(n):
    c = (i + 0.5) * length / n
    if any(a <= c <= b2 for a, b2 in skip):
      continue
    ops.append({"center_dist": c, "width": width, "z_bottom": z_bottom, "z_top": z_top, "kind": "window"})
  return ops


def add_building(b: ArenaBuilder, sem: Semantic, name: str, x0: float, y0: float, w: float, d: float, floors: int,
                 door_side: str = "south", door_kind: str = "hinged", partition: bool = True, pad: bool = True,
                 window_spacing: float = 3.0, label: str = "") -> dict:
  """Multi-storey building: exterior walls with windows, one ground door, a switchback stairwell in the south-west
  corner from the ground to the roof, slabs with the stairwell opening railed, optional north/south partition with an
  open doorway, a parapet and a rooftop drone pad."""
  rng = b.rng
  x1, y1 = x0 + w, y0 + d
  ix0, iy0, ix1, iy1 = x0 + WALL_T / 2, y0 + WALL_T / 2, x1 - WALL_T / 2, y1 - WALL_T / 2   # inner faces
  sx0, sy0 = ix0 + ARRIVAL, iy0 + 0.05
  hole = (sx0, sy0, sx0 + WELL_L, sy0 + WELL_W)
  yA, yB = sy0 + LANE / 2, sy0 + LANE + 0.10 + LANE / 2
  part_y = y0 + max(WELL_W + 1.4, 0.58 * d)
  bd = {"id": name, "label": label or name, "footprint": [x0, y0, x1, y1], "floors": floors,
        "roof_z": floors * FLOOR_H, "rooms": [], "doors": [], "stairwell": {"footprint": list(hole), "flights": []},
        "windows": []}

  # stairwell, ground -> roof: an enclosed shaft (north + east walls), two 1.25 m flights split by a divider wall,
  # thin sloped flights (0.45 m thick) and a thin mid landing, so every flight keeps 2.55 m headroom under the flight
  # stacked above it. The west side of the shaft is open: each storey enters flight A and leaves flight B there.
  for f in range(floors):
    z = f * FLOOR_H
    _flight(b, f"{name}_f{f}_flightA", sx0, yA, +1, z, z - 0.25 if f else z)
    _flight(b, f"{name}_f{f}_flightB", sx0 + N_FLIGHT * TREAD, yB, -1, z + 1.5, z + 1.25)
    lz = z + 1.5
    if f == 0:   # ground storey: fill under the landing and under flight B (no crawl space)
      b.add_box(f"{name}_f0_landing", (sx0 + N_FLIGHT * TREAD + LANDING / 2, sy0 + WELL_W / 2, lz / 2),
                (LANDING / 2, WELL_W / 2, lz / 2), "mat_stair", friction="1.0 0.005 0.0001")
      b.add_box(f"{name}_f0_underB", (sx0 + N_FLIGHT * TREAD / 2, yB, 0.6), (N_FLIGHT * TREAD / 2, LANE / 2, 0.6),
                "mat_concrete")
    else:
      b.add_box(f"{name}_f{f}_landing", (sx0 + N_FLIGHT * TREAD + LANDING / 2, sy0 + WELL_W / 2, lz - 0.125),
                (LANDING / 2, WELL_W / 2, 0.125), "mat_stair", friction="1.0 0.005 0.0001")
    b.add_box(f"{name}_f{f}_divider", (sx0 + N_FLIGHT * TREAD / 2, sy0 + LANE + 0.05, z + FLOOR_H / 2),
              (N_FLIGHT * TREAD / 2, 0.05, FLOOR_H / 2), "mat_wall_int")
    b.add_box(f"{name}_f{f}_shaft_n", ((hole[0] + hole[2]) / 2, hole[3] + 0.08, z + FLOOR_H / 2),
              ((hole[2] - hole[0]) / 2 + 0.16, 0.08, FLOOR_H / 2), "mat_wall_int")
    b.add_box(f"{name}_f{f}_shaft_e", (hole[2] + 0.08, (hole[1] + hole[3]) / 2, z + FLOOR_H / 2),
              (0.08, (hole[3] - hole[1]) / 2, FLOOR_H / 2), "mat_wall_int")
    bd["stairwell"]["flights"].append({"from_floor": f, "to_floor": f + 1, "entry": [sx0 - 0.5, yA, z],
                                       "exit": [sx0 - 0.6, yB, z + FLOOR_H]})

  # slabs (levels 1..floors; the top one is the roof) with the shaft opening; on the roof the shaft is railed
  for lv in range(1, floors + 1):
    zt = lv * FLOOR_H
    _slab_with_hole(b, f"{name}_l{lv}", ix0, iy0, ix1, iy1, zt, hole)
  zr = floors * FLOOR_H
  # rooftop stair penthouse: closes the shaft (no line of sight down the stairwell from the air) and covers the
  # arrival strip; the robot leaves flight B westward, turns north and steps out through the penthouse door
  ph_x1, ph_y1, ph_h = hole[2] + 0.16, hole[3] + 0.16, WALL_H
  b.add_wall_segment((ix0, ph_y1 - 0.08), (ph_x1, ph_y1 - 0.08), z0=zr, height=ph_h, thickness=0.16,
                     material="mat_wall_ext", prefix=f"{name}_penthouse_n",
                     openings=[{"center_dist": ARRIVAL / 2 + 0.05, "width": 1.2, "z_bottom": 0.0, "z_top": 2.1,
                                "kind": "door"}])
  b.add_box(f"{name}_penthouse_e", (hole[2] + 0.08, (iy0 + ph_y1) / 2, zr + ph_h / 2),
            (0.08, (ph_y1 - iy0) / 2, ph_h / 2), "mat_wall_ext")
  b.add_box(f"{name}_penthouse_s", ((ix0 + ph_x1) / 2, iy0 - WALL_T / 4, zr + ph_h / 2),
            ((ph_x1 - ix0) / 2, WALL_T / 4, ph_h / 2), "mat_wall_ext")
  b.add_box(f"{name}_penthouse_w", (ix0 - WALL_T / 4, (iy0 + ph_y1) / 2, zr + ph_h / 2),
            (WALL_T / 4, (ph_y1 - iy0) / 2, ph_h / 2), "mat_wall_ext")
  b.add_box(f"{name}_penthouse_roof", ((ix0 + ph_x1) / 2, (iy0 + ph_y1) / 2, zr + ph_h + 0.1),
            ((ph_x1 - ix0) / 2 + 0.1, (ph_y1 - iy0) / 2 + 0.1, 0.1), "mat_concrete")
  bd["doors"].append({"id": f"{name}_roof_door", "kind": "opening",
                      "pos": [round(ix0 + ARRIVAL / 2 + 0.05, 2), round(ph_y1, 2), zr], "side": "roof",
                      "outward": [0.0, 1.0, 0.0]})

  # exterior walls, per storey
  door_w = 1.5 if door_kind == "hinged" else 1.44
  sides = {"south": ((x0, y0), (x1, y0)), "east": ((x1, y0), (x1, y1)), "north": ((x1, y1), (x0, y1)),
           "west": ((x0, y1), (x0, y0))}
  door_c = None
  for f in range(floors):
    z = f * FLOOR_H
    for side, (p0, p1) in sides.items():
      L = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
      skip = []
      ops = []
      if f == 0 and side == door_side:
        door_c = L - 2.4 if side == "south" else L / 2 + rng.uniform(-0.2 * L, 0.2 * L)
        door_c = min(max(door_c, 1.4), L - 1.4)
        ops.append({"center_dist": door_c, "width": door_w + 0.06, "z_bottom": 0.0, "z_top": 2.12, "kind": "door"})
        skip.append((door_c - 1.6, door_c + 1.6))
      ops += _windows(L, spacing=window_spacing, skip=skip)
      b.add_wall_segment(p0, p1, z0=z, height=WALL_H, thickness=WALL_T, material="mat_wall_ext",
                         prefix=f"{name}_f{f}_{side}", openings=ops)
      ux, uy = (p1[0] - p0[0]) / L, (p1[1] - p0[1]) / L
      nx, ny = uy, -ux   # outward normal for the clockwise-around-the-outside order above
      for o in ops:
        if o["kind"] == "window":
          c = o["center_dist"]
          bd["windows"].append({"floor": f, "side": side, "pos": [round(p0[0] + ux * c, 2), round(p0[1] + uy * c, 2),
                                                                     round(z + 1.4, 2)], "normal": [nx, ny, 0.0]})
      if f == 0 and side == door_side:
        hx, hy = p0[0] + ux * (door_c - door_w / 2), p0[1] + uy * (door_c - door_w / 2)
        yaw = math.atan2(uy, ux)
        tag = f"{name}_door_main"
        if door_kind == "hinged":
          b.add_hinged_door((hx, hy, 0.0), yaw, width=door_w, height=2.06, exact_name=tag)
        else:
          b.add_kick_door((hx, hy, 0.0), yaw, width=door_w, height=2.04, exact_name=tag)
        dpos = (p0[0] + ux * door_c, p0[1] + uy * door_c, 0.0)
        bd["doors"].append({"id": tag, "kind": door_kind, "pos": [round(v, 2) for v in dpos], "side": side,
                            "outward": [nx, ny, 0.0]})
  # parapet + rooftop pad
  for side, (p0, p1) in sides.items():
    b.add_wall_segment(p0, p1, z0=zr, height=1.0, thickness=WALL_T, material="mat_wall_ext",
                       prefix=f"{name}_parapet_{side}")
  if pad:
    px, py = (hole[2] + ix1) / 2 if ix1 - hole[2] > 3.0 else (ix0 + ix1) / 2, (part_y + iy1) / 2
    pad_id = f"pad_{name}_roof"
    b.add_box(f"{pad_id}_mark", (px, py, zr + 0.01), (0.9, 0.9, 0.01), "mat_pad")
    b.add_site(pad_id, (px, py, zr + 0.03), (1.0, 0.55, 0.1, 0.6), size=0.9)
    sem.d["pads"].append({"id": pad_id, "pos": [round(px, 2), round(py, 2), zr], "building": name, "charging": True})
    bd["roof_pad"] = pad_id

  # interior partition (north / south rooms) with an open doorway, per storey
  rooms = ["south", "north"] if partition else ["room"]
  for f in range(floors):
    z = f * FLOOR_H
    if partition:
      dc = rng.uniform(0.35, 0.8) * (ix1 - ix0)
      if sx0 - 0.4 < ix0 + dc < hole[2] + 0.6:
        dc = (hole[2] + 1.2) - ix0 if hole[2] + 1.8 < ix1 else ARRIVAL / 2
      b.add_wall_segment((ix0, part_y), (ix1, part_y), z0=z, height=WALL_H, thickness=0.15, material="mat_wall_int",
                         prefix=f"{name}_f{f}_partition",
                         openings=[{"center_dist": dc, "width": 1.2, "z_bottom": 0.0, "z_top": 2.1, "kind": "door"}])
      sem.edge(f"{name}.F{f}.south", f"{name}.F{f}.north", via=f"{name}_f{f}_doorway",
               pos=[round(ix0 + dc, 2), round(part_y, 2), z])
    for r in rooms:
      ry0, ry1 = (iy0, part_y) if r == "south" else ((part_y, iy1) if r == "north" else (iy0, iy1))
      rid = f"{name}.F{f}.{r}"
      bd["rooms"].append({"id": rid, "floor": f, "box": [round(ix0, 2), round(ry0, 2), round(ix1, 2), round(ry1, 2)],
                          "z": z})
      sem.node(rid, "room", ((ix0 + ix1) / 2, (ry0 + ry1) / 2, z), building=name, floor=f)
  first = rooms[0]
  for f in range(floors):
    sem.edge(f"{name}.F{f}.{first}", f"{name}.F{f + 1}.{first}" if f + 1 < floors else f"{name}.roof",
             via=f"{name}_stairwell", kind="stairs", risers=2 * N_FLIGHT)
  sem.node(f"{name}.roof", "roof", ((ix0 + ix1) / 2, (iy0 + iy1) / 2, zr), building=name)
  sem.d["buildings"].append(bd)
  return bd


def add_warehouse(b: ArenaBuilder, sem: Semantic, name: str, x0, y0, w, d, height=6.0, door_side="north"):
  """Single tall storey, wide vehicle opening (no door), shelving rows as interior cover, roof pad (drone only)."""
  x1, y1 = x0 + w, y0 + d
  sides = {"south": ((x0, y0), (x1, y0)), "east": ((x1, y0), (x1, y1)), "north": ((x1, y1), (x0, y1)),
           "west": ((x0, y1), (x0, y0))}
  bd = {"id": name, "label": "warehouse", "footprint": [x0, y0, x1, y1], "floors": 1, "roof_z": height, "rooms": [],
        "doors": [], "windows": [], "stairwell": None}
  for side, (p0, p1) in sides.items():
    L = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
    ops = _windows(L, z_bottom=3.6, z_top=4.6, spacing=4.0, width=1.6)
    if side == door_side:
      ops = [o for o in ops if abs(o["center_dist"] - L / 2) > 3.0]
      ops = [o for o in ops if abs(o["center_dist"] - L / 2) > 4.0]
      ops.append({"center_dist": L / 2, "width": 6.0, "z_bottom": 0.0, "z_top": 4.6, "kind": "door"})   # vehicle bay
      ux, uy = (p1[0] - p0[0]) / L, (p1[1] - p0[1]) / L
      bd["doors"].append({"id": f"{name}_bay", "kind": "opening", "pos": [round(p0[0] + ux * L / 2, 2),
                                                                         round(p0[1] + uy * L / 2, 2), 0.0],
                          "side": side, "outward": [uy, -ux, 0.0]})
    # a side personnel door
    if side == "east":
      ops = [o for o in ops if abs(o["center_dist"] - L * 0.3) > 2.0]
      ops.append({"center_dist": L * 0.3, "width": 1.2, "z_bottom": 0.0, "z_top": 2.1, "kind": "door"})
    b.add_wall_segment(p0, p1, z0=0.0, height=height, thickness=0.25, material="mat_wall_ext",
                       prefix=f"{name}_{side}", openings=ops)
  b.add_box(f"{name}_roof", ((x0 + x1) / 2, (y0 + y1) / 2, height + 0.1), (w / 2, d / 2, 0.1), "mat_steel")
  # shelving rows (cover, line-of-sight breaks), leaving a central aisle a vehicle can drive into
  for i, fy in enumerate((0.3, 0.55)):
    for j, fx in enumerate((0.16, 0.84)):
      cx = x0 + w * fx
      b.add_box(f"{name}_shelf_{i}_{j}", (cx, y0 + d * fy, 1.1), (2.2, 0.5, 1.1), "mat_crate")
  rid = f"{name}.F0.hall"
  bd["rooms"].append({"id": rid, "floor": 0, "box": [x0, y0, x1, y1], "z": 0.0})
  sem.node(rid, "room", ((x0 + x1) / 2, (y0 + y1) / 2, 0.0), building=name, floor=0)
  px, py = x0 + w * 0.8, y0 + d * 0.75
  b.add_box(f"pad_{name}_roof_mark", (px, py, height + 0.21), (0.9, 0.9, 0.01), "mat_pad")
  b.add_site(f"pad_{name}_roof", (px, py, height + 0.23), (1.0, 0.55, 0.1, 0.6), size=0.9)
  sem.d["pads"].append({"id": f"pad_{name}_roof", "pos": [round(px, 2), round(py, 2), height + 0.2],
                        "building": name, "charging": False})
  sem.d["buildings"].append(bd)
  return bd


def generate(out: Path, seed: int = 7) -> dict:
  b = ArenaBuilder("ops_compound", seed)
  sem = Semantic(seed)
  _material(b, "mat_pad", (0.95, 0.55, 0.12, 1.0))
  _material(b, "mat_road", (0.17, 0.17, 0.18, 1.0))
  _material(b, "mat_vehicle", (0.30, 0.33, 0.27, 1.0))
  ET.SubElement(b.asset, "texture", name="tex_ground", type="2d", builtin="checker", rgb1="0.42 0.40 0.34",
                rgb2="0.38 0.36 0.31", width="512", height="512")
  ET.SubElement(b.asset, "material", name="mat_ground", texture="tex_ground", texrepeat="60 60", reflectance="0.02")
  b.add_lighting(110.0)
  ET.SubElement(b.worldbody, "geom", name="ground", type="plane", size="80 70 0.1", material="mat_ground",
                friction="0.9 0.005 0.0001")
  rng = b.rng

  _material(b, "mat_earth", (0.45, 0.40, 0.30, 1.0))
  # roads: the east-west main road through both gates (8 m, two lanes / one MBT with margin) and vehicle spurs
  RW = 4.0
  b.add_box("road", (0.0, 0.0, 0.005), (62.0, RW, 0.005), "mat_road")
  b.add_box("road_spur_c", (-10.0, -8.5, 0.005), (3.5, 4.6, 0.005), "mat_road")          # main road -> C's bay
  b.add_box("road_spur_s", (24.0, -6.5, 0.005), (3.5, 2.6, 0.005), "mat_road")           # main road -> underpass
  b.add_box("road_underpass", (32.0, -10.5, 0.006), (11.0, 3.0, 0.005), "mat_road")    # through the underpass
  b.add_box("road_spur_e", (40.5, -0.25, 0.005), (2.6, 13.25, 0.005), "mat_road")           # underpass -> east yard
  b.add_box("road_spur_n", (30.0, 14.0, 0.005), (3.5, 10.0, 0.005), "mat_road")          # main road -> east yard north

  # perimeter wall with west / east gates and a north postern
  W, H = 45.0, 35.0
  gate = [{"center_frac": 0.5, "width": 8.0, "z_bottom": 0.0, "z_top": 2.6, "kind": "door"}]
  b.add_wall_segment((-W, -H), (W, -H), height=2.6, thickness=0.3, prefix="perimeter_s")
  b.add_wall_segment((W, -H), (W, H), height=2.6, thickness=0.3, prefix="perimeter_e", openings=gate)
  b.add_wall_segment((W, H), (-W, H), height=2.6, thickness=0.3, prefix="perimeter_n",
                     openings=[{"center_frac": 0.7, "width": 1.6, "z_bottom": 0.0, "z_top": 2.2, "kind": "door"}])
  b.add_wall_segment((-W, H), (-W, -H), height=2.6, thickness=0.3, prefix="perimeter_w", openings=gate)

  kinds = ["hinged", "kick"]
  A = add_building(b, sem, "A", -30.0, 8.0, 12.0, 9.0, floors=2, door_side="south", door_kind=rng.choice(kinds),
                   label="two-storey office")
  B = add_building(b, sem, "B", -8.0, 10.0, 14.0, 10.0, floors=3, door_side="south", door_kind=rng.choice(kinds),
                   label="three-storey headquarters")
  T = add_building(b, sem, "T", 14.0, 14.0, 7.0, 6.0, floors=4, door_side="north", door_kind="kick",
                   partition=False, window_spacing=2.0, label="overwatch tower")
  D = add_building(b, sem, "D", 12.0, -22.0, 12.0, 9.0, floors=2, door_side="north", door_kind=rng.choice(kinds),
                   label="two-storey barracks")
  C = add_warehouse(b, sem, "C", -20.0, -27.0, 20.0, 14.0)

  # underpass: roofed passage the drones cannot see into (ISR / comms denied)
  ux0, ux1, uy0, uy1 = 25.0, 37.0, -13.5, -7.5     # 6 m wide, 3 m clear: an MBT fits and is hidden from the air
  b.add_wall_segment((ux0, uy0), (ux1, uy0), height=3.0, thickness=0.4, prefix="underpass_s")
  b.add_wall_segment((ux0, uy1), (ux1, uy1), height=3.0, thickness=0.4, prefix="underpass_n")
  b.add_box("underpass_roof", ((ux0 + ux1) / 2, (uy0 + uy1) / 2, 3.15), ((ux1 - ux0) / 2, (uy1 - uy0) / 2 + 0.2, 0.15),
            "mat_concrete")
  sem.d["denied_zones"].append({"id": "underpass", "box": [ux0, uy0, ux1, uy1], "z": [0.0, 3.0],
                                "isr_denied": True, "comms_denied": True})
  # motor pool: parked vehicle hulks along the road (cover)
  for i in range(5):
    vx = -38 + i * 15 + rng.uniform(-2, 2)
    vy = rng.choice([-6.6, 6.6])          # off the 8 m road
    b.add_box(f"vehicle_{i}", (vx, vy, 1.0), (2.3, 1.1, 1.0), "mat_vehicle", euler=(0, 0, rng.uniform(-0.2, 0.2)))
  # courtyard cover
  for i in range(8):
    kind = rng.choice(["crate_stack", "jersey_barrier", "sandbag_wall", "l_wall", "barrel_cluster"])
    b.add_cover_obstacle(kind, (rng.uniform(-3, 8), rng.uniform(-10.5, -5.8)), yaw=rng.uniform(0, math.pi))

  # hull-down berms west of the gate: an MBT drives up the back ramp until only the turret shows over the crest
  for bid, (bx, by) in {"berm_n": (-57.0, 9.0), "berm_s": (-57.0, -15.0)}.items():
    b.add_box(f"{bid}_crest", (bx + 2.0, by, 0.7), (1.0, 4.0, 0.7), "mat_earth")
    b.add_box(f"{bid}_front", (bx + 3.6, by, 0.0), (1.4, 4.0, 0.75), "mat_earth", euler=(0, -0.45, 0))
    b.add_box(f"{bid}_ramp", (bx - 1.2, by, 0.0), (2.6, 4.0, 0.62), "mat_earth", euler=(0, 0.25, 0))
    sem.d.setdefault("vehicle_positions", []).append(
      {"id": bid, "kind": "hull_down", "pos": [bx - 1.0, by, 0.0], "facing": [1.0, 0.0, 0.0]})

  # ground pads (team bases) and spawns
  for pid, (px, py) in {"pad_west_base": (-54.0, -9.0), "pad_east_yard": (38.0, 22.0)}.items():
    b.add_box(f"{pid}_mark", (px, py, 0.01), (1.2, 1.2, 0.01), "mat_pad")
    b.add_site(pid, (px, py, 0.03), (1.0, 0.55, 0.1, 0.6), size=1.2)
    sem.d["pads"].append({"id": pid, "pos": [px, py, 0.0], "building": None, "charging": True})
  sem.d["spawns"] = [{"id": "west", "team": "blue", "pos": [-54.0, 0.0, 0.0], "yaw": 0.0},
                     {"id": "east", "team": "red", "pos": [38.0, 0.0, 0.0], "yaw": math.pi},
                     {"id": "mbt_west", "team": "blue", "pos": [-64.0, 2.0, 0.0], "yaw": 0.0, "vehicle": True},
                     {"id": "mbt_east", "team": "red", "pos": [56.0, 2.0, 0.0], "yaw": math.pi, "vehicle": True}]
  for s in sem.d["spawns"]:
    b.add_site(f"spawn_{s['id']}", tuple(s["pos"]), (0.2, 0.5, 1.0, 0.5) if s["team"] == "blue" else
               (1.0, 0.3, 0.2, 0.5), size=1.0)

  # named outdoor regions (order vocabulary) and the traversal graph between them
  regions = {
    "west_approach": [-62, -10, -45, 10], "west_gate": [-46, -3.5, -40, 3.5], "road": [-40, -3, 40, 3],
    "north_lot": [-40, 4, 40, 33], "courtyard": [-5, -11, 10, -3], "south_lot": [-44, -34, 44, -12],
    "east_yard": [30, -7, 44, 34], "east_gate": [40, -3.5, 46, 3.5], "underpass": [ux0, uy0, ux1, uy1],
  }
  for rid, box in regions.items():
    sem.d["regions"].append({"id": rid, "box": box})
    sem.node(rid, "region", ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2, 0.0))
  for a, c in [("west_approach", "west_gate"), ("west_gate", "road"), ("road", "north_lot"), ("road", "courtyard"),
               ("courtyard", "south_lot"), ("road", "east_gate"), ("east_gate", "east_yard"), ("road", "east_yard"),
               ("south_lot", "underpass"), ("underpass", "east_yard"), ("road", "south_lot")]:
    sem.edge(a, c, via="ground")
  for bd in sem.d["buildings"]:
    for dr in bd["doors"]:
      x, y = dr["pos"][:2]
      outside = next((r for r, bx in regions.items() if r not in ("road", "underpass") and bx[0] <= x <= bx[2]
                      and bx[1] - 1.5 <= y <= bx[3] + 1.5), "road")
      sem.edge(outside, bd["rooms"][0]["id"], via=dr["id"], kind=dr["kind"])

  # vehicle route graph (road centrelines; width = drivable width in metres)
  vn = {"mbt_west": (-64, 2), "west_gate": (-45, 0), "road_c": (-10, 0), "c_bay": (-10, -15), "road_e": (24, 0),
        "underpass_w": (24, -10.5), "underpass_e": (40.5, -10.5), "east_yard": (40.5, 12), "east_gate": (45, 0),
        "mbt_east": (56, 2), "north_lot_e": (30, 22), "berm_n": (-58, 9), "berm_s": (-58, -15)}
  sem.d["vehicle_graph"] = {"nodes": [{"id": k, "pos": [float(v[0]), float(v[1]), 0.0]} for k, v in vn.items()],
                            "edges": []}
  for a_, c_, wd in [("mbt_west", "west_gate", 8.0), ("west_gate", "road_c", 8.0), ("road_c", "road_e", 8.0),
                     ("road_e", "east_gate", 8.0), ("east_gate", "mbt_east", 8.0), ("road_c", "c_bay", 6.0),
                     ("road_e", "underpass_w", 6.0), ("underpass_w", "underpass_e", 5.2), ("underpass_e", "east_yard", 5.2),
                     ("road_e", "north_lot_e", 7.0), ("mbt_west", "berm_n", 8.0), ("mbt_west", "berm_s", 8.0)]:
    sem.d["vehicle_graph"]["edges"].append({"a": a_, "b": c_, "width": wd})

  sem.d["objectives"] = [
    {"id": "obj_alpha", "desc": "documents, building B floor 2, north room", "node": "B.F2.north"},
    {"id": "obj_bravo", "desc": "supply cache, warehouse C", "node": "C.F0.hall"},
    {"id": "obj_charlie", "desc": "overwatch position, tower T roof", "node": "T.roof"},
  ]
  for o in sem.d["objectives"]:
    n = next(n for n in sem.d["graph"]["nodes"] if n["id"] == o["node"])
    o["pos"] = n["pos"]
    b.add_site(o["id"], (n["pos"][0], n["pos"][1], n["pos"][2] + 0.03), (0.95, 0.85, 0.1, 0.7), size=0.5)

  b.write(out)
  sem_dir = MJCF_DIR / "data" if out.resolve().parent == (MJCF_DIR / "scenes").resolve() else out.parent   # previews stay out of the repo
  sem_path = sem_dir / f"{out.stem}_semantic.json"
  sem_path.parent.mkdir(parents=True, exist_ok=True)
  sem_path.write_text(json.dumps(sem.d, indent=1))
  return sem.d


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--seed", type=int, default=7)
  ap.add_argument("--out", default=str(MJCF_DIR / "scenes" / "ops_compound.xml"))
  a = ap.parse_args()
  d = generate(Path(a.out), a.seed)
  print(f"wrote {a.out}: {len(d['buildings'])} buildings, {len(d['pads'])} pads, "
        f"{len(d['graph']['nodes'])} graph nodes, {len(d['graph']['edges'])} edges")


if __name__ == "__main__":
  main()
