"""Procedural theater generator: large maps (default 2 km x 1.5 km) for company-scale battles (128 vs 128 infantry,
MBTs, drones) and for training tactics on many different maps.

Two stages:
  layout (generate_layout)  pure numpy, about a second per map: terrain, river, fords, team bases, villages and a
                            central town, road network with bridges, forests, hedgerows, hull-down berms,
                            objectives, and 4 m grids (height, slope, cover, infantry / vehicle traversability,
                            roads, water). This is all a tactical trainer needs, so it can generate thousands of maps.
  scene   (write_mjcf)      the MuJoCo world for the same layout: heightfield terrain, buildings from the Ops Compound
                            builder (enclosed switchback stairwells on the trained stair geometry, doors, windows,
                            roof pads), road surfaces, bridges, water, trees, hedgerows, berms, and team bases with
                            128 infantry spawns, MBT slots and drone pads per side.

Outputs for `--out sim/mjcf/scenes/theater_<seed>.xml`:
  theater_<seed>.xml, theater_<seed>.hfield.bin (terrain), theater_<seed>_semantic.json (everything named, with
  coordinates and graphs), theater_<seed>_grids.npz (the 4 m grids).

  python sim/mjcf/generate_theater.py --seed 3 [--infantry 128 --mbt 8 --drones 6] [--size X Y] [--layout-only]
"""

from __future__ import annotations

import argparse
import heapq
import json
import math
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_ops_compound import Semantic, _material, add_building, add_warehouse  # noqa: E402
from generate_scenes import ArenaBuilder, _fmt  # noqa: E402

MJCF_DIR = Path(__file__).resolve().parent
GRID_CELL = 4.0          # tactical grid resolution


@dataclass
class TheaterConfig:
  seed: int = 0
  size: tuple[float, float] = (2048.0, 1536.0)   # x (east), y (north), metres
  cell: float = 2.0                               # heightfield resolution
  relief: float = 38.0                            # rough peak-to-valley height
  villages: int = 8
  river: bool = True
  river_width: float = 20.0
  infantry_per_side: int = 128
  mbt_per_side: int = 8
  drones_per_side: int = 6
  forest_fraction: float = 0.16

  @classmethod
  def for_forces(cls, infantry_per_side: int = 128, mbt_per_side: int = 8, drones_per_side: int = 6,
                 seed: int = 0, **kw) -> "TheaterConfig":
    """Size the map from the order of battle (per side).

    frontage (north-south, y): room for every infantry section and tank platoon to manoeuvre side by side,
      ~7 m of front per rifleman (a 128-strong company group holds ~0.9 km) plus ~60 m per tank, + 250 m margins.
    depth (east-west, x): two bases (bases sit 70 m in from the edge) plus a no-man's land that grows with tank
      count (tank engagement standoff and room to bound) and with infantry (approach depth): 600 m + 3 m/rifleman
      + 80 m/tank.
    drones: each X2 needs ~0.12 km^2 of its own sky (80 m AGL camera footprint x revisit) - if the area is short
      both axes grow together.
    settlements: one town + a village per ~0.45 km^2; relief grows slowly with size; the heightfield cell goes
      from 2 m to 4 m beyond 3 km so the hfield stays < ~1.5 M cells.
    """
    inf, mbt, uav = max(int(infantry_per_side), 1), max(int(mbt_per_side), 0), max(int(drones_per_side), 0)
    frontage = float(np.clip(250 + 7.0 * inf + 60.0 * mbt, 800, 8000))
    fob = _fob_extent(inf, mbt, uav)
    depth = float(np.clip(2 * (70 + 2 * fob[0]) + 600 + 3.0 * inf + 80.0 * mbt, 1000, 12000))
    need = 0.12e6 * 2 * uav
    if frontage * depth < need:
      g = math.sqrt(need / (frontage * depth)); frontage *= g; depth *= g
    frontage, depth = (math.ceil(v / 64.0) * 64.0 for v in (frontage, depth))
    area_km2 = frontage * depth / 1e6
    kw.setdefault("villages", int(np.clip(round(area_km2 / 0.45) - 1, 2, 60)))
    kw.setdefault("relief", float(np.clip(24 + 8 * math.sqrt(area_km2), 24, 90)))
    kw.setdefault("cell", 2.0 if max(frontage, depth) <= 3000 else 4.0)
    return cls(seed=seed, size=(depth, frontage), infantry_per_side=inf, mbt_per_side=mbt, drones_per_side=uav, **kw)


INF_COLS, INF_PITCH = 16, 3.0          # infantry spawn grid inside a base
MBT_COLS, MBT_PITCH = 4, 12.0          # tank slots
PAD_COLS, PAD_PITCH = 6, 10.0          # drone pads


def _fob_extent(inf: int, mbt: int, uav: int) -> tuple[float, float]:
  """Half-extent (x, y) of a base that holds the side's spawns: drone pads, infantry block, tank park, containers."""
  inf_cols = INF_COLS if inf <= 256 else 2 * INF_COLS
  mbt_cols = MBT_COLS if mbt <= 16 else 2 * MBT_COLS
  depth = (15 + PAD_PITCH * math.ceil(uav / PAD_COLS) + 10 + INF_PITCH * math.ceil(inf / inf_cols) + 10
           + MBT_PITCH * math.ceil(mbt / mbt_cols) + 30)
  width = max(200.0, 40 + INF_PITCH * inf_cols + 30 + MBT_PITCH * mbt_cols)
  return width / 2, max(70.0, depth / 2)


@dataclass
class Layout:
  cfg: TheaterConfig
  height: np.ndarray                     # (ny, nx) metres, row = y (south -> north), col = x (west -> east)
  origin: tuple[float, float]            # world (x, y) of cell (0, 0)
  river: dict | None = None
  fobs: list = field(default_factory=list)
  settlements: list = field(default_factory=list)
  roads: list = field(default_factory=list)
  trees: np.ndarray | None = None        # (n, 4): x, y, trunk radius, height
  hedgerows: list = field(default_factory=list)
  berms: list = field(default_factory=list)
  objectives: list = field(default_factory=list)
  vehicle_graph: dict = field(default_factory=dict)
  forest_mask: np.ndarray | None = None
  water_mask: np.ndarray | None = None
  road_mask: np.ndarray | None = None

  # ---------------------------------------------------------------- coordinate helpers
  def ij(self, x, y):
    c = self.cfg.cell
    return (np.asarray(y) - self.origin[1]) / c, (np.asarray(x) - self.origin[0]) / c

  def h(self, x, y):
    """Bilinear terrain height at world (x, y)."""
    i, j = self.ij(x, y)
    return ndimage.map_coordinates(self.height, [np.atleast_1d(i), np.atleast_1d(j)], order=1, mode="nearest")

  def xy_grid(self):
    ny, nx = self.height.shape; c = self.cfg.cell
    return np.meshgrid(self.origin[0] + np.arange(nx) * c, self.origin[1] + np.arange(ny) * c)


# ==================================================================================================== terrain
def _noise(rng, shape, scale_cells):
  gy, gx = int(shape[0] / scale_cells) + 4, int(shape[1] / scale_cells) + 4
  g = rng.standard_normal((gy, gx))
  z = ndimage.zoom(g, scale_cells, order=3, mode="reflect")
  oy, ox = rng.integers(0, max(1, z.shape[0] - shape[0])), rng.integers(0, max(1, z.shape[1] - shape[1]))
  return z[oy:oy + shape[0], ox:ox + shape[1]]


def _fbm(rng, shape, base_cells, octaves=5, ridged=False):
  out = np.zeros(shape); amp = 1.0; total = 0.0; s = base_cells
  for _ in range(octaves):
    n = _noise(rng, shape, max(s, 2.0))
    if ridged:
      n = 1.0 - np.abs(n)
    out += amp * n; total += amp; amp *= 0.5; s /= 2.0
  return out / total


def _blend_flat(H, mask_w, h):
  """H <- H * (1 - w) + h * w for a weight field w in [0, 1]."""
  return H * (1 - mask_w) + h * mask_w


def _rect_weight(X, Y, x0, y0, x1, y1, blend):
  dx = np.maximum(np.maximum(x0 - X, X - x1), 0); dy = np.maximum(np.maximum(y0 - Y, Y - y1), 0)
  return np.clip(1 - np.hypot(dx, dy) / blend, 0, 1)


def _disc_weight(X, Y, cx, cy, r, blend):
  return np.clip(1 - np.maximum(np.hypot(X - cx, Y - cy) - r, 0) / blend, 0, 1)


# ==================================================================================================== layout
def generate_layout(cfg: TheaterConfig) -> Layout:
  rng = np.random.default_rng(cfg.seed)
  W, Hm = cfg.size; c = cfg.cell
  nx, ny = int(W / c) + 1, int(Hm / c) + 1
  base = _fbm(rng, (ny, nx), 400 / c, 5)
  ridges = _fbm(rng, (ny, nx), 600 / c, 3, ridged=True)
  H = base * 0.65 + (ridges - ridges.mean()) * 0.8
  H = (H - H.min()) / (H.max() - H.min()) * cfg.relief
  lay = Layout(cfg, H, (-W / 2, -Hm / 2))
  X, Y = lay.xy_grid()

  # ---- river: meanders north -> south through the middle third
  if cfg.river:
    xc = rng.uniform(-0.15, 0.15) * W
    a1, a2 = rng.uniform(60, 140), rng.uniform(15, 40)
    l1, l2 = rng.uniform(700, 1100), rng.uniform(180, 320)
    p1, p2 = rng.uniform(0, 2 * np.pi, 2)
    xr = lambda y: xc + a1 * np.sin(2 * np.pi * y / l1 + p1) + a2 * np.sin(2 * np.pi * y / l2 + p2)  # noqa: E731
    ys = np.arange(-Hm / 2, Hm / 2 + 1, 10.0)
    dxr = np.gradient(xr(ys), ys)
    d_r = np.abs(X - xr(Y)) / np.sqrt(1 + np.interp(Y, ys, dxr) ** 2)     # distance to the centreline (approx.)
    band = d_r < 60
    row_min = np.where(band, H, np.inf).min(axis=1)
    bed = ndimage.uniform_filter1d(row_min, 25) - 3.2
    bed = np.minimum.accumulate(bed[::-1])[::-1]                            # never flows uphill (south = downstream)
    water = bed + 1.9
    fords = sorted(rng.choice(np.arange(int(0.15 * ny), int(0.85 * ny)), 2, replace=False).tolist())
    bed_eff = bed.copy()
    for f in fords:
      lo, hi = max(0, f - 6), min(ny, f + 7)
      bed_eff[lo:hi] = water[lo:hi] - 0.45                                  # shallow ford: wadeable, drivable
    w2 = cfg.river_width / 2
    carved = bed_eff[:, None] + np.maximum(d_r - w2, 0) * 0.45
    H = np.minimum(H, carved)
    lay.height = H
    lay.water_mask = d_r < w2 + 1.0
    lay.river = {"centerline": [[float(xr(y)), float(y)] for y in ys], "width": cfg.river_width,
                 "water_z": [float(np.interp(y, Y[:, 0], water)) for y in ys],
                 "fords": [{"id": f"ford_{k}", "pos": [float(xr(Y[f, 0])), float(Y[f, 0]), float(water[f] - 0.45)],
                            "depth": 0.45} for k, f in enumerate(fords)],
                 "_xr": xr, "_dr": d_r}
  else:
    lay.water_mask = np.zeros_like(H, bool)

  # ---- team bases on the west / east edges, on the flattest rows near the middle
  rx, ry = _fob_extent(cfg.infantry_per_side, cfg.mbt_per_side, cfg.drones_per_side)
  inf_cols = INF_COLS if cfg.infantry_per_side <= 256 else 2 * INF_COLS
  mbt_cols = MBT_COLS if cfg.mbt_per_side <= 16 else 2 * MBT_COLS
  for team, xb, gate_dir in (("blue", -W / 2 + 70 + rx, 1.0), ("red", W / 2 - 70 - rx, -1.0)):
    cand = np.linspace(-max(Hm / 2 - ry - 60, 0) * 0.5, max(Hm / 2 - ry - 60, 0) * 0.5, 9)
    score = [np.std(lay.h(np.full(20, xb) + rng.uniform(-rx, rx, 20), np.full(20, y) + rng.uniform(-ry, ry, 20)))
             for y in cand]
    yb = float(cand[int(np.argmin(score))])
    hb = float(np.median(lay.h(np.linspace(xb - rx, xb + rx, 20), np.full(20, yb))))
    wgt = _rect_weight(X, Y, xb - rx, yb - ry, xb + rx, yb + ry, 40)
    lay.height = H = _blend_flat(H, wgt, hb)
    fob = {"id": f"fob_{team}", "team": team, "rect": [xb - rx, yb - ry, xb + rx, yb + ry], "z": hb,
           "gate": [xb + gate_dir * rx, yb, hb], "facing": [gate_dir, 0.0, 0.0]}
    # Stage ALL forces right inside the main gate (gx, yb), centered on the gate axis so every unit rolls straight out!
    gx = xb + gate_dir * rx
    # 1. Infantry: 8-man tactical squad blocks (2 cols x 4 rows per squad) right behind the gate
    inf_spawns: list[list[float]] = []
    sq_size = 8
    n_sq = max(1, math.ceil(cfg.infantry_per_side / sq_size))
    sq_per_row = min(n_sq, max(2, int((2.0 * ry - 20.0) // 11.0)))
    for k in range(cfg.infantry_per_side):
      sq = k // sq_size
      mi = k % sq_size
      sq_r = sq // sq_per_row          # depth back from gate
      sq_c = sq % sq_per_row           # lateral column centered on yb
      cols_in_this_row = min(sq_per_row, n_sq - sq_r * sq_per_row)
      sq_y_center = yb + (sq_c - 0.5 * (cols_in_this_row - 1)) * 10.5
      sq_x_front = gx - gate_dir * (10.0 + sq_r * 7.5)
      local_row = mi // 4              # 2 ranks deep (2.2 m apart)
      local_col = mi % 4               # 4 abreast (2.0 m apart)
      px = sq_x_front - gate_dir * (local_row * 2.2)
      py = sq_y_center + (local_col - 1.5) * 2.0
      inf_spawns.append([float(px), float(py), hb])
    fob["spawns_infantry"] = inf_spawns

    # 2. UMBT armor: staged directly behind the infantry staging yard, centered on the gate axis
    inf_depth = 10.0 + math.ceil(n_sq / max(1, sq_per_row)) * 7.5 + 8.0
    mbt_per_row = min(max(1, cfg.mbt_per_side), 4)
    mbt_spawns: list[list[float]] = []
    for k in range(cfg.mbt_per_side):
      mr = k // mbt_per_row
      mc = k % mbt_per_row
      cols_r = min(mbt_per_row, cfg.mbt_per_side - mr * mbt_per_row)
      mx = gx - gate_dir * (inf_depth + mr * 12.5)
      my = yb + (mc - 0.5 * (cols_r - 1)) * 9.5
      mbt_spawns.append([float(mx), float(my), hb, 0.0 if team == "blue" else math.pi])
    fob["spawns_mbt"] = mbt_spawns

    # 3. ISR Drone pads: neatly centered behind the armor park
    mbt_depth = inf_depth + math.ceil(max(1, cfg.mbt_per_side) / max(1, mbt_per_row)) * 12.5 + 6.0
    pad_per_row = min(max(1, cfg.drones_per_side), 6)
    drone_pads: list[list[float]] = []
    for k in range(cfg.drones_per_side):
      pr = k // pad_per_row
      pc = k % pad_per_row
      cols_r = min(pad_per_row, cfg.drones_per_side - pr * pad_per_row)
      dx = gx - gate_dir * (mbt_depth + pr * 7.0)
      dy = yb + (pc - 0.5 * (cols_r - 1)) * 7.0
      drone_pads.append([float(dx), float(dy), hb])
    fob["drone_pads"] = drone_pads
    lay.fobs.append(fob)

  # ---- settlements: a central town plus villages (Poisson-disc), away from the river, bases and each other
  small = W * Hm < 2.0e6                          # skirmish maps: smaller towns, tighter spacing
  gate_x = min(abs(f["gate"][0]) for f in lay.fobs)
  band = min(160.0, 0.2 * gate_x)                 # open ground in front of each base
  spacing = min(160.0, 0.1 * W)

  def ok_site(x, y, r):
    if lay.river is not None and np.min(np.abs(x - lay.river["_xr"](np.array([y - r, y, y + r])))) < r + 45:
      return False
    for s in lay.settlements:
      if math.hypot(x - s["center"][0], y - s["center"][1]) < s["radius"] + r + spacing:
        return False
    return abs(x) < gate_x - band - r and abs(y) < Hm / 2 - r - 60

  sites = []
  for attempt in range(4000):
    town = not sites
    r = (65.0 if small else 95.0) if town else rng.uniform(*((40, 55) if small else (55, 75)))
    relax = attempt > 800                                   # no room by the river: put the town anywhere mid-map
    if town:
      x, y = rng.uniform(-0.12, 0.12) * W, rng.uniform(-0.15, 0.15) * Hm
      if relax:
        x, y = rng.uniform(-gate_x, gate_x), rng.uniform(-0.35, 0.35) * Hm
      elif lay.river is not None:   # the town sits next to the river, on the side with more room
        xr0 = float(lay.river["_xr"](np.array([y]))[0]); x = xr0 + math.copysign(r + 60, -xr0 if abs(xr0) > 30 else rng.choice([-1, 1]))
    else:
      x, y = rng.uniform(-W / 2, W / 2), rng.uniform(-Hm / 2, Hm / 2)
    if not ok_site(x, y, r):
      continue
    hs = lay.h(x + rng.uniform(-r, r, 30), y + rng.uniform(-r, r, 30))
    if np.std(hs) > (4.0 if town else 3.0) * (1.5 if relax else 1.0):
      continue
    hz = float(np.median(hs))
    lay.height = H = _blend_flat(H, _disc_weight(X, Y, x, y, r, 45), hz)
    s = {"id": "town" if town else f"village_{len(sites)}", "kind": "town" if town else "village",
         "center": [float(x), float(y), hz], "radius": r, "buildings": []}
    lay.settlements.append(s); sites.append(s)
    if len(sites) >= cfg.villages + 1:
      break
  for s in lay.settlements:
    _plan_settlement(s, rng)

  # ---- roads: MST + loops over settlements (building areas) ONLY — no paved roads extending into/out of the FOB bases!
  nodes = [(s["id"], s["center"][:2]) for s in lay.settlements]
  pts = np.array([p for _, p in nodes]) if nodes else np.zeros((0, 2)); n = len(nodes)
  D = np.linalg.norm(pts[:, None] - pts[None], axis=2) if n > 0 else np.zeros((0, 0))
  in_tree, edges = ({0} if n > 0 else set()), []
  while len(in_tree) < n:
    best = min(((D[a, b], a, b) for a in in_tree for b in range(n) if b not in in_tree))
    edges.append((best[1], best[2])); in_tree.add(best[2])
  for a in range(n):                                   # loops: each node to its second-nearest, if not linked
    order = np.argsort(D[a])
    for b in order[2:3]:
      if (a, b) not in edges and (b, a) not in edges and D[a, b] < 900:
        edges.append((a, int(b)))
  coarse = 8.0
  step = int(coarse / c)
  Hc = H[::step, ::step]
  water_c = lay.water_mask[::step, ::step] if lay.water_mask is not None else np.zeros_like(Hc, bool)
  for ea, eb in edges:
    path = _astar(Hc, water_c, lay.ij(*pts[ea]), lay.ij(*pts[eb]), step)
    if path is None:
      continue
    xy = np.array([[lay.origin[0] + j * c, lay.origin[1] + i * c] for i, j in path])
    xy = _chaikin(_rdp(xy, 6.0), 2)
    road = _grade_road(lay, xy, nodes[ea][0], nodes[eb][0], width=8.0 if "fob" in nodes[ea][0] + nodes[eb][0]
                       or "town" in nodes[ea][0] + nodes[eb][0] else 6.0)
    lay.roads.append(road)
  H = lay.height
  lay.road_mask = np.zeros_like(H, bool)
  for road in lay.roads:
    _carve_road(lay, road)
  H = lay.height
  lay.vehicle_graph = {"nodes": [{"id": nid, "pos": [float(p[0]), float(p[1]), float(lay.h(*p)[0])]} for nid, p in nodes],
                       "edges": [{"a": r["a"], "b": r["b"], "length": r["length"], "width": r["width"],
                                  "bridges": len(r["bridges"])} for r in lay.roads]}

  # ---- forests (noise patches) and scattered trees; nothing on roads, water, bases or settlements
  fn = _fbm(rng, H.shape, 180 / c, 3)
  keep_out = ndimage.binary_dilation(lay.road_mask | lay.water_mask, iterations=int(10 / c))
  for s in lay.settlements:
    keep_out |= np.hypot(X - s["center"][0], Y - s["center"][1]) < s["radius"] + 12
  for f in lay.fobs:
    keep_out |= _rect_weight(X, Y, *f["rect"], 30) > 0
  thr = np.quantile(fn[~keep_out], 1 - cfg.forest_fraction) if (~keep_out).any() else 1e9
  lay.forest_mask = (fn > thr) & ~keep_out
  gx, gy = np.meshgrid(np.arange(-W / 2 + 5, W / 2 - 5, 9.0), np.arange(-Hm / 2 + 5, Hm / 2 - 5, 9.0))
  tx = gx.ravel() + rng.uniform(-3.5, 3.5, gx.size); ty = gy.ravel() + rng.uniform(-3.5, 3.5, gx.size)
  ti, tj = lay.ij(tx, ty); ti = np.clip(np.round(ti).astype(int), 0, H.shape[0] - 1); tj = np.clip(np.round(tj).astype(int), 0, H.shape[1] - 1)
  in_forest = lay.forest_mask[ti, tj]
  pick = (in_forest & (rng.random(tx.size) < 0.7)) | (~keep_out[ti, tj] & ~in_forest & (rng.random(tx.size) < 0.012))
  lay.trees = np.stack([tx[pick], ty[pick], rng.uniform(0.15, 0.3, pick.sum()), rng.uniform(7, 14, pick.sum())], 1)

  # ---- hedgerows (field boundaries near settlements) and hull-down berms in front of each base
  for s in lay.settlements:
    for _ in range(rng.integers(1, 4)):
      ang = rng.uniform(0, 2 * np.pi); r0 = s["radius"] + rng.uniform(30, 90)
      cx, cy = s["center"][0] + r0 * math.cos(ang), s["center"][1] + r0 * math.sin(ang)
      yaw = ang + math.pi / 2 + rng.uniform(-0.3, 0.3); L = rng.uniform(40, 120)
      p0 = (cx - L / 2 * math.cos(yaw), cy - L / 2 * math.sin(yaw)); p1 = (cx + L / 2 * math.cos(yaw), cy + L / 2 * math.sin(yaw))
      if abs(p0[0]) < W / 2 - 20 and abs(p1[0]) < W / 2 - 20 and abs(p0[1]) < Hm / 2 - 20 and abs(p1[1]) < Hm / 2 - 20:
        lay.hedgerows.append({"p0": list(p0), "p1": list(p1), "height": 1.7, "thickness": 1.2})
  for f in lay.fobs:
    gx_, gy_ = f["gate"][:2]; d = f["facing"][0]
    for k, off in enumerate((-90, -45, 45, 90)):
      bx, by = gx_ + d * rng.uniform(140, 220), gy_ + off + rng.uniform(-15, 15)
      lay.berms.append({"id": f"berm_{f['team']}_{k}", "pos": [float(bx), float(by), float(lay.h(bx, by)[0])],
                        "facing": [d, 0.0, 0.0]})

  # ---- objectives: the town, every village, every bridge, and the highest hill away from the bases
  for s in lay.settlements:
    lay.objectives.append({"id": f"obj_{s['id']}", "kind": "control_point", "pos": s["center"],
                           "value": 3 if s["kind"] == "town" else 1})
  for r in lay.roads:
    for k, b in enumerate(r["bridges"]):
      lay.objectives.append({"id": f"obj_bridge_{r['a']}_{r['b']}_{k}", "kind": "bridge", "pos": b["mid"], "value": 2})
  far = np.ones_like(H, bool)
  for f in lay.fobs:
    far &= np.hypot(X - f["gate"][0], Y - f["gate"][1]) > 400
  ih, jh = np.unravel_index(np.argmax(np.where(far, H, -1e9)), H.shape)
  lay.objectives.append({"id": "obj_hill", "kind": "observation_post",
                         "pos": [float(X[ih, jh]), float(Y[ih, jh]), float(H[ih, jh])], "value": 2})
  return lay


def _plan_settlement(s, rng):
  """Street plan: a main street (x) and a cross street (y) through the centre, lots along both, a door to the street."""
  cx, cy, _ = s["center"]; r = s["radius"]; town = s["kind"] == "town"
  lots = []
  for along in np.arange(-r + 14, r - 14, 17.0):
    for side in (-1, 1):
      lots.append(("x", along, side)); lots.append(("y", along, side))
  rng.shuffle(lots)
  placed = []
  n_target = rng.integers(10, 15) if town else rng.integers(4, 8)
  for axis, along, side in lots:
    if len(placed) >= n_target:
      break
    big = town and rng.random() < 0.12
    w, d = (rng.uniform(16, 20), rng.uniform(12, 14)) if big else (rng.uniform(8, 13), rng.uniform(7, 10))
    if axis == "x":
      x0 = cx + along - w / 2; y0 = cy + side * 7.5 + (0 if side > 0 else -d); door = "south" if side > 0 else "north"
    else:
      y0 = cy + along - d / 2; x0 = cx + side * 7.5 + (0 if side > 0 else -w); door = "west" if side > 0 else "east"
    box = (x0 - 1.5, y0 - 1.5, x0 + w + 1.5, y0 + d + 1.5)
    if math.hypot(max(abs(box[0] - cx), abs(box[2] - cx)), max(abs(box[1] - cy), abs(box[3] - cy))) > r:
      continue
    if any(not (box[2] < q[0] or box[0] > q[2] or box[3] < q[1] or box[1] > q[3]) for q in placed):
      continue
    if abs((x0 + w / 2) - cx) < 8 and abs((y0 + d / 2) - cy) < 8:
      continue
    placed.append(box)
    floors = int(rng.choice([1, 2, 2, 3, 3, 4] if town else [1, 1, 2, 2, 3]))
    s["buildings"].append({"id": f"{s['id']}_b{len(s['buildings'])}", "kind": "warehouse" if big else "house",
                           "x0": float(x0), "y0": float(y0), "w": float(w), "d": float(d), "floors": floors,
                           "door_side": door})


def _astar(Hc, water, start_ij, goal_ij, step):
  ny, nx = Hc.shape
  s = (int(round(start_ij[0] / step)), int(round(start_ij[1] / step))); g = (int(round(goal_ij[0] / step)), int(round(goal_ij[1] / step)))
  s = (min(max(s[0], 0), ny - 1), min(max(s[1], 0), nx - 1)); g = (min(max(g[0], 0), ny - 1), min(max(g[1], 0), nx - 1))
  cell = 8.0
  openq = [(0.0, s)]; came = {s: None}; cost = {s: 0.0}
  nbr = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
  while openq:
    _, cur = heapq.heappop(openq)
    if cur == g:
      break
    for di, dj in nbr:
      nb = (cur[0] + di, cur[1] + dj)
      if not (0 <= nb[0] < ny and 0 <= nb[1] < nx):
        continue
      dist = cell * math.hypot(di, dj); grade = abs(Hc[nb] - Hc[cur]) / dist
      w = dist * (1 + 60 * grade ** 2) * (6.0 if water[nb] else 1.0)
      nc = cost[cur] + w
      if nc < cost.get(nb, 1e18):
        cost[nb] = nc; came[nb] = cur
        heapq.heappush(openq, (nc + cell * math.hypot(g[0] - nb[0], g[1] - nb[1]), nb))
  if g not in came:
    return None
  out = []; cur = g
  while cur is not None:
    out.append((cur[0] * step, cur[1] * step)); cur = came[cur]
  return out[::-1]


def _rdp(P, eps):
  if len(P) < 3:
    return P
  a, b = P[0], P[-1]; ab = b - a; L = np.linalg.norm(ab) + 1e-9
  d = np.abs(np.cross(ab, P - a)) / L; k = int(np.argmax(d))
  if d[k] > eps:
    return np.vstack([_rdp(P[:k + 1], eps)[:-1], _rdp(P[k:], eps)])
  return np.vstack([a, b])


def _chaikin(P, it):
  for _ in range(it):
    Q = [P[0]]
    for a, b in zip(P[:-1], P[1:]):
      Q += [0.75 * a + 0.25 * b, 0.25 * a + 0.75 * b]
    Q.append(P[-1]); P = np.array(Q)
  return P


def _grade_road(lay: Layout, xy, a, b, width):
  """Resample every 5 m, take the terrain profile, smooth it and limit the grade to 10 %; bridges over the river."""
  seg = np.linalg.norm(np.diff(xy, axis=0), axis=1); s = np.concatenate([[0], np.cumsum(seg)]); L = s[-1]
  ss = np.linspace(0, L, max(2, int(L / 5.0) + 1))
  px, py = np.interp(ss, s, xy[:, 0]), np.interp(ss, s, xy[:, 1])
  z = lay.h(px, py)
  in_river = np.zeros(len(ss), bool)
  if lay.river is not None:
    in_river = np.abs(px - lay.river["_xr"](py)) < lay.cfg.river_width / 2 + 6
  zs = z.copy()
  if in_river.any():   # bridge decks run level between the banks
    zs[in_river] = np.nan
    idx = np.arange(len(zs)); good = ~np.isnan(zs)
    zs = np.interp(idx, idx[good], zs[good])
  zs = ndimage.uniform_filter1d(zs, 7, mode="nearest")
  for _ in range(3):   # grade limit (forward and backward passes)
    for k in range(1, len(zs)):
      zs[k] = np.clip(zs[k], zs[k - 1] - 0.5, zs[k - 1] + 0.5)
    for k in range(len(zs) - 2, -1, -1):
      zs[k] = np.clip(zs[k], zs[k + 1] - 0.5, zs[k + 1] + 0.5)
  bridges = []
  k = 0
  while k < len(ss):
    if in_river[k]:
      k1 = k
      while k1 + 1 < len(ss) and in_river[k1 + 1]:
        k1 += 1
      lo, hi = max(k - 1, 0), min(k1 + 1, len(ss) - 1)
      deck = float(max(zs[lo], zs[hi]) + 0.3); zs[lo:hi + 1] = deck
      bridges.append({"start": [float(px[lo]), float(py[lo]), deck], "end": [float(px[hi]), float(py[hi]), deck],
                      "mid": [float(px[(lo + hi) // 2]), float(py[(lo + hi) // 2]), deck], "k": [int(lo), int(hi)]})
      k = k1 + 1
    else:
      k += 1
  return {"a": a, "b": b, "width": width, "length": float(L), "points": np.stack([px, py, zs], 1),
          "bridged": in_river, "bridges": bridges}


def _carve_road(lay: Layout, road):
  """Cut / fill the terrain to the road profile over its width plus a 6 m shoulder (not under bridges)."""
  c = lay.cfg.cell; H = lay.height; pts = road["points"]; half = road["width"] / 2; reach = half + 6.0
  R = int(math.ceil(reach / c)) + 1
  for k, (x, y, z) in enumerate(pts):
    if road["bridged"][k]:
      continue
    i0, j0 = lay.ij(x, y); i0, j0 = int(round(float(i0))), int(round(float(j0)))
    ia, ib, ja, jb = max(i0 - R, 0), min(i0 + R + 1, H.shape[0]), max(j0 - R, 0), min(j0 + R + 1, H.shape[1])
    if ia >= ib or ja >= jb:
      continue
    yy = lay.origin[1] + np.arange(ia, ib) * c; xx = lay.origin[0] + np.arange(ja, jb) * c
    XX, YY = np.meshgrid(xx, yy); dd = np.hypot(XX - x, YY - y)
    wgt = np.clip((reach - dd) / (reach - half), 0, 1)
    sub = H[ia:ib, ja:jb]; H[ia:ib, ja:jb] = sub * (1 - wgt) + (z - 0.06) * wgt
    lay.road_mask[ia:ib, ja:jb] |= dd < half + 1


# ==================================================================================================== grids + json
def tactical_grids(lay: Layout) -> dict:
  """4 m grids for a tactical trainer: height, slope (deg), cover class, traversability, roads, water."""
  k = int(GRID_CELL / lay.cfg.cell)
  Hc = lay.height[::k, ::k]
  gy, gx = np.gradient(Hc, GRID_CELL)
  slope = np.degrees(np.arctan(np.hypot(gx, gy)))
  cover = np.zeros(Hc.shape, np.uint8)                       # 0 open, 1 hedgerow / berm, 2 forest, 3 building
  cover[lay.forest_mask[::k, ::k]] = 2
  ox, oy = lay.origin
  def mark_seg(p0, p1, val):
    n = int(np.hypot(p1[0] - p0[0], p1[1] - p0[1]) / 2) + 2
    for t in np.linspace(0, 1, n):
      x, y = p0[0] + (p1[0] - p0[0]) * t, p0[1] + (p1[1] - p0[1]) * t
      i, j = int((y - oy) / GRID_CELL), int((x - ox) / GRID_CELL)
      if 0 <= i < cover.shape[0] and 0 <= j < cover.shape[1]:
        cover[i, j] = max(cover[i, j], val)
  for hr in lay.hedgerows:
    mark_seg(hr["p0"], hr["p1"], 1)
  for s in lay.settlements:
    for b in s["buildings"]:
      i0, i1 = int((b["y0"] - oy) / GRID_CELL), int((b["y0"] + b["d"] - oy) / GRID_CELL) + 1
      j0, j1 = int((b["x0"] - ox) / GRID_CELL), int((b["x0"] + b["w"] - ox) / GRID_CELL) + 1
      cover[i0:i1, j0:j1] = 3
  water = lay.water_mask[::k, ::k].copy()
  fords = np.zeros_like(water)
  if lay.river is not None:
    for f in lay.river["fords"]:
      i, j = int((f["pos"][1] - oy) / GRID_CELL), int((f["pos"][0] - ox) / GRID_CELL)
      fords[max(i - 3, 0):i + 4, max(j - 8, 0):j + 9] = True
  road = lay.road_mask[::k, ::k]
  infantry = (slope < 35) & (cover != 3) & (~water | fords | road)
  vehicle = (slope < 22) & (cover < 2) & (~water | fords | road)
  return {"cell": GRID_CELL, "origin": np.array([ox, oy]), "height": Hc.astype(np.float32),
          "slope_deg": slope.astype(np.float32), "cover": cover, "infantry_ok": infantry, "vehicle_ok": vehicle,
          "road": road, "water": water}


def layout_json(lay: Layout, hfield_file: str | None, buildings_sem: dict | None) -> dict:
  cfg = lay.cfg
  river = None if lay.river is None else {k: v for k, v in lay.river.items() if not k.startswith("_")}
  return {
    "name": f"theater_{cfg.seed}", "seed": cfg.seed, "units": "m", "frame": "x east, y north, z up",
    "size": list(cfg.size),
    "terrain": {"hfield": hfield_file, "origin": list(lay.origin), "cell": cfg.cell, "shape": list(lay.height.shape),
                "z_min": float(lay.height.min()), "z_max": float(lay.height.max())},
    "river": river, "fobs": lay.fobs,
    "settlements": [{k: v for k, v in s.items()} for s in lay.settlements],
    "roads": [{"a": r["a"], "b": r["b"], "width": r["width"], "length": r["length"],
               "points": np.round(r["points"], 2).tolist(), "bridges": [{k: v for k, v in b.items() if k != "k"}
                                                                       for b in r["bridges"]]} for r in lay.roads],
    "vehicle_graph": lay.vehicle_graph, "hedgerows": lay.hedgerows, "berms": lay.berms, "objectives": lay.objectives,
    "trees": int(len(lay.trees)), "forest_fraction": float(lay.forest_mask.mean()),
    "buildings_semantic": buildings_sem,
  }


# ==================================================================================================== MuJoCo scene
def write_mjcf(lay: Layout, out: Path) -> dict:
  cfg = lay.cfg; H = lay.height
  b = ArenaBuilder(out.stem, cfg.seed)
  sem = Semantic(cfg.seed); sem.d["name"] = out.stem
  for name, rgba in {"mat_pad": (0.95, 0.55, 0.12, 1), "mat_road": (0.18, 0.185, 0.195, 1), "mat_earth": (0.45, 0.40, 0.30, 1),
                     "mat_shoulder": (0.34, 0.32, 0.25, 1), "mat_fob_tarmac": (0.26, 0.265, 0.27, 1),
                     "mat_fob_pad": (0.34, 0.345, 0.35, 1),
                     "mat_water": (0.16, 0.30, 0.38, 0.75), "mat_bark": (0.30, 0.24, 0.18, 1),
                     "mat_leaf": (0.20, 0.32, 0.16, 1), "mat_leaf2": (0.26, 0.36, 0.18, 1), "mat_hedge": (0.22, 0.33, 0.17, 1),
                     "mat_hesco": (0.55, 0.50, 0.38, 1), "mat_vehicle": (0.30, 0.33, 0.27, 1)}.items():
    _material(b, name, rgba)
  ET.SubElement(b.asset, "texture", name="tex_asphalt", type="2d", builtin="flat", rgb1="0.175 0.18 0.19",
                rgb2="0.155 0.16 0.17", mark="random", markrgb="0.26 0.265 0.27", random="0.08", width="256", height="256")
  ET.SubElement(b.asset, "material", name="mat_asphalt", texture="tex_asphalt", texrepeat="1 1",
                specular="0.12", shininess="0.15", reflectance="0.0")
  ET.SubElement(b.asset, "texture", name="tex_theater", type="2d", builtin="checker", rgb1="0.40 0.42 0.30",
                rgb2="0.37 0.39 0.28", width="512", height="512")
  ET.SubElement(b.asset, "material", name="mat_theater", texture="tex_theater", texrepeat="300 220", reflectance="0.0")
  # heightfield: MuJoCo binary format (int32 nrow, int32 ncol, float32 data), rows from -y to +y
  zmin, zmax = float(H.min()), float(H.max())
  hf = out.with_suffix(".hfield.bin")
  with open(hf, "wb") as f:
    np.array(H.shape, np.int32).tofile(f); H.astype(np.float32).tofile(f)
  W, Hm = cfg.size
  ET.SubElement(b.asset, "hfield", name="terrain", file=hf.name, size=_fmt((W / 2, Hm / 2, max(zmax - zmin, 1.0), 2.0)))
  ET.SubElement(b.worldbody, "geom", name="terrain", type="hfield", hfield="terrain", pos=_fmt((0, 0, zmin)),
                material="mat_theater", friction="0.9 0.005 0.0001")
  b.add_lighting(max(W, Hm))
  vis = b.root.find("visual")
  if vis is not None:
    q = vis.find("quality") if vis.find("quality") is not None else ET.SubElement(vis, "quality")
    q.set("shadowsize", "8192")
    mp = vis.find("map") if vis.find("map") is not None else ET.SubElement(vis, "map")
    mp.set("zfar", "60"); mp.set("znear", "0.0005")

  # High-quality seamless mitered highway meshes (asphalt + sloped gravel shoulders + white edge & dashed yellow center lines)
  def _write_ribbon_obj(obj_path: Path, quads: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]]) -> bool:
    if not quads:
      return False
    lines = ["# Seamless highway ribbon mesh"]
    v_idx = 1
    for p00, p10, p11, p01, u0, u1 in quads:
      # Guarantee upward (+Z) face normal so OpenGL backface culling NEVER hides the road!
      if float(np.cross(p10 - p00, p11 - p00)[2]) < 0.0:
        p00, p10, p11, p01 = p10, p00, p01, p11
      lines.append(f"v {p00[0]:.3f} {p00[1]:.3f} {p00[2]:.3f}")
      lines.append(f"v {p10[0]:.3f} {p10[1]:.3f} {p10[2]:.3f}")
      lines.append(f"v {p11[0]:.3f} {p11[1]:.3f} {p11[2]:.3f}")
      lines.append(f"v {p01[0]:.3f} {p01[1]:.3f} {p01[2]:.3f}")
      lines.append(f"vt 0.000 {u0:.3f}")
      lines.append(f"vt 1.000 {u0:.3f}")
      lines.append(f"vt 1.000 {u1:.3f}")
      lines.append(f"vt 0.000 {u1:.3f}")
      lines.append(f"f {v_idx}/{v_idx} {v_idx+1}/{v_idx+1} {v_idx+2}/{v_idx+2}")
      lines.append(f"f {v_idx}/{v_idx} {v_idx+2}/{v_idx+2} {v_idx+3}/{v_idx+3}")
      v_idx += 4
    obj_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return True

  asphalt_quads: list = []
  shoulder_quads: list = []
  white_quads: list = []
  yellow_quads: list = []

  for ri, r in enumerate(lay.roads):
    P = np.asarray(r["points"], dtype=np.float64)
    if len(P) < 2:
      continue
    half_w = float(r["width"]) * 0.5
    sh_w = half_w + 1.6
    # Smooth per-vertex tangent & lateral normal for seamless mitered curves (zero boxy corners!)
    K = len(P)
    tang = np.zeros((K, 2), dtype=np.float64)
    for k in range(K):
      dv = P[min(k + 1, K - 1), :2] - P[max(k - 1, 0), :2]
      nrm = float(np.hypot(dv[0], dv[1]))
      tang[k] = dv / nrm if nrm > 1e-6 else np.array([1.0, 0.0])
    lat = np.stack([-tang[:, 1], tang[:, 0]], axis=-1)

    # Smooth surface z across center + left/right shoulders so road NEVER Z-fights or steps
    z_top = np.zeros(K, dtype=np.float64)
    z_out_l = np.zeros(K, dtype=np.float64)
    z_out_r = np.zeros(K, dtype=np.float64)
    for k in range(K):
      if r["bridged"][k]:
        z_top[k] = float(P[k, 2]) + 0.06
        z_out_l[k] = z_top[k] - 0.10
        z_out_r[k] = z_top[k] - 0.10
      else:
        xs = np.array([P[k, 0], P[k, 0] + lat[k, 0] * half_w, P[k, 0] - lat[k, 0] * half_w,
                       P[k, 0] + lat[k, 0] * sh_w, P[k, 0] - lat[k, 0] * sh_w])
        ys = np.array([P[k, 1], P[k, 1] + lat[k, 1] * half_w, P[k, 1] - lat[k, 1] * half_w,
                       P[k, 1] + lat[k, 1] * sh_w, P[k, 1] - lat[k, 1] * sh_w])
        hs = lay.h(xs, ys)
        z_top[k] = max(float(P[k, 2]), float(np.max(hs[:3]))) + 0.10
        z_out_l[k] = float(hs[3]) - 0.25
        z_out_r[k] = float(hs[4]) - 0.25
    # Gentle 3-point smoothing on non-bridged z_top
    z_sm = z_top.copy()
    for k in range(1, K - 1):
      if not r["bridged"][k]:
        z_sm[k] = max(z_top[k], 0.25 * z_top[k - 1] + 0.5 * z_top[k] + 0.25 * z_top[k + 1])
    z_top = z_sm

    s_acc = 0.0
    for k in range(K - 1):
      a, c2 = P[k], P[k + 1]; dv = c2 - a; L = float(np.hypot(dv[0], dv[1]))
      if L < 0.4:
        continue
      bridged = r["bridged"][k] or r["bridged"][k + 1]
      u0, u1 = s_acc * 0.18, (s_acc + L) * 0.18
      if bridged:
        mid = (a + c2) / 2
        yaw = math.atan2(dv[1], dv[0]); pitch = -math.atan2(dv[2], L)
        th = 0.35
        b.add_box(f"road{ri}_{k}", (mid[0], mid[1], mid[2] - th / 2 + 0.05), (L / 2 + 0.3, half_w, th / 2), "mat_concrete",
                  euler=(0, pitch, yaw))
        for sgn in (-1, 1):
          ox_, oy_ = -math.sin(yaw) * sgn * (half_w - 0.15), math.cos(yaw) * sgn * (half_w - 0.15)
          b.add_box(f"road{ri}_{k}_rail{sgn}", (mid[0] + ox_, mid[1] + oy_, mid[2] + 0.55), (L / 2 + 0.3, 0.12, 0.5),
                    "mat_concrete", euler=(0, pitch, yaw))
      else:
        # Seamless asphalt quad
        p_l0 = np.array([P[k, 0] + lat[k, 0] * half_w, P[k, 1] + lat[k, 1] * half_w, z_top[k]])
        p_r0 = np.array([P[k, 0] - lat[k, 0] * half_w, P[k, 1] - lat[k, 1] * half_w, z_top[k]])
        p_l1 = np.array([P[k + 1, 0] + lat[k + 1, 0] * half_w, P[k + 1, 1] + lat[k + 1, 1] * half_w, z_top[k + 1]])
        p_r1 = np.array([P[k + 1, 0] - lat[k + 1, 0] * half_w, P[k + 1, 1] - lat[k + 1, 1] * half_w, z_top[k + 1]])
        asphalt_quads.append((p_r0, p_l0, p_l1, p_r1, u0, u1))

        # Smooth beveled gravel shoulders blending into the terrain (no highway markings on military theater roads)
        o_l0 = np.array([P[k, 0] + lat[k, 0] * sh_w, P[k, 1] + lat[k, 1] * sh_w, z_out_l[k]])
        o_l1 = np.array([P[k + 1, 0] + lat[k + 1, 0] * sh_w, P[k + 1, 1] + lat[k + 1, 1] * sh_w, z_out_l[k + 1]])
        o_r0 = np.array([P[k, 0] - lat[k, 0] * sh_w, P[k, 1] - lat[k, 1] * sh_w, z_out_r[k]])
        o_r1 = np.array([P[k + 1, 0] - lat[k + 1, 0] * sh_w, P[k + 1, 1] - lat[k + 1, 1] * sh_w, z_out_r[k + 1]])
        shoulder_quads.append((p_l0, o_l0, o_l1, p_l1, u0, u1))
        shoulder_quads.append((o_r0, p_r0, p_r1, o_r1, u0, u1))
      s_acc += L
    for bi, br in enumerate(r["bridges"]):
      for end in ("start", "end"):
        x, y, z = br[end]; zt = float(lay.h(x, y)[0])
        if z - zt > 0.5:
          b.add_box(f"road{ri}_br{bi}_{end}_pier", (x, y, (z + zt) / 2 - 0.3), (1.0, r["width"] / 2, (z - zt) / 2),
                    "mat_concrete")
      x, y, z = br["mid"]
      b.add_box(f"road{ri}_br{bi}_mid_pier", (x, y, z - 3.0), (0.8, 0.8, 2.6), "mat_concrete")

  for tag, quads, mat_name in (
      ("asphalt", asphalt_quads, "mat_asphalt"),
      ("shoulder", shoulder_quads, "mat_shoulder"),
  ):
    obj_p = out.with_name(f"{out.stem}_roads_{tag}.obj")
    if _write_ribbon_obj(obj_p, quads):
      ET.SubElement(b.asset, "mesh", name=f"mesh_roads_{tag}", file=obj_p.name, inertia="shell")
      ET.SubElement(b.worldbody, "geom", name=f"geom_roads_{tag}", type="mesh", mesh=f"mesh_roads_{tag}",
                    material=mat_name, contype="0", conaffinity="0")

  # river surface (visual only: water does not collide; the river bed is the terrain)
  if lay.river is not None:
    cl = np.array(lay.river["centerline"]); wz = np.array(lay.river["water_z"])
    for k in range(len(cl) - 1):
      a, c2 = cl[k], cl[k + 1]; mid = (a + c2) / 2; dv = c2 - a
      ET.SubElement(b.worldbody, "geom", name=f"water_{k}", type="box", pos=_fmt((mid[0], mid[1], (wz[k] + wz[k + 1]) / 2)),
                    size=_fmt((np.linalg.norm(dv) / 2 + 0.5, cfg.river_width / 2 + 2.5, 0.02)),
                    euler=_fmt((0, 0, math.atan2(dv[1], dv[0]))), material="mat_water", contype="0", conaffinity="0",
                    group="1")

  # settlements: buildings from the Ops Compound builder, raised to the settlement's ground level
  world = b.worldbody
  rng = np.random.default_rng(cfg.seed + 1)
  for s in lay.settlements:
    hz = s["center"][2]
    body = ET.SubElement(world, "body", name=f"{s['id']}_ground", pos=_fmt((0, 0, hz)))
    b.worldbody = body
    for bd in s["buildings"]:
      nb = len(sem.d["buildings"])
      if bd["kind"] == "warehouse":
        add_warehouse(b, sem, bd["id"], bd["x0"], bd["y0"], bd["w"], bd["d"], height=6.0, door_side=bd["door_side"])
      else:
        add_building(b, sem, bd["id"], bd["x0"], bd["y0"], bd["w"], bd["d"], floors=bd["floors"],
                     door_side=bd["door_side"], door_kind=str(rng.choice(["hinged", "kick"])),
                     partition=bd["d"] >= 8.0, label=f"{s['kind']} building")
      for bs in sem.d["buildings"][nb:]:
        _shift_building_sem(sem, bs, hz)
    for k in range(3):   # a little cover in the square
      b.add_cover_obstacle(str(rng.choice(["crate_stack", "jersey_barrier", "sandbag_wall", "barrel_cluster"])),
                           (s["center"][0] + rng.uniform(-5, 5), s["center"][1] + rng.uniform(-5, 5)), yaw=rng.uniform(0, 3.14))
    b.worldbody = world

  # team bases: HESCO walls with a 22m gate, spawn sites, MBT bays, drone pads, containers (no paved roads at base)
  for f in lay.fobs:
    x0, y0, x1, y1 = f["rect"]; z = f["z"]; gd = f["facing"][0]
    body = ET.SubElement(world, "body", name=f"{f['id']}_ground", pos=_fmt((0, 0, z)))
    b.worldbody = body
    gate = [{"center_frac": 0.5, "width": 22.0, "z_bottom": 0.0, "z_top": 2.2, "kind": "door"}]
    for side, (p0, p1) in {"s": ((x0, y0), (x1, y0)), "n": ((x1, y1), (x0, y1)), "w": ((x0, y1), (x0, y0)),
                           "e": ((x1, y0), (x1, y1))}.items():
      ops = gate if (side == "e" and gd > 0) or (side == "w" and gd < 0) else None
      b.add_wall_segment(p0, p1, z0=0.0, height=2.2, thickness=1.1, material="mat_hesco",
                         prefix=f"{f['id']}_hesco_{side}", openings=ops)
    for k, p in enumerate(f["spawns_infantry"]):
      b.add_site(f"{f['id']}_inf{k:03d}", (p[0], p[1], 0.02), (0.2, 0.5, 1.0, 0.35) if f["team"] == "blue" else
                 (1.0, 0.3, 0.2, 0.35), size=0.4)
    for k, p in enumerate(f["spawns_mbt"]):
      b.add_box(f"{f['id']}_mbt_slot{k}", (p[0], p[1], 0.01), (4.2, 2.2, 0.01), "mat_road")
    for k, p in enumerate(f["drone_pads"]):
      b.add_box(f"{f['id']}_pad{k}_mark", (p[0], p[1], 0.012), (1.2, 1.2, 0.012), "mat_pad")
      b.add_site(f"{f['id']}_pad{k}", (p[0], p[1], 0.03), (1.0, 0.55, 0.1, 0.6), size=1.2)
    for k in range(6):
      b.add_box(f"{f['id']}_container{k}", (x0 + 20 + 9 * (k % 3) if gd > 0 else x1 - 20 - 9 * (k % 3),
                                            y1 - 18 - 4 * (k // 3), 1.3), (3.0, 1.2, 1.3), "mat_vehicle")
    b.worldbody = world

  # hedgerows (10 m pieces on the ground), berms, trees
  for hi, hr in enumerate(lay.hedgerows):
    p0, p1 = np.array(hr["p0"]), np.array(hr["p1"]); L = np.linalg.norm(p1 - p0); n = max(1, int(L / 10))
    yaw = math.atan2(*(p1 - p0)[::-1])
    for k in range(n):
      a = p0 + (p1 - p0) * (k + 0.5) / n; z = float(lay.h(*a)[0])
      b.add_box(f"hedge{hi}_{k}", (a[0], a[1], z + hr["height"] / 2 - 0.2), (L / n / 2, hr["thickness"] / 2, hr["height"] / 2),
                "mat_hedge", euler=(0, 0, yaw))
  for bm in lay.berms:
    x, y, z = bm["pos"]; d = bm["facing"][0]
    for nm, (dx, hz_, sx, sz, pitch) in {"crest": (2.0, 0.7, 1.0, 0.7, 0.0), "front": (3.6, 0.0, 1.4, 0.75, -0.45),
                                          "ramp": (-1.2, 0.0, 2.6, 0.62, 0.25)}.items():
      b.add_box(f"{bm['id']}_{nm}", (x + d * dx, y, z + hz_), (sx, 4.0, sz), "mat_earth",
                euler=(0, pitch * d, 0 if d > 0 else math.pi))
  for k, (x, y, r, h) in enumerate(lay.trees):
    z = float(lay.h(x, y)[0])
    ET.SubElement(world, "geom", name=f"tree{k}", type="cylinder", pos=_fmt((x, y, z + h * 0.3)), size=_fmt((r, h * 0.3)),
                  material="mat_bark")
    ET.SubElement(world, "geom", name=f"crown{k}", type="ellipsoid", pos=_fmt((x, y, z + h * 0.68)),
                  size=_fmt((h * 0.22, h * 0.22, h * 0.36)), material="mat_leaf" if k % 2 else "mat_leaf2",
                  contype="0", conaffinity="0")
  for o in lay.objectives:
    b.add_site(o["id"], (o["pos"][0], o["pos"][1], o["pos"][2] + 0.05), (0.95, 0.85, 0.1, 0.7), size=1.5)
  b.write(out)
  return sem.d


def _shift_building_sem(sem, bd, dz):
  name = bd["id"]; bd["roof_z"] += dz
  for r in bd["rooms"]:
    r["z"] += dz
  for w in bd.get("windows", []):
    w["pos"][2] += dz
  for dr in bd["doors"]:
    dr["pos"][2] += dz
  sw = bd.get("stairwell")
  if sw:
    for fl in sw["flights"]:
      fl["entry"][2] += dz; fl["exit"][2] += dz
  for p in sem.d["pads"]:
    if p.get("building") == name and not p.get("_shifted"):
      p["pos"][2] += dz; p["_shifted"] = True
  for nd in sem.d["graph"]["nodes"]:
    if nd.get("building") == name and not nd.get("_shifted"):
      nd["pos"][2] += dz; nd["_shifted"] = True
  for e in sem.d["graph"]["edges"]:
    if "pos" in e and str(e.get("via", "")).startswith(name + "_") and not e.get("_shifted"):
      e["pos"][2] += dz; e["_shifted"] = True


def generate(cfg: TheaterConfig, out: Path, layout_only: bool = False) -> Layout:
  lay = generate_layout(cfg)
  out.parent.mkdir(parents=True, exist_ok=True)
  grids = tactical_grids(lay)
  np.savez_compressed(out.with_name(out.stem + "_grids.npz"), **grids)
  bsem = None if layout_only else write_mjcf(lay, out)
  if bsem is not None:
    for coll in ("pads",):
      for p in bsem[coll]:
        p.pop("_shifted", None)
    for nd in bsem["graph"]["nodes"]:
      nd.pop("_shifted", None)
    for e in bsem["graph"]["edges"]:
      e.pop("_shifted", None)
  doc = layout_json(lay, None if layout_only else out.with_suffix(".hfield.bin").name, bsem)
  out.with_name(out.stem + "_semantic.json").write_text(json.dumps(doc, indent=1, default=float))
  return lay


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--infantry", type=int, default=128, help="infantry per side (sizes the map)")
  ap.add_argument("--mbt", type=int, default=8, help="tanks per side")
  ap.add_argument("--drones", type=int, default=6, help="X2 drones per side")
  ap.add_argument("--size", type=float, nargs=2, default=None, help="override: x (east) y (north) metres")
  ap.add_argument("--villages", type=int, default=None)
  ap.add_argument("--no-river", action="store_true")
  ap.add_argument("--layout-only", action="store_true", help="only the semantic map + grids (fast, for tactics training)")
  ap.add_argument("--out", default=None)
  a = ap.parse_args()
  kw = {"river": not a.no_river}
  if a.villages is not None:
    kw["villages"] = a.villages
  cfg = TheaterConfig.for_forces(a.infantry, a.mbt, a.drones, seed=a.seed, **kw)
  if a.size is not None:
    cfg.size = tuple(a.size)
  out = Path(a.out) if a.out else MJCF_DIR / "scenes" / "theater" / f"theater_{a.seed}.xml"
  lay = generate(cfg, out, a.layout_only)
  nb = sum(len(s["buildings"]) for s in lay.settlements)
  nbr = sum(len(r["bridges"]) for r in lay.roads)
  print(f"theater seed {a.seed} for {cfg.infantry_per_side} inf + {cfg.mbt_per_side} MBT + {cfg.drones_per_side} UAV "
        f"per side: {cfg.size[0]:.0f} x {cfg.size[1]:.0f} m ({cfg.size[0] * cfg.size[1] / 1e6:.2f} km^2, "
        f"cell {cfg.cell:g} m), {len(lay.settlements)} settlements, "
        f"{nb} buildings, {len(lay.roads)} roads ({nbr} bridges), {len(lay.trees)} trees, "
        f"{len(lay.hedgerows)} hedgerows, {len(lay.objectives)} objectives -> {out}")


if __name__ == "__main__":
  main()
