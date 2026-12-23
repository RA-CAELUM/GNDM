"""Procedural mjlab sub-terrains mirroring the GNDM Training Complex (`sim/mjcf/scenes/training_complex.xml`).

Each config reproduces one element of the course at the course's real dimensions at `difficulty = 1`, with an
easier version at `difficulty = 0`, so a curriculum ends exactly at the deployment geometry:

  | sub-terrain                  | course element                                   | difficulty 0 -> 1          |
  |------------------------------|--------------------------------------------------|----------------------------|
  | TcStraightStairsTerrainCfg   | S1 (20 x 0.15/0.30 up), S3 (10 x down)          | riser 0.08 -> 0.15(+jitter)|
  | TcSwitchbackStairsTerrainCfg | S2: 10 up -> landing -> 180 deg turn -> 10 up    | riser 0.08 -> 0.15         |
  | TcRampTerrainCfg             | R8 / R12 / R15 ramps: long "up" and "down" variants | 4 deg -> 15 deg (snap 8/12/15)|
  | TcNarrowBeamTerrainCfg       | beam_01 (0.30 then 0.20 m wide, 0.15 m high)     | 0.45 -> 0.20 m wide        |
  | stepping stones (mjlab)      | stones (0.38-0.42 m squares, 0.58 m pitch)       | gap 0.02 -> 0.18 m, 0.14 m drop |
  | rubble (mjlab random grid)   | rubble patch (0.6 m cells, <= 0.085 m)           | 0.0 -> 0.09 m              |

Nothing here is registered with a task: a later RL phase builds its generator with
`training_complex_terrain_generator_cfg()` (or picks entries from `training_complex_sub_terrains()`).

Spawn conventions: `origin` is where the robot is reset. Up-terrains spawn at the bottom facing +X, down-terrains
(`descend=True`) spawn on the top platform facing +X so the first thing in front of the robot is the descent.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from mjlab.terrains import (
  BoxFlatTerrainCfg,
  BoxRandomGridTerrainCfg,
  BoxSteppingStonesTerrainCfg,
  TerrainGeneratorCfg,
)
from mjlab.terrains.terrain_generator import SubTerrainCfg, TerrainGeometry, TerrainOutput

# Course constants (keep in sync with sim/mjcf/generate_training_complex.py)
COURSE_RISER = 0.15
COURSE_TREAD = 0.30
COURSE_STAIR_WIDTH = 1.6
COURSE_SWITCHBACK_WIDTH = 1.2
COURSE_RAMP_DEG = (8.0, 12.0, 15.0)
COURSE_BEAM_WIDTHS = (0.30, 0.20)
COURSE_BEAM_HEIGHT = 0.15

_BASE_T = 0.20


def _box(body, geoms, size_half, pos, color, euler=None) -> None:
  kw = {}
  if euler is not None:
    q = np.zeros(4)
    mujoco.mju_euler2Quat(q, np.asarray(euler, dtype=np.float64), "xyz")
    kw["quat"] = q
  g = body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=tuple(size_half), pos=tuple(pos), **kw)
  geoms.append(TerrainGeometry(geom=g, color=color))


def _shade(z: float, z_max: float) -> tuple[float, float, float, float]:
  s = 0.38 + 0.35 * (z / max(z_max, 1e-6))
  return (s * 0.85, s * 0.92, s, 1.0)


@dataclass(kw_only=True)
class TcStraightStairsTerrainCfg(SubTerrainCfg):
  """Straight flight (course S1/S3): bottom pad -> N risers -> top platform, full patch width.

  descend=False: spawn on the bottom pad facing up the flight (+X).
  descend=True : the flight is mirrored so the robot spawns on the top platform and walks down along +X.
  """

  riser_range: tuple[float, float] = (0.08, COURSE_RISER)
  tread: float = COURSE_TREAD
  num_steps: int = 20
  riser_jitter: float = 0.01        # per-step +- jitter at difficulty 1 (real stairs are never perfect)
  pad_length: float = 1.6
  descend: bool = False
  # Course S1 handrails: rail_width > 0 puts guardrails (posts + top / mid bars, stepped per tread so the descend mirror
  # needs no rotated geoms) just outside a corridor of that width centred on the spawn line, from 1 m onto the bottom
  # pad to 1 m onto the top platform. The flight itself stays full width.
  rail_width: float = 0.0
  rail_height: float = 0.95
  rail_post_every: int = 6
  # Course S1 / S3 are 1.6 m wide flights with open drops beside them (deck edges railed except at the opening):
  # flight_width > 0 narrows the risers to that width (the strip beside the flight stays at pad level) and rails the
  # top platform edge on both sides of the opening.
  flight_width: float = 0.0
  # descend only: spawn this far (m) back from the top step instead of at the far end of the top platform
  # (< 0 keeps the original spawn at 0.5 * pad_length)
  descend_spawn_back: float = -1.0

  def function(self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator) -> TerrainOutput:
    body = spec.body("terrain")
    sx, sy = float(self.size[0]), float(self.size[1])
    geoms: list[TerrainGeometry] = []
    r0 = self.riser_range[0] + difficulty * (self.riser_range[1] - self.riser_range[0])
    run_avail = sx - 2.0 * self.pad_length
    n = int(max(2, min(self.num_steps, run_avail // self.tread)))
    jit = self.riser_jitter * difficulty
    rises = np.clip(r0 + rng.uniform(-jit, jit, size=n), 0.03, 0.20)
    tops = np.cumsum(rises)
    z_max = float(tops[-1])
    # bottom pad
    _box(body, geoms, (0.5 * self.pad_length, 0.5 * sy, 0.5 * _BASE_T), (0.5 * self.pad_length, 0.5 * sy, -0.5 * _BASE_T),
         (0.35, 0.42, 0.50, 1.0))
    fw = self.flight_width if self.flight_width > 0.0 else sy
    if fw < sy:  # ground strip beside the narrow flight, at pad level
      run_len = n * self.tread
      _box(body, geoms, (0.5 * run_len, 0.5 * sy, 0.5 * _BASE_T),
           (self.pad_length + 0.5 * run_len, 0.5 * sy, -0.5 * _BASE_T), (0.30, 0.34, 0.38, 1.0))
    for k in range(n):
      x_c = self.pad_length + (k + 0.5) * self.tread
      h = tops[k] + _BASE_T
      _box(body, geoms, (0.5 * self.tread, 0.5 * fw, 0.5 * h), (x_c, 0.5 * sy, tops[k] - 0.5 * h), _shade(tops[k], z_max))
    x_top0 = self.pad_length + n * self.tread
    top_len = sx - x_top0
    h = z_max + _BASE_T
    _box(body, geoms, (0.5 * top_len, 0.5 * sy, 0.5 * h), (x_top0 + 0.5 * top_len, 0.5 * sy, z_max - 0.5 * h),
         (0.45, 0.55, 0.65, 1.0))
    if self.rail_width > 0.0:
      self._rails(body, geoms, n, tops, x_top0, z_max, sy)
    if fw < sy:
      self._edge_rails(body, geoms, x_top0, z_max, sy, fw)
    if self.descend:
      # mirror in X: flip every geom so the top platform is at the low-X end (robot walks +X downhill)
      for tg in geoms:
        p = np.array(tg.geom.pos)
        p[0] = sx - p[0]
        tg.geom.pos = p
      ox = 0.5 * self.pad_length if self.descend_spawn_back < 0.0 else max(0.4, top_len - self.descend_spawn_back)
      origin = np.array([ox, 0.5 * sy, z_max])
    else:
      origin = np.array([0.5 * self.pad_length, 0.5 * sy, 0.0])
    return TerrainOutput(origin=origin, geometries=geoms)

  def _edge_rails(self, body, geoms, x_top0: float, z_max: float, sy: float, fw: float) -> None:
    rail_c = (0.80, 0.72, 0.20, 1.0)
    hb, rh = 0.02, self.rail_height
    x = x_top0 + hb
    for y0, y1 in ((0.0, 0.5 * sy - 0.5 * fw - 0.05), (0.5 * sy + 0.5 * fw + 0.05, sy)):
      yc, hy = 0.5 * (y0 + y1), 0.5 * (y1 - y0)
      _box(body, geoms, (hb, hy, hb), (x, yc, z_max + rh), rail_c)
      _box(body, geoms, (hb, hy, hb), (x, yc, z_max + 0.5 * rh), rail_c)
      for py in (y0, y1):
        _box(body, geoms, (hb, hb, 0.5 * rh), (x, py, z_max + 0.5 * rh), rail_c)

  def _rails(self, body, geoms, n: int, tops, x_top0: float, z_max: float, sy: float) -> None:
    rail_c = (0.80, 0.72, 0.20, 1.0)
    hb = 0.02  # bar / post half thickness
    rh = self.rail_height
    # (x0, x1, z) runs: bottom pad tail, one per tread, top platform head
    runs = [(self.pad_length - 1.0, self.pad_length, 0.0)]
    runs += [(self.pad_length + k * self.tread, self.pad_length + (k + 1) * self.tread, float(tops[k])) for k in range(n)]
    runs.append((x_top0, x_top0 + 1.0, z_max))
    for side in (-1.0, 1.0):
      y = 0.5 * sy + side * (0.5 * self.rail_width + hb)
      for i, (x0, x1, z) in enumerate(runs):
        xc, hx = 0.5 * (x0 + x1), 0.5 * (x1 - x0)
        _box(body, geoms, (hx, hb, hb), (xc, y, z + rh), rail_c)
        _box(body, geoms, (hx, hb, hb), (xc, y, z + 0.5 * rh), rail_c)
        if i == 0 or i == len(runs) - 1 or i % self.rail_post_every == 0:
          px = x0 if i < len(runs) - 1 else x1
          _box(body, geoms, (hb, hb, 0.5 * rh), (px, y, z + 0.5 * rh), rail_c)


@dataclass(kw_only=True)
class TcSwitchbackStairsTerrainCfg(SubTerrainCfg):
  """Course S2: flight A (+X) -> landing -> 180 deg U-turn -> flight B (-X) -> top platform.

  Like the course, the two flights sit side by side with NO gap (no foot-trap slot). Flight A's inner side is the solid
  flank of the higher flight B. Every drop is guarded:
    * full-height stairwell walls on both outer sides and at the landing end,
    * a sloped 0.9 m parapet inset on flight B's inner edge (over the lower flight A), as the course's inset rail,
    * a lane-divider wall between flight A's bottom pad (z=0) and the top platform (z_top), plus an end wall.
  Spawn at the bottom of flight A facing +X.
  """

  riser_range: tuple[float, float] = (0.08, COURSE_RISER)
  tread: float = COURSE_TREAD
  steps_per_flight: int = 10
  flight_width: float = COURSE_SWITCHBACK_WIDTH
  landing_depth: float = 1.9
  pad_length: float = 1.4
  wall_thickness: float = 0.10
  parapet_height: float = 0.90

  def function(self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator) -> TerrainOutput:
    del rng
    body = spec.body("terrain")
    sx, sy = float(self.size[0]), float(self.size[1])
    geoms: list[TerrainGeometry] = []
    r = self.riser_range[0] + difficulty * (self.riser_range[1] - self.riser_range[0])
    n = self.steps_per_flight
    run = n * self.tread
    x0 = max(0.4, 0.5 * (sx - (self.pad_length + run + self.landing_depth)))
    w = self.flight_width
    yc = 0.5 * sy
    ya = yc - 0.5 * w   # flight A centre (south)
    yb = yc + 0.5 * w   # flight B centre (north), flush against A: no slot
    z_land = n * r
    z_top = 2 * n * r
    wt = self.wall_thickness
    wall_rgba = (0.62, 0.60, 0.56, 1.0)
    _box(body, geoms, (0.5 * sx, 0.5 * sy, 0.5 * _BASE_T), (0.5 * sx, 0.5 * sy, -0.5 * _BASE_T), (0.35, 0.42, 0.50, 1.0))
    xa = x0 + self.pad_length
    for k in range(n):
      t = (k + 1) * r
      _box(body, geoms, (0.5 * self.tread, 0.5 * w, 0.5 * t), (xa + (k + 0.5) * self.tread, ya, 0.5 * t), _shade(t, z_top))
    x_land = xa + run
    x_end = x_land + self.landing_depth
    _box(body, geoms, (0.5 * self.landing_depth, w, 0.5 * z_land), (x_land + 0.5 * self.landing_depth, yc, 0.5 * z_land),
         (0.45, 0.55, 0.65, 1.0))
    for k in range(n):
      t = z_land + (k + 1) * r
      _box(body, geoms, (0.5 * self.tread, 0.5 * w, 0.5 * t), (x_land - (k + 0.5) * self.tread, yb, 0.5 * t), _shade(t, z_top))
    x_tp0 = x0 - 0.30   # top platform runs from the west end wall to the top of flight B
    _box(body, geoms, (0.5 * (xa - x_tp0), 0.5 * w, 0.5 * z_top), (0.5 * (xa + x_tp0), yb, 0.5 * z_top),
         (0.45, 0.55, 0.65, 1.0))
    h_wall = z_top + 1.0
    # outer stairwell walls (south of A, north of B) from the west end wall to past the landing
    for y_w in (yc - w - 0.5 * wt, yc + w + 0.5 * wt):
      _box(body, geoms, (0.5 * (x_end - x_tp0) + wt, 0.5 * wt, 0.5 * h_wall), (0.5 * (x_end + x_tp0), y_w, 0.5 * h_wall), wall_rgba)
    # landing end wall and west end wall (behind the top platform)
    _box(body, geoms, (0.5 * wt, w + wt, 0.5 * (z_land + 1.0)), (x_end + 0.5 * wt, yc, 0.5 * (z_land + 1.0)), wall_rgba)
    _box(body, geoms, (0.5 * wt, 0.5 * w, 0.5 * h_wall), (x_tp0 - 0.5 * wt, yb, 0.5 * h_wall), wall_rgba)
    # lane divider between flight A's pad (z = 0) and the top platform (z_top): x in [x_tp0, xa]
    _box(body, geoms, (0.5 * (xa - x_tp0), 0.5 * wt, 0.5 * h_wall), (0.5 * (xa + x_tp0), yc - 0.5 * wt, 0.5 * h_wall), wall_rgba)
    # sloped parapet inset on flight B's inner edge (B is higher than A by 0 .. z_land over the flight)
    th = float(np.arctan2(r, self.tread))
    L = float(np.hypot(run, n * r))
    z_mid = z_land + 0.5 * n * r
    hp = self.parapet_height
    _box(body, geoms, (0.5 * L, 0.5 * wt, 0.5 * (hp + 0.25)),
         (x_land - 0.5 * run, yc + 0.5 * wt, z_mid + 0.5 * (hp - 0.25)), (0.88, 0.70, 0.12, 1.0), euler=(0.0, th, 0.0))
    origin = np.array([x0 + 0.5 * self.pad_length, ya, 0.0])
    return TerrainOutput(origin=origin, geometries=geoms)


@dataclass(kw_only=True)
class TcRampTerrainCfg(SubTerrainCfg):
  """Course R8/R12/R15 ramps along +X.

  mode = "up_down": pad -> up-ramp -> plateau -> down-ramp (both directions in one patch, shorter ramps)
  mode = "up"     : pad -> one long up-ramp -> plateau   (spawn at the bottom)
  mode = "down"   : plateau -> one long down-ramp -> pad (spawn on the plateau)
  angle_range_deg interpolates with difficulty; `snap_to_course=True` rounds to the nearest course angle
  (8/12/15 deg) above 7 deg so the top rows match the deployment ramp angles exactly.

  Length note: mjlab's BoxRandomGrid (rubble) requires square patches, so all patches share one square size. With
  12 m patches a single "up"/"down" ramp runs up to ~8.8 m (course: R8 10.7 m, R15 11.2 m, R12 14.1 m). Use
  `training_complex_terrain_generator_cfg(size=(16, 16))` for ~12.8 m ramps (all course lengths except R12).
  """

  angle_range_deg: tuple[float, float] = (4.0, 15.0)
  snap_to_course: bool = True
  mode: str = "up_down"
  plateau_length: float = 2.0
  pad_length: float = 1.2
  max_rise: float = 3.0
  slab_thickness: float = 0.18

  def function(self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator) -> TerrainOutput:
    del rng
    body = spec.body("terrain")
    sx, sy = float(self.size[0]), float(self.size[1])
    geoms: list[TerrainGeometry] = []
    ang = self.angle_range_deg[0] + difficulty * (self.angle_range_deg[1] - self.angle_range_deg[0])
    if self.snap_to_course and ang > 7.0:
      ang = min(COURSE_RAMP_DEG, key=lambda a: abs(a - ang))
    th = float(np.radians(ang))
    t = self.slab_thickness
    _box(body, geoms, (0.5 * sx, 0.5 * sy, 0.5 * _BASE_T), (0.5 * sx, 0.5 * sy, -0.5 * _BASE_T), (0.35, 0.42, 0.50, 1.0))

    def slab(x_lo: float, run: float, rise: float, up_toward_plus_x: bool) -> None:
      L = float(np.hypot(run, rise))
      sgn = 1.0 if up_toward_plus_x else -1.0
      xm = x_lo + 0.5 * run + sgn * np.sin(th) * 0.5 * t
      zm = 0.5 * rise - np.cos(th) * 0.5 * t
      _box(body, geoms, (0.5 * L, 0.5 * sy, 0.5 * t), (xm, 0.5 * sy, zm), (0.45, 0.47, 0.42, 1.0),
           euler=(0.0, -sgn * th, 0.0))

    def plateau(x_lo: float, length: float, rise: float) -> None:
      _box(body, geoms, (0.5 * length, 0.5 * sy, 0.5 * (rise + _BASE_T)), (x_lo + 0.5 * length, 0.5 * sy, 0.5 * (rise - _BASE_T)),
           (0.45, 0.55, 0.65, 1.0))

    if self.mode == "up_down":
      run = 0.5 * (sx - 2.0 * self.pad_length - self.plateau_length)
      rise = min(self.max_rise, run * np.tan(th))
      run = rise / np.tan(th)
      x_up0 = 0.5 * sx - 0.5 * self.plateau_length - run
      slab(x_up0, run, rise, True)
      slab(0.5 * sx + 0.5 * self.plateau_length, run, rise, False)
      plateau(0.5 * sx - 0.5 * self.plateau_length, self.plateau_length, rise)
      origin = np.array([max(0.5, x_up0 - 0.6), 0.5 * sy, 0.0])
    else:
      run = sx - self.pad_length - self.plateau_length
      rise = min(self.max_rise, run * np.tan(th))
      run = rise / np.tan(th)
      pl = sx - self.pad_length - run
      if self.mode == "up":
        slab(self.pad_length, run, rise, True)
        plateau(self.pad_length + run, pl, rise)
        origin = np.array([0.6 * self.pad_length, 0.5 * sy, 0.0])
      else:
        plateau(0.0, pl, rise)
        slab(pl, run, rise, False)
        origin = np.array([0.5 * pl, 0.5 * sy, rise])
    return TerrainOutput(origin=origin, geometries=geoms)


@dataclass(kw_only=True)
class TcNarrowBeamTerrainCfg(SubTerrainCfg):
  """Course beam_01: start pad -> single raised beam along +X -> end pad. Width shrinks with difficulty.

  The second half of the beam is `narrow_ratio` x the first half (course: 0.30 m then 0.20 m).
  """

  width_range: tuple[float, float] = (0.45, COURSE_BEAM_WIDTHS[0])
  narrow_ratio: float = COURSE_BEAM_WIDTHS[1] / COURSE_BEAM_WIDTHS[0]
  beam_height: float = COURSE_BEAM_HEIGHT
  pad_length: float = 1.0
  lateral_jitter: float = 0.0       # optional random lateral offset of the second half (precision cue)

  def function(self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator) -> TerrainOutput:
    body = spec.body("terrain")
    sx, sy = float(self.size[0]), float(self.size[1])
    geoms: list[TerrainGeometry] = []
    w1 = self.width_range[0] + difficulty * (self.width_range[1] - self.width_range[0])
    w2 = w1 * (1.0 - difficulty * (1.0 - self.narrow_ratio))
    h = self.beam_height
    _box(body, geoms, (0.5 * sx, 0.5 * sy, 0.5 * _BASE_T), (0.5 * sx, 0.5 * sy, -0.5 * _BASE_T), (0.30, 0.35, 0.21, 1.0))
    yc = 0.5 * sy
    for xc in (0.5 * self.pad_length + 0.2, sx - 0.5 * self.pad_length - 0.2):
      _box(body, geoms, (0.5 * self.pad_length, 0.6, 0.5 * h), (xc, yc, 0.5 * h), (0.48, 0.50, 0.53, 1.0))
    x0, x1 = self.pad_length + 0.2, sx - self.pad_length - 0.2
    xm = 0.5 * (x0 + x1)
    dy = rng.uniform(-self.lateral_jitter, self.lateral_jitter) * difficulty
    _box(body, geoms, (0.5 * (xm - x0), 0.5 * w1, 0.5 * h), (0.5 * (x0 + xm), yc, 0.5 * h), (0.15, 0.55, 0.75, 1.0))
    _box(body, geoms, (0.5 * (x1 - xm), 0.5 * w2, 0.5 * h), (0.5 * (xm + x1), yc + dy, 0.5 * h), (0.15, 0.55, 0.75, 1.0))
    origin = np.array([0.5 * self.pad_length + 0.2, yc, h])
    return TerrainOutput(origin=origin, geometries=geoms)


@dataclass(kw_only=True)
class TcDoorBayTerrainCfg(SubTerrainCfg):
  """Kick-door bay: flat floor with a wall ahead (+X, a door-sized panel with a kick plate) and side walls, open
  behind (-X). Course kick doors: after a missed kick GENERAL (athletic v9/v10) stood 0.5-0.7 m from the door and
  could not back away under a -0.34 m/s command, then turned in place and pushed the door open with its arms.
  The wall comes closer with difficulty; with mjlab's +-0.5 m spawn jitter and random yaw the robot starts anywhere
  from ~0.5 m to ~1.8 m from it, facing any way."""

  front_dist: tuple[float, float] = (1.40, 1.00)   # origin -> front wall face, difficulty 0 -> 1
  side_dist: tuple[float, float] = (1.60, 1.10)    # origin -> each side wall face
  wall_height: float = 2.1
  wall_thickness: float = 0.12

  def function(self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator) -> TerrainOutput:
    body = spec.body("terrain")
    sx, sy = float(self.size[0]), float(self.size[1])
    geoms: list[TerrainGeometry] = []
    _box(body, geoms, (0.5 * sx, 0.5 * sy, 0.5 * _BASE_T), (0.5 * sx, 0.5 * sy, -0.5 * _BASE_T), (0.40, 0.42, 0.40, 1.0))
    xo, yo = 0.5 * sx, 0.5 * sy
    jit = rng.uniform(-0.1, 0.1)
    df = self.front_dist[0] + difficulty * (self.front_dist[1] - self.front_dist[0]) + jit
    ds = self.side_dist[0] + difficulty * (self.side_dist[1] - self.side_dist[0]) + rng.uniform(-0.1, 0.1)
    t, h = self.wall_thickness, self.wall_height
    wall = (0.62, 0.60, 0.56, 1.0)
    door = (0.45, 0.30, 0.18, 1.0)
    depth = ds + 0.8  # side walls run from the front wall back past the spawn
    _box(body, geoms, (0.5 * t, ds + t, 0.5 * h), (xo + df + 0.5 * t, yo, 0.5 * h), wall)
    # door-sized panel + kick plate on the front wall (visual + a slightly proud plate like the course doors)
    _box(body, geoms, (0.02, 0.45, 1.0), (xo + df - 0.02, yo + rng.uniform(-0.3, 0.3), 1.0), door)
    for sgn in (-1.0, 1.0):
      _box(body, geoms, (0.5 * depth, 0.5 * t, 0.5 * h), (xo + df - 0.5 * depth, yo + sgn * (ds + 0.5 * t), 0.5 * h), wall)
    origin = np.array([xo, yo, 0.0])
    return TerrainOutput(origin=origin, geometries=geoms)


def training_complex_sub_terrains() -> dict[str, SubTerrainCfg]:
  """All course-matched sub-terrains with suggested curriculum proportions (sum = 1)."""
  return {
    "tc_stairs_up": TcStraightStairsTerrainCfg(proportion=0.16, num_steps=20),
    "tc_stairs_down": TcStraightStairsTerrainCfg(proportion=0.14, num_steps=10, descend=True),
    "tc_switchback": TcSwitchbackStairsTerrainCfg(proportion=0.14),
    "tc_ramp_up": TcRampTerrainCfg(proportion=0.08, mode="up"),
    "tc_ramp_down": TcRampTerrainCfg(proportion=0.08, mode="down"),
    "tc_beam": TcNarrowBeamTerrainCfg(proportion=0.12, lateral_jitter=0.05),
    # Course stones: 0.38-0.42 m squares, 0.58 m pitch (0.16-0.20 m gaps), tops 0.08-0.20 m above flat ground.
    # mjlab keeps the pitch fixed at s_max + d_min = 0.58 m and shrinks stones 0.56 -> 0.40 m with difficulty,
    # so the hardest row has ~0.18 m gaps; floor_depth 0.14 m (shallow, like the course), not a deep pit.
    "tc_stones": BoxSteppingStonesTerrainCfg(
      proportion=0.12,
      stone_size_range=(0.40, 0.56),
      stone_distance_range=(0.02, 0.18),
      stone_height=0.0,
      stone_height_variation=0.06,
      stone_size_variation=0.02,
      displacement_range=0.03,
      floor_depth=0.14,
      platform_width=1.4,
      border_width=0.25,
    ),
    "tc_rubble": BoxRandomGridTerrainCfg(
      proportion=0.10,
      grid_width=0.6,
      grid_height_range=(0.0, 0.09),
      platform_width=1.4,
      border_width=0.25,
    ),
    # flat patch for sprint / zig-zag / aiming drills
    "tc_flat_sprint": BoxFlatTerrainCfg(proportion=0.06),
  }


def training_complex_terrain_generator_cfg(
  num_rows: int = 10, size: tuple[float, float] = (12.0, 12.0), seed: int | None = None, curriculum: bool = True
) -> TerrainGeneratorCfg:
  """Ready-to-use generator (one column per sub-terrain in curriculum mode, difficulty along rows).

  12 m x 12 m patches (square: required by mjlab BoxRandomGrid) fit the 20-step straight flight
  (2 x 1.6 m pads + 6.0 m run + top) and the switchback.
  """
  subs = training_complex_sub_terrains()
  for cfg in subs.values():
    cfg.size = size
  return TerrainGeneratorCfg(
    seed=seed,
    curriculum=curriculum,
    size=size,
    border_width=10.0,
    num_rows=num_rows,
    num_cols=len(subs),
    sub_terrains=subs,
    add_lights=True,
  )


__all__ = [
  "TcNarrowBeamTerrainCfg",
  "TcRampTerrainCfg",
  "TcStraightStairsTerrainCfg",
  "TcSwitchbackStairsTerrainCfg",
  "training_complex_sub_terrains",
  "training_complex_terrain_generator_cfg",
]
