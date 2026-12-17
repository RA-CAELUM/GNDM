"""Close-quarters (CQB) sub-terrain: a walled corridor with doorway frames and a jog (corner) along +X.

Trains moving and aiming inside narrow, walled spaces: muzzle / slung-rifle discipline near walls (with the rifle
collision proxies of `tasks/rifle_collision_cfg.py`, a rifle-wall contact is penalised), squeezing through door
openings, and slicing the corner at the jog. Difficulty narrows everything:

  | difficulty | corridor width | door opening | jog (lateral offset) |
  |------------|----------------|--------------|----------------------|
  | 0          | 1.80 m         | 1.20 m       | 0.0 m                |
  | 1          | 1.05 m         | 0.80 m       | 0.7 m                |

The robot spawns at the corridor entrance facing +X. Walls are 2.2 m tall, so the height scan sees them as obstacles.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from mjlab.terrains.terrain_generator import SubTerrainCfg, TerrainGeometry, TerrainOutput

from gndm_train.terrains.training_complex_terrains import _BASE_T, _box

_WALL_H = 2.2
_WALL_T = 0.15
_WALL_RGBA = (0.62, 0.60, 0.55, 1.0)
_FLOOR_RGBA = (0.35, 0.42, 0.50, 1.0)


@dataclass(kw_only=True)
class CqbCorridorTerrainCfg(SubTerrainCfg):
  width_range: tuple[float, float] = (1.80, 1.05)
  door_range: tuple[float, float] = (1.20, 0.80)
  jog_range: tuple[float, float] = (0.0, 0.70)
  door_x_frac: tuple[float, ...] = (0.28, 0.72)
  jog_x_frac: float = 0.5

  def function(self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator) -> TerrainOutput:
    body = spec.body("terrain")
    sx, sy = float(self.size[0]), float(self.size[1])
    geoms: list[TerrainGeometry] = []
    lerp = lambda r: r[0] + difficulty * (r[1] - r[0])  # noqa: E731
    w = lerp(self.width_range)
    door = min(lerp(self.door_range), w - 0.10)
    jog = lerp(self.jog_range) * (1.0 if rng.random() < 0.5 else -1.0)
    cy = 0.5 * sy - 0.5 * jog
    x0, x1 = 0.4, sx - 0.4
    xj = x0 + self.jog_x_frac * (x1 - x0)

    _box(body, geoms, (0.5 * sx, 0.5 * sy, 0.5 * _BASE_T), (0.5 * sx, 0.5 * sy, -0.5 * _BASE_T), _FLOOR_RGBA)

    def wall_x(xa: float, xb: float, y: float) -> None:  # wall running along X
      if xb - xa > 1e-3:
        _box(body, geoms, (0.5 * (xb - xa), 0.5 * _WALL_T, 0.5 * _WALL_H), (0.5 * (xa + xb), y, 0.5 * _WALL_H), _WALL_RGBA)

    def wall_y(x: float, ya: float, yb: float) -> None:  # wall running along Y
      ya, yb = min(ya, yb), max(ya, yb)
      if yb - ya > 1e-3:
        _box(body, geoms, (0.5 * _WALL_T, 0.5 * (yb - ya), 0.5 * _WALL_H), (x, 0.5 * (ya + yb), 0.5 * _WALL_H), _WALL_RGBA)

    half = 0.5 * w + 0.5 * _WALL_T
    for c, xa, xb in ((cy, x0, xj), (cy + jog, xj, x1)):
      wall_x(xa, xb, c - half)
      wall_x(xa, xb, c + half)
    # close the jog: the two side walls of segment A and B are joined by short cross walls at xj
    if abs(jog) > 1e-3:
      wall_y(xj, cy - half, cy + jog - half)
      wall_y(xj, cy + half, cy + jog + half)
    # doorway frames: a cross wall with an opening `door` wide, centred on the corridor
    for f in self.door_x_frac:
      xd = x0 + f * (x1 - x0)
      c = cy if xd < xj else cy + jog
      side = 0.5 * (w - door)
      if side > 0.02:
        wall_y(xd, c - 0.5 * w, c - 0.5 * w + side)
        wall_y(xd, c + 0.5 * w - side, c + 0.5 * w)
    origin = np.array([x0 + 0.8, cy, 0.0])
    return TerrainOutput(origin=origin, geometries=geoms)


@dataclass(kw_only=True)
class FlankedStairsTerrainCfg(SubTerrainCfg):
  """Course S2A-style straight flight hugging a solid flank: the GENERAL leg climbs flight A right next to the higher
  flight B (a full-height wall on one side, random side) and a 0.9 m rail on the other. Riser 0.10 -> 0.16 m with
  difficulty (course 0.15 m), 1.2 m wide (course switchback width), 10-14 steps. Spawn at the bottom facing +X."""

  riser_range: tuple[float, float] = (0.10, 0.16)
  tread: float = 0.30
  width: float = 1.2
  steps_range: tuple[int, int] = (10, 14)
  pad_length: float = 1.4
  rail_height: float = 0.9

  def function(self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator) -> TerrainOutput:
    body = spec.body("terrain")
    sx, sy = float(self.size[0]), float(self.size[1])
    geoms: list[TerrainGeometry] = []
    r = self.riser_range[0] + difficulty * (self.riser_range[1] - self.riser_range[0])
    n = int(rng.integers(self.steps_range[0], self.steps_range[1] + 1))
    run = n * self.tread
    x0 = 0.4
    xa = x0 + self.pad_length
    yc = 0.5 * sy
    w = self.width
    z_top = n * r
    _box(body, geoms, (0.5 * sx, 0.5 * sy, 0.5 * _BASE_T), (0.5 * sx, 0.5 * sy, -0.5 * _BASE_T), _FLOOR_RGBA)
    for k in range(n):
      t = (k + 1) * r
      _box(body, geoms, (0.5 * self.tread, 0.5 * w, 0.5 * t), (xa + (k + 0.5) * self.tread, yc, 0.5 * t), (0.5, 0.5, 0.55, 1.0))
    x_top_end = min(sx - 0.3, xa + run + 2.0)
    _box(body, geoms, (0.5 * (x_top_end - xa - run), 0.5 * w, 0.5 * z_top), (0.5 * (xa + run + x_top_end), yc, 0.5 * z_top),
         (0.45, 0.55, 0.65, 1.0))
    side = 1.0 if rng.random() < 0.5 else -1.0
    h_flank = z_top + 1.6
    x_lo, x_hi = x0, x_top_end
    # solid flank (the higher flight next door) flush against the stair edge
    _box(body, geoms, (0.5 * (x_hi - x_lo), 0.5 * _WALL_T, 0.5 * h_flank), (0.5 * (x_lo + x_hi), yc + side * (0.5 * w + 0.5 * _WALL_T), 0.5 * h_flank), _WALL_RGBA)
    # rail on the open side: a thin sloped wall 0.9 m above the stair nosing line (pads: level rail)
    th = float(np.arctan2(r, self.tread))
    L = float(np.hypot(run, z_top))
    _box(body, geoms, (0.5 * L, 0.03, 0.5 * self.rail_height), (xa + 0.5 * run, yc - side * (0.5 * w + 0.03), 0.5 * z_top + 0.5 * self.rail_height),
         (0.88, 0.70, 0.12, 1.0), euler=(0.0, -th, 0.0))
    origin = np.array([x0 + 0.6, yc, 0.0])
    return TerrainOutput(origin=origin, geometries=geoms)


__all__ = ["CqbCorridorTerrainCfg", "FlankedStairsTerrainCfg"]


_BEAM_RGBA = (0.55, 0.45, 0.30, 1.0)


@dataclass(kw_only=True)
class PlatformBeamTerrainCfg(SubTerrainCfg):
  """Step-up platform followed by a raised balance beam along +X (course: beam_platform_start + beam_01_wide/narrow).

  Since v3 the COMBAT policy freezes in front of the course's 0.15 m platform + beam (the v3+ terrain mix has no
  narrow raised walkway; v1 walked it). Difficulty raises the step and narrows the beam:

  | difficulty | height | beam width | platform depth |
  |------------|--------|------------|----------------|
  | 0          | 0.08 m | 0.60 m     | 1.2 m          |
  | 1          | 0.20 m | 0.20 m     | 0.8 m          |

  A second, lower-difficulty beam section narrows halfway (wide -> narrow, as on the course). Origin: 1.2 m before
  the platform, facing +X.
  """

  height_range: tuple[float, float] = (0.08, 0.20)
  width_range: tuple[float, float] = (0.60, 0.20)
  platform_depth_range: tuple[float, float] = (1.2, 0.8)
  platform_width: float = 1.2

  def function(self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator) -> TerrainOutput:
    body = spec.body("terrain")
    sx, sy = float(self.size[0]), float(self.size[1])
    geoms: list[TerrainGeometry] = []
    lerp = lambda r: r[0] + difficulty * (r[1] - r[0])  # noqa: E731
    h = lerp(self.height_range)
    w = lerp(self.width_range)
    pd = lerp(self.platform_depth_range)
    cy = 0.5 * sy
    _box(body, geoms, (0.5 * sx, 0.5 * sy, 0.5 * _BASE_T), (0.5 * sx, 0.5 * sy, -0.5 * _BASE_T), _FLOOR_RGBA)
    xp = 2.0  # platform front edge
    _box(body, geoms, (0.5 * pd, 0.5 * self.platform_width, 0.5 * h), (xp + 0.5 * pd, cy, 0.5 * h), _BEAM_RGBA)
    xb0, xb1 = xp + pd, sx - 0.8
    xm = xb0 + 0.6 * (xb1 - xb0)
    w2 = max(0.18, 0.7 * w)
    _box(body, geoms, (0.5 * (xm - xb0), 0.5 * w, 0.5 * h), (0.5 * (xb0 + xm), cy, 0.5 * h), _BEAM_RGBA)
    _box(body, geoms, (0.5 * (xb1 - xm), 0.5 * w2, 0.5 * h), (0.5 * (xm + xb1), cy, 0.5 * h), _BEAM_RGBA)
    origin = np.array([xp - 1.2, cy, 0.0])
    return TerrainOutput(origin=origin, geometries=geoms)
