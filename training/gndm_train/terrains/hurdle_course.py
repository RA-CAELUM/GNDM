"""Zero-escape 4-sided concentric pure-RL athletic hurdle ring curriculum (`0.12 -> 0.48 m`).

Builds closed 4-sided square hurdle rings around the central flat spawn pad `(cx, cy)` so
NO MATTER which 360-degree yaw direction G1 spawns or turns, it MUST athletically leap over
the hurdles (zero ±Y escape corridors!) to track commanded velocity and promote levels.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from mjlab.terrains.terrain_generator import SubTerrainCfg, TerrainGeometry, TerrainOutput


def _add_square_ring(
    body: mujoco.MjsBody,
    cx: float,
    cy: float,
    r_inner: float,
    r_outer: float,
    z_bot: float,
    z_top: float,
    color: tuple[float, float, float, float],
    geoms: list[TerrainGeometry],
) -> None:
    """Add 4 non-overlapping box segments forming a closed square ring from `r_inner` to `r_outer`."""
    thick = r_outer - r_inner
    height = z_top - z_bot
    if thick <= 1e-4 or height <= 1e-4 or r_inner <= 1e-4:
        return
    r_mid = 0.5 * (r_inner + r_outer)
    z_mid = 0.5 * (z_bot + z_top)
    # East (+X) and West (-X) walls span full outer Y width [-r_outer, +r_outer]
    for sx in (+1.0, -1.0):
        g = body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=(0.5 * thick, r_outer, 0.5 * height),
            pos=(cx + sx * r_mid, cy, z_mid),
        )
        geoms.append(TerrainGeometry(geom=g, color=color))
    # North (+Y) and South (-Y) walls span inner X width [-r_inner, +r_inner] (zero corner overlap!)
    for sy in (+1.0, -1.0):
        g = body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=(r_inner, 0.5 * thick, 0.5 * height),
            pos=(cx, cy + sy * r_mid, z_mid),
        )
        geoms.append(TerrainGeometry(geom=g, color=color))


@dataclass(kw_only=True)
class HurdleCourseTerrainCfg(SubTerrainCfg):
    """Zero-escape 4-sided concentric hurdle rings scaling from 0.12 m to 0.48 m."""

    hurdle_height_range: tuple[float, float] = (0.12, 0.48)
    hurdle_thickness: float = 0.22
    hurdle_spacing_range: tuple[float, float] = (1.75, 2.25)
    platform_width_range: tuple[float, float] = (1.60, 2.20)
    border_width: float = 0.35

    def function(
        self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
    ) -> TerrainOutput:
        body = spec.body("terrain")
        sx, sy = float(self.size[0]), float(self.size[1])
        cx, cy = 0.5 * sx, 0.5 * sy

        hurdle_h = float(
            self.hurdle_height_range[0] + difficulty * (self.hurdle_height_range[1] - self.hurdle_height_range[0])
        )
        spacing = float(rng.uniform(*self.hurdle_spacing_range))
        r0 = 0.5 * float(rng.uniform(*self.platform_width_range))
        geoms: list[TerrainGeometry] = []

        # Base flat runway slab (top flush at z = 0.0)
        base_thick = 0.20
        base_g = body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=(0.5 * sx, 0.5 * sy, 0.5 * base_thick),
            pos=(cx, cy, -0.5 * base_thick),
        )
        geoms.append(TerrainGeometry(geom=base_g, color=(0.28, 0.42, 0.34, 1.0)))

        # Build concentric 4-sided hurdle rings outward from r0 (0.80..1.10 m) to tile edge
        max_r = 0.5 * min(sx, sy) - self.border_width
        r_in = r0
        ring_idx = 0
        while r_in + self.hurdle_thickness <= max_r:
            rgba = (0.95, 0.72, 0.10, 1.0) if (ring_idx % 2 == 0) else (0.88, 0.36, 0.14, 1.0)
            _add_square_ring(
                body, cx, cy, r_in, r_in + self.hurdle_thickness, 0.0, hurdle_h, rgba, geoms
            )
            r_in += spacing
            ring_idx += 1

        origin = np.array([cx, cy, 0.0], dtype=np.float64)
        return TerrainOutput(origin=origin, geometries=geoms)
