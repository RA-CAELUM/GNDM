"""Zero-escape 4-sided concentric elevated parkour gap-jump platforms (`0.25 -> 1.15 m` gaps).

Spawns the G1 on an elevated central rooftop pad (`z = 0.65 m`) surrounded by concentric
elevated landing rings separated by real open drop-off pits (`z = 0.0 m`). No matter which
direction the G1 runs, it must detect the gap edge with its local `height_scan` and leap
across to land on the next elevated platform.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from mjlab.terrains.terrain_generator import SubTerrainCfg, TerrainGeometry, TerrainOutput

from .hurdle_course import _add_square_ring


@dataclass(kw_only=True)
class ParkourGapPlatformsTerrainCfg(SubTerrainCfg):
    """Concentric elevated platforms separated by real open gap-jump chasms."""

    gap_width_range: tuple[float, float] = (0.22, 1.10)
    ring_depth_range: tuple[float, float] = (1.10, 1.45)
    platform_height: float = 0.65
    spawn_width_range: tuple[float, float] = (1.60, 2.00)
    border_width: float = 0.25

    def function(
        self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
    ) -> TerrainOutput:
        body = spec.body("terrain")
        sx, sy = float(self.size[0]), float(self.size[1])
        cx, cy = 0.5 * sx, 0.5 * sy

        gap_w = float(
            self.gap_width_range[0] + difficulty * (self.gap_width_range[1] - self.gap_width_range[0])
        )
        r0 = 0.5 * float(rng.uniform(*self.spawn_width_range))
        h = float(self.platform_height)
        geoms: list[TerrainGeometry] = []

        # Pit floor at z = 0.0 (deep drop below the elevated gap decks)
        base_thick = 0.20
        base_g = body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=(0.5 * sx, 0.5 * sy, 0.5 * base_thick),
            pos=(cx, cy, -0.5 * base_thick),
        )
        geoms.append(TerrainGeometry(geom=base_g, color=(0.18, 0.20, 0.24, 1.0)))

        # Central elevated spawn deck (top flush at z = h)
        sp_g = body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=(r0, r0, 0.5 * h),
            pos=(cx, cy, 0.5 * h),
        )
        geoms.append(TerrainGeometry(geom=sp_g, color=(0.24, 0.29, 0.36, 1.0)))

        # Concentric elevated landing rings separated by real open gaps of width `gap_w`
        max_r = 0.5 * min(sx, sy) - self.border_width
        r_in = r0 + gap_w
        idx = 0
        while r_in + 0.65 < max_r:
            depth = min(float(rng.uniform(*self.ring_depth_range)), max_r - r_in)
            rgba = (0.86, 0.42, 0.12, 1.0) if (idx % 2 == 0) else (0.24, 0.29, 0.36, 1.0)
            _add_square_ring(body, cx, cy, r_in, r_in + depth, 0.0, h, rgba, geoms)
            r_in += depth + gap_w
            idx += 1

        origin = np.array([cx, cy, h], dtype=np.float64)
        return TerrainOutput(origin=origin, geometries=geoms)
