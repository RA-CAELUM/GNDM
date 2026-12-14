"""Repeating paintball barrier hurdles terrain for legged jump/vault training.

Spawns G1 on a compact `1.4 m` central flat pad with full-width low paintball hurdles
spaced along both `+X` and `-X` (`0.10 -> 0.38 m` curriculum height, `0.22 m` thick,
`2.0 m` spacing) so the policy sees approaching barriers in its `height_scan` and
learns clean two-foot takeoff, mid-air tuck clearance, and stable landing.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from mjlab.terrains.terrain_generator import SubTerrainCfg, TerrainGeometry, TerrainOutput


@dataclass(kw_only=True)
class BarrierHurdleTerrainCfg(SubTerrainCfg):
    """Flat paintball lane with repeating jumpable hurdles along +X and -X."""

    hurdle_height_range: tuple[float, float] = (0.10, 0.38)
    hurdle_thickness: float = 0.22
    hurdle_spacing: float = 2.00
    platform_width: float = 1.40
    border_width: float = 0.50

    def function(
        self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
    ) -> TerrainOutput:
        del rng
        body = spec.body("terrain")
        sx, sy = float(self.size[0]), float(self.size[1])
        cx, cy = 0.5 * sx, 0.5 * sy

        hurdle_h = float(
            self.hurdle_height_range[0] + difficulty * (self.hurdle_height_range[1] - self.hurdle_height_range[0])
        )
        geoms: list[TerrainGeometry] = []

        # Base flat floor slab (top flush at z = 0.0)
        base_thick = 0.20
        base_g = body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=(0.5 * sx, 0.5 * sy, 0.5 * base_thick),
            pos=(cx, cy, -0.5 * base_thick),
        )
        geoms.append(TerrainGeometry(geom=base_g, color=(0.30, 0.44, 0.34, 1.0)))

        # Repeating full-width low hurdles along +X and -X outside the central spawn pad
        start_x = 0.5 * self.platform_width + 0.65
        max_x = 0.5 * sx - self.border_width - 0.5 * self.hurdle_thickness
        n_hurdles = max(1, int((max_x - start_x) // self.hurdle_spacing) + 1)
        for k in range(n_hurdles):
            ox = start_x + k * self.hurdle_spacing
            if ox > max_x:
                break
            rgba = (0.90, 0.62, 0.12, 1.0) if (k % 2 == 0) else (0.85, 0.32, 0.18, 1.0)
            for sign in (+1.0, -1.0):
                hg = body.add_geom(
                    type=mujoco.mjtGeom.mjGEOM_BOX,
                    size=(0.5 * self.hurdle_thickness, 0.5 * sy - 0.10, 0.5 * hurdle_h),
                    pos=(cx + sign * ox, cy, 0.5 * hurdle_h),
                )
                geoms.append(TerrainGeometry(geom=hg, color=rgba))

        origin = np.array([cx, cy, 0.0], dtype=np.float64)
        return TerrainOutput(origin=origin, geometries=geoms)
