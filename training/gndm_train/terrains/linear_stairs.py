"""Straight bidirectional ascending staircase terrain matching GNDM's paintball arena.

Unlike `BoxInvertedPyramidStairsTerrainCfg` (where a 3 m flat pit + 4 corners cause
diagonal corner collisions), `LinearStairsTerrainCfg` spawns G1 on a compact `1.4 m`
central flat pad with wide full-tile ascending staircases going UP in both `+X` and `-X`
directions (exact `0.32 m` tread width, `0.04 -> 0.20 m` curriculum step height).
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from mjlab.terrains.terrain_generator import SubTerrainCfg, TerrainGeometry, TerrainOutput


@dataclass(kw_only=True)
class LinearStairsTerrainCfg(SubTerrainCfg):
    """Wide straight ascending staircase in both +X and -X from a compact central landing."""

    step_height_range: tuple[float, float] = (0.04, 0.20)
    step_width: float = 0.32
    platform_width: float = 1.40
    border_width: float = 0.50

    def function(
        self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
    ) -> TerrainOutput:
        del rng
        body = spec.body("terrain")
        sx, sy = float(self.size[0]), float(self.size[1])
        cx, cy = 0.5 * sx, 0.5 * sy

        step_h = float(
            self.step_height_range[0] + difficulty * (self.step_height_range[1] - self.step_height_range[0])
        )
        half_plat = 0.5 * self.platform_width
        usable_run = max(0.0, 0.5 * sx - half_plat - self.border_width)
        num_steps = max(1, int(usable_run // self.step_width))

        geoms: list[TerrainGeometry] = []

        # Base floor slab under central landing (top flush at z = 0.0)
        base_thick = 0.20
        base_g = body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=(0.5 * sx, 0.5 * sy, 0.5 * base_thick),
            pos=(cx, cy, -0.5 * base_thick),
        )
        geoms.append(TerrainGeometry(geom=base_g, color=(0.35, 0.42, 0.50, 1.0)))

        # Ascending treads along BOTH +X and -X across full Y width (zero corner traps!)
        for k in range(num_steps):
            top_z = (k + 1) * step_h
            box_h = top_z + base_thick
            z_mid = top_z - 0.5 * box_h
            offset_x = half_plat + (k + 0.5) * self.step_width
            shade = 0.38 + 0.35 * (k / max(num_steps - 1, 1))
            rgba = (shade * 0.85, shade * 0.92, shade, 1.0)

            for sign in (+1.0, -1.0):
                g = body.add_geom(
                    type=mujoco.mjtGeom.mjGEOM_BOX,
                    size=(0.5 * self.step_width, 0.5 * sy, 0.5 * box_h),
                    pos=(cx + sign * offset_x, cy, z_mid),
                )
                geoms.append(TerrainGeometry(geom=g, color=rgba))

        # Top landing deck on both ends (+X and -X) flush with the highest step
        top_deck_z = num_steps * step_h
        rem_x = max(0.10, 0.5 * sx - (half_plat + num_steps * self.step_width))
        deck_h = top_deck_z + base_thick
        deck_z_mid = top_deck_z - 0.5 * deck_h
        deck_offset = half_plat + num_steps * self.step_width + 0.5 * rem_x
        for sign in (+1.0, -1.0):
            dg = body.add_geom(
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=(0.5 * rem_x, 0.5 * sy, 0.5 * deck_h),
                pos=(cx + sign * deck_offset, cy, deck_z_mid),
            )
            geoms.append(TerrainGeometry(geom=dg, color=(0.45, 0.55, 0.65, 1.0)))

        origin = np.array([cx, cy, 0.0], dtype=np.float64)
        return TerrainOutput(origin=origin, geometries=geoms)
