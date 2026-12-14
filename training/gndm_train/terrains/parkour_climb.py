"""Zero-escape 4-sided concentric climbable tactical crate / platform rings (`0.14 -> 0.44 m`).

Builds closed 4-sided concentric crate terraces around the central flat spawn pad `(cx, cy)`
so NO MATTER which 360-degree direction G1 spawns or turns, it MUST climb UP onto raised
tactical crates (zero ±Y escape corridors!):
  - Type A (Up-and-Over Crate Ring, 50%): climb UP onto raised ring (`step_h`, `1.25 m` wide),
    run across its top, drop/jump DOWN to `z = 0.0` moat, and climb UP outer crate ring.
  - Type B (Two-Tier Concentric Sniper Stack, 50%): climb UP Tier-1 ring (`step_h`),
    then climb UP Tier-2 outer terrace (`2 * step_h`, up to `0.84 m` elevated perch!).
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from mjlab.terrains.terrain_generator import SubTerrainCfg, TerrainGeometry, TerrainOutput

from .hurdle_course import _add_square_ring


@dataclass(kw_only=True)
class ClimbBoxesTerrainCfg(SubTerrainCfg):
    """Zero-escape 4-sided concentric climbable crates, stepped perches, and drop-offs."""

    step_height_range: tuple[float, float] = (0.14, 0.44)
    crate_depth_range: tuple[float, float] = (1.15, 1.45)
    gap_runway_range: tuple[float, float] = (1.05, 1.35)
    platform_width_range: tuple[float, float] = (1.60, 2.20)
    two_tier_prob: float = 0.50
    border_width: float = 0.25

    def function(
        self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
    ) -> TerrainOutput:
        body = spec.body("terrain")
        sx, sy = float(self.size[0]), float(self.size[1])
        cx, cy = 0.5 * sx, 0.5 * sy

        step_h = float(
            self.step_height_range[0] + difficulty * (self.step_height_range[1] - self.step_height_range[0])
        )
        r0 = 0.5 * float(rng.uniform(*self.platform_width_range))
        two_tier = bool(rng.random() < self.two_tier_prob)
        geoms: list[TerrainGeometry] = []

        # Base flat floor slab (top flush at z = 0.0)
        base_thick = 0.20
        base_g = body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=(0.5 * sx, 0.5 * sy, 0.5 * base_thick),
            pos=(cx, cy, -0.5 * base_thick),
        )
        geoms.append(TerrainGeometry(geom=base_g, color=(0.27, 0.36, 0.32, 1.0)))

        max_r = 0.5 * min(sx, sy) - self.border_width
        if two_tier:
            # Closed Tier-1 ring (z = t1_h) -> Closed Tier-2 outer terrace (z = 2 * t1_h)!
            t1_h = min(step_h, 0.42)
            t2_h = 2.0 * t1_h
            d1 = float(rng.uniform(*self.crate_depth_range))
            r1 = min(r0 + d1, max_r - 0.80)
            _add_square_ring(body, cx, cy, r0, r1, 0.0, t1_h, (0.58, 0.44, 0.28, 1.0), geoms)
            if r1 + 0.50 < max_r:
                _add_square_ring(body, cx, cy, r1, max_r, 0.0, t2_h, (0.42, 0.48, 0.32, 1.0), geoms)
        else:
            # Repeating closed up-and-over crate rings separated by floor moats
            r_in = r0
            idx = 0
            while r_in + 0.70 < max_r:
                depth = min(float(rng.uniform(*self.crate_depth_range)), max_r - r_in)
                rgba = (0.55, 0.42, 0.26, 1.0) if (idx % 2 == 0) else (0.36, 0.46, 0.34, 1.0)
                _add_square_ring(body, cx, cy, r_in, r_in + depth, 0.0, step_h, rgba, geoms)
                r_in += depth + float(rng.uniform(*self.gap_runway_range))
                idx += 1

        origin = np.array([cx, cy, 0.0], dtype=np.float64)
        return TerrainOutput(origin=origin, geometries=geoms)
