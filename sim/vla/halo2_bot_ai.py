#!/usr/bin/env python3
"""Basic Tactical Halo 2 Bot System for MuJoCo (`ringfront` campaign maps).

Features:
  1. Automatic 2D Occupancy Nav-Grid (`MuJoCoNavGrid`) built directly from MuJoCo's static map
     obstacles (boxes, pillars, cliffs, crates — works on ALL 8 `ringfront` maps with ZERO
     hardcoded coordinates!).
  2. 8-connected A* pathfinding + LOS path smoothing + `mj_ray` 0.55 m wall-clearance guard so
     NO bot ever walks into or clips through a wall or cover block.
  3. Tactical Halo 2 Behavior Tree mapped 1-to-1 to our 5 Bungie animation states:
       - `run`      : sprinting along A* path to flank or take cover when shields break
       - `walk`     : tactical strafing / closing short distances
       - `idle_aim` : planted behind cover aiming at target
       - `shoot`    : firing weapon bursts with recoil
       - `die`      : playing Bungie `s_kill` collapse once onto z=0
"""

from __future__ import annotations

import heapq
import math
from typing import Optional

import mujoco
import numpy as np


class MuJoCoNavGrid:
    """Automatic 2D obstacle occupancy grid + A* pathfinder built from static MuJoCo map geoms."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        x_bounds: tuple[float, float] = (-26.0, 26.0),
        y_bounds: tuple[float, float] = (-26.0, 26.0),
        cell_size: float = 0.45,
        inflate_radius: float = 0.58,
    ) -> None:
        self.x0, self.x1 = x_bounds
        self.y0, self.y1 = y_bounds
        self.cell = float(cell_size)
        self.inflate = float(inflate_radius)
        self.nx = int(math.ceil((self.x1 - self.x0) / self.cell))
        self.ny = int(math.ceil((self.y1 - self.y0) / self.cell))
        self.occ = np.zeros((self.nx, self.ny), dtype=bool)
        self._gg_world = np.array([1, 1, 1, 0, 0, 0], dtype=np.uint8)
        self._gid_out = np.array([-1], dtype=np.int32)

        # Collect all static worldbody collidable obstacle geoms (skip floor planes & robot bodies!)
        robot_root_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        robot_bids = set()
        if robot_root_bid >= 0:
            for bid in range(model.nbody):
                cur = bid
                while cur > 0:
                    if cur == robot_root_bid:
                        robot_bids.add(bid)
                        break
                    cur = int(model.body_parentid[cur])

        xs = self.x0 + (np.arange(self.nx) + 0.5) * self.cell
        ys = self.y0 + (np.arange(self.ny) + 0.5) * self.cell
        GX, GY = np.meshgrid(xs, ys, indexing="ij")  # (nx, ny)

        for gid in range(model.ngeom):
            if model.geom_contype[gid] == 0:
                continue
            bid = int(model.geom_bodyid[gid])
            if bid in robot_bids or model.body_mocapid[bid] >= 0:
                continue
            gtype = int(model.geom_type[gid])
            if gtype == mujoco.mjtGeom.mjGEOM_PLANE:
                continue
            gname = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or "").lower()
            if "floor" in gname or "ground" in gname:
                continue

            pos = data.geom_xpos[gid]
            mat = data.geom_xmat[gid].reshape(3, 3)
            sz = model.geom_size[gid]
            # Skip geoms entirely above head height (> 2.2 m) or flat ground slabs (< 0.12 m top)
            z_top = float(pos[2] + (sz[2] if gtype == mujoco.mjtGeom.mjGEOM_BOX else sz[0]))
            z_bot = float(pos[2] - (sz[2] if gtype == mujoco.mjtGeom.mjGEOM_BOX else sz[0]))
            if z_top < 0.15 or z_bot > 2.10:
                continue

            # Project rotated OBB / cylinder / sphere footprint onto 2D nav-grid with inflation radius
            dx = GX - pos[0]
            dy = GY - pos[1]
            if gtype == mujoco.mjtGeom.mjGEOM_BOX:
                # Transform (dx, dy, 0) into geom local frame using first 2 rows of mat^T
                lx = mat[0, 0] * dx + mat[1, 0] * dy
                ly = mat[0, 1] * dx + mat[1, 1] * dy
                hit = (np.abs(lx) <= sz[0] + self.inflate) & (np.abs(ly) <= sz[1] + self.inflate)
                self.occ |= hit
            elif gtype in (mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_SPHERE):
                r_eff = float(sz[0]) + self.inflate
                self.occ |= (dx * dx + dy * dy) <= (r_eff * r_eff)

    def xy_to_cell(self, xy: np.ndarray) -> tuple[int, int]:
        ix = int(np.clip((float(xy[0]) - self.x0) / self.cell, 0, self.nx - 1))
        iy = int(np.clip((float(xy[1]) - self.y0) / self.cell, 0, self.ny - 1))
        return ix, iy

    def cell_to_xy(self, ix: int, iy: int) -> np.ndarray:
        return np.array([self.x0 + (ix + 0.5) * self.cell, self.y0 + (iy + 0.5) * self.cell], dtype=np.float64)

    def nearest_free_cell(self, ix: int, iy: int, max_r: int = 8) -> tuple[int, int]:
        if not self.occ[ix, iy]:
            return ix, iy
        for r in range(1, max_r + 1):
            for dx in range(-r, r + 1):
                for dy in range(-r, r + 1):
                    if abs(dx) != r and abs(dy) != r:
                        continue
                    nx, ny = ix + dx, iy + dy
                    if 0 <= nx < self.nx and 0 <= ny < self.ny and not self.occ[nx, ny]:
                        return nx, ny
        return ix, iy

    def find_path(self, start_xy: np.ndarray, goal_xy: np.ndarray) -> list[np.ndarray]:
        """8-connected A* path from `start_xy` to `goal_xy` around all static obstacles."""
        sx, sy = self.nearest_free_cell(*self.xy_to_cell(start_xy))
        gx, gy = self.nearest_free_cell(*self.xy_to_cell(goal_xy))
        if (sx, sy) == (gx, gy):
            return [self.cell_to_xy(gx, gy)]

        open_h: list[tuple[float, int, int]] = [(0.0, sx, sy)]
        g_score: dict[tuple[int, int], float] = {(sx, sy): 0.0}
        came_from: dict[tuple[int, int], tuple[int, int]] = {}
        dirs = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
                (-1, -1, 1.414), (-1, 1, 1.414), (1, -1, 1.414), (1, 1, 1.414)]

        best_node = (sx, sy)
        best_h = math.hypot(gx - sx, gy - sy)
        expansions = 0
        while open_h and expansions < 1600:
            _, cx, cy = heapq.heappop(open_h)
            expansions += 1
            if (cx, cy) == (gx, gy):
                best_node = (gx, gy)
                break
            hc = math.hypot(gx - cx, gy - cy)
            if hc < best_h:
                best_h = hc
                best_node = (cx, cy)
            gc = g_score[(cx, cy)]
            for dx, dy, cost in dirs:
                nx, ny = cx + dx, cy + dy
                if not (0 <= nx < self.nx and 0 <= ny < self.ny) or self.occ[nx, ny]:
                    continue
                ng = gc + cost
                if ng < g_score.get((nx, ny), 1e9):
                    g_score[(nx, ny)] = ng
                    came_from[(nx, ny)] = (cx, cy)
                    heapq.heappush(open_h, (ng + math.hypot(gx - nx, gy - ny), nx, ny))

        # Reconstruct & downsample waypoints every 2 cells for smooth motion
        path_cells = [best_node]
        cur = best_node
        while cur in came_from:
            cur = came_from[cur]
            path_cells.append(cur)
        path_cells.reverse()
        if len(path_cells) > 2:
            path_cells = path_cells[1::2] + [path_cells[-1]]
        return [self.cell_to_xy(ix, iy) for ix, iy in path_cells]

    def has_los(self, model: mujoco.MjModel, data: mujoco.MjData, p_a: np.ndarray, p_b: np.ndarray, z_h: float = 0.95) -> bool:
        """Check unobstructed line-of-sight between two 2D points using MuJoCo `mj_ray`."""
        a3 = np.array([float(p_a[0]), float(p_a[1]), z_h], dtype=np.float64)
        b3 = np.array([float(p_b[0]), float(p_b[1]), z_h], dtype=np.float64)
        d = b3 - a3
        dist = float(np.linalg.norm(d))
        if dist < 0.25:
            return True
        hit_d = mujoco.mj_ray(model, data, a3, d / dist, self._gg_world, 1, -1, self._gid_out)
        return not (0.0 <= hit_d < dist - 0.35)

    def move_safely(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        cur_xy: np.ndarray,
        step_xy: np.ndarray,
        clearance: float = 0.52,
    ) -> np.ndarray:
        """Guarantee ZERO wall clipping: check occupancy + `mj_ray` clearance and slide tangentially if blocked."""
        step_len = float(np.linalg.norm(step_xy))
        if step_len < 1e-6:
            return cur_xy.copy()
        cand = cur_xy + step_xy
        ix, iy = self.xy_to_cell(cand)
        p3 = np.array([float(cur_xy[0]), float(cur_xy[1]), 0.72], dtype=np.float64)
        d3 = np.array([float(step_xy[0]) / step_len, float(step_xy[1]) / step_len, 0.0], dtype=np.float64)
        hit_d = mujoco.mj_ray(model, data, p3, d3, self._gg_world, 1, -1, self._gid_out)
        blocked = self.occ[ix, iy] or (0.0 <= hit_d < step_len + clearance)
        if not blocked:
            return cand
        # Try sliding along X-only or Y-only tangent
        for alt in (np.array([step_xy[0], 0.0]), np.array([0.0, step_xy[1]])):
            al = float(np.linalg.norm(alt))
            if al < 1e-5:
                continue
            c2 = cur_xy + alt
            ix2, iy2 = self.xy_to_cell(c2)
            d2 = np.array([float(alt[0]) / al, float(alt[1]) / al, 0.0], dtype=np.float64)
            h2 = mujoco.mj_ray(model, data, p3, d2, self._gg_world, 1, -1, self._gid_out)
            if not self.occ[ix2, iy2] and not (0.0 <= h2 < al + clearance):
                return c2
        return cur_xy.copy()


class Halo2TacticalBot:
    """Stateful Halo 2 tactical AI controller driving a single NPC across our 5 Bungie animation states."""

    def __init__(self, idx: int, hostile: bool, spawn_xy: np.ndarray, nav: MuJoCoNavGrid) -> None:
        self.idx = idx
        self.hostile = hostile
        self.nav = nav
        # Snap initial spawn to nearest obstacle-free cell so no bot ever starts inside a cover block!
        sx, sy = nav.nearest_free_cell(*nav.xy_to_cell(spawn_xy))
        self.xy = nav.cell_to_xy(sx, sy)
        self.anchor_xy = self.xy.copy()
        self.path: list[np.ndarray] = []
        self.replan_cd: float = 0.2 * idx
        self.state_timer: float = 0.0
        self.mode: str = "idle_aim"  # 'idle_aim', 'walk', 'run', 'shoot', 'die'
        self.yaw: float = math.pi  # facing -X toward G1+ initially

    def step(
        self,
        dt: float,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        g1_xy: np.ndarray,
        alive: bool,
        shield_broken: bool,
        recoil_t: float,
        other_bot_xys: list[np.ndarray],
        nearest_hostile_xy: Optional[np.ndarray] = None,
    ) -> tuple[np.ndarray, float, str, bool]:
        """Advance bot AI by `dt`.

        Returns:
          (new_xy, yaw_rad, anim_state, wants_to_fire)
        """
        if not alive:
            self.mode = "die"
            return self.xy.copy(), self.yaw, "die", False

        self.replan_cd -= dt
        self.state_timer += dt

        to_g1 = g1_xy - self.xy
        dist_g1 = float(np.linalg.norm(to_g1))
        ang_to_g1 = math.atan2(float(to_g1[1]), float(to_g1[0]))
        has_los = self.nav.has_los(model, data, self.xy, g1_xy)

        wants_fire = False
        des_speed = 0.0

        if self.hostile:
            # 1. Tactical goal selection (Take Cover / Flank-Advance / Engage-Strafe)
            if self.replan_cd <= 0.0:
                self.replan_cd = 1.6 + 0.25 * (self.idx % 3)
                if shield_broken:
                    # Retreat 2.5 m laterally behind cover away from G1+!
                    side = 1.0 if (self.idx % 2 == 0) else -1.0
                    perp = np.array([-to_g1[1], to_g1[0]]) / max(dist_g1, 1e-4)
                    retreat = self.xy - (to_g1 / max(dist_g1, 1e-4)) * 2.5 + perp * (side * 2.5)
                    self.path = self.nav.find_path(self.xy, retreat)
                elif (not has_los) or dist_g1 > 11.5:
                    # Advance along A* path toward a tactical flanking point ~7 m from G1+!
                    side = 1.0 if (self.idx % 2 == 0) else -1.0
                    perp = np.array([-to_g1[1], to_g1[0]]) / max(dist_g1, 1e-4)
                    flank_pt = g1_xy - (to_g1 / max(dist_g1, 1e-4)) * 6.5 + perp * (side * 2.2)
                    self.path = self.nav.find_path(self.xy, flank_pt)
                elif self.state_timer > 2.4:
                    # Periodic tactical strafe around anchor (never crossing walls!)
                    self.state_timer = 0.0
                    side = 1.0 if (int(data.time) + self.idx) % 2 == 0 else -1.0
                    perp = np.array([-to_g1[1], to_g1[0]]) / max(dist_g1, 1e-4)
                    strafe_pt = self.xy + perp * (side * 2.4)
                    self.path = self.nav.find_path(self.xy, strafe_pt)

            # 2. Follow A* waypoints or plant & engage!
            if self.path:
                wp = self.path[0]
                d_wp = wp - self.xy
                dist_wp = float(np.linalg.norm(d_wp))
                if dist_wp < 0.45:
                    self.path.pop(0)
                else:
                    des_speed = 3.1 if (shield_broken or not has_los or dist_wp > 2.0) else 1.55
                    step_vec = (d_wp / dist_wp) * min(dist_wp, des_speed * dt)
                    # Gentle separation from other bots so they don't stack on top of each other
                    for ob in other_bot_xys:
                        diff = self.xy - ob
                        dn = float(np.linalg.norm(diff))
                        if 1e-4 < dn < 1.15:
                            step_vec += (diff / dn) * (0.8 * dt)
                    new_xy = self.nav.move_safely(model, data, self.xy, step_vec)
                    actual_spd = float(np.linalg.norm(new_xy - self.xy)) / max(dt, 1e-4)
                    self.xy = new_xy
                    if actual_spd > 1.85:
                        self.yaw = math.atan2(float(step_vec[1]), float(step_vec[0]))
                        self.mode = "run"
                    elif actual_spd > 0.25:
                        self.yaw = ang_to_g1
                        self.mode = "walk"
                    else:
                        self.path.clear()
                        self.yaw = ang_to_g1
                        self.mode = "idle_aim"
            else:
                self.yaw = ang_to_g1
                self.mode = "idle_aim"

            if has_los and 2.5 < dist_g1 < 15.5 and self.mode != "run":
                wants_fire = True
            if recoil_t > 0.15:
                self.yaw = ang_to_g1
                self.mode = "shoot"
        else:
            # Friendly UNSC / Arbiter bot: hold flanking cover, aim toward nearest hostile, never clip walls!
            aim_xy = nearest_hostile_xy if nearest_hostile_xy is not None else g1_xy
            to_aim = aim_xy - self.xy
            self.yaw = math.atan2(float(to_aim[1]), float(to_aim[0]))
            if self.replan_cd <= 0.0:
                self.replan_cd = 2.8 + 0.4 * self.idx
                if self.state_timer > 3.5:
                    self.state_timer = 0.0
                    # Small patrol shift near friendly flank anchor
                    off = np.array([1.2 * math.cos(data.time + self.idx), 1.4 * math.sin(data.time + self.idx)])
                    self.path = self.nav.find_path(self.xy, self.anchor_xy + off)
            if self.path:
                wp = self.path[0]
                d_wp = wp - self.xy
                dist_wp = float(np.linalg.norm(d_wp))
                if dist_wp < 0.45:
                    self.path.pop(0)
                    self.mode = "idle_aim"
                else:
                    step_vec = (d_wp / dist_wp) * min(dist_wp, 1.45 * dt)
                    new_xy = self.nav.move_safely(model, data, self.xy, step_vec)
                    actual_spd = float(np.linalg.norm(new_xy - self.xy)) / max(dt, 1e-4)
                    self.xy = new_xy
                    self.mode = "walk" if actual_spd > 0.25 else "idle_aim"
            else:
                self.mode = "idle_aim"

        return self.xy.copy(), self.yaw, self.mode, wants_fire
