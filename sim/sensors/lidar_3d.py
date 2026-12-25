#!/usr/bin/env python3
"""360-degree 3D LiDAR sensor (Unitree G1 Livox Mid-360 style) for MuJoCo.

Uses MuJoCo's native C++ batched `mujoco.mj_multiRay` (~1.5 ms for 360 rays on CPU,
zero OpenGL context required) to scan all 360° around G1, maintain a thread-safe
rolling world-frame elevation map, classify stairs/ramps/flat terrain, feed the
17x11 `height_scan` observation to `StairPolicyRouter`, and render a top-down
360° tactical radar minimap for `gameplay_viewer.py`.
"""

from __future__ import annotations

import math
import threading
import time
from typing import Literal

import mujoco
import numpy as np

from sim.sensors.head_rgbd import TerrainAssessment, TerrainLabel


class Lidar3DSensor:
    """Livox Mid-360-inspired 360° 3D LiDAR mounted on Unitree G1's torso/head mast."""

    def __init__(
        self,
        mj_model: mujoco.MjModel,
        *,
        mount_body: str = "torso_link",
        mount_offset_local: tuple[float, float, float] = (0.04, 0.0, 0.53),
        n_azimuth: int = 36,
        elevation_deg: tuple[float, ...] = (-60.0, -52.0, -45.0, -38.0, -31.0, -24.0, -17.0, -10.0, -2.0, 8.0),
        max_range_m: float = 12.0,
        min_range_m: float = 0.22,
        map_res_m: float = 0.08,
        map_radius_m: float = 4.5,
    ) -> None:
        self.mj_model = mj_model
        self.mount_body_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, mount_body)
        self.pelvis_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.torso_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        if self.mount_body_id < 0:
            self.mount_body_id = self.pelvis_id
        if self.torso_id < 0:
            self.torso_id = self.pelvis_id

        self.mount_offset = np.asarray(mount_offset_local, dtype=np.float64)
        self.max_range_m = float(max_range_m)
        self.min_range_m = float(min_range_m)

        # Collect all G1 + M4A1 body IDs so self-hits are filtered cleanly
        self._robot_bodies: set[int] = set()
        if self.pelvis_id >= 0:
            for b in range(mj_model.nbody):
                cur = b
                while cur > 0:
                    if cur == self.pelvis_id:
                        self._robot_bodies.add(b)
                        break
                    cur = int(mj_model.body_parentid[cur])

        # Precompute unit ray directions in yaw-aligned sensor frame (n_rays, 3)
        az = np.linspace(0.0, 2.0 * math.pi, int(n_azimuth), endpoint=False, dtype=np.float64)
        el = np.radians(np.asarray(elevation_deg, dtype=np.float64))
        aa, ee = np.meshgrid(az, el)
        self._local_dirs = np.stack(
            [np.cos(ee) * np.cos(aa), np.cos(ee) * np.sin(aa), np.sin(ee)], axis=-1
        ).reshape(-1, 3)
        self.n_rays = int(self._local_dirs.shape[0])

        # Pre-allocated buffers for mj_multiRay (zero per-scan allocation overhead)
        self._world_dirs = np.zeros((self.n_rays, 3), dtype=np.float64)
        self._geomid_buf = np.full(self.n_rays, -1, dtype=np.int32)
        self._dist_buf = np.full(self.n_rays, -1.0, dtype=np.float64)
        self._scan_phase = 0

        # Precompute 17x11 height_scan grid matching IsaacLab & mjlab ([-0.8..+0.8] x [-0.5..+0.5])
        _ix = np.round(np.arange(-0.8, 0.8 + 1e-6, 0.1), 4)
        _iy = np.round(np.arange(-0.5, 0.5 + 1e-6, 0.1), 4)
        _gx, _gy = np.meshgrid(_ix, _iy, indexing="xy")
        self._isaac_grid_xy = np.stack([_gx.reshape(-1), _gy.reshape(-1)], axis=-1).astype(np.float64)

        # Thread-safe rolling world-frame ground elevation map (0.08 m cells -> median Z)
        self._map_lock = threading.Lock()
        self._map_res = float(map_res_m)
        self._map_radius_sq = float(map_radius_m) ** 2
        self._world_elev_map: dict[tuple[int, int], float] = {}
        # Optional map hygiene (`reject_walls`), from LiDAR returns only: cells with returns well above the pelvis are
        # walls / doors, not ground, and cells that beams now pass through are forgotten (opened doors, moved crates).
        self.reject_walls = False
        self._wall_top: dict[tuple[int, int], float] = {}
        self._pass_count: dict[tuple[int, int], int] = {}
        self._last_points_w = np.zeros((0, 3), dtype=np.float32)
        self._last_hit_count = 0
        self._last_scan_ms = 0.0
        self._last_assessment = TerrainAssessment()

        # Precompute subtle angular jitter across frames to fill inter-ring gaps densely
        self._phase_offsets_rad = np.radians(np.array([0.0, 2.5, 5.0, 1.25, 3.75, 6.25], dtype=np.float64))

    @property
    def available(self) -> bool:
        return self.mount_body_id >= 0

    @property
    def last_hit_count(self) -> int:
        return self._last_hit_count

    @property
    def last_scan_ms(self) -> float:
        return self._last_scan_ms

    def clear_map(self) -> None:
        with self._map_lock:
            self._world_elev_map.clear()
            self._wall_top.clear()
            self._pass_count.clear()
            self._last_points_w = np.zeros((0, 3), dtype=np.float32)

    def scan(self, data: mujoco.MjData) -> TerrainAssessment:
        """Run one 360° batched `mj_multiRay` scan, update the rolling terrain map & classify terrain."""
        if not self.available:
            return self._last_assessment

        t0 = time.perf_counter()
        p_body = data.xpos[self.mount_body_id]
        R_body = data.xmat[self.mount_body_id].reshape(3, 3)
        sensor_pos = p_body + R_body @ self.mount_offset

        # Rotate ray fan by pelvis heading + tiny multi-frame azimuth dither for dense stair coverage
        R_pel = data.xmat[self.pelvis_id].reshape(3, 3)
        pel_pos = data.xpos[self.pelvis_id]
        yaw = math.atan2(float(R_pel[1, 0]), float(R_pel[0, 0]))
        dither = float(self._phase_offsets_rad[self._scan_phase % len(self._phase_offsets_rad)])
        self._scan_phase += 1
        cy, sy = math.cos(yaw + dither), math.sin(yaw + dither)
        R_yaw = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        np.matmul(self._local_dirs, R_yaw.T, out=self._world_dirs)

        self._geomid_buf.fill(-1)
        self._dist_buf.fill(-1.0)
        mujoco.mj_multiRay(
            self.mj_model,
            data,
            sensor_pos,
            self._world_dirs.reshape(-1),
            None,
            True,
            int(self.mount_body_id),
            self._geomid_buf,
            self._dist_buf,
            None,
            self.n_rays,
            self.max_range_m,
        )

        # Keep valid non-robot hits within [min_range_m, max_range_m]
        valid = (self._dist_buf >= self.min_range_m) & (self._dist_buf <= self.max_range_m) & (self._geomid_buf >= 0)
        if np.any(valid):
            v_idx = np.flatnonzero(valid)
            gids = self._geomid_buf[v_idx]
            body_ids = self.mj_model.geom_bodyid[gids]
            keep = np.array([int(b) not in self._robot_bodies for b in body_ids], dtype=bool)
            v_idx = v_idx[keep]
            pts_w = sensor_pos[None, :] + self._world_dirs[v_idx] * self._dist_buf[v_idx, None]
        else:
            pts_w = np.zeros((0, 3), dtype=np.float64)

        self._last_hit_count = int(pts_w.shape[0])
        self._last_scan_ms = (time.perf_counter() - t0) * 1000.0

        # Update thread-safe rolling world elevation map (filter out tall walls/ceilings > pelvis_z + 0.45 m
        # so vertical handrails & upper ceilings don't corrupt walkable ground elevation!)
        px, py, pz = float(pel_pos[0]), float(pel_pos[1]), float(pel_pos[2])
        inv_r = 1.0 / self._map_res
        cell_buckets: dict[tuple[int, int], list[float]] = {}
        if pts_w.shape[0] > 0:
            dx = pts_w[:, 0] - px
            dy = pts_w[:, 1] - py
            dz = pts_w[:, 2] - pz
            gmask = (dx * dx + dy * dy <= self._map_radius_sq) & (dz >= -1.6) & (dz <= 0.42)
            gpts = pts_w[gmask]
            if gpts.shape[0] > 0:
                cxs = np.floor(gpts[:, 0] * inv_r).astype(np.int32)
                cys = np.floor(gpts[:, 1] * inv_r).astype(np.int32)
                zs = gpts[:, 2]
                for cx_i, cy_i, z_v in zip(cxs.tolist(), cys.tolist(), zs.tolist()):
                    cell_buckets.setdefault((cx_i, cy_i), []).append(z_v)

        wall_hits: dict[tuple[int, int], float] = {}
        passed: list[tuple[tuple[int, int], float]] = []
        if self.reject_walls:
            wall_hits = self._wall_returns(pts_w, pel_pos)
            passed = self._cells_passed(sensor_pos)

        with self._map_lock:
            if self.reject_walls:
                self._update_walls_locked(cell_buckets, wall_hits, passed)
            self._last_points_w = pts_w.astype(np.float32)
            for key, zlist in cell_buckets.items():
                z_med = float(np.median(zlist))
                prev = self._world_elev_map.get(key)
                self._world_elev_map[key] = z_med if prev is None else (0.65 * z_med + 0.35 * prev)
            # Prune distant cells beyond radius + 1 m
            if len(self._world_elev_map) > 3600:
                cx0, cy0 = int(math.floor(px * inv_r)), int(math.floor(py * inv_r))
                max_c2 = int(((math.sqrt(self._map_radius_sq) + 1.0) * inv_r) ** 2)
                self._world_elev_map = {
                    k: v
                    for k, v in self._world_elev_map.items()
                    if (k[0] - cx0) ** 2 + (k[1] - cy0) ** 2 <= max_c2
                }
            wmap_snap = dict(self._world_elev_map)

        assessment = self._classify_forward_terrain(data, wmap_snap)
        self._last_assessment = assessment
        return assessment

    # -- wall rejection ------------------------------------------------------------------------------------------
    WALL_MIN_DZ = 0.42   # returns this far above the pelvis (~1.15 m above the floor) cannot be steppable ground
    WALL_MAX_DZ = 1.00   # ... and above this they may be lintels / ceilings over walkable floor
    CLEAR_SCANS = 3      # consecutive scans with a beam through a cell, and no return from it, before it is dropped

    def _wall_returns(self, pts_w: np.ndarray, pel_pos: np.ndarray) -> dict[tuple[int, int], float]:
        """{cell: highest return} over the returns in the wall height band."""
        out: dict[tuple[int, int], float] = {}
        dz = pts_w[:, 2] - pel_pos[2]
        near = (pts_w[:, 0] - pel_pos[0]) ** 2 + (pts_w[:, 1] - pel_pos[1]) ** 2 <= self._map_radius_sq
        hi = pts_w[near & (dz > self.WALL_MIN_DZ) & (dz < self.WALL_MAX_DZ)]
        cells = np.floor(hi[:, :2] / self._map_res).astype(np.int64)
        for cx, cy, z in zip(cells[:, 0].tolist(), cells[:, 1].tolist(), hi[:, 2].tolist()):
            out[(cx, cy)] = max(z, out.get((cx, cy), -np.inf))
        return out

    def _cells_passed(self, sensor_pos: np.ndarray, reach_m: float = 2.4) -> list[tuple[tuple[int, int], float]]:
        """[(cell, lowest beam height)] for the free part of every beam, stopping 0.15 m short of its return."""
        s = np.arange(0.2, reach_m, 0.04)
        free = np.where(self._dist_buf >= 0.0, self._dist_buf - 0.15, reach_m)
        ray, k = np.nonzero(s[None, :] < free[:, None])
        if ray.size == 0:
            return []
        p = sensor_pos[None, :] + self._world_dirs[ray] * s[k, None]
        c = np.floor(p[:, :2] / self._map_res).astype(np.int64)
        c0 = c.min(axis=0)
        span = int(c[:, 1].max() - c0[1]) + 1
        code = (c[:, 0] - c0[0]) * span + (c[:, 1] - c0[1])
        order = np.lexsort((p[:, 2], code))
        code, z = code[order], p[order, 2]
        first = np.flatnonzero(np.r_[True, code[1:] != code[:-1]])
        cx, cy = code[first] // span + c0[0], code[first] % span + c0[1]
        return list(zip(zip(cx.tolist(), cy.tolist()), z[first].tolist()))

    def _update_walls_locked(self, seen: dict, wall_hits: dict, passed: list) -> None:
        for key in seen:
            self._pass_count.pop(key, None)
        for key, z in wall_hits.items():
            self._wall_top[key] = z
            self._pass_count.pop(key, None)
        for key, z_beam in passed:
            if key in seen or key in wall_hits:
                continue
            top = max(self._world_elev_map.get(key, -np.inf), self._wall_top.get(key, -np.inf))
            if top <= z_beam + 0.06:
                continue
            n = self._pass_count.get(key, 0) + 1
            if n >= self.CLEAR_SCANS:
                self._world_elev_map.pop(key, None)
                self._wall_top.pop(key, None)
                self._pass_count.pop(key, None)
            else:
                self._pass_count[key] = n
        if len(self._wall_top) > 3600:
            self._wall_top = {k: v for k, v in self._wall_top.items() if k in self._world_elev_map}

    def _ground_map_locked(self, pelvis_z: float) -> dict[tuple[int, int], float]:
        """Copy of the elevation map without wall cells. Judged against the current pelvis height, so the upper
        treads of a flight stop counting as a wall while the robot climbs."""
        if not self.reject_walls:
            return dict(self._world_elev_map)
        lim = pelvis_z + self.WALL_MIN_DZ
        return {k: v for k, v in self._world_elev_map.items() if self._wall_top.get(k, -np.inf) <= lim}

    def _classify_forward_terrain(
        self, data: mujoco.MjData, wmap: dict[tuple[int, int], float]
    ) -> TerrainAssessment:
        """Analyze forward 0.25..2.2 m terrain elevation strip from the 360° LiDAR map."""
        vratio = float(self._last_hit_count) / max(float(self.n_rays), 1.0)
        if not wmap:
            return TerrainAssessment(label="FLAT", valid_ratio=vratio)
        pel_pos = data.xpos[self.pelvis_id]
        R_pel = data.xmat[self.pelvis_id].reshape(3, 3)
        yaw = math.atan2(float(R_pel[1, 0]), float(R_pel[0, 0]))
        cy, sy = math.cos(yaw), math.sin(yaw)
        px, py, pz = float(pel_pos[0]), float(pel_pos[1]), float(pel_pos[2])
        inv_r = 1.0 / self._map_res

        # Sample forward profile from 0.25 m to 2.25 m in 0.12 m bins (averaged across y in [-0.28, +0.28])
        n_bins = 16
        profile = np.full(n_bins, np.nan, dtype=np.float32)
        for bi in range(n_bins):
            lx = 0.25 + bi * 0.125
            vals = []
            for ly in (-0.24, -0.12, 0.0, 0.12, 0.24):
                wx = px + cy * lx - sy * ly
                wy = py + sy * lx + cy * ly
                z_v = wmap.get((int(math.floor(wx * inv_r)), int(math.floor(wy * inv_r))))
                if z_v is not None:
                    vals.append(z_v - (pz - 0.74))
            if vals:
                profile[bi] = float(np.median(vals))

        valid_idx = np.where(np.isfinite(profile))[0]
        if valid_idx.size < 5:
            return TerrainAssessment(label="FLAT", valid_ratio=vratio)

        xs = 0.25 + valid_idx.astype(np.float64) * 0.125
        zs = profile[valid_idx].astype(np.float64)
        slope = float(np.polyfit(xs, zs, 1)[0])
        slope_deg = math.degrees(math.atan(slope))
        net_rise = float(zs[-1] - zs[0])

        up_risers: list[float] = []
        down_risers: list[float] = []
        k = 0
        while k < zs.size - 1:
            dz1 = float(zs[k + 1] - zs[k])
            if 0.085 <= dz1 <= 0.28:
                up_risers.append(dz1)
                k += 2
                continue
            if -0.28 <= dz1 <= -0.085:
                down_risers.append(-dz1)
                k += 2
                continue
            k += 1

        label: TerrainLabel = "FLAT"
        step_h = 0.0
        n_steps = 0
        if len(up_risers) >= 2 or (len(up_risers) >= 1 and net_rise >= 0.16 and slope_deg >= 14.0):
            label, step_h, n_steps = "STAIRS_UP", float(np.median(up_risers)), len(up_risers)
        elif len(down_risers) >= 2 or (len(down_risers) >= 1 and net_rise <= -0.16 and slope_deg <= -14.0):
            label, step_h, n_steps = "STAIRS_DOWN", float(np.median(down_risers)), len(down_risers)
        elif slope_deg >= 8.0 and net_rise >= 0.14:
            label = "RAMP_UP"
        elif slope_deg <= -8.0 and net_rise <= -0.14:
            label = "RAMP_DOWN"

        return TerrainAssessment(
            label=label,
            step_height_m=step_h,
            slope_deg=slope_deg,
            net_rise_m=net_rise,
            n_risers=n_steps,
            valid_ratio=vratio,
        )

    def sample_isaaclab_height_scan(
        self,
        data: mujoco.MjData,
        *,
        height_offset: float = 0.5,
        height_clip: float = 1.0,
        use_pelvis_frame: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Sample the 360° rolling LiDAR elevation map onto the 17x11 policy `height_scan` grid."""
        scan = np.zeros(self._isaac_grid_xy.shape[0], dtype=np.float32)
        valid = np.zeros(self._isaac_grid_xy.shape[0], dtype=bool)
        with self._map_lock:
            if not self._world_elev_map:
                return scan, valid
            wmap = self._ground_map_locked(float(data.xpos[self.pelvis_id][2]))

        frame_id = self.pelvis_id if use_pelvis_frame else self.torso_id
        p_frame = data.xpos[frame_id]
        R_pel = data.xmat[self.pelvis_id].reshape(3, 3)
        yaw = math.atan2(float(R_pel[1, 0]), float(R_pel[0, 0]))
        cy, sy = math.cos(yaw), math.sin(yaw)
        inv_r = 1.0 / self._map_res
        fz = float(p_frame[2])

        for k in range(self._isaac_grid_xy.shape[0]):
            lx = float(self._isaac_grid_xy[k, 0])
            ly = float(self._isaac_grid_xy[k, 1])
            wx = float(p_frame[0]) + cy * lx - sy * ly
            wy = float(p_frame[1]) + sy * lx + cy * ly
            cx = int(math.floor(wx * inv_r))
            cy_i = int(math.floor(wy * inv_r))
            hit_z = wmap.get((cx, cy_i))
            if hit_z is None:
                # 8-neighbor fill (0.08 m) bridges inter-ring scan spacing cleanly
                nbrs = [
                    wmap[nk]
                    for nk in (
                        (cx + 1, cy_i),
                        (cx - 1, cy_i),
                        (cx, cy_i + 1),
                        (cx, cy_i - 1),
                        (cx + 1, cy_i + 1),
                        (cx - 1, cy_i - 1),
                        (cx + 1, cy_i - 1),
                        (cx - 1, cy_i + 1),
                    )
                    if nk in wmap
                ]
                if nbrs:
                    hit_z = float(np.median(nbrs))
            if hit_z is not None:
                scan[k] = float(np.clip(fz - hit_z - height_offset, -height_clip, height_clip))
                valid[k] = True
        return scan, valid

    def render_radar_rgb(
        self,
        data: mujoco.MjData,
        *,
        size: int = 168,
        range_m: float = 6.0,
    ) -> np.ndarray:
        """Build a bottom-up uint8 RGB 360° LiDAR radar minimap (heading-up) for `mjr_drawPixels`."""
        img = np.zeros((size, size, 3), dtype=np.uint8)
        img[:, :] = (16, 22, 28)  # Dark tactical slate background
        half = size // 2
        scale = (half - 6) / max(range_m, 1.0)

        # Draw border + subtle 2 m / 4 m / 6 m range rings + cross axes
        img[0:2, :] = (60, 120, 140)
        img[-2:, :] = (60, 120, 140)
        img[:, 0:2] = (60, 120, 140)
        img[:, -2:] = (60, 120, 140)
        img[half, 4:-4] = (32, 46, 56)
        img[4:-4, half] = (32, 46, 56)

        angles = np.linspace(0.0, 2.0 * math.pi, 96, endpoint=False)
        ca, sa = np.cos(angles), np.sin(angles)
        for ring_m in (2.0, 4.0, 6.0):
            if ring_m > range_m:
                continue
            r_px = ring_m * scale
            ux = np.clip(np.round(half + r_px * ca).astype(np.int32), 2, size - 3)
            uy = np.clip(np.round(half + r_px * sa).astype(np.int32), 2, size - 3)
            img[uy, ux] = (38, 62, 74)

        with self._map_lock:
            pts = self._last_points_w.copy()

        pel_pos = data.xpos[self.pelvis_id]
        R_pel = data.xmat[self.pelvis_id].reshape(3, 3)
        yaw = math.atan2(float(R_pel[1, 0]), float(R_pel[0, 0]))
        cy, sy = math.cos(yaw), math.sin(yaw)

        if pts.shape[0] > 0:
            dx = pts[:, 0] - float(pel_pos[0])
            dy = pts[:, 1] - float(pel_pos[1])
            dz = pts[:, 2] - (float(pel_pos[2]) - 0.74)  # Height relative to feet
            # Rotate into heading-up frame: +fwd = UP (+row in bottom-up image), +left = LEFT (-col)
            fwd = cy * dx + sy * dy
            left = -sy * dx + cy * dy
            col = np.round(half - left * scale).astype(np.int32)
            row = np.round(half + fwd * scale).astype(np.int32)
            in_bounds = (col >= 3) & (col < size - 3) & (row >= 3) & (row < size - 3)
            col = col[in_bounds]
            row = row[in_bounds]
            dz = dz[in_bounds]

            # Color by height above feet:
            #   floor (~0 m): teal/green, stairs/ramp (0.12..0.9 m): bright yellow-orange, walls (>0.9 m): vivid red-cyan
            for c_i, r_i, z_rel in zip(col.tolist(), row.tolist(), dz.tolist()):
                if z_rel > 0.85:
                    color = (255, 85, 85)    # Walls / handrails / cover
                elif z_rel > 0.12:
                    color = (255, 200, 60)   # Stairs / uphill ramp
                elif z_rel < -0.15:
                    color = (80, 150, 255)   # Drop-off / downhill stairs
                else:
                    color = (60, 220, 145)   # Walkable flat floor
                img[r_i - 1 : r_i + 1, c_i - 1 : c_i + 1] = color

        # Draw G1 marker + forward heading chevron at center (bottom-up: +row is forward!)
        img[half - 3 : half + 4, half - 3 : half + 4] = (240, 255, 255)
        img[half + 4 : half + 10, half - 1 : half + 2] = (80, 255, 160)
        return np.ascontiguousarray(img)

    def draw_radar_overlay(
        self,
        data: mujoco.MjData,
        rect: mujoco.MjrRect,
        *,
        range_m: float = 6.0,
    ) -> None:
        """Render an alpha-blended 360° heading-up LiDAR radar minimap via `mujoco.mjr_rectangle`."""
        x0, y0, w, h = int(rect.left), int(rect.bottom), int(rect.width), int(rect.height)
        if w < 40 or h < 40:
            return
        cx = x0 + w // 2
        cy = y0 + h // 2
        scale = (min(w, h) * 0.5 - 8.0) / max(range_m, 1.0)

        # Translucent dark tactical background + crisp teal border + crosshairs
        mujoco.mjr_rectangle(mujoco.MjrRect(x0, y0, w, h), 0.05, 0.08, 0.11, 0.78)
        mujoco.mjr_rectangle(mujoco.MjrRect(x0, y0, w, 2), 0.25, 0.55, 0.65, 0.90)
        mujoco.mjr_rectangle(mujoco.MjrRect(x0, y0 + h - 2, w, 2), 0.25, 0.55, 0.65, 0.90)
        mujoco.mjr_rectangle(mujoco.MjrRect(x0, y0, 2, h), 0.25, 0.55, 0.65, 0.90)
        mujoco.mjr_rectangle(mujoco.MjrRect(x0 + w - 2, y0, 2, h), 0.25, 0.55, 0.65, 0.90)
        mujoco.mjr_rectangle(mujoco.MjrRect(x0 + 4, cy, w - 8, 1), 0.20, 0.34, 0.42, 0.55)
        mujoco.mjr_rectangle(mujoco.MjrRect(cx, y0 + 4, 1, h - 8), 0.20, 0.34, 0.42, 0.55)

        with self._map_lock:
            pts = self._last_points_w.copy()

        pel_pos = data.xpos[self.pelvis_id]
        R_pel = data.xmat[self.pelvis_id].reshape(3, 3)
        yaw = math.atan2(float(R_pel[1, 0]), float(R_pel[0, 0]))
        cos_y, sin_y = math.cos(yaw), math.sin(yaw)

        if pts.shape[0] > 0:
            dx = pts[:, 0] - float(pel_pos[0])
            dy = pts[:, 1] - float(pel_pos[1])
            dz = pts[:, 2] - (float(pel_pos[2]) - 0.74)
            fwd = cos_y * dx + sin_y * dy
            left = -sin_y * dx + cos_y * dy
            pxs = np.round(cx - left * scale).astype(np.int32)
            pys = np.round(cy + fwd * scale).astype(np.int32)
            in_b = (pxs >= x0 + 3) & (pxs < x0 + w - 5) & (pys >= y0 + 3) & (pys < y0 + h - 5)
            for px_i, py_i, z_rel in zip(pxs[in_b].tolist(), pys[in_b].tolist(), dz[in_b].tolist()):
                if z_rel > 0.85:
                    r, g, b = 1.00, 0.32, 0.32   # Walls / handrails / cover
                elif z_rel > 0.12:
                    r, g, b = 1.00, 0.80, 0.22   # Stairs / uphill ramp
                elif z_rel < -0.15:
                    r, g, b = 0.32, 0.62, 1.00   # Drop-off / downhill stairs
                else:
                    r, g, b = 0.22, 0.88, 0.58   # Flat floor
                mujoco.mjr_rectangle(mujoco.MjrRect(px_i - 1, py_i - 1, 3, 3), r, g, b, 0.92)

        # G1 center marker + forward heading pointer
        mujoco.mjr_rectangle(mujoco.MjrRect(cx - 3, cy - 3, 7, 7), 0.95, 1.00, 1.00, 1.0)
        mujoco.mjr_rectangle(mujoco.MjrRect(cx - 1, cy + 4, 3, 7), 0.32, 1.00, 0.62, 1.0)

    def render_points_to_scene(
        self,
        scene: mujoco.MjvScene,
        data: mujoco.MjData,
        *,
        stride: int = 2,
    ) -> None:
        """Optionally draw faint 3D LiDAR hit spheres directly in the MuJoCo viewport (toggle `L`)."""
        with self._map_lock:
            pts = self._last_points_w
        if pts.shape[0] == 0:
            return
        foot_z = float(data.xpos[self.pelvis_id][2]) - 0.74
        eye_mat = np.eye(3, dtype=np.float64).reshape(9)
        size_vec = np.array([0.022, 0.0, 0.0], dtype=np.float64)
        for idx in range(0, pts.shape[0], max(1, stride)):
            if scene.ngeom >= scene.maxgeom:
                break
            p = pts[idx]
            z_rel = float(p[2]) - foot_z
            if z_rel > 0.85:
                rgba = np.array([1.0, 0.30, 0.30, 0.72], dtype=np.float32)
            elif z_rel > 0.12:
                rgba = np.array([1.0, 0.78, 0.18, 0.78], dtype=np.float32)
            else:
                rgba = np.array([0.20, 0.92, 0.65, 0.60], dtype=np.float32)
            g = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(
                g,
                mujoco.mjtGeom.mjGEOM_SPHERE.value,
                size_vec,
                p.astype(np.float64),
                eye_mat,
                rgba,
            )
            g.emission = 0.9
            scene.ngeom += 1
