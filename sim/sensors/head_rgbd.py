#!/usr/bin/env python3
"""Head-mounted RGB-D sensor, local terrain elevation map, and stair/ramp detector.

Uses Unitree G1's built-in downward-pitched `head_camera` (RealSense D435i mount
on `torso_link`) rendered via MuJoCo's `mjFB_OFFSCREEN` buffer on the active
GLFW OpenGL context (<0.5 ms per frame on GPU, zero extra EGL contexts).

Filters out G1's own arms/hands/M4A1 rifle in the near-field, deprojects depth
pixels into a robot-centric local elevation heightmap (`height_scan`) suitable
for perceptive stair-climbing RL policies, and classifies upcoming terrain into
`FLAT`, `STAIRS_UP`, `STAIRS_DOWN`, `RAMP_UP`, or `RAMP_DOWN`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import mujoco
import numpy as np


TerrainLabel = Literal["FLAT", "STAIRS_UP", "STAIRS_DOWN", "RAMP_UP", "RAMP_DOWN"]


@dataclass
class TerrainAssessment:
    label: TerrainLabel = "FLAT"
    step_height_m: float = 0.0
    slope_deg: float = 0.0
    net_rise_m: float = 0.0
    n_risers: int = 0
    valid_ratio: float = 0.0
    height_scan: np.ndarray | None = None  # shape (nx, ny), meters relative to foot ground


class HeadRGBDSensor:
    """Renders RGB + metric Depth from G1's `head_camera` and builds a local elevation map."""

    def __init__(
        self,
        mj_model: mujoco.MjModel,
        *,
        camera_name: str = "head_camera",
        width: int = 160,
        height: int = 120,
        grid_nx: int = 17,
        grid_ny: int = 11,
        grid_res: float = 0.10,
        grid_x_min: float = 0.15,
        min_depth_m: float = 0.68,
        max_depth_m: float = 4.50,
    ) -> None:
        self.mj_model = mj_model
        self.width = int(width)
        self.height = int(height)
        self.grid_nx = int(grid_nx)
        self.grid_ny = int(grid_ny)
        self.grid_res = float(grid_res)
        self.grid_x_min = float(grid_x_min)
        self.grid_y_min = -0.5 * (self.grid_ny - 1) * self.grid_res
        self.min_depth_m = float(min_depth_m)
        self.max_depth_m = float(max_depth_m)

        self.cam_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
        self.pelvis_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.torso_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        if self.torso_id < 0:
            self.torso_id = self.pelvis_id

        # Rolling world-frame 2D elevation map (populated purely from head_camera RGB-D depth)
        # so stair treads seen 0.5-2.0 s earlier remain available underfoot/behind G1!
        self._map_res = 0.08
        self._map_max_radius_m = 3.5
        self._world_elev_map: dict[tuple[int, int], float] = {}
        self._map_lock = __import__("threading").Lock()
        self._prune_counter = 0

        # Precompute IsaacLab 17x11 height_scan grid offsets ([-0.8..+0.8] x [-0.5..+0.5], ordering='xy')
        _ix = np.round(np.arange(-0.8, 0.8 + 1e-6, 0.1), 4)
        _iy = np.round(np.arange(-0.5, 0.5 + 1e-6, 0.1), 4)
        _gx, _gy = np.meshgrid(_ix, _iy, indexing="xy")
        self._isaac_grid_xy = np.stack([_gx.reshape(-1), _gy.reshape(-1)], axis=-1).astype(np.float64)

        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        self.cam.fixedcamid = max(self.cam_id, 0)
        self.opt = mujoco.MjvOption()
        self.scene = mujoco.MjvScene(mj_model, maxgeom=10000)

        # Precompute normalized pinhole camera rays (stride=2 for fast ~4800-point deprojection)
        fovy_deg = float(mj_model.cam_fovy[self.cam_id]) if self.cam_id >= 0 else 45.0
        fovy_rad = math.radians(fovy_deg)
        fy = 0.5 * self.height / math.tan(0.5 * fovy_rad)
        fx = fy  # square pixels
        cx = 0.5 * (self.width - 1)
        cy = 0.5 * (self.height - 1)

        self._stride = 2
        uu, vv = np.meshgrid(
            np.arange(0, self.width, self._stride, dtype=np.float32),
            np.arange(0, self.height, self._stride, dtype=np.float32),
        )
        # MuJoCo camera frame: +X right, +Y up, -Z forward (image row 0 is top -> +Y)
        self._ray_x = (uu - cx) / fx
        self._ray_y = (cy - vv) / fy

        self._rgb_buf = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        self._depth_buf = np.zeros((self.height, self.width), dtype=np.float32)

        self.last_rgb: np.ndarray | None = None
        self.last_depth_m: np.ndarray | None = None
        self.last_pip_rgb: np.ndarray | None = None  # side-by-side RGB | colorized Depth (bottom-up for mjr_drawPixels)
        self.last_assessment = TerrainAssessment(
            height_scan=np.zeros((self.grid_nx, self.grid_ny), dtype=np.float32)
        )

    @property
    def available(self) -> bool:
        return self.cam_id >= 0

    def capture(self, data: mujoco.MjData, ctx: mujoco.MjrContext) -> TerrainAssessment:
        """Capture RGB + metric Depth on the active GL context and update TerrainAssessment."""
        if not self.available:
            return self.last_assessment

        vp = mujoco.MjrRect(0, 0, self.width, self.height)
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN.value, ctx)
        mujoco.mjv_updateScene(
            self.mj_model, data, self.opt, None, self.cam, mujoco.mjtCatBit.mjCAT_ALL.value, self.scene
        )
        mujoco.mjr_render(vp, self.scene, ctx)
        mujoco.mjr_readPixels(self._rgb_buf, self._depth_buf, vp, ctx)
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_WINDOW.value, ctx)

        # Flip to standard top-down image orientation for deprojection
        rgb = np.flipud(self._rgb_buf)
        depth_ndc = np.flipud(self._depth_buf)

        extent = float(self.mj_model.stat.extent)
        znear = float(self.mj_model.vis.map.znear) * extent
        zfar = float(self.mj_model.vis.map.zfar) * extent
        depth_m = znear / np.clip(1.0 - depth_ndc * (1.0 - znear / zfar), 1e-6, 1.0)

        self.last_rgb = rgb
        self.last_depth_m = depth_m
        self.last_assessment = self._analyze_depth(data, depth_m)
        self.last_pip_rgb = self._build_pip_buffer(rgb, depth_m)
        return self.last_assessment

    def _analyze_depth(self, data: mujoco.MjData, depth_m: np.ndarray) -> TerrainAssessment:
        z_sub = depth_m[:: self._stride, :: self._stride]
        valid = (z_sub >= self.min_depth_m) & (z_sub <= self.max_depth_m)
        if not np.any(valid):
            return TerrainAssessment(
                label="FLAT",
                height_scan=np.zeros((self.grid_nx, self.grid_ny), dtype=np.float32),
            )

        # 3D points in MuJoCo camera frame (+X right, +Y up, -Z forward)
        zv = z_sub[valid]
        pts_cam = np.stack([self._ray_x[valid] * zv, self._ray_y[valid] * zv, -zv], axis=-1)

        p_cam = data.cam_xpos[self.cam_id]
        R_cam = data.cam_xmat[self.cam_id].reshape(3, 3)
        pts_world = p_cam + pts_cam @ R_cam.T

        # Express points in robot heading frame (pelvis XY, pelvis yaw, foot ground Z)
        p_pelvis = data.xpos[self.pelvis_id]
        R_pelvis = data.xmat[self.pelvis_id].reshape(3, 3)
        yaw = math.atan2(float(R_pelvis[1, 0]), float(R_pelvis[0, 0]))
        cy, sy = math.cos(yaw), math.sin(yaw)

        dx = pts_world[:, 0] - p_pelvis[0]
        dy = pts_world[:, 1] - p_pelvis[1]
        x_rob = cy * dx + sy * dy
        y_rob = -sy * dx + cy * dy
        # Nominal ground height under feet when standing (~0.79 m below pelvis)
        foot_z = float(p_pelvis[2]) - 0.793
        z_rel = pts_world[:, 2] - foot_z

        # Update rolling world-frame elevation map from clean walk-height RGB-D points
        # Use per-cell median Z (rejects thin handrail/post outliers above stair treads!)
        map_keep = (
            (x_rob >= 0.25)
            & (x_rob <= 2.60)
            & (np.abs(y_rob) <= 1.60)
            & (pts_world[:, 2] <= float(p_pelvis[2]) + 0.30)
            & (pts_world[:, 2] >= float(foot_z) - 1.50)
        )
        if np.any(map_keep):
            mw = pts_world[map_keep]
            inv_r = 1.0 / self._map_res
            gx_i = np.floor(mw[:, 0] * inv_r).astype(np.int32)
            gy_i = np.floor(mw[:, 1] * inv_r).astype(np.int32)
            zs_w = mw[:, 2]
            frame_buckets: dict[tuple[int, int], list[float]] = {}
            for cx_i, cy_i, cz in zip(gx_i.tolist(), gy_i.tolist(), zs_w.tolist()):
                key = (cx_i, cy_i)
                bucket = frame_buckets.get(key)
                if bucket is None:
                    frame_buckets[key] = [cz]
                else:
                    bucket.append(cz)
            with self._map_lock:
                wmap = self._world_elev_map
                for key, vals in frame_buckets.items():
                    vals.sort()
                    cz_med = vals[len(vals) // 2]
                    old = wmap.get(key)
                    wmap[key] = cz_med if old is None else (0.55 * cz_med + 0.45 * old)
                self._prune_counter += 1
                if self._prune_counter >= 15:
                    self._prune_counter = 0
                    px_c = int(math.floor(float(p_pelvis[0]) * inv_r))
                    py_c = int(math.floor(float(p_pelvis[1]) * inv_r))
                    rad_c = int(math.ceil(self._map_max_radius_m * inv_r))
                    r2 = rad_c * rad_c
                    stale = [k for k in wmap if (k[0] - px_c) ** 2 + (k[1] - py_c) ** 2 > r2]
                    for k in stale:
                        del wmap[k]

        # Filter out self-occluding hands/rifle/walls far above step range
        keep = (
            (x_rob >= self.grid_x_min)
            & (x_rob < self.grid_x_min + self.grid_nx * self.grid_res)
            & (y_rob >= self.grid_y_min - 0.5 * self.grid_res)
            & (y_rob < self.grid_y_min + (self.grid_ny - 0.5) * self.grid_res)
            & (z_rel >= -1.20)
            & (z_rel <= 1.20)
        )
        grid = np.full((self.grid_nx, self.grid_ny), np.nan, dtype=np.float32)
        if np.any(keep):
            ix = np.floor((x_rob[keep] - self.grid_x_min) / self.grid_res).astype(np.int32)
            iy = np.floor((y_rob[keep] - (self.grid_y_min - 0.5 * self.grid_res)) / self.grid_res).astype(np.int32)
            ix = np.clip(ix, 0, self.grid_nx - 1)
            iy = np.clip(iy, 0, self.grid_ny - 1)
            z_kept = z_rel[keep]
            # Use max elevation per cell (captures stair tread top edges cleanly)
            cell_idx = ix * self.grid_ny + iy
            flat_max = np.full(self.grid_nx * self.grid_ny, -np.inf, dtype=np.float32)
            np.maximum.at(flat_max, cell_idx, z_kept.astype(np.float32))
            has_pts = np.isfinite(flat_max)
            grid_flat = grid.reshape(-1)
            grid_flat[has_pts] = flat_max[has_pts]

        valid_cells = np.isfinite(grid)
        valid_ratio = float(np.mean(valid_cells))

        # Extract forward centerline elevation profile (y in [-0.30, +0.30] m)
        c_lo = max(0, self.grid_ny // 2 - 3)
        c_hi = min(self.grid_ny, self.grid_ny // 2 + 4)
        corridor = grid[:, c_lo:c_hi]
        profile = np.full(self.grid_nx, np.nan, dtype=np.float32)
        for i in range(self.grid_nx):
            row = corridor[i]
            ok = np.isfinite(row)
            if np.any(ok):
                profile[i] = float(np.median(row[ok]))

        # Fill missing height_scan cells with nearest valid row / 0.0 for RL policy input
        filled_grid = grid.copy()
        for i in range(self.grid_nx):
            row = filled_grid[i]
            ok = np.isfinite(row)
            if np.any(ok):
                row[~ok] = float(np.median(row[ok]))
            elif i > 0:
                filled_grid[i] = filled_grid[i - 1]
            else:
                filled_grid[i] = 0.0

        label, step_h, slope_deg, net_rise, n_risers = self._classify_profile(profile)
        return TerrainAssessment(
            label=label,
            step_height_m=step_h,
            slope_deg=slope_deg,
            net_rise_m=net_rise,
            n_risers=n_risers,
            valid_ratio=valid_ratio,
            height_scan=filled_grid,
        )

    def _classify_profile(self, profile: np.ndarray) -> tuple[TerrainLabel, float, float, float, int]:
        """Classify 1D forward elevation profile into FLAT / STAIRS_* / RAMP_*."""
        ok_idx = np.where(np.isfinite(profile))[0]
        if len(ok_idx) < 4:
            return ("FLAT", 0.0, 0.0, 0.0, 0)

        # Look at the immediate 1.4 m walking horizon ahead of G1
        xs = self.grid_x_min + ok_idx * self.grid_res
        zs = profile[ok_idx]
        horizon = xs <= 1.55
        if np.sum(horizon) >= 4:
            xs = xs[horizon]
            zs = zs[horizon]

        span_x = float(xs[-1] - xs[0])
        if span_x < 0.30:
            return ("FLAT", 0.0, 0.0, 0.0, 0)

        # Linear slope fit
        slope, intercept = np.polyfit(xs, zs, 1)
        slope_deg = math.degrees(math.atan(float(slope)))
        net_rise = float(zs[-1] - zs[0])

        # Detect discrete stair risers (jumps of 0.08..0.28 m over 1-2 grid bins)
        up_risers: list[float] = []
        down_risers: list[float] = []
        k = 0
        while k < len(zs) - 1:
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

        # Classify: discrete risers -> STAIRS, smooth sustained slope -> RAMP, else FLAT
        if len(up_risers) >= 2 or (len(up_risers) >= 1 and net_rise >= 0.16 and slope_deg >= 14.0):
            return ("STAIRS_UP", float(np.median(up_risers)), slope_deg, net_rise, len(up_risers))
        if len(down_risers) >= 2 or (len(down_risers) >= 1 and net_rise <= -0.16 and slope_deg <= -14.0):
            return ("STAIRS_DOWN", float(np.median(down_risers)), slope_deg, net_rise, len(down_risers))
        if slope_deg >= 8.0 and net_rise >= 0.14:
            return ("RAMP_UP", 0.0, slope_deg, net_rise, 0)
        if slope_deg <= -8.0 and net_rise <= -0.14:
            return ("RAMP_DOWN", 0.0, slope_deg, net_rise, 0)
        return ("FLAT", 0.0, slope_deg, net_rise, 0)

    def sample_isaaclab_height_scan(
        self,
        data: mujoco.MjData,
        *,
        height_offset: float = 0.5,
        height_clip: float = 1.0,
        use_pelvis_frame: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Sample the rolling Head RGB-D world map on the 17x11 torso/pelvis-centered grid.

        Returns `(scan_187, valid_mask_187)` where each valid entry equals:
            clip(frame_z - terrain_z - height_offset, -height_clip, height_clip)
        matching both IsaacLab `height_scan` (torso, offset=0.5, clip=1.0) and
        mjlab `terrain_scan` (pelvis, offset=0.0, clip=5.0).
        """
        scan = np.zeros(self._isaac_grid_xy.shape[0], dtype=np.float32)
        valid = np.zeros(self._isaac_grid_xy.shape[0], dtype=bool)
        with self._map_lock:
            if not self._world_elev_map:
                return scan, valid
            wmap = dict(self._world_elev_map)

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
                # Check 4-connected neighbors (0.08 m) to fill tiny quantization gaps
                nbrs = [
                    wmap[nk]
                    for nk in ((cx + 1, cy_i), (cx - 1, cy_i), (cx, cy_i + 1), (cx, cy_i - 1))
                    if nk in wmap
                ]
                if nbrs:
                    hit_z = float(np.median(nbrs))
            if hit_z is not None:
                scan[k] = float(np.clip(fz - hit_z - height_offset, -height_clip, height_clip))
                valid[k] = True
        return scan, valid

    def _build_pip_buffer(self, rgb_topdown: np.ndarray, depth_m_topdown: np.ndarray) -> np.ndarray:
        """Build a bottom-up RGB | Colorized-Depth side-by-side PiP buffer for mjr_drawPixels."""
        dn = np.clip((depth_m_topdown - 0.35) / 3.65, 0.0, 1.0)
        r_ch = np.clip((1.0 - dn) * 255.0, 0, 255).astype(np.uint8)
        g_ch = np.clip((1.0 - np.abs(dn - 0.5) * 2.0) * 255.0, 0, 255).astype(np.uint8)
        b_ch = np.clip(dn * 255.0, 0, 255).astype(np.uint8)
        depth_rgb = np.stack([r_ch, g_ch, b_ch], axis=-1)
        combined = np.concatenate([rgb_topdown, depth_rgb], axis=1)
        # mjr_drawPixels expects bottom-up contiguous uint8 RGB
        return np.ascontiguousarray(np.flipud(combined))
