#!/usr/bin/env python3
"""Sensor-only 2.5D localization & kidnapped-robot acquisition for Unitree G1.

Uses ONLY onboard sensor measurements — never reads ground-truth world pose
(`data.xpos` / `data.xmat`) inside the estimator:
  - 360° raycast rangefinder returns `(ranges, local_dirs)` in sensor frame
  - Pelvis IMU angular velocity (`gyro_b`) and specific force (`accel_b`)
  - Legged kinematic odometry from foot positions in the pelvis body frame
  - A known 2D static obstacle/wall map (precomputed Euclidean Distance Transform)

Traditional estimation pipeline (no ML, no cheat forces):
  1. Gravity-gated complementary filter on IMU -> roll, pitch, yaw increment
  2. Stance-foot kinematic odometry -> high-rate planar displacement prediction
  3. Coarse-to-fine correlative scan matching (EDT) -> global acquisition / re-acquisition
  4. Huber-weighted Gauss-Newton scan-to-map + odometry prior -> continuous tracking
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Iterable

import mujoco
import numpy as np
from scipy import ndimage


def _wrap_angle(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def _rot_xy(roll: float, pitch: float) -> np.ndarray:
    """Rotation matrix R_rp = R_y(pitch) @ R_x(roll) mapping body -> gravity-aligned frame."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    return np.array(
        [
            [cp, sp * sr, sp * cr],
            [0.0, cr, -sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


# --------------------------------------------------------------------------------------------------
# 2D Static Map & Precomputed Euclidean Distance Transform (EDT)
# --------------------------------------------------------------------------------------------------
class OccupancyMap2D:
    """2D static wall/obstacle map with precomputed EDT and gradients for fast scan matching."""

    def __init__(
        self,
        occ: np.ndarray,
        origin_xy: tuple[float, float],
        res_m: float = 0.10,
    ) -> None:
        self.occ = np.asarray(occ, dtype=bool)  # shape (ny, nx), True = wall/obstacle
        self.ny, self.nx = self.occ.shape
        self.ox = float(origin_xy[0])
        self.oy = float(origin_xy[1])
        self.res = float(res_m)
        self.inv_res = 1.0 / self.res

        # Distance in meters from every cell to the nearest occupied (wall) cell
        self.dist = ndimage.distance_transform_edt(~self.occ).astype(np.float64) * self.res
        # Analytical central-difference gradients (d/dx, d/dy)
        gy, gx = np.gradient(self.dist, self.res)
        self.grad_x = gx.astype(np.float64)
        self.grad_y = gy.astype(np.float64)

        # Free space mask (at least 0.45 m clear of walls) for global acquisition search
        self.free_mask = self.dist >= 0.45

    @classmethod
    def from_mujoco_model(
        cls,
        m: mujoco.MjModel,
        d: mujoco.MjData,
        *,
        res_m: float = 0.10,
        margin_m: float = 1.0,
        z_min: float = 0.30,
        z_max: float = 2.60,
        exclude_bodies: Iterable[int] = (),
        bounds_xy: tuple[float, float, float, float] | None = None,
    ) -> "OccupancyMap2D":
        """Rasterize static wall/pillar/cover geoms from a MuJoCo scene into a 2D wall map."""
        excl = set(int(b) for b in exclude_bodies)
        boxes: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []  # (center_xy, rot2, half_xy)
        cyls: list[tuple[np.ndarray, float]] = []  # (center_xy, radius)

        xs_all: list[float] = []
        ys_all: list[float] = []

        for g in range(m.ngeom):
            b = int(m.geom_bodyid[g])
            if b in excl:
                continue
            gtype = int(m.geom_type[g])
            if gtype == int(mujoco.mjtGeom.mjGEOM_PLANE):
                continue
            # Only static world-attached bodies (no free/movable joints)
            if m.body_jntnum[b] > 0:
                continue
            pos = d.geom_xpos[g]
            R = d.geom_xmat[g].reshape(3, 3)
            sz = m.geom_size[g]
            if gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
                # Approximate world z extent
                hz = float(np.sum(np.abs(R[2, :]) * sz))
                # Skip ramps/inclines (tilted box top) and low walkable steps/rubble/curbs
                if abs(float(R[2, 2])) < 0.995:
                    continue
                if pos[2] + hz < z_min or pos[2] - hz > z_max:
                    continue
                # Skip flat floor slabs, stair treads, and low rubble (< 0.50 m tall, i.e. hz < 0.25 m)
                # Keep cover walls (e.g. 0.70 m tall -> hz = 0.35 m) and full walls!
                if hz < 0.25:
                    continue
                if hz < 0.40 and (sz[0] > 4.0 and sz[1] > 4.0):
                    continue
                boxes.append((pos[:2].copy(), R[:2, :2].copy(), sz[:2].copy()))
                r_xy = float(math.hypot(sz[0], sz[1]))
                xs_all.extend([float(pos[0]) - r_xy, float(pos[0]) + r_xy])
                ys_all.extend([float(pos[1]) - r_xy, float(pos[1]) + r_xy])
            elif gtype in (int(mujoco.mjtGeom.mjGEOM_CYLINDER), int(mujoco.mjtGeom.mjGEOM_CAPSULE)):
                hz = float(sz[1]) + (float(sz[0]) if gtype == int(mujoco.mjtGeom.mjGEOM_CAPSULE) else 0.0)
                if pos[2] + hz < z_min or pos[2] - hz > z_max:
                    continue
                cyls.append((pos[:2].copy(), float(sz[0])))
                xs_all.extend([float(pos[0]) - float(sz[0]), float(pos[0]) + float(sz[0])])
                ys_all.extend([float(pos[1]) - float(sz[0]), float(pos[1]) + float(sz[0])])

        if bounds_xy is not None:
            xmin, xmax, ymin, ymax = bounds_xy
        elif xs_all:
            xmin, xmax = min(xs_all) - margin_m, max(xs_all) + margin_m
            ymin, ymax = min(ys_all) - margin_m, max(ys_all) + margin_m
        else:
            xmin, xmax, ymin, ymax = -20.0, 20.0, -20.0, 20.0

        nx = max(16, int(math.ceil((xmax - xmin) / res_m)))
        ny = max(16, int(math.ceil((ymax - ymin) / res_m)))
        occ = np.zeros((ny, nx), dtype=bool)

        gx = xmin + (np.arange(nx, dtype=np.float64) + 0.5) * res_m
        gy = ymin + (np.arange(ny, dtype=np.float64) + 0.5) * res_m
        XX, YY = np.meshgrid(gx, gy)  # (ny, nx)

        for c_xy, R2, h_xy in boxes:
            # Local coordinates in box frame
            dx = XX - c_xy[0]
            dy = YY - c_xy[1]
            lx = R2[0, 0] * dx + R2[1, 0] * dy
            ly = R2[0, 1] * dx + R2[1, 1] * dy
            inside = (np.abs(lx) <= h_xy[0]) & (np.abs(ly) <= h_xy[1])
            occ |= inside

        for c_xy, rad in cyls:
            inside = (XX - c_xy[0]) ** 2 + (YY - c_xy[1]) ** 2 <= rad * rad
            occ |= inside

        # Keep only boundary cells of filled obstacles so EDT measures distance to visible wall surfaces
        eroded = ndimage.binary_erosion(occ)
        surface = occ & ~eroded
        if not np.any(surface):
            surface = occ
        return cls(surface, (xmin, ymin), res_m=res_m)

    def query_bilinear(self, pts_xy: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized bilinear interpolation of (dist, grad_x, grad_y) at world points (N, 2)."""
        u = (pts_xy[:, 0] - self.ox) * self.inv_res - 0.5
        v = (pts_xy[:, 1] - self.oy) * self.inv_res - 0.5

        oob = (u < 0.0) | (u >= self.nx - 1.001) | (v < 0.0) | (v >= self.ny - 1.001)
        uc = np.clip(u, 0.0, self.nx - 1.001)
        vc = np.clip(v, 0.0, self.ny - 1.001)

        ix = np.floor(uc).astype(np.int32)
        iy = np.floor(vc).astype(np.int32)
        fx = uc - ix
        fy = vc - iy

        w00 = (1.0 - fx) * (1.0 - fy)
        w10 = fx * (1.0 - fy)
        w01 = (1.0 - fx) * fy
        w11 = fx * fy

        d = (
            w00 * self.dist[iy, ix]
            + w10 * self.dist[iy, ix + 1]
            + w01 * self.dist[iy + 1, ix]
            + w11 * self.dist[iy + 1, ix + 1]
        )
        gx = (
            w00 * self.grad_x[iy, ix]
            + w10 * self.grad_x[iy, ix + 1]
            + w01 * self.grad_x[iy + 1, ix]
            + w11 * self.grad_x[iy + 1, ix + 1]
        )
        gy = (
            w00 * self.grad_y[iy, ix]
            + w10 * self.grad_y[iy, ix + 1]
            + w01 * self.grad_y[iy + 1, ix]
            + w11 * self.grad_y[iy + 1, ix + 1]
        )
        if np.any(oob):
            d = np.where(oob, 4.0, d)
            gx = np.where(oob, 0.0, gx)
            gy = np.where(oob, 0.0, gy)
        return d, gx, gy

    def query_nearest(self, pts_xy: np.ndarray) -> np.ndarray:
        """Fast nearest-neighbor EDT lookup for coarse grid search."""
        ix = np.floor((pts_xy[..., 0] - self.ox) * self.inv_res).astype(np.int32)
        iy = np.floor((pts_xy[..., 1] - self.oy) * self.inv_res).astype(np.int32)
        oob = (ix < 0) | (ix >= self.nx) | (iy < 0) | (iy >= self.ny)
        ixc = np.clip(ix, 0, self.nx - 1)
        iyc = np.clip(iy, 0, self.ny - 1)
        d = self.dist[iyc, ixc]
        return np.where(oob, 4.0, d)


# --------------------------------------------------------------------------------------------------
# Simulated Hardware Sensor Driver (outputs ONLY local sensor-frame readings)
# --------------------------------------------------------------------------------------------------
@dataclass
class SensorPacket:
    """Strict sensor-only measurement packet (no world pose or world velocity)."""

    t: float
    gyro_b: np.ndarray          # (3,) rad/s in pelvis IMU frame
    accel_b: np.ndarray         # (3,) m/s^2 specific force in pelvis IMU frame
    lfoot_b: np.ndarray         # (3,) m left foot position in pelvis frame (leg FK)
    rfoot_b: np.ndarray         # (3,) m right foot position in pelvis frame (leg FK)
    ranges: np.ndarray | None = None        # (n_rays,) m in sensor frame (-1 = no hit)
    local_dirs: np.ndarray | None = None    # (n_rays, 3) unit ray dirs in sensor frame
    p_mount_in_pelvis: np.ndarray | None = None  # (3,) sensor origin in pelvis frame (waist FK)
    R_mount_in_pelvis: np.ndarray | None = None  # (3, 3) sensor rot in pelvis frame (waist FK)
    mag_yaw: float | None = None                 # optional noisy 3-axis magnetometer heading (rad)


class HumanoidSensorDriver:
    """Simulates G1's onboard sensors and returns strictly body/sensor-frame packets."""

    def __init__(
        self,
        m: mujoco.MjModel,
        *,
        mount_body: str = "torso_link",
        mount_offset_local: tuple[float, float, float] = (0.04, 0.0, 0.53),
        n_azimuth: int = 48,
        elevation_deg: tuple[float, ...] = (-45.0, -30.0, -15.0, -4.0, -0.5, 2.5, 8.0),
        max_range_m: float = 30.0,
        min_range_m: float = 0.35,
        gyro_noise_std: float = 0.005,
        accel_noise_std: float = 0.05,
        range_noise_std: float = 0.02,
        mag_noise_deg: float | None = None,
        seed: int = 0,
    ) -> None:
        self.m = m
        self.rng = np.random.default_rng(seed)
        self.pelvis_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.mount_body_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, mount_body)
        if self.mount_body_id < 0:
            self.mount_body_id = self.pelvis_id
        self.lfoot_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
        self.rfoot_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")

        self.mount_offset = np.asarray(mount_offset_local, dtype=np.float64)
        self.max_range_m = float(max_range_m)
        self.min_range_m = float(min_range_m)
        self.gyro_noise_std = float(gyro_noise_std)
        self.accel_noise_std = float(accel_noise_std)
        self.range_noise_std = float(range_noise_std)
        self.mag_noise_rad = math.radians(float(mag_noise_deg)) if mag_noise_deg is not None else None

        # Robot body set for filtering self-hits
        self._robot_bodies: set[int] = set()
        if self.pelvis_id >= 0:
            for b in range(m.nbody):
                cur = b
                while cur > 0:
                    if cur == self.pelvis_id:
                        self._robot_bodies.add(b)
                        break
                    cur = int(m.body_parentid[cur])

        # IMU sensor addresses if present in MJCF
        self._gyro_adr = self._sensor_adr("imu-pelvis-angular-velocity")
        self._accel_adr = self._sensor_adr("imu-pelvis-linear-acceleration")

        # Precompute sensor-frame unit ray directions
        az = np.linspace(0.0, 2.0 * math.pi, int(n_azimuth), endpoint=False, dtype=np.float64)
        el = np.radians(np.asarray(elevation_deg, dtype=np.float64))
        aa, ee = np.meshgrid(az, el)
        self.local_dirs = np.stack(
            [np.cos(ee) * np.cos(aa), np.cos(ee) * np.sin(aa), np.sin(ee)], axis=-1
        ).reshape(-1, 3)
        self.n_rays = int(self.local_dirs.shape[0])
        self._world_dirs = np.zeros((self.n_rays, 3), dtype=np.float64)
        self._geomid_buf = np.full(self.n_rays, -1, dtype=np.int32)
        self._dist_buf = np.full(self.n_rays, -1.0, dtype=np.float64)

    def _sensor_adr(self, name: str) -> int:
        sid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SENSOR, name)
        return int(self.m.sensor_adr[sid]) if sid >= 0 else -1

    def read(self, d: mujoco.MjData, *, include_lidar: bool = False) -> SensorPacket:
        R_pel = d.xmat[self.pelvis_id].reshape(3, 3)
        p_pel = d.xpos[self.pelvis_id]

        # Gyro in pelvis frame
        if self._gyro_adr >= 0:
            gyro_b = d.sensordata[self._gyro_adr : self._gyro_adr + 3].copy()
        else:
            gyro_b = d.qvel[3:6].copy()
        if self.gyro_noise_std > 0.0:
            gyro_b += self.rng.normal(0.0, self.gyro_noise_std, 3)

        # Accelerometer (specific force) in pelvis frame
        if self._accel_adr >= 0:
            accel_b = d.sensordata[self._accel_adr : self._accel_adr + 3].copy()
        else:
            # Gravity reaction + pelvis linear acceleration in body frame
            accel_w = d.qacc[0:3] - self.m.opt.gravity
            accel_b = R_pel.T @ accel_w
        if self.accel_noise_std > 0.0:
            accel_b += self.rng.normal(0.0, self.accel_noise_std, 3)

        # Foot positions in pelvis body frame (equivalent to exact leg FK from joint encoders)
        lfoot_b = R_pel.T @ (d.xpos[self.lfoot_id] - p_pel)
        rfoot_b = R_pel.T @ (d.xpos[self.rfoot_id] - p_pel)

        ranges = None
        local_dirs = None
        p_mount_in_pelvis = None
        R_mount_in_pelvis = None
        if include_lidar:
            # Cast rays in the true torso/mount body frame, then return ONLY (ranges, local_dirs)
            # plus exact waist-FK mount pose relative to pelvis (computable from waist joint encoders).
            R_mnt = d.xmat[self.mount_body_id].reshape(3, 3)
            p_mnt = d.xpos[self.mount_body_id] + R_mnt @ self.mount_offset
            p_mount_in_pelvis = R_pel.T @ (p_mnt - p_pel)
            R_mount_in_pelvis = R_pel.T @ R_mnt
            np.matmul(self.local_dirs, R_mnt.T, out=self._world_dirs)
            self._geomid_buf.fill(-1)
            self._dist_buf.fill(-1.0)
            mujoco.mj_multiRay(
                self.m,
                d,
                p_mnt,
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
            ranges = self._dist_buf.copy()
            # Filter out self-hits and out-of-range
            valid = (ranges >= self.min_range_m) & (ranges <= self.max_range_m) & (self._geomid_buf >= 0)
            if np.any(valid):
                v_idx = np.flatnonzero(valid)
                body_ids = self.m.geom_bodyid[self._geomid_buf[v_idx]]
                self_hit = np.array([int(b) in self._robot_bodies for b in body_ids], dtype=bool)
                ranges[v_idx[self_hit]] = -1.0
            ranges[~valid] = -1.0
            if self.range_noise_std > 0.0:
                ok = ranges > 0.0
                ranges[ok] = np.clip(
                    ranges[ok] + self.rng.normal(0.0, self.range_noise_std, int(np.sum(ok))),
                    self.min_range_m,
                    self.max_range_m,
                )
            local_dirs = self.local_dirs

        mag_yaw = None
        if self.mag_noise_rad is not None:
            true_yaw = math.atan2(float(R_pel[1, 0]), float(R_pel[0, 0]))
            mag_yaw = _wrap_angle(true_yaw + float(self.rng.normal(0.0, self.mag_noise_rad)))

        return SensorPacket(
            t=float(d.time),
            gyro_b=gyro_b,
            accel_b=accel_b,
            lfoot_b=lfoot_b,
            rfoot_b=rfoot_b,
            ranges=ranges,
            local_dirs=local_dirs,
            p_mount_in_pelvis=p_mount_in_pelvis,
            R_mount_in_pelvis=R_mount_in_pelvis,
            mag_yaw=mag_yaw,
        )


# --------------------------------------------------------------------------------------------------
# Pure Sensor-Only Localizer (IMU + Legged Odometry + Raycast Scan-to-Map + Global Acquisition)
# --------------------------------------------------------------------------------------------------
@dataclass
class LocalizerEstimate:
    x: float
    y: float
    z: float
    yaw: float
    roll: float
    pitch: float
    vx: float
    vy: float
    acquired: bool
    inlier_ratio: float
    mean_residual_m: float
    last_update_ms: float
    n_wall_pts: int
    acquisitions: int
    lost_count: int


class SensorLocalizer:
    """Traditional IMU + legged odometry + raycast EDT scan-matching localizer."""

    def __init__(
        self,
        occ_map: OccupancyMap2D,
        *,
        mount_offset_pelvis: tuple[float, float, float] = (0.04, 0.0, 0.58),
        initial_pose: tuple[float, float, float] | None = None,
        coarse_step_m: float = 0.75,
        coarse_n_yaw: int = 36,
        huber_delta_m: float = 0.25,
        inlier_thresh_m: float = 0.30,
    ) -> None:
        self.map = occ_map
        self.mount_offset = np.asarray(mount_offset_pelvis, dtype=np.float64)
        self.coarse_step_m = float(coarse_step_m)
        self.coarse_n_yaw = int(coarse_n_yaw)
        self.huber_delta = float(huber_delta_m)
        self.inlier_thresh = float(inlier_thresh_m)

        # Precompute coarse search grid in map free space
        step_cells = max(1, int(round(self.coarse_step_m / self.map.res)))
        gy_idx = np.arange(0, self.map.ny, step_cells, dtype=np.int32)
        gx_idx = np.arange(0, self.map.nx, step_cells, dtype=np.int32)
        GX, GY = np.meshgrid(gx_idx, gy_idx)
        free = self.map.free_mask[GY, GX]
        self._coarse_xy = np.stack(
            [
                self.map.ox + (GX[free] + 0.5) * self.map.res,
                self.map.oy + (GY[free] + 0.5) * self.map.res,
            ],
            axis=-1,
        ).astype(np.float64)
        self._coarse_yaws = np.linspace(-math.pi, math.pi, self.coarse_n_yaw, endpoint=False, dtype=np.float64)

        self.reset(initial_pose=initial_pose)

    def reset(self, initial_pose: tuple[float, float, float] | None = None) -> None:
        if initial_pose is not None:
            self.x, self.y, self.yaw = float(initial_pose[0]), float(initial_pose[1]), _wrap_angle(float(initial_pose[2]))
            self.acquired = True
            self._confirm_streak = 2
        else:
            self.x, self.y, self.yaw = 0.0, 0.0, 0.0
            self.acquired = False
            self._confirm_streak = 0
        self._cand_pose: tuple[float, float, float] | None = None
        self.z = 0.74
        self.roll = 0.0
        self.pitch = 0.0
        self.vx = 0.0
        self.vy = 0.0
        self._prev_t: float | None = None
        self._prev_lfoot_g: np.ndarray | None = None
        self._prev_rfoot_g: np.ndarray | None = None
        self._bad_scan_streak = 0
        self.inlier_ratio = 0.0
        self.mean_residual_m = 9.9
        self.last_update_ms = 0.0
        self.n_wall_pts = 0
        self.acquisitions = 0
        self.lost_count = 0

    def perturb_pose(self, dx: float, dy: float, dyaw: float, *, mark_lost: bool = False) -> None:
        """Inject a pose jump (for testing kidnapped-robot re-acquisition)."""
        self.x += float(dx)
        self.y += float(dy)
        self.yaw = _wrap_angle(self.yaw + float(dyaw))
        if mark_lost:
            self.acquired = False
            self._confirm_streak = 0
            self._cand_pose = None

    def update(self, pkt: SensorPacket) -> LocalizerEstimate:
        """Process one sensor packet (IMU + foot FK at high rate, optional LiDAR scan)."""
        if self._prev_t is None:
            self._prev_t = pkt.t
            self._init_attitude_from_accel(pkt.accel_b)
            R_rp = _rot_xy(self.roll, self.pitch)
            self._prev_lfoot_g = R_rp @ pkt.lfoot_b
            self._prev_rfoot_g = R_rp @ pkt.rfoot_b
        else:
            dt = max(1e-4, min(0.1, pkt.t - self._prev_t))
            self._prev_t = pkt.t
            self._predict_imu_and_odometry(pkt, dt)

        if pkt.ranges is not None and pkt.local_dirs is not None:
            self._update_lidar(
                pkt.ranges,
                pkt.local_dirs,
                p_mount_in_pelvis=pkt.p_mount_in_pelvis,
                R_mount_in_pelvis=pkt.R_mount_in_pelvis,
            )

        return LocalizerEstimate(
            x=self.x,
            y=self.y,
            z=self.z,
            yaw=self.yaw,
            roll=self.roll,
            pitch=self.pitch,
            vx=self.vx,
            vy=self.vy,
            acquired=self.acquired,
            inlier_ratio=self.inlier_ratio,
            mean_residual_m=self.mean_residual_m,
            last_update_ms=self.last_update_ms,
            n_wall_pts=self.n_wall_pts,
            acquisitions=self.acquisitions,
            lost_count=self.lost_count,
        )

    def _init_attitude_from_accel(self, accel_b: np.ndarray) -> None:
        ax, ay, az = float(accel_b[0]), float(accel_b[1]), float(accel_b[2])
        norm = math.sqrt(ax * ax + ay * ay + az * az)
        if norm > 1.0:
            self.roll = math.atan2(ay, az)
            self.pitch = math.atan2(-ax, math.sqrt(ay * ay + az * az))

    def _predict_imu_and_odometry(self, pkt: SensorPacket, dt: float) -> None:
        # 1. Complementary attitude filter (gravity-gated for high-speed running)
        wx, wy, wz = float(pkt.gyro_b[0]), float(pkt.gyro_b[1]), float(pkt.gyro_b[2])
        sr, cr = math.sin(self.roll), math.cos(self.roll)
        cp = max(0.2, math.cos(self.pitch))
        tp = math.tan(self.pitch)

        d_roll = wx + sr * tp * wy + cr * tp * wz
        d_pitch = cr * wy - sr * wz
        d_yaw = (sr / cp) * wy + (cr / cp) * wz

        roll_pred = self.roll + d_roll * dt
        pitch_pred = self.pitch + d_pitch * dt
        self.yaw = _wrap_angle(self.yaw + d_yaw * dt)
        if pkt.mag_yaw is not None and self.acquired:
            # Gentle 9-DOF magnetometer yaw anchor prevents open-range drift
            self.yaw = _wrap_angle(self.yaw + 0.03 * _wrap_angle(pkt.mag_yaw - self.yaw))

        ax, ay, az = float(pkt.accel_b[0]), float(pkt.accel_b[1]), float(pkt.accel_b[2])
        anorm = math.sqrt(ax * ax + ay * ay + az * az)
        if abs(anorm - 9.81) < 2.8 and anorm > 1.0:
            roll_acc = math.atan2(ay, az)
            pitch_acc = math.atan2(-ax, math.sqrt(ay * ay + az * az))
            alpha = 0.04
            self.roll = (1.0 - alpha) * roll_pred + alpha * roll_acc
            self.pitch = (1.0 - alpha) * pitch_pred + alpha * pitch_acc
        else:
            self.roll = roll_pred
            self.pitch = pitch_pred

        # 2. Legged kinematic odometry in gravity-aligned pelvis frame
        R_rp = _rot_xy(self.roll, self.pitch)
        lf_g = R_rp @ pkt.lfoot_b
        rf_g = R_rp @ pkt.rfoot_b

        if self._prev_lfoot_g is not None and self._prev_rfoot_g is not None:
            # Stance foot is the lower foot in gravity-aligned frame
            dz_lr = float(lf_g[2] - rf_g[2])
            if dz_lr < -0.025:
                dp_b = -(lf_g[:2] - self._prev_lfoot_g[:2])
                foot_z = float(lf_g[2])
            elif dz_lr > 0.025:
                dp_b = -(rf_g[:2] - self._prev_rfoot_g[:2])
                foot_z = float(rf_g[2])
            else:
                dp_b = -0.5 * ((lf_g[:2] - self._prev_lfoot_g[:2]) + (rf_g[:2] - self._prev_rfoot_g[:2]))
                foot_z = 0.5 * float(lf_g[2] + rf_g[2])

            # Clamp single-step displacement to plausible sprint speed (reject swing transitions)
            max_step = 4.5 * dt
            step_n = float(np.linalg.norm(dp_b))
            if step_n > max_step and step_n > 1e-9:
                dp_b = dp_b * (max_step / step_n)

            cy, sy = math.cos(self.yaw), math.sin(self.yaw)
            dx_w = cy * float(dp_b[0]) - sy * float(dp_b[1])
            dy_w = sy * float(dp_b[0]) + cy * float(dp_b[1])

            # Blend kinematic velocity with exponentially smoothed velocity (bridges brief flight phases)
            inst_vx = dx_w / dt
            inst_vy = dy_w / dt
            beta = 0.25
            self.vx = (1.0 - beta) * self.vx + beta * inst_vx
            self.vy = (1.0 - beta) * self.vy + beta * inst_vy
            self.x += self.vx * dt
            self.y += self.vy * dt
            # Nominal pelvis height above stance foot
            self.z = 0.90 * self.z + 0.10 * max(0.25, -foot_z + 0.03)

        self._prev_lfoot_g = lf_g
        self._prev_rfoot_g = rf_g

    def _extract_wall_points_body(
        self,
        ranges: np.ndarray,
        local_dirs: np.ndarray,
        *,
        p_mount_in_pelvis: np.ndarray | None = None,
        R_mount_in_pelvis: np.ndarray | None = None,
    ) -> tuple[np.ndarray, float | None]:
        """Convert raw sensor-frame ray returns into gravity-aligned 2D wall points (N, 2) + floor height."""
        ok = ranges > 0.0
        if not np.any(ok):
            return np.zeros((0, 2), dtype=np.float64), None

        # Sensor frame -> pelvis frame (using waist FK so side-aiming/torso-twist introduces zero bias)
        pts_s = local_dirs[ok] * ranges[ok, None]
        if R_mount_in_pelvis is not None and p_mount_in_pelvis is not None:
            pts_pel = p_mount_in_pelvis[None, :] + pts_s @ R_mount_in_pelvis.T
        else:
            pts_pel = self.mount_offset[None, :] + pts_s

        # Pelvis frame -> gravity-aligned body frame (yaw = 0)
        R_rp = _rot_xy(self.roll, self.pitch)
        pts_g = pts_pel @ R_rp.T

        # Estimate local floor height below pelvis from downward hits near the robot
        r_xy = np.hypot(pts_g[:, 0], pts_g[:, 1])
        floor_mask = (pts_g[:, 2] < -0.30) & (pts_g[:, 2] > -1.30) & (r_xy < 2.8)
        floor_z_est = float(-np.median(pts_g[floor_mask, 2])) if np.sum(floor_mask) >= 4 else None

        # Keep vertical wall/pillar hits well above local floor (works standing, crouching, on ramps/stairs)
        pel_h = floor_z_est if floor_z_est is not None else self.z
        z_above_floor = pts_g[:, 2] + pel_h
        wall_mask = (z_above_floor >= 0.45) & (z_above_floor <= 2.25) & (r_xy >= 0.50)
        wall_xy = pts_g[wall_mask, :2]
        return wall_xy, floor_z_est

    def _gauss_newton_refine(
        self,
        wall_xy: np.ndarray,
        x0: float,
        y0: float,
        yaw0: float,
        *,
        n_iters: int = 8,
        prior_pose: tuple[float, float, float] | None = None,
        prior_weights: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> tuple[float, float, float, float, float]:
        """Huber-weighted Gauss-Newton scan-to-map refinement on the 2D EDT."""
        x, y, yaw = x0, y0, yaw0
        delta = self.huber_delta
        px_b = wall_xy[:, 0]
        py_b = wall_xy[:, 1]
        n_pts = wall_xy.shape[0]

        for _ in range(n_iters):
            cy, sy = math.cos(yaw), math.sin(yaw)
            wx = x + cy * px_b - sy * py_b
            wy = y + sy * px_b + cy * py_b
            pts_w = np.stack([wx, wy], axis=-1)
            d, gx, gy = self.map.query_bilinear(pts_w)

            # Huber weights on distance residual d >= 0
            ad = np.abs(d)
            w = np.where(ad <= delta, 1.0, delta / np.maximum(ad, 1e-6))

            # Jacobian of d(wx, wy) w.r.t. [x, y, yaw]
            # dwx/dyaw = -sy*px_b - cy*py_b = -(wy - y)
            # dwy/dyaw =  cy*px_b - sy*py_b =  (wx - x)
            j_yaw = gx * (-sy * px_b - cy * py_b) + gy * (cy * px_b - sy * py_b)
            J = np.stack([gx, gy, j_yaw], axis=-1)  # (N, 3)

            Jw = J * w[:, None]
            H = Jw.T @ J
            g_vec = Jw.T @ d

            # Add odometry prior + Levenberg-Marquardt damping
            if prior_pose is not None:
                dx_p = x - prior_pose[0]
                dy_p = y - prior_pose[1]
                dyaw_p = _wrap_angle(yaw - prior_pose[2])
                lp = np.array(prior_weights, dtype=np.float64) * float(n_pts)
                H[0, 0] += lp[0]
                H[1, 1] += lp[1]
                H[2, 2] += lp[2]
                g_vec[0] += lp[0] * dx_p
                g_vec[1] += lp[1] * dy_p
                g_vec[2] += lp[2] * dyaw_p

            H[0, 0] += 1e-2
            H[1, 1] += 1e-2
            H[2, 2] += 1e-2

            try:
                step = -np.linalg.solve(H, g_vec)
            except np.linalg.LinAlgError:
                break

            # Trust-region clamp per iteration
            step[0] = float(np.clip(step[0], -0.45, 0.45))
            step[1] = float(np.clip(step[1], -0.45, 0.45))
            step[2] = float(np.clip(step[2], -0.25, 0.25))

            x += float(step[0])
            y += float(step[1])
            yaw = _wrap_angle(yaw + float(step[2]))
            if abs(step[0]) < 1e-3 and abs(step[1]) < 1e-3 and abs(step[2]) < 1e-3:
                break

        # Final score
        cy, sy = math.cos(yaw), math.sin(yaw)
        pts_w = np.stack([x + cy * px_b - sy * py_b, y + sy * px_b + cy * py_b], axis=-1)
        d, _, _ = self.map.query_bilinear(pts_w)
        inliers = d <= self.inlier_thresh
        inlier_ratio = float(np.mean(inliers))
        mean_res = float(np.mean(d[inliers])) if np.any(inliers) else float(np.mean(d))
        return x, y, yaw, inlier_ratio, mean_res

    def _global_acquire(self, wall_xy: np.ndarray) -> tuple[float, float, float, float, float] | None:
        """Coarse-to-fine global correlative scan matching across the entire map."""
        if self._coarse_xy.shape[0] == 0 or wall_xy.shape[0] < 12:
            return None

        # Subsample wall points to <= 72 for ultra-fast vectorized coarse scoring
        if wall_xy.shape[0] > 72:
            idx = np.linspace(0, wall_xy.shape[0] - 1, 72, dtype=np.int32)
            pts_sub = wall_xy[idx]
        else:
            pts_sub = wall_xy

        # Score all (coarse_xy, coarse_yaw) candidates using truncated quadratic cost
        best_candidates: list[tuple[float, float, float, float]] = []  # (cost, x, y, yaw)
        trunc = 0.80
        cxy = self._coarse_xy  # (M, 2)

        for yaw in self._coarse_yaws:
            cy, sy = math.cos(float(yaw)), math.sin(float(yaw))
            rot_x = cy * pts_sub[:, 0] - sy * pts_sub[:, 1]  # (K,)
            rot_y = sy * pts_sub[:, 0] + cy * pts_sub[:, 1]  # (K,)
            # Broadcast (M, K, 2)
            wx = cxy[:, 0:1] + rot_x[None, :]
            wy = cxy[:, 1:2] + rot_y[None, :]
            pts_mk = np.stack([wx, wy], axis=-1)
            d = np.minimum(self.map.query_nearest(pts_mk), trunc)
            costs = np.mean(d * d, axis=1)  # (M,)
            top_i = int(np.argmin(costs))
            best_candidates.append((float(costs[top_i]), float(cxy[top_i, 0]), float(cxy[top_i, 1]), float(yaw)))

        # Refine top 6 yaw hypotheses with full wall_xy via Gauss-Newton
        best_candidates.sort(key=lambda t: t[0])
        best_res: tuple[float, float, float, float, float] | None = None
        best_score = -1e9
        for _, cx, cy_v, cyaw in best_candidates[:6]:
            rx, ry, ryaw, inl, mres = self._gauss_newton_refine(wall_xy, cx, cy_v, cyaw, n_iters=12)
            # Composite score: reward high inlier ratio and low residual
            score = inl - 1.2 * mres
            if score > best_score:
                best_score = score
                best_res = (rx, ry, ryaw, inl, mres)
        return best_res

    def _update_lidar(
        self,
        ranges: np.ndarray,
        local_dirs: np.ndarray,
        *,
        p_mount_in_pelvis: np.ndarray | None = None,
        R_mount_in_pelvis: np.ndarray | None = None,
    ) -> None:
        t0 = time.perf_counter()
        wall_xy, floor_z_est = self._extract_wall_points_body(
            ranges,
            local_dirs,
            p_mount_in_pelvis=p_mount_in_pelvis,
            R_mount_in_pelvis=R_mount_in_pelvis,
        )
        self.n_wall_pts = int(wall_xy.shape[0])
        if floor_z_est is not None:
            self.z = 0.70 * self.z + 0.30 * floor_z_est

        if self.n_wall_pts < 12:
            self.last_update_ms = (time.perf_counter() - t0) * 1000.0
            return

        if not self.acquired:
            res = self._global_acquire(wall_xy)
            if res is not None:
                rx, ry, ryaw, inl, mres = res
                self.inlier_ratio = inl
                self.mean_residual_m = mres
                if inl >= 0.62 and mres <= 0.22:
                    if self._cand_pose is not None:
                        dpos = math.hypot(rx - self._cand_pose[0], ry - self._cand_pose[1])
                        dyaw = abs(_wrap_angle(ryaw - self._cand_pose[2]))
                        if dpos <= 0.85 and dyaw <= math.radians(18.0):
                            self._confirm_streak += 1
                        else:
                            self._confirm_streak = 1
                    else:
                        self._confirm_streak = 1
                    self._cand_pose = (rx, ry, ryaw)
                    self.x, self.y, self.yaw = rx, ry, ryaw
                    if self._confirm_streak >= 2:
                        self.acquired = True
                        self._bad_scan_streak = 0
                        self._cand_pose = None
                        self.acquisitions += 1
                else:
                    self._confirm_streak = 0
                    self._cand_pose = None
        else:
            # Tracking mode: Gauss-Newton anchored to odometry prior.
            # Increase prior weight when wall returns are sparse (e.g. open firing range).
            sparse_scale = 1.0 if self.n_wall_pts >= 40 else (4.0 if self.n_wall_pts >= 20 else 10.0)
            rx, ry, ryaw, inl, mres = self._gauss_newton_refine(
                wall_xy,
                self.x,
                self.y,
                self.yaw,
                n_iters=8,
                prior_pose=(self.x, self.y, self.yaw),
                prior_weights=(0.04 * sparse_scale, 0.04 * sparse_scale, 0.10 * sparse_scale),
            )
            self.inlier_ratio = inl
            self.mean_residual_m = mres

            if inl >= 0.45 and mres <= 0.28:
                # Smoothly fuse velocity correction and snap pose
                self.x, self.y, self.yaw = rx, ry, ryaw
                self._bad_scan_streak = 0
            else:
                self._bad_scan_streak += 1
                if self._bad_scan_streak >= 3:
                    # Lost lock -> trigger global re-acquisition on next scan
                    self.acquired = False
                    self._confirm_streak = 0
                    self.lost_count += 1

        self.last_update_ms = (time.perf_counter() - t0) * 1000.0
