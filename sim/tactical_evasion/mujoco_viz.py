"""3D MuJoCo visualizers for Tactical Evasion & Cover Inferencing (zero text HUD).

Draws physical 3D `mjvGeom` overlays directly into `renderer.scene`:
  1. Ego-centric 21x21 Cover-Value Heatmap projected onto the floor (green = ray-occluded cover,
     red = exposed kill-zone, gold beacon column = selected cover waypoint).
  2. Incoming Nerf Mega dart trajectories (red/yellow swept rays + physical dart capsules).
  3. Cyan 3D Link-CBF escape arrow in EVADE mode, or emerald trajectory arc to the cover beacon
     in TAKE_COVER mode.
  4. Ground Mode Halo Ring under the robot's feet:
       Blue    = ADVANCE / PARKOUR
       Amber   = EVADE (Link-CBF)
       Emerald = TAKE_COVER (Saturated)
"""

from __future__ import annotations

import math
import mujoco
import numpy as np

from sim.tactical_evasion.cover_net import (
    CoverInferenceOutput,
    GRID_RES_M,
    GRID_SIZE,
    MODE_ADVANCE,
    MODE_EVADE,
    MODE_TAKE_COVER,
)

MODE_HALO_RGBA = {
    MODE_ADVANCE: np.array([0.18, 0.55, 0.96, 0.80], dtype=np.float32),     # Blue
    MODE_EVADE: np.array([0.98, 0.68, 0.10, 0.90], dtype=np.float32),       # Amber
    MODE_TAKE_COVER: np.array([0.08, 0.85, 0.48, 0.90], dtype=np.float32),  # Emerald
}


def _add_geom(scn: mujoco.MjvScene, gtype: int, size, pos, mat, rgba) -> None:
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(
        g,
        gtype,
        np.asarray(size, dtype=np.float64),
        np.asarray(pos, dtype=np.float64),
        np.asarray(mat, dtype=np.float64).reshape(9),
        np.asarray(rgba, dtype=np.float32),
    )
    scn.ngeom += 1


def _add_connector(scn: mujoco.MjvScene, gtype: int, width: float, p0, p1, rgba) -> None:
    if scn.ngeom >= scn.maxgeom:
        return
    p0 = np.asarray(p0, dtype=np.float64)
    p1 = np.asarray(p1, dtype=np.float64)
    if np.linalg.norm(p1 - p0) < 1e-4:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, gtype, np.zeros(3), np.zeros(3), np.eye(3).reshape(9), np.asarray(rgba, dtype=np.float32))
    mujoco.mjv_connector(g, gtype, float(width), p0, p1)
    scn.ngeom += 1


def _clip_ray_to_boxes(p0: np.ndarray, vdir: np.ndarray, max_len: float, boxes) -> float:
    best_t = max_len
    if not boxes:
        return best_t
    for b in boxes:
        cx, cy, hx, hy, hz = float(b[1]), float(b[2]), float(b[3]), float(b[4]), float(b[5])
        bmin = np.array([cx - hx, cy - hy, 0.0])
        bmax = np.array([cx + hx, cy + hy, 2.0 * hz])
        tmin, tmax = 0.0, best_t
        hit = True
        for i in range(3):
            if abs(vdir[i]) < 1e-8:
                if p0[i] < bmin[i] or p0[i] > bmax[i]:
                    hit = False
                    break
            else:
                t1 = (bmin[i] - p0[i]) / vdir[i]
                t2 = (bmax[i] - p0[i]) / vdir[i]
                if t1 > t2:
                    t1, t2 = t2, t1
                tmin = max(tmin, t1)
                tmax = min(tmax, t2)
                if tmin > tmax:
                    hit = False
                    break
        if hit and 0.0 <= tmin < best_t:
            best_t = tmin
    return best_t


def draw_tactical_inference(
    scn: mujoco.MjvScene,
    robot_xy: np.ndarray,
    robot_yaw: float,
    out: CoverInferenceOutput,
    walkable_mask: np.ndarray,          # (21, 21) bool
    active_darts: list[dict],           # each: {"pos": (3,), "vel": (3,), "origin": (3,)}
    escape_dir_w: np.ndarray | None = None,  # (2,) unit xy escape vector in world frame
    obstacle_boxes: list | None = None,
    always_show_heatmap: bool = False,
    stride: int = 1,
) -> None:
    """Inject clean 3D tactical inference visuals into MuJoCo scene."""
    rx, ry = float(robot_xy[0]), float(robot_xy[1])
    c, s = math.cos(robot_yaw), math.sin(robot_yaw)
    R_yaw = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    # 1. Ground Mode Halo Ring (16-segment ring around the robot's feet)
    halo_rgba = MODE_HALO_RGBA[out.mode]
    ring_r = 0.44
    n_seg = 16
    for i in range(n_seg):
        a0 = 2.0 * math.pi * i / n_seg
        a1 = 2.0 * math.pi * (i + 1) / n_seg
        p0 = [rx + ring_r * math.cos(a0), ry + ring_r * math.sin(a0), 0.018]
        p1 = [rx + ring_r * math.cos(a1), ry + ring_r * math.sin(a1), 0.018]
        _add_connector(scn, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.018, p0, p1, halo_rgba)

    # 2. Ego-centric Cover-Value Heatmap on walkable floor cells (shown whenever threats active or forced)
    if always_show_heatmap or len(active_darts) > 0:
        cmap = out.cover_map.numpy()
        half = (GRID_SIZE - 1) * 0.5
        step_g = max(1, int(stride))
        for iy in range(0, GRID_SIZE, step_g):
            for ix in range(0, GRID_SIZE, step_g):
                if not walkable_mask[iy, ix]:
                    continue
                v = float(cmap[iy, ix])
                lx = (ix - half) * GRID_RES_M
                ly = (iy - half) * GRID_RES_M
                wx = rx + c * lx - s * ly
                wy = ry + s * lx + c * ly
                if v >= 0.35:
                    # Green = occluded cover (alpha scales with utility)
                    rgba = [0.08, 0.85, 0.42, min(0.58, 0.18 + 0.45 * v)]
                else:
                    # Live red exposure field (stronger during TAKE_COVER, subtle during ADVANCE/EVADE)
                    alpha = 0.16 if out.mode == MODE_TAKE_COVER else (0.11 if len(active_darts) > 0 else 0.08)
                    rgba = [0.92, 0.22, 0.18, alpha]
                _add_geom(
                    scn,
                    mujoco.mjtGeom.mjGEOM_BOX,
                    [GRID_RES_M * 0.44 * step_g, GRID_RES_M * 0.44 * step_g, 0.004],
                    [wx, wy, 0.008],
                    R_yaw,
                    rgba,
                )

    # 3. Mode-specific 3D action indicator
    if out.mode == MODE_TAKE_COVER and out.cover_score > 0.2:
        lx, ly = out.cover_waypoint_ego
        wx = rx + c * lx - s * ly
        wy = ry + s * lx + c * ly
        # Gold cover beacon column (taller if stand cover, shorter if crouch cover)
        bh = 0.45 if out.stance_crouch else 0.75
        _add_geom(
            scn,
            mujoco.mjtGeom.mjGEOM_CYLINDER,
            [0.14, bh * 0.5, 0.0],
            [wx, wy, bh * 0.5 + 0.01],
            np.eye(3),
            [0.98, 0.82, 0.14, 0.72],
        )
        # Emerald trajectory arc from robot pelvis to cover beacon
        n_arc = 10
        for i in range(n_arc):
            t0 = i / n_arc
            t1 = (i + 1) / n_arc
            p0 = [rx + (wx - rx) * t0, ry + (wy - ry) * t0, 0.22 + 0.28 * math.sin(math.pi * t0)]
            p1 = [rx + (wx - rx) * t1, ry + (wy - ry) * t1, 0.22 + 0.28 * math.sin(math.pi * t1)]
            _add_connector(scn, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.022, p0, p1, [0.08, 0.90, 0.52, 0.92])

    elif out.mode == MODE_EVADE and escape_dir_w is not None:
        # Cyan 3D Link-CBF escape arrow from pelvis
        ex, ey = float(escape_dir_w[0]), float(escape_dir_w[1])
        p0 = [rx, ry, 0.85]
        p1 = [rx + ex * 1.15, ry + ey * 1.15, 0.85]
        _add_connector(scn, mujoco.mjtGeom.mjGEOM_ARROW, 0.032, p0, p1, [0.10, 0.88, 0.98, 0.95])

    # 4. Incoming Nerf Mega darts (19 mm x 95 mm red capsule + predicted yellow/red threat ray)
    for d in active_darts:
        pos = np.asarray(d["pos"], dtype=np.float64)
        vel = np.asarray(d["vel"], dtype=np.float64)
        vn = np.linalg.norm(vel)
        if vn < 1e-3:
            continue
        vdir = vel / vn
        # Predicted ballistic ray ahead of dart (clipped cleanly at bunker/wall faces!)
        ray_len = _clip_ray_to_boxes(pos, vdir, 4.5, obstacle_boxes)
        if ray_len > 0.08:
            _add_connector(scn, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.006, pos, pos + vdir * ray_len, [1.0, 0.78, 0.12, 0.55])
        # Actual 19 mm x 95 mm Nerf Mega dart body (bright crimson)
        _add_connector(scn, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.014, pos - vdir * 0.047, pos + vdir * 0.047, [0.96, 0.14, 0.14, 1.0])
