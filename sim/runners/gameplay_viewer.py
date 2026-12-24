#!/usr/bin/env python3
"""Fullscreen-ready MuJoCo GLFW gameplay viewport for GNDM Paintball.

Replaces MuJoCo's built-in `Simulate` UI in rifle mode so pressing WASD, Shift,
C, Space, E, R, T, etc. while fullscreened NEVER toggles wireframe, contacts,
shadows, or pauses physics.

Features:
  - True F11 fullscreen & third-person over-the-shoulder follow camera
  - Real hardware key-hold detection (8-way WASD diagonals + Left/Right Shift sprint)
  - True FPS mouse-lock aiming (`GLFW_CURSOR_DISABLED`) on Left-Click or `M` (`Esc` unlocks)
  - Left-Click shooting (AUTO ~650 RPM / SEMI via `B`, or `F` key) with:
      * Real MuJoCo physics recoil impulses + kinematic muzzle-climb recoil
      * Ballistic glowing tracer bullet trails (`mjv_connector` capsules)
      * Muzzle flash + raycast paintball impact splat marks & splash particles
  - Streams input packets over localhost UDP (default 127.0.0.1:5557) to `run_rifle_zmq_controller.py`
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import random
import socket
import sys
import time
from typing import Any, Callable

import glfw
import mujoco
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from policies.offhand_manipulator import OffhandManipulator  # noqa: E402
from sim.configs.rifle_config import load_rifle_config  # noqa: E402
from sim.sensors.head_rgbd import HeadRGBDSensor, TerrainAssessment  # noqa: E402
from sim.sensors.lidar_3d import Lidar3DSensor  # noqa: E402


DEFAULT_INPUT_UDP_PORT = 5557
IDENTITY_MAT = np.eye(3, dtype=np.float64).reshape(9)


@dataclass
class ActiveBullet:
    pos: np.ndarray
    vel: np.ndarray
    age: float = 0.0
    max_age: float = 1.6
    alive: bool = True
    history: deque[np.ndarray] = field(default_factory=lambda: deque(maxlen=10))
    kind: str = "bullet"            # bullet | pellets | rocket | grenade
    blast_radius: float = 0.0       # rocket / grenade: targets within this distance of the impact are hit


@dataclass
class TrailSegment:
    p0: np.ndarray
    p1: np.ndarray
    age: float = 0.0
    lifetime: float = 0.32
    radius: float = 0.0075


@dataclass
class SplashParticle:
    pos: np.ndarray
    vel: np.ndarray
    age: float = 0.0
    lifetime: float = 0.28
    rgba: tuple[float, float, float, float] = (1.0, 0.35, 0.05, 1.0)


@dataclass
class ImpactSplat:
    pos: np.ndarray
    radius: float
    rgba: tuple[float, float, float, float]


class BulletSystem:
    """Renders glowing tracer bullet trails, muzzle flashes, and paintball impact splats."""

    def __init__(self, mj_model: mujoco.MjModel, rifle_cfg: dict[str, Any] | None = None) -> None:
        self.mj_model = mj_model
        cfg = rifle_cfg if rifle_cfg is not None else load_rifle_config()
        self.firing_cfg = cfg["firing"]
        self.vis_cfg = cfg["visuals"]
        self.gravity = np.array([0.0, 0.0, -float(self.firing_cfg["gravity_mps2"])], dtype=float)

        self.muzzle_site_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SITE, "rifle_muzzle_site")
        self.rifle_body_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "m4a1_rifle")
        self.pelvis_body_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")

        # Identify all robot body IDs so bullets never self-collide with G1's hands/arms/torso
        self.robot_bodies: set[int] = set()
        if self.pelvis_body_id >= 0:
            self.robot_bodies.add(self.pelvis_body_id)
            for b in range(mj_model.nbody):
                p = mj_model.body_parentid[b]
                while p > 0:
                    if p == self.pelvis_body_id:
                        self.robot_bodies.add(b)
                        break
                    p = mj_model.body_parentid[p]

        self.bullets: list[ActiveBullet] = []
        self.trails: list[TrailSegment] = []
        self.splashes: list[SplashParticle] = []
        self.splats: deque[ImpactSplat] = deque(maxlen=max(1, int(self.vis_cfg["splat_max_count"])))
        self.muzzle_flash_timer: float = 0.0
        self.muzzle_flash_pos = np.zeros(3, dtype=float)
        self.muzzle_flash_dir = np.array([1.0, 0.0, 0.0], dtype=float)
        self.shots_fired: int = 0
        self.hits: int = 0
        # Impacts on named combat target plates (`target_plate_*` / `combat_target_*`)
        self.target_hits: int = 0
        self.target_hit_names: list[str] = []
        self._last_ray_geom: int = -1
        # Optional hooks (e.g. sim/destructibles.py): callbacks(geom_id, hit_pos) on every world impact,
        # and an mj_ray geom-group mask so destroyed geometry is skipped.
        self.hit_callbacks: list = []
        self.ray_geomgroup: np.ndarray | None = None
        self._target_geoms: dict[int, str] = {}
        for gid in range(mj_model.ngeom):
            gname = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if gname.startswith(("target_plate_", "combat_target_")):
                self._target_geoms[gid] = gname

    def get_muzzle_frame(self, data: mujoco.MjData) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (muzzle_pos, barrel_fwd, barrel_up, barrel_right) in world frame."""
        R_rifle = data.xmat[self.rifle_body_id].reshape(3, 3)
        fwd = R_rifle[:, 0].copy()
        fwd /= max(np.linalg.norm(fwd), 1e-9)
        up = R_rifle[:, 2].copy()
        up /= max(np.linalg.norm(up), 1e-9)
        right = -R_rifle[:, 1].copy()
        right /= max(np.linalg.norm(right), 1e-9)
        if self.muzzle_site_id >= 0:
            pos = data.site_xpos[self.muzzle_site_id].copy()
        else:
            pos = data.xpos[self.rifle_body_id] + fwd * 0.50
        return pos, fwd, up, right

    def spawn_shot(
        self,
        data: mujoco.MjData,
        speed: float | None = None,
        *,
        pellets: int | None = None,
        spread_deg: float | None = None,
        projectile: str | None = None,
        blast_radius: float | None = None,
        max_flight_time: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Fire one round from the muzzle: `pellets` projectiles (shotgun), each with Gaussian `spread_deg`.

        Defaults come from the rifle config's `firing:` block (sim/weapons/configs/<id>.yaml per weapon)."""
        fc = self.firing_cfg
        pos, fwd, up, right = self.get_muzzle_frame(data)
        launch_speed = float(fc["muzzle_velocity_mps"]) if speed is None else float(speed)
        spread_rad = math.radians(float(fc["spread_deg"]) if spread_deg is None else float(spread_deg))
        n = max(1, int(fc.get("pellets", 1) if pellets is None else pellets))
        kind = str(fc.get("projectile", "bullet") if projectile is None else projectile)
        blast = float(fc.get("blast_radius_m", 0.0) if blast_radius is None else blast_radius)
        max_age = float(fc["max_flight_time_s"] if max_flight_time is None else max_flight_time)
        aim_dir = fwd
        for _ in range(n):
            aim_dir = fwd + random.gauss(0.0, spread_rad) * right + random.gauss(0.0, spread_rad) * up
            aim_dir /= max(np.linalg.norm(aim_dir), 1e-9)
            start = pos + aim_dir * 0.03
            b = ActiveBullet(pos=start.copy(), vel=aim_dir * launch_speed, max_age=max_age, kind=kind,
                             blast_radius=blast)
            b.history.append(pos.copy())
            b.history.append(start.copy())
            self.bullets.append(b)

        self.muzzle_flash_timer = float(self.vis_cfg["muzzle_flash_duration_s"]) * (2.5 if kind in ("rocket", "grenade") else 1.0)
        self.muzzle_flash_pos = pos.copy()
        self.muzzle_flash_dir = aim_dir.copy()
        self.shots_fired += 1
        self.pellets_fired = getattr(self, "pellets_fired", 0) + n
        return fwd, up, right

    def _blast(self, data: mujoco.MjData, center: np.ndarray, radius: float, direct: str | None) -> list[str]:
        """Targets within `radius` of an explosive impact (excluding the directly hit one), with no wall between."""
        out = []
        for gid, name in self._target_geoms.items():
            if name == direct:
                continue
            tp = data.geom_xpos[gid]
            if float(np.linalg.norm(tp - center)) <= radius + float(self.mj_model.geom_rbound[gid]) * 0.5:
                seg = tp - center
                L = float(np.linalg.norm(seg))
                geomid = np.array([-1], dtype=np.int32)
                dist = mujoco.mj_ray(self.mj_model, data, center + seg / max(L, 1e-9) * 0.02, seg / max(L, 1e-9),
                                     self.ray_geomgroup, 1, -1, geomid)
                if dist < 0 or geomid[0] == gid or dist >= L - 0.05:
                    out.append(name)
        return out

    def _raycast_world(self, data: mujoco.MjData, p0: np.ndarray, p1: np.ndarray) -> tuple[bool, np.ndarray]:
        """Raycast segment p0 -> p1 against arena geometry (ignoring G1's own robot bodies)."""
        seg = p1 - p0
        seg_len = float(np.linalg.norm(seg))
        if seg_len < 1e-6:
            return False, p1
        ray_dir = seg / seg_len
        geomid = np.array([-1], dtype=np.int32)
        self._last_ray_geom = -1
        dist = mujoco.mj_ray(
            self.mj_model,
            data,
            p0.astype(np.float64),
            ray_dir.astype(np.float64),
            self.ray_geomgroup,
            1,
            -1,
            geomid,
        )
        if 0.0 <= dist <= seg_len and geomid[0] >= 0:
            hit_body = int(self.mj_model.geom_bodyid[geomid[0]])
            if hit_body not in self.robot_bodies:
                self._last_ray_geom = int(geomid[0])
                return True, p0 + ray_dir * dist
        return False, p1

    def step(self, data: mujoco.MjData, dt: float) -> None:
        if self.muzzle_flash_timer > 0.0:
            self.muzzle_flash_timer = max(0.0, self.muzzle_flash_timer - dt)

        trail_life = float(self.vis_cfg["trail_lifetime_s"])
        trail_rad = float(self.vis_cfg["trail_radius_m"])
        splat_rad = float(self.vis_cfg["splat_radius_m"])
        splat_rgba_raw = self.vis_cfg["splat_rgba"]
        splat_color = (
            float(splat_rgba_raw[0]),
            float(splat_rgba_raw[1]),
            float(splat_rgba_raw[2]),
            float(splat_rgba_raw[3]),
        )
        n_splash = int(self.vis_cfg["splash_particles"])
        splash_life = float(self.vis_cfg["splash_lifetime_s"])

        next_bullets: list[ActiveBullet] = []
        for b in self.bullets:
            if not b.alive:
                continue
            b.age += dt
            if b.age >= b.max_age:
                continue
            prev_pos = b.pos.copy()
            b.vel = b.vel + self.gravity * dt
            cand_pos = prev_pos + b.vel * dt

            hit, hit_pos = self._raycast_world(data, prev_pos, cand_pos)
            # Emit a visible glowing tracer trail segment along this step
            self.trails.append(
                TrailSegment(p0=prev_pos, p1=hit_pos.copy(), age=0.0, lifetime=trail_life, radius=trail_rad)
            )
            b.pos = hit_pos
            b.history.append(hit_pos.copy())

            if hit or hit_pos[2] <= 0.01:
                self.hits += 1
                tname = self._target_geoms.get(self._last_ray_geom) if hit else None
                if hit and self._last_ray_geom >= 0:
                    for cb in self.hit_callbacks:
                        cb(self._last_ray_geom, hit_pos)
                if tname is not None:
                    self.target_hits += 1
                    self.target_hit_names.append(tname)
                explosive = b.kind in ("rocket", "grenade") and b.blast_radius > 0.0
                if explosive:
                    for nm in self._blast(data, hit_pos, b.blast_radius, tname):
                        self.target_hits += 1
                        self.target_hit_names.append(nm)
                    self.explosions = getattr(self, "explosions", 0) + 1
                big = 4.0 if explosive else 1.0
                self.splats.append(ImpactSplat(pos=hit_pos.copy(), radius=splat_rad * big, rgba=splat_color))
                for _ in range(n_splash * (6 if explosive else 1)):
                    v_sp = np.array(
                        [
                            random.uniform(-2.6, 2.6),
                            random.uniform(-2.6, 2.6),
                            random.uniform(0.8, 3.4),
                        ],
                        dtype=float,
                    ) * (2.2 if explosive else 1.0)
                    self.splashes.append(
                        SplashParticle(pos=hit_pos.copy(), vel=v_sp, lifetime=splash_life, rgba=splat_color)
                    )
            else:
                next_bullets.append(b)
        self.bullets = next_bullets

        next_trails: list[TrailSegment] = []
        for t in self.trails:
            t.age += dt
            if t.age < t.lifetime:
                next_trails.append(t)
        self.trails = next_trails

        next_splashes: list[SplashParticle] = []
        for sp in self.splashes:
            sp.age += dt
            if sp.age < sp.lifetime:
                sp.vel = sp.vel + self.gravity * dt
                sp.pos = sp.pos + sp.vel * dt
                next_splashes.append(sp)
        self.splashes = next_splashes

    def _add_sphere(
        self,
        scene: mujoco.MjvScene,
        pos: np.ndarray,
        radius: float,
        rgba: tuple[float, float, float, float],
        emission: float = 0.85,
    ) -> None:
        if scene.ngeom >= scene.maxgeom:
            return
        g = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(
            g,
            mujoco.mjtGeom.mjGEOM_SPHERE.value,
            np.array([radius, 0.0, 0.0], dtype=np.float64),
            pos.astype(np.float64),
            IDENTITY_MAT,
            np.array(rgba, dtype=np.float32),
        )
        g.emission = emission
        g.shininess = 0.8
        scene.ngeom += 1

    def _add_capsule(
        self,
        scene: mujoco.MjvScene,
        p0: np.ndarray,
        p1: np.ndarray,
        radius: float,
        rgba: tuple[float, float, float, float],
        emission: float = 1.0,
    ) -> None:
        if scene.ngeom >= scene.maxgeom:
            return
        if float(np.linalg.norm(p1 - p0)) < 1e-4:
            return
        g = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(
            g,
            mujoco.mjtGeom.mjGEOM_CAPSULE.value,
            np.zeros(3, dtype=np.float64),
            np.zeros(3, dtype=np.float64),
            IDENTITY_MAT,
            np.array(rgba, dtype=np.float32),
        )
        mujoco.mjv_connector(
            g,
            mujoco.mjtGeom.mjGEOM_CAPSULE.value,
            float(radius),
            p0.astype(np.float64),
            p1.astype(np.float64),
        )
        g.emission = emission
        scene.ngeom += 1

    def render_to_scene(self, scene: mujoco.MjvScene, data: mujoco.MjData) -> None:
        """Inject dynamic tracer trails, bullets, muzzle flash, and splats into MjvScene."""
        # 1. Persistent paintball impact splat marks on walls/cover
        for splat in self.splats:
            self._add_sphere(scene, splat.pos, splat.radius, splat.rgba, emission=0.45)

        # 2. Glowing fading bullet tracer trails (tapered ribbon capsules!)
        for t in self.trails:
            frac = max(0.0, 1.0 - (t.age / t.lifetime))
            alpha = 0.92 * (frac ** 1.35)
            rad = t.radius * (0.35 + 0.65 * frac)
            # Hot bright yellow-white near muzzle/head fading to vivid orange-amber tail
            rgba = (1.0, 0.45 + 0.50 * frac, 0.08 + 0.55 * (frac ** 2), alpha)
            self._add_capsule(scene, t.p0, t.p1, rad, rgba, emission=1.0)

        # 3. Active glowing tracer bullet heads
        head_rad = float(self.vis_cfg["bullet_head_radius_m"])
        hrgba = self.vis_cfg["bullet_head_rgba"]
        head_color = (float(hrgba[0]), float(hrgba[1]), float(hrgba[2]), float(hrgba[3]))
        for b in self.bullets:
            self._add_sphere(scene, b.pos, head_rad, head_color, emission=1.0)

        # 4. Impact splash droplets
        for sp in self.splashes:
            frac = max(0.0, 1.0 - (sp.age / sp.lifetime))
            rgba = (sp.rgba[0], sp.rgba[1], sp.rgba[2], frac)
            self._add_sphere(scene, sp.pos, 0.014 * frac, rgba, emission=0.6)

        # 5. Crisp muzzle flash (tracked live to muzzle position!)
        flash_dur = max(float(self.vis_cfg["muzzle_flash_duration_s"]), 1e-4)
        if self.muzzle_flash_timer > 0.0:
            m_pos, m_fwd, _, _ = self.get_muzzle_frame(data)
            frac = self.muzzle_flash_timer / flash_dur
            flash_r = float(self.vis_cfg["muzzle_flash_radius_m"])
            flash_len = float(self.vis_cfg["muzzle_flash_length_m"])
            self._add_sphere(
                scene, m_pos + m_fwd * 0.03, flash_r * (0.6 + 0.5 * frac), (1.0, 0.85, 0.25, 0.92 * frac), emission=1.0
            )
            self._add_capsule(
                scene,
                m_pos,
                m_pos + m_fwd * (flash_len * frac),
                0.018 * frac,
                (1.0, 0.60, 0.10, 0.88 * frac),
                emission=1.0,
            )


def _raycast_arena(
    mj_model: mujoco.MjModel,
    data: mujoco.MjData,
    origin: np.ndarray,
    ray_dir: np.ndarray,
    robot_bodies: set[int],
    *,
    start_dist: float = 0.05,
    max_dist: float = 60.0,
) -> tuple[bool, np.ndarray, float]:
    """Cast a world ray skipping G1 + rifle geoms and return `(hit, world_point, dist_m)`."""
    d_unit = ray_dir / max(float(np.linalg.norm(ray_dir)), 1e-9)
    geomid = np.array([-1], dtype=np.int32)
    traveled = float(start_dist)
    for _ in range(10):
        if traveled >= max_dist:
            break
        p_cur = origin + d_unit * traveled
        dist = float(
            mujoco.mj_ray(
                mj_model,
                data,
                p_cur.astype(np.float64),
                d_unit.astype(np.float64),
                None,
                1,
                -1,
                geomid,
            )
        )
        if dist < 0.0 or geomid[0] < 0:
            break
        total_d = traveled + dist
        if total_d > max_dist:
            break
        if int(mj_model.geom_bodyid[int(geomid[0])]) not in robot_bodies:
            return True, origin + d_unit * total_d, total_d
        traveled = total_d + 0.03
    fallback_d = min(40.0, max_dist)
    return False, origin + d_unit * fallback_d, fallback_d


def _project_world_to_pixel(
    scene: mujoco.MjvScene,
    world_pt: np.ndarray,
    fb_w: int,
    fb_h: int,
) -> tuple[int, int] | None:
    """Project a 3D world point onto OpenGL framebuffer pixels `(x, y)` (bottom-left origin)."""
    cam0 = scene.camera[0]
    cam1 = scene.camera[1]
    eye = 0.5 * (np.asarray(cam0.pos, dtype=np.float64) + np.asarray(cam1.pos, dtype=np.float64))
    fwd = np.asarray(cam0.forward, dtype=np.float64)
    fwd /= max(float(np.linalg.norm(fwd)), 1e-9)
    up = np.asarray(cam0.up, dtype=np.float64)
    up /= max(float(np.linalg.norm(up)), 1e-9)
    right = np.cross(fwd, up)
    right /= max(float(np.linalg.norm(right)), 1e-9)

    rel = world_pt - eye
    z = float(np.dot(rel, fwd))
    if z <= max(float(cam0.frustum_near), 0.05):
        return None
    x_cam = float(np.dot(rel, right))
    y_cam = float(np.dot(rel, up))

    near = float(cam0.frustum_near)
    top = float(cam0.frustum_top)
    bottom = float(cam0.frustum_bottom)
    center_x = float(cam0.frustum_center)
    half_h = 0.5 * (top - bottom)
    if half_h <= 1e-6 or fb_h <= 0 or fb_w <= 0:
        return None
    aspect = float(fb_w) / float(fb_h)
    half_w = half_h * aspect
    ndc_x = ((x_cam * near / z) - center_x) / half_w
    ndc_y = ((y_cam * near / z) - 0.5 * (top + bottom)) / half_h
    if abs(ndc_x) > 1.05 or abs(ndc_y) > 1.05:
        return None
    px = int(round((ndc_x * 0.5 + 0.5) * fb_w))
    py = int(round((ndc_y * 0.5 + 0.5) * fb_h))
    return (px, py)


class CrosshairHUD:
    """Crisp, alpha-blended GPU FPS crosshair + live M4A1 barrel-convergence pip using `mjr_rectangle`."""

    def __init__(self) -> None:
        self._tick_len = 13
        self._tick_thick = 2

    @staticmethod
    def _outlined_rect(
        x: int,
        y: int,
        w: int,
        h: int,
        rgba: tuple[float, float, float, float],
        fb_w: int,
        fb_h: int,
    ) -> None:
        if x < 1 or y < 1 or (x + w + 1) >= fb_w or (y + h + 1) >= fb_h:
            return
        # 1-px dark shadow outline for crisp visibility against bright sky & dark cover
        mujoco.mjr_rectangle(mujoco.MjrRect(x - 1, y - 1, w + 2, h + 2), 0.04, 0.06, 0.08, 0.85)
        mujoco.mjr_rectangle(mujoco.MjrRect(x, y, w, h), rgba[0], rgba[1], rgba[2], rgba[3])

    def draw(
        self,
        ctx: mujoco.MjrContext,
        fb_w: int,
        fb_h: int,
        *,
        bloom_px: int = 0,
        locked_mode: bool = False,
        barrel_pip_xy: tuple[int, int] | None = None,
    ) -> None:
        del ctx  # mjr_rectangle draws directly onto the active viewport
        cx = fb_w // 2
        cy = fb_h // 2
        gap = 7 + int(np.clip(bloom_px, 0, 24))
        tlen = self._tick_len
        tth = self._tick_thick
        col = (0.35, 0.96, 1.00, 0.95) if locked_mode else (0.30, 1.00, 0.52, 0.92)

        # 4 outer tactical ticks + crisp 2x2 center dot
        self._outlined_rect(cx - gap - tlen, cy - tth // 2, tlen, tth, col, fb_w, fb_h)
        self._outlined_rect(cx + gap, cy - tth // 2, tlen, tth, col, fb_w, fb_h)
        self._outlined_rect(cx - tth // 2, cy + gap, tth, tlen, col, fb_w, fb_h)
        self._outlined_rect(cx - tth // 2, cy - gap - tlen, tth, tlen, col, fb_w, fb_h)
        self._outlined_rect(cx - 1, cy - 1, 2, 2, col, fb_w, fb_h)

        # Live M4A1 barrel-ray impact pip (amber while slewing/recoiling, bright lime when locked on!)
        if barrel_pip_xy is not None:
            bx, by = barrel_pip_xy
            dist_px = math.hypot(bx - cx, by - cy)
            pip_col = (0.45, 1.00, 0.35, 0.95) if dist_px <= 16.0 else (1.00, 0.75, 0.18, 0.92)
            self._outlined_rect(bx - 2, by - 2, 4, 4, pip_col, fb_w, fb_h)


def run_gameplay_viewer(
    sim_env,
    *,
    spawn_xyz: tuple[float, float, float],
    spawn_yaw: float,
    camera_mode: str = "third-person",
    cam_dist: float = 2.65,
    fullscreen: bool = False,
    udp_port: int = DEFAULT_INPUT_UDP_PORT,
    rifle_cfg: dict[str, Any] | None = None,
    enable_rgbd: bool = True,
    stair_router: Any = None,
    offhand: OffhandManipulator | None = None,
    bullets: BulletSystem | None = None,
    lidar_3d: Lidar3DSensor | None = None,
    on_fire: Callable[[np.ndarray, np.ndarray, np.ndarray], None] | None = None,
    on_close: Callable[[], None] | None = None,
) -> None:
    """Run the dedicated GLFW OpenGL viewport on the main thread at ~60 FPS."""
    if not glfw.init():
        raise RuntimeError("Failed to initialize GLFW (check DISPLAY / NVIDIA GLX env vars).")

    glfw.window_hint(glfw.SAMPLES, 4)
    glfw.window_hint(glfw.DOUBLEBUFFER, glfw.TRUE)

    monitor = glfw.get_primary_monitor() if fullscreen else None
    if fullscreen and monitor is not None:
        vid = glfw.get_video_mode(monitor)
        width, height = vid.size.width, vid.size.height
    else:
        width, height = 1280, 720

    window = glfw.create_window(
        width,
        height,
        "GNDM Paintball - Unitree G1 + M4A1 (Third-Person Gameplay)",
        monitor,
        None,
    )
    if not window:
        glfw.terminate()
        raise RuntimeError("Failed to create GLFW window.")

    glfw.make_context_current(window)
    glfw.swap_interval(1)

    mj_model = sim_env.mj_model
    render_data = mujoco.MjData(mj_model)
    scene = mujoco.MjvScene(mj_model, maxgeom=10000)
    opt = mujoco.MjvOption()
    cam = mujoco.MjvCamera()
    ctx = mujoco.MjrContext(mj_model, mujoco.mjtFontScale.mjFONTSCALE_150.value)

    cfg = rifle_cfg if rifle_cfg is not None else load_rifle_config()
    firing_cfg = cfg["firing"]
    recoil_cfg = cfg["recoil"]
    rpm = max(float(firing_cfg["rpm"]), 1.0)

    bullets = bullets if bullets is not None else BulletSystem(mj_model, cfg)
    crosshair = CrosshairHUD()
    head_rgbd = HeadRGBDSensor(mj_model) if enable_rgbd else None
    lidar_3d = lidar_3d if lidar_3d is not None else Lidar3DSensor(mj_model)
    offhand = offhand if offhand is not None else OffhandManipulator(mj_model)
    if head_rgbd is not None and head_rgbd.available and stair_router is not None:
        stair_router.attach_rgbd_sensor(head_rgbd)
    if lidar_3d.available and stair_router is not None:
        stair_router.attach_lidar_sensor(lidar_3d)
    if stair_router is not None:
        stair_router.attach_offhand_manipulator(offhand)
    terrain_info = TerrainAssessment()
    rgbd_terrain = TerrainAssessment()
    lidar_terrain = TerrainAssessment()
    last_rgbd_t = 0.0
    last_lidar_t = 0.0
    rgbd_interval = 1.0 / 15.0   # 15 Hz live head RGB-D + stair detection
    lidar_interval = 1.0 / 30.0  # 30 Hz live 360° Livox Mid-360 LiDAR (~1.5 ms CPU)

    pelvis_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    torso_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")

    # Saved windowed geometry for clean F11 fullscreen toggle
    win_geom = {"x": 100, "y": 80, "w": 1280, "h": 720, "fs": fullscreen}
    default_mode = str(firing_cfg.get("default_mode", "AUTO")).upper()
    state = {
        "tpv": camera_mode == "third-person",
        "mouse_locked": False,
        "show_hud": True,
        "show_crosshair": True,
        "show_rgbd_pip": enable_rgbd,
        "show_lidar_pip": lidar_3d.available,
        "show_lidar_3d": False,
        "yaw": float(spawn_yaw),
        "pitch": 0.0,
        "cam_yaw": float(spawn_yaw),
        "cam_el": -0.14,  # ~ -8 deg natural over-the-shoulder look
        "aim_yaw": float(spawn_yaw),
        "aim_pitch": -0.22,
        "trim_pitch": -0.22,  # Feedforward compensation for 1.5 kg M4A1 gravity sag + stance lean
        "trim_yaw": -0.12,    # Feedforward compensation for +7.4 deg neutral rifle C-clamp offset
        "crosshair_range_m": 40.0,
        "crosshair_err_deg": 0.0,
        "crouch_height": 0.52,
        "rifle_hold": True,
        "was_stair_active": False,
        "cam_recoil_el": 0.0,
        "cam_recoil_az": 0.0,
        "lookat": np.array([spawn_xyz[0], spawn_xyz[1], spawn_xyz[2] + 0.34], dtype=float),
        "last_cursor": None,
        "mouse_dx": 0.0,
        "mouse_dy": 0.0,
        "drag_button": None,
        "trigger_held": False,
        "fire_mode": "SEMI" if default_mode == "SEMI" else "AUTO",
        "last_shot_t": 0.0,
        "fire_interval": 60.0 / rpm,
        "pending_semi_shot": False,
        "pending_interact": False,
        "lean": 0.0,
        "jump_until": 0.0,
        "events": [],
        "policy_started": False,
        "stance": "STAND",
    }
    # Config-driven crouch height / adjust range (v1 configs: 0.52 m start, 0.45..0.76 m range -> unchanged)
    _rcfg = getattr(stair_router, "router_cfg", None) or {}
    _crouch_rng = _rcfg.get("crouch_height_range_m", (0.45, 0.76))
    crouch_h_lo, crouch_h_hi = float(_crouch_rng[0]), float(_crouch_rng[1])
    if "crouch_height_m" in _rcfg:
        state["crouch_height"] = float(_rcfg["crouch_height_m"])
    # v2: Shift while crouched = crouch-RUN (stay low) instead of standing up to sprint
    crouch_sprint_keeps_crouch = bool(_rcfg.get("crouch_sprint_keeps_crouch", False))

    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.elevation = math.degrees(state["cam_el"])
    cam.distance = float(cam_dist)
    cam.azimuth = math.degrees(spawn_yaw)
    cam.lookat[:] = state["lookat"]

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    udp_target = ("127.0.0.1", int(udp_port))

    def _set_mouse_lock(locked: bool) -> None:
        if state["mouse_locked"] == locked:
            return
        state["mouse_locked"] = locked
        state["last_cursor"] = None
        state["trigger_held"] = False
        if locked:
            glfw.set_input_mode(window, glfw.CURSOR, glfw.CURSOR_DISABLED)
            if glfw.raw_mouse_motion_supported():
                glfw.set_input_mode(window, glfw.RAW_MOUSE_MOTION, glfw.TRUE)
        else:
            if glfw.raw_mouse_motion_supported():
                glfw.set_input_mode(window, glfw.RAW_MOUSE_MOTION, glfw.FALSE)
            glfw.set_input_mode(window, glfw.CURSOR, glfw.CURSOR_NORMAL)

    def _toggle_fullscreen() -> None:
        mon = glfw.get_primary_monitor()
        if mon is None:
            return
        if not win_geom["fs"]:
            wx, wy = glfw.get_window_pos(window)
            ww, wh = glfw.get_window_size(window)
            win_geom.update({"x": wx, "y": wy, "w": ww, "h": wh, "fs": True})
            vid = glfw.get_video_mode(mon)
            glfw.set_window_monitor(window, mon, 0, 0, vid.size.width, vid.size.height, vid.refresh_rate)
        else:
            win_geom["fs"] = False
            glfw.set_window_monitor(
                window, None, win_geom["x"], win_geom["y"], win_geom["w"], win_geom["h"], 0
            )

    def _fire_one_round(now: float) -> None:
        # If rifle is slung on back (GENERAL mode), clicking LMB / F smoothly Quick-Draws back to COMBAT!
        if stair_router is not None and stair_router.is_general_mode:
            stair_router.set_rifle_slung(False, manual=True)
            state["rifle_hold"] = True
            return
        state["last_shot_t"] = now
        fwd, up, right = bullets.spawn_shot(render_data)
        # Visual third-person camera recoil micro-kick from rifle_config.yaml
        cam_kick = float(recoil_cfg["camera_pitch_kick_deg"])
        cam_max = float(recoil_cfg["camera_max_pitch_deg"])
        cam_yaw_j = float(recoil_cfg["camera_yaw_jitter_deg"])
        state["cam_recoil_el"] = min(cam_max, state["cam_recoil_el"] + cam_kick)
        state["cam_recoil_az"] = float(
            np.clip(state["cam_recoil_az"] + random.uniform(-cam_yaw_j, cam_yaw_j), -2.5, 2.5)
        )
        # Optional fire callback (zero external xfrc_applied)
        if on_fire is not None:
            on_fire(fwd, up, right)
        # Kinematic muzzle-climb recoil when stair policy is active
        if stair_router is not None:
            stair_router.trigger_recoil_kick(
                pitch_kick_rad=float(recoil_cfg.get("kinematic_pitch_kick_rad", 0.052)),
                max_pitch_rad=float(recoil_cfg.get("kinematic_max_pitch_rad", 0.24)),
                yaw_jitter_rad=float(recoil_cfg.get("kinematic_yaw_jitter_rad", 0.016)),
                max_yaw_rad=float(recoil_cfg.get("kinematic_max_yaw_rad", 0.06)),
            )
        # Notify ZMQ controller for kinematic muzzle-climb recoil kick
        state["events"].append("fire")

    def _key_callback(_win, key: int, _scancode: int, action: int, _mods: int) -> None:
        if action != glfw.PRESS:
            return
        if key == glfw.KEY_ESCAPE:
            if state["mouse_locked"]:
                _set_mouse_lock(False)
            elif win_geom["fs"]:
                _toggle_fullscreen()
        elif key == glfw.KEY_F11:
            _toggle_fullscreen()
        elif key == glfw.KEY_F1:
            state["show_hud"] = not state["show_hud"]
        elif key == glfw.KEY_F2:
            if head_rgbd is not None:
                state["show_rgbd_pip"] = not state["show_rgbd_pip"]
        elif key == glfw.KEY_F3:
            if lidar_3d.available:
                state["show_lidar_pip"] = not state["show_lidar_pip"]
        elif key == glfw.KEY_L:
            if lidar_3d.available:
                state["show_lidar_3d"] = not state["show_lidar_3d"]
        elif key == glfw.KEY_F4:
            state["show_crosshair"] = not state["show_crosshair"]
        elif key == glfw.KEY_TAB:
            state["pending_interact"] = True
        elif key == glfw.KEY_G:
            if stair_router is not None:
                stair_router.cycle_route_mode()
        elif key == glfw.KEY_M:
            _set_mouse_lock(not state["mouse_locked"])
        elif key == glfw.KEY_B:
            state["fire_mode"] = "SEMI" if state["fire_mode"] == "AUTO" else "AUTO"
        elif key == glfw.KEY_F:
            state["pending_semi_shot"] = True
        elif key == glfw.KEY_V:
            state["tpv"] = not state["tpv"]
            if state["tpv"]:
                R_p = render_data.xmat[pelvis_id].reshape(3, 3)
                state["cam_yaw"] = math.atan2(float(R_p[1, 0]), float(R_p[0, 0]))
                state["cam_el"] = -0.14
        elif key == glfw.KEY_9:
            band = getattr(sim_env, "elastic_band", None)
            if band is not None:
                band.enable = not band.enable
                print(f"[Gameplay] Support elastic band: {'ON' if band.enable else 'OFF (dropped)'}", flush=True)
        elif key == glfw.KEY_7:
            band = getattr(sim_env, "elastic_band", None)
            if band is not None:
                band.length -= 0.1
        elif key == glfw.KEY_8:
            band = getattr(sim_env, "elastic_band", None)
            if band is not None:
                band.length += 0.1
        elif key == glfw.KEY_RIGHT_BRACKET:
            state["events"].append("]")
            state["policy_started"] = True
        elif key in (glfw.KEY_C, glfw.KEY_LEFT_CONTROL):
            state["events"].append("c")
            state["stance"] = "STAND" if state["stance"] == "CROUCH" else "CROUCH"
        elif key == glfw.KEY_SPACE:
            # Trigger 0.65 s barrier jump pulse (auto-exits crouch/kneel to stand for takeoff!)
            state["jump_until"] = time.monotonic() + 0.65
            state["stance"] = "STAND"
        elif key == glfw.KEY_K:
            state["events"].append("k")
            state["stance"] = "STAND" if state["stance"] == "KNEEL" else "KNEEL"
        elif key == glfw.KEY_1:
            state["events"].append("1")
            state["stance"] = "STAND"
        elif key == glfw.KEY_2:
            state["events"].append("2")
            state["stance"] = "STAND"
        elif key == glfw.KEY_3:
            state["events"].append("3")
            state["stance"] = "STAND"
        elif key == glfw.KEY_4:
            state["events"].append("4")
            state["stance"] = "STAND"
        elif key == glfw.KEY_MINUS:
            state["events"].append("-")
            state["crouch_height"] = round(max(crouch_h_lo, state["crouch_height"] - 0.04), 2)
        elif key == glfw.KEY_EQUAL:
            state["events"].append("=")
            state["crouch_height"] = round(min(crouch_h_hi, state["crouch_height"] + 0.04), 2)
        elif key == glfw.KEY_T:
            state["events"].append("t")
            if stair_router is not None:
                is_slung = stair_router.toggle_rifle_slung()
                state["rifle_hold"] = not is_slung
                if is_slung:
                    state["stance"] = "STAND"
            else:
                state["rifle_hold"] = not state["rifle_hold"]
        elif key == glfw.KEY_H:
            state["events"].append("h")
            state["aim_pitch"] = 0.0
            state["trim_pitch"] = 0.0
            state["trim_yaw"] = 0.0
            state["cam_el"] = -0.10
            # Re-center crosshair camera & horizontal aim onto current pelvis heading
            R_p = render_data.xmat[pelvis_id].reshape(3, 3)
            pyaw = math.atan2(float(R_p[1, 0]), float(R_p[0, 0]))
            state["cam_yaw"] = pyaw
            state["aim_yaw"] = pyaw
        elif key == glfw.KEY_R:
            state["events"].append("r")
        elif key == glfw.KEY_O:
            state["events"].append("o")

    def _mouse_button_callback(_win, button: int, action: int, _mods: int) -> None:
        if button == glfw.MOUSE_BUTTON_LEFT:
            if action == glfw.PRESS:
                if state["mouse_locked"]:
                    state["trigger_held"] = True
                    state["pending_semi_shot"] = True
                    return
                if state["tpv"]:
                    # First click locks FPS mouse aim; click again (or hold) to shoot!
                    _set_mouse_lock(True)
                    return
                state["drag_button"] = button
                state["last_cursor"] = glfw.get_cursor_pos(window)
            elif action == glfw.RELEASE:
                state["trigger_held"] = False
                if state["drag_button"] == button:
                    state["drag_button"] = None
        elif button == glfw.MOUSE_BUTTON_RIGHT and action == glfw.PRESS and (state["mouse_locked"] or state["tpv"]):
            # Right-Click detaches left hand from handguard to open/close doors or reach/push objects!
            state["pending_interact"] = True
        else:
            if action == glfw.PRESS:
                state["drag_button"] = button
                state["last_cursor"] = glfw.get_cursor_pos(window)
            elif action == glfw.RELEASE and state["drag_button"] == button:
                state["drag_button"] = None

    def _cursor_pos_callback(_win, xpos: float, ypos: float) -> None:
        if state["last_cursor"] is None:
            state["last_cursor"] = (xpos, ypos)
            return
        dx = xpos - state["last_cursor"][0]
        dy = ypos - state["last_cursor"][1]
        state["last_cursor"] = (xpos, ypos)

        if state["mouse_locked"]:
            if abs(dx) < 250 and abs(dy) < 250:
                state["mouse_dx"] += dx
                state["mouse_dy"] += dy
        elif not state["tpv"] and state["drag_button"] is not None:
            ww, wh = glfw.get_window_size(window)
            h_scale = max(wh, 1)
            if state["drag_button"] == glfw.MOUSE_BUTTON_LEFT:
                mujoco.mjv_moveCamera(
                    mj_model, mujoco.mjtMouse.mjMOUSE_ROTATE_H, dx / h_scale, dy / h_scale, scene, cam
                )
            elif state["drag_button"] == glfw.MOUSE_BUTTON_RIGHT:
                mujoco.mjv_moveCamera(
                    mj_model, mujoco.mjtMouse.mjMOUSE_MOVE_H, dx / h_scale, dy / h_scale, scene, cam
                )

    def _scroll_callback(_win, _xoff: float, yoff: float) -> None:
        cam.distance = float(np.clip(cam.distance * (0.90 ** yoff), 1.1, 14.0))

    glfw.set_key_callback(window, _key_callback)
    glfw.set_mouse_button_callback(window, _mouse_button_callback)
    glfw.set_cursor_pos_callback(window, _cursor_pos_callback)
    glfw.set_scroll_callback(window, _scroll_callback)

    def _key_down(k: int) -> bool:
        return glfw.get_key(window, k) == glfw.PRESS

    def _update_tpv(dt: float, instant: bool = False) -> None:
        if not state["tpv"]:
            return
        p = render_data.xpos[pelvis_id]
        if not instant:
            # Exponential camera recoil recovery from rifle_config.yaml
            decay = math.exp(-float(recoil_cfg["camera_recovery_rate"]) * dt)
            state["cam_recoil_el"] *= decay
            state["cam_recoil_az"] *= decay

        cy = state["cam_yaw"]
        fwd = np.array([math.cos(cy), math.sin(cy), 0.0], dtype=float)
        right = np.array([math.sin(cy), -math.cos(cy), 0.0], dtype=float)
        # Over-the-right-shoulder tactical framing + lateral camera peek offset when leaning (Z=left, X=right)
        lean_lat = -0.30 * float(state["lean"])
        target_lookat = p + fwd * 0.55 + right * (0.24 + lean_lat) + np.array([0.0, 0.0, 0.34], dtype=float)
        if instant:
            state["lookat"] = target_lookat
        else:
            alpha = 1.0 - math.exp(-16.0 * dt)
            state["lookat"] = (1.0 - alpha) * state["lookat"] + alpha * target_lookat

        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = state["lookat"]
        cam.azimuth = math.degrees(cy) + state["cam_recoil_az"]
        cam.elevation = float(np.clip(math.degrees(state["cam_el"]) + state["cam_recoil_el"], -38.0, 28.0))

    def _compute_crosshair_ray() -> tuple[np.ndarray, np.ndarray]:
        """Return exact un-recoiled center-screen `(cam_eye, cam_dir)` in world coordinates."""
        az_r = state["cam_yaw"] if state["tpv"] else math.radians(float(cam.azimuth))
        el_r = state["cam_el"] if state["tpv"] else math.radians(float(cam.elevation))
        c_dir = np.array(
            [math.cos(el_r) * math.cos(az_r), math.cos(el_r) * math.sin(az_r), math.sin(el_r)],
            dtype=np.float64,
        )
        c_eye = np.asarray(cam.lookat, dtype=np.float64) - float(cam.distance) * c_dir
        return c_eye, c_dir

    render_data.qpos[:] = sim_env.mj_data.qpos
    mujoco.mj_forward(mj_model, render_data)
    _update_tpv(0.016, instant=True)
    prev_t = time.monotonic()

    try:
        while not glfw.window_should_close(window):
            now = time.monotonic()
            dt = float(np.clip(now - prev_t, 0.001, 0.05))
            prev_t = now

            glfw.poll_events()

            # Snapshot qpos from physics thread into local render_data BEFORE shooting/aiming
            render_data.qpos[:] = sim_env.mj_data.qpos
            mujoco.mj_forward(mj_model, render_data)

            # Handle shooting (Left-Click when mouse locked, or `F` key anytime)
            want_fire = state["pending_semi_shot"] or (
                state["fire_mode"] == "AUTO" and (state["trigger_held"] or _key_down(glfw.KEY_F))
            )
            if want_fire and (now - state["last_shot_t"]) >= state["fire_interval"]:
                _fire_one_round(now)
            state["pending_semi_shot"] = False

            # Advance ballistic tracer bullets, trails, muzzle flash, and splash particles
            bullets.step(render_data, dt)

            # Scan live 360° Livox Mid-360 LiDAR at ~30 Hz (~1.5 ms CPU) & Head RGB-D at ~15 Hz
            if lidar_3d.available and (now - last_lidar_t) >= lidar_interval:
                last_lidar_t = now
                lidar_terrain = lidar_3d.scan(render_data)
            if head_rgbd is not None and head_rgbd.available and (now - last_rgbd_t) >= rgbd_interval:
                last_rgbd_t = now
                rgbd_terrain = head_rgbd.capture(render_data, ctx)

            # Fuse terrain labels: if either LiDAR or RGB-D detects STAIRS or RAMP, prioritize it
            if lidar_terrain.label != "FLAT":
                terrain_info = lidar_terrain
            elif rgbd_terrain.label != "FLAT":
                terrain_info = rgbd_terrain
            else:
                terrain_info = lidar_terrain if lidar_3d.available else rgbd_terrain

            # Read live continuous key-hold states (zero key-repeat stutter, real Shift sprint!)
            move_x = 0.0
            move_y = 0.0
            if _key_down(glfw.KEY_W) or _key_down(glfw.KEY_UP):
                move_x += 1.0
            if _key_down(glfw.KEY_S) or _key_down(glfw.KEY_DOWN):
                move_x -= 1.0
            if _key_down(glfw.KEY_A) or _key_down(glfw.KEY_COMMA):
                move_y += 1.0
            if _key_down(glfw.KEY_D) or _key_down(glfw.KEY_PERIOD):
                move_y -= 1.0

            turn = 0.0
            if _key_down(glfw.KEY_Q) or _key_down(glfw.KEY_LEFT):
                turn += 1.0
            if _key_down(glfw.KEY_E) or _key_down(glfw.KEY_RIGHT):
                turn -= 1.0

            pitch_key = 0.0
            if _key_down(glfw.KEY_U):
                pitch_key -= 1.0
            if _key_down(glfw.KEY_J):
                pitch_key += 1.0

            sprint = _key_down(glfw.KEY_LEFT_SHIFT) or _key_down(glfw.KEY_RIGHT_SHIFT)
            lean_val = 0.0
            if _key_down(glfw.KEY_Z):
                lean_val += 1.0
            if _key_down(glfw.KEY_X):
                lean_val -= 1.0
            state["lean"] = lean_val
            jump_active = now < state["jump_until"]

            events = state["events"]
            state["events"] = []
            mdx, mdy = state["mouse_dx"], state["mouse_dy"]
            state["mouse_dx"] = 0.0
            state["mouse_dy"] = 0.0

            # Rotate smooth over-the-shoulder FPS crosshair camera directly with mouse or Q/E/U/J
            if state["tpv"]:
                if state["mouse_locked"]:
                    if mdx != 0.0:
                        state["cam_yaw"] = math.atan2(
                            math.sin(state["cam_yaw"] - mdx * 0.0038),
                            math.cos(state["cam_yaw"] - mdx * 0.0038),
                        )
                    if mdy != 0.0:
                        state["cam_el"] = float(np.clip(state["cam_el"] - mdy * 0.0030, -0.50, 0.44))
                if turn != 0.0:
                    state["cam_yaw"] = math.atan2(
                        math.sin(state["cam_yaw"] + turn * 1.45 * dt),
                        math.cos(state["cam_yaw"] + turn * 1.45 * dt),
                    )
                if pitch_key != 0.0:
                    state["cam_el"] = float(np.clip(state["cam_el"] - pitch_key * 1.05 * dt, -0.50, 0.44))

            # Update camera BEFORE crosshair raycast so reticle & rifle target are 100% frame-synced
            _update_tpv(dt, instant=False)

            # Exact 3D world point under the center-screen crosshair (zero parallax error!)
            cam_eye, cam_dir = _compute_crosshair_ray()
            start_d = max(0.4, float(cam.distance) - 0.15) if state["tpv"] else 0.15
            _, target_world, range_m = _raycast_arena(
                mj_model, render_data, cam_eye, cam_dir, bullets.robot_bodies, start_dist=start_d, max_dist=60.0
            )
            state["crosshair_range_m"] = range_m

            # Off-hand (left arm) door opening / object manipulation trigger (Right-Click or Tab)
            if state["pending_interact"]:
                state["pending_interact"] = False
                offhand.trigger_interact(render_data, fallback_target_w=target_world)

            # Closed-loop 3D M4A1 barrel-to-crosshair aim solver (works in BOTH SONIC and Unified/Stair!)
            R_pel_now = render_data.xmat[pelvis_id].reshape(3, 3)
            pelvis_yaw_now = math.atan2(float(R_pel_now[1, 0]), float(R_pel_now[0, 0]))
            muzzle_pos, barrel_fwd, _, _ = bullets.get_muzzle_frame(render_data)
            des_vec = target_world - muzzle_pos
            des_dist = float(np.linalg.norm(des_vec))
            if des_dist > 0.35:
                des_dir = des_vec / des_dist
            else:
                des_dir = cam_dir

            des_yaw = math.atan2(float(des_dir[1]), float(des_dir[0]))
            des_pitch = math.asin(float(np.clip(des_dir[2], -0.92, 0.92)))  # + = UP
            act_yaw = math.atan2(float(barrel_fwd[1]), float(barrel_fwd[0]))
            act_pitch = math.asin(float(np.clip(barrel_fwd[2], -0.92, 0.92)))  # + = UP

            err_pitch = des_pitch - act_pitch
            err_yaw = math.atan2(math.sin(des_yaw - act_yaw), math.cos(des_yaw - act_yaw))
            state["crosshair_err_deg"] = math.degrees(math.hypot(err_pitch, err_yaw))

            # Integrate smooth closed-loop trim only when rifle hold is active and NOT recoiling
            # (eliminates rifle sag, camera parallax, crouch height shift, and ramp/stair pitch lean!)
            band = getattr(sim_env, "elastic_band", None)
            is_grounded = (band is None) or (not band.enable)
            not_recoiling = (now - state["last_shot_t"]) > 0.22 and abs(state["cam_recoil_el"]) < 0.35
            stair_active = (stair_router is not None) and (stair_router.active_policy == "STAIR")
            if state["tpv"] and state["rifle_hold"] and not_recoiling and (state["policy_started"] or stair_active) and is_grounded:
                # Fast PI convergence onto crosshair (only integrate yaw trim within waist_yaw reachable cone)
                pel_to_des = math.atan2(math.sin(des_yaw - pelvis_yaw_now), math.cos(des_yaw - pelvis_yaw_now))
                state["trim_pitch"] = float(np.clip(state["trim_pitch"] - 4.5 * err_pitch * dt, -0.45, 0.45))
                if abs(pel_to_des) < 0.48:
                    state["trim_yaw"] = float(np.clip(state["trim_yaw"] + 3.5 * err_yaw * dt, -0.35, 0.35))
                else:
                    state["trim_yaw"] *= math.exp(-3.0 * dt)
            elif not state["rifle_hold"]:
                state["trim_pitch"] *= math.exp(-4.0 * dt)
                state["trim_yaw"] *= math.exp(-4.0 * dt)

            yaw_from_pelvis = math.atan2(math.sin(des_yaw - pelvis_yaw_now), math.cos(des_yaw - pelvis_yaw_now))
            p_kick = -0.65 * err_pitch if not_recoiling else 0.0
            y_kick = 0.55 * err_yaw if (not_recoiling and abs(yaw_from_pelvis) < 0.48) else 0.0
            cmd_aim_pitch = float(np.clip(-des_pitch + state["trim_pitch"] + p_kick, -0.62, 0.52))
            cmd_aim_yaw = float(np.clip(yaw_from_pelvis + state["trim_yaw"] + y_kick, -0.52, 0.52))
            state["aim_pitch"] = cmd_aim_pitch
            state["aim_yaw"] = des_yaw

            # Stream crosshair-convergent aim + continuous WASD/Sprint inputs to ZMQ SONIC controller
            use_crosshair_ctrl = state["tpv"] and state["show_crosshair"]
            pkt = {
                "move_x": move_x,
                "move_y": move_y,
                "sprint": sprint,
                "turn": turn,
                "pitch_key": pitch_key,
                "mouse_dx": mdx,
                "mouse_dy": mdy,
                "events": events,
                "crosshair_active": use_crosshair_ctrl,
                "aim_facing_yaw": des_yaw,
                "aim_waist_yaw": cmd_aim_yaw,
                "aim_pitch_cmd": cmd_aim_pitch,
            }
            try:
                sock.sendto(json.dumps(pkt).encode("utf-8"), udp_target)
            except OSError:
                pass

            if stair_router is not None:
                # Dual-zone leg turning toward crosshair:
                #   - Instant upper-body waist_yaw snaps rifle onto crosshair across ±28 deg
                #   - Beyond deadzone (20 deg walking, 10 deg standing), legs smoothly turn to follow!
                deadzone = 0.35 if abs(move_x) > 0.1 else 0.17
                if abs(yaw_from_pelvis) > deadzone:
                    excess = math.copysign(abs(yaw_from_pelvis) - deadzone, yaw_from_pelvis)
                    auto_turn = float(np.clip(2.4 * excess, -1.0, 1.0))
                else:
                    auto_turn = 0.0
                stair_turn = float(np.clip(auto_turn if abs(auto_turn) > abs(turn) else turn, -1.0, 1.0))

                is_moving = (abs(move_x) > 0.05) or (abs(move_y) > 0.05)
                if state["stance"] == "CROUCH":
                    target_h = (
                        float(stair_router.router_cfg.get("stand_height_m", 0.74))
                        if (sprint and is_moving and not crouch_sprint_keeps_crouch)
                        else state["crouch_height"]
                    )
                elif state["stance"] == "KNEEL":
                    if sprint and is_moving and not crouch_sprint_keeps_crouch:
                        target_h = float(stair_router.router_cfg.get("stand_height_m", 0.74))
                    elif is_moving:
                        # Smoothly lift out of one-knee kneel into tactical crouch-walk while moving!
                        target_h = state["crouch_height"]
                    else:
                        target_h = float(stair_router.router_cfg.get("kneel_height_m", 0.38))
                else:
                    target_h = float(stair_router.router_cfg.get("stand_height_m", 0.74))
                stair_router.update_perception(
                    terrain_info.label,
                    None,
                    move_x=move_x,
                    move_y=move_y,
                    turn=stair_turn,
                    sprint=sprint,
                    stance_height=target_h,
                    aim_pitch=cmd_aim_pitch,
                    aim_yaw=cmd_aim_yaw,
                    rifle_hold=state["rifle_hold"],
                    lean=lean_val,
                    jump=jump_active,
                )

            fb_w, fb_h = glfw.get_framebuffer_size(window)
            viewport = mujoco.MjrRect(0, 0, fb_w, fb_h)
            mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_WINDOW.value, ctx)
            mujoco.mjv_updateScene(
                mj_model, render_data, opt, None, cam, mujoco.mjtCatBit.mjCAT_ALL.value, scene
            )
            bullets.render_to_scene(scene, render_data)
            if state["show_lidar_3d"] and lidar_3d.available:
                lidar_3d.render_points_to_scene(scene, render_data, stride=2)
            mujoco.mjr_render(viewport, scene, ctx)

            # Center-screen tactical FPS crosshair + live projected M4A1 barrel-convergence pip (only in COMBAT mode!)
            is_slung_now = (stair_router is not None) and stair_router.is_general_mode
            if state["show_crosshair"] and state["tpv"] and (not is_slung_now) and fb_w >= 200 and fb_h >= 200:
                _, barrel_hit_w, _ = _raycast_arena(
                    mj_model, render_data, muzzle_pos, barrel_fwd, bullets.robot_bodies, start_dist=0.04, max_dist=60.0
                )
                barrel_pip_xy = _project_world_to_pixel(scene, barrel_hit_w, fb_w, fb_h)
                bloom_px = int(round(abs(state["cam_recoil_el"]) * 2.4))
                crosshair.draw(
                    ctx,
                    fb_w,
                    fb_h,
                    bloom_px=bloom_px,
                    locked_mode=state["mouse_locked"],
                    barrel_pip_xy=barrel_pip_xy,
                )

            # Top-right GPU-accelerated Head RGB-D Picture-in-Picture overlay (toggle with F2)
            if (
                state["show_rgbd_pip"]
                and head_rgbd is not None
                and head_rgbd.available
                and fb_w >= 400
                and fb_h >= 260
            ):
                pip_w = min(260, fb_w // 4)
                pip_h = int(pip_w * 0.75)
                pip_rect = mujoco.MjrRect(fb_w - pip_w - 14, fb_h - pip_h - 14, pip_w, pip_h)
                mujoco.mjr_render(pip_rect, head_rgbd.scene, ctx)
                pip_lbl = f"HEAD RGB-D: {terrain_info.label}"
                if terrain_info.label.startswith("STAIRS"):
                    pip_lbl += f" ({terrain_info.step_height_m*100:.0f}cm)"
                elif terrain_info.label.startswith("RAMP"):
                    pip_lbl += f" ({terrain_info.slope_deg:+.0f}deg)"
                mujoco.mjr_overlay(
                    mujoco.mjtFont.mjFONT_NORMAL.value,
                    mujoco.mjtGridPos.mjGRID_TOPRIGHT.value,
                    pip_rect,
                    pip_lbl,
                    "",
                    ctx,
                )

            # Bottom-right 360° Livox Mid-360 LiDAR Radar Minimap PiP (toggle with F3)
            if state["show_lidar_pip"] and lidar_3d.available and fb_w >= 420 and fb_h >= 340:
                radar_sz = min(176, fb_h // 4)
                radar_rect = mujoco.MjrRect(fb_w - radar_sz - 14, 14, radar_sz, radar_sz)
                lidar_3d.draw_radar_overlay(render_data, radar_rect, range_m=6.0)
                cov_pct = int(round(stair_router.last_sensor_coverage * 100.0)) if stair_router is not None else 100
                mujoco.mjr_overlay(
                    mujoco.mjtFont.mjFONT_NORMAL.value,
                    mujoco.mjtGridPos.mjGRID_TOPRIGHT.value,
                    radar_rect,
                    f"360 LiDAR ({lidar_3d.last_hit_count} pts | {cov_pct}%)",
                    "",
                    ctx,
                )

            if state["show_hud"]:
                band_str = "HANGING (press 9)" if (band is not None and band.enable) else "GROUNDED"
                cam_str = "3RD-PERSON" if state["tpv"] else "FREE ORBIT"
                mouse_str = "LOCKED (LMB Shoot | Esc Unlock)" if state["mouse_locked"] else "CLICK or M to lock aim"
                sprint_str = " | SPRINTING" if (sprint and (move_x != 0 or move_y != 0)) else ""
                pol_str = "ACTIVE" if state["policy_started"] else "PRESS ] TO START"
                router_str = stair_router.status_summary() if stair_router is not None else "SONIC"
                cov_str = (
                    f"{int(round(stair_router.last_sensor_coverage * 100.0))}%"
                    if stair_router is not None
                    else "N/A"
                )
                terr_extra = (
                    f" (step {terrain_info.step_height_m*100:.0f}cm)"
                    if terrain_info.label.startswith("STAIRS")
                    else (f" ({terrain_info.slope_deg:+.0f}deg)" if terrain_info.label.startswith("RAMP") else "")
                )
                lean_str = " | LEAN L" if state["lean"] > 0.5 else (" | LEAN R" if state["lean"] < -0.5 else "")
                jump_str = " | VAULT" if offhand.is_vaulting else (" | PARKOUR" if jump_active else "")
                mode_badge = "GENERAL [RIFLE SLUNG | 29-DOF PARKOUR & 2-HANDED]" if is_slung_now else "COMBAT [M4A1 READY]"
                near_barrier, bar_dist, _, _ = offhand.find_nearest_barrier(render_data, max_dist_m=1.40)
                near_door, _, near_dist = offhand.find_nearest_door(render_data, max_dist_m=1.60)
                interact_hint = ""
                if near_barrier is not None:
                    interact_hint = (
                        f" | Walk/Sprint over Obstacle ({bar_dist:.1f}m)"
                        if is_slung_now
                        else f" | [Space] Auto-Sling & Hurdle/Climb ({bar_dist:.1f}m)"
                    )
                elif near_door is not None:
                    interact_hint = f" | Auto-Door ({near_dist:.1f}m | RMB/Tab manual)"
                top_left = (
                    f"GNDM PAINTBALL | {mode_badge} | {state['stance']}{sprint_str}{lean_str}{jump_str}\n"
                    f"M4A1: {'SLUNG ON BACK (T/LMB Draw)' if is_slung_now else state['fire_mode'] + ' (B)'} | Shots: {bullets.shots_fired} | Hits: {bullets.hits} | Range: {state['crosshair_range_m']:.1f}m\n"
                    f"Hands: {offhand.status_label}{interact_hint} | Policy: {router_str} (G) | {pol_str} | {band_str}\n"
                    f"360 LiDAR + RGB-D: {terrain_info.label}{terr_extra} ({cov_str}) | Camera: {cam_str} | {mouse_str}"
                )
                bot_left = (
                    "T: Sling/Draw Rifle (Combat <-> General 29-DOF) | LMB/F: Shoot (or Quick-Draw) | Space: Auto-Sling Hurdle/Climb | Auto-Door & 2-Hand Crate Push\n"
                    "WASD: Move | Shift: Sprint | C: Crouch | K: Kneel | Z/X: Lean | F2: RGB-D | F3: LiDAR | F4: Crosshair | F11: Fullscreen | V: Cam | 9: Drop | ]: Start"
                )
                mujoco.mjr_overlay(
                    mujoco.mjtFont.mjFONT_NORMAL.value,
                    mujoco.mjtGridPos.mjGRID_TOPLEFT.value,
                    viewport,
                    top_left,
                    "",
                    ctx,
                )
                mujoco.mjr_overlay(
                    mujoco.mjtFont.mjFONT_NORMAL.value,
                    mujoco.mjtGridPos.mjGRID_BOTTOMLEFT.value,
                    viewport,
                    bot_left,
                    "",
                    ctx,
                )

            glfw.swap_buffers(window)
    except KeyboardInterrupt:
        pass
    finally:
        _set_mouse_lock(False)
        sock.close()
        ctx.free()
        glfw.destroy_window(window)
        glfw.terminate()
        if on_close is not None:
            on_close()
