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
from sim.configs.rifle_config import load_rifle_config  # noqa: E402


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

    def spawn_shot(self, data: mujoco.MjData, speed: float | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Spawn a paintball/tracer projectile from the M4A1 muzzle and trigger muzzle flash."""
        pos, fwd, up, right = self.get_muzzle_frame(data)
        launch_speed = float(self.firing_cfg["muzzle_velocity_mps"]) if speed is None else float(speed)
        spread_rad = math.radians(float(self.firing_cfg["spread_deg"]))
        spread_h = random.gauss(0.0, spread_rad)
        spread_v = random.gauss(0.0, spread_rad)
        aim_dir = fwd + spread_h * right + spread_v * up
        aim_dir /= max(np.linalg.norm(aim_dir), 1e-9)

        start = pos + aim_dir * 0.03
        b = ActiveBullet(
            pos=start.copy(),
            vel=aim_dir * launch_speed,
            max_age=float(self.firing_cfg["max_flight_time_s"]),
        )
        b.history.append(pos.copy())
        b.history.append(start.copy())
        self.bullets.append(b)

        self.muzzle_flash_timer = float(self.vis_cfg["muzzle_flash_duration_s"])
        self.muzzle_flash_pos = pos.copy()
        self.muzzle_flash_dir = aim_dir.copy()
        self.shots_fired += 1
        return fwd, up, right

    def _raycast_world(self, data: mujoco.MjData, p0: np.ndarray, p1: np.ndarray) -> tuple[bool, np.ndarray]:
        """Raycast segment p0 -> p1 against arena geometry (ignoring G1's own robot bodies)."""
        seg = p1 - p0
        seg_len = float(np.linalg.norm(seg))
        if seg_len < 1e-6:
            return False, p1
        ray_dir = seg / seg_len
        geomid = np.array([-1], dtype=np.int32)
        dist = mujoco.mj_ray(
            self.mj_model,
            data,
            p0.astype(np.float64),
            ray_dir.astype(np.float64),
            None,
            1,
            -1,
            geomid,
        )
        if 0.0 <= dist <= seg_len and geomid[0] >= 0:
            hit_body = int(self.mj_model.geom_bodyid[geomid[0]])
            if hit_body not in self.robot_bodies:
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
                self.splats.append(ImpactSplat(pos=hit_pos.copy(), radius=splat_rad, rgba=splat_color))
                for _ in range(n_splash):
                    v_sp = np.array(
                        [
                            random.uniform(-2.6, 2.6),
                            random.uniform(-2.6, 2.6),
                            random.uniform(0.8, 3.4),
                        ],
                        dtype=float,
                    )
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
        "GNDM Paintball — Unitree G1 + M4A1 (Third-Person Gameplay)",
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

    bullets = BulletSystem(mj_model, cfg)
    pelvis_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    torso_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")

    # Saved windowed geometry for clean F11 fullscreen toggle
    win_geom = {"x": 100, "y": 80, "w": 1280, "h": 720, "fs": fullscreen}
    default_mode = str(firing_cfg.get("default_mode", "AUTO")).upper()
    state = {
        "tpv": camera_mode == "third-person",
        "mouse_locked": False,
        "show_hud": True,
        "yaw": float(spawn_yaw),
        "pitch": 0.0,
        "cam_recoil_el": 0.0,
        "cam_recoil_az": 0.0,
        "lookat": np.array([spawn_xyz[0], spawn_xyz[1], spawn_xyz[2] + 0.25], dtype=float),
        "last_cursor": None,
        "mouse_dx": 0.0,
        "mouse_dy": 0.0,
        "drag_button": None,
        "trigger_held": False,
        "fire_mode": "SEMI" if default_mode == "SEMI" else "AUTO",
        "last_shot_t": 0.0,
        "fire_interval": 60.0 / rpm,
        "pending_semi_shot": False,
        "events": [],
        "policy_started": False,
        "stance": "STAND",
    }

    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.elevation = -15.0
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
        # Physical MuJoCo recoil impulse on rifle + torso
        if on_fire is not None:
            on_fire(fwd, up, right)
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
        elif key == glfw.KEY_M:
            _set_mouse_lock(not state["mouse_locked"])
        elif key == glfw.KEY_B:
            state["fire_mode"] = "SEMI" if state["fire_mode"] == "AUTO" else "AUTO"
        elif key == glfw.KEY_F:
            state["pending_semi_shot"] = True
        elif key == glfw.KEY_V:
            state["tpv"] = not state["tpv"]
            if state["tpv"]:
                cam.elevation = -15.0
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
        elif key in (glfw.KEY_C, glfw.KEY_LEFT_CONTROL, glfw.KEY_SPACE):
            state["events"].append("c")
            state["stance"] = "STAND" if state["stance"] == "CROUCH" else "CROUCH"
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
        elif key == glfw.KEY_EQUAL:
            state["events"].append("=")
        elif key == glfw.KEY_T:
            state["events"].append("t")
        elif key == glfw.KEY_H:
            state["events"].append("h")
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
        R = render_data.xmat[pelvis_id].reshape(3, 3)
        raw_yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
        R_t = render_data.xmat[torso_id].reshape(3, 3) if torso_id >= 0 else R
        raw_pitch = math.asin(float(np.clip(-R_t[2, 0], -0.8, 0.8)))

        if instant:
            state["yaw"] = raw_yaw
            state["pitch"] = raw_pitch
        else:
            diff = math.atan2(
                math.sin(raw_yaw - state["yaw"]),
                math.cos(raw_yaw - state["yaw"]),
            )
            state["yaw"] += 0.16 * diff
            state["pitch"] += 0.16 * (raw_pitch - state["pitch"])
            # Exponential camera recoil recovery from rifle_config.yaml
            decay = math.exp(-float(recoil_cfg["camera_recovery_rate"]) * dt)
            state["cam_recoil_el"] *= decay
            state["cam_recoil_az"] *= decay

        cy = state["yaw"]
        fwd = np.array([math.cos(cy), math.sin(cy), 0.0], dtype=float)
        right = np.array([math.sin(cy), -math.cos(cy), 0.0], dtype=float)
        target_lookat = p + fwd * 0.55 + right * 0.22 + np.array([0.0, 0.0, 0.25], dtype=float)
        if instant:
            state["lookat"] = target_lookat
        else:
            state["lookat"] = 0.78 * state["lookat"] + 0.22 * target_lookat

        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = state["lookat"]
        cam.azimuth = math.degrees(cy) + state["cam_recoil_az"]
        cam.elevation = float(
            np.clip(-15.0 + 0.55 * math.degrees(state["pitch"]) + state["cam_recoil_el"], -35.0, 20.0)
        )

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

            # Snapshot qpos from physics thread into local render_data BEFORE shooting so muzzle pos is exact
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

            events = state["events"]
            state["events"] = []
            mdx, mdy = state["mouse_dx"], state["mouse_dy"]
            state["mouse_dx"] = 0.0
            state["mouse_dy"] = 0.0

            pkt = {
                "move_x": move_x,
                "move_y": move_y,
                "sprint": sprint,
                "turn": turn,
                "pitch_key": pitch_key,
                "mouse_dx": mdx,
                "mouse_dy": mdy,
                "events": events,
            }
            try:
                sock.sendto(json.dumps(pkt).encode("utf-8"), udp_target)
            except OSError:
                pass

            _update_tpv(dt, instant=False)

            fb_w, fb_h = glfw.get_framebuffer_size(window)
            viewport = mujoco.MjrRect(0, 0, fb_w, fb_h)
            mujoco.mjv_updateScene(
                mj_model, render_data, opt, None, cam, mujoco.mjtCatBit.mjCAT_ALL.value, scene
            )
            bullets.render_to_scene(scene, render_data)
            mujoco.mjr_render(viewport, scene, ctx)

            if state["show_hud"]:
                band = getattr(sim_env, "elastic_band", None)
                band_str = "HANGING (press 9)" if (band is not None and band.enable) else "GROUNDED"
                cam_str = "3RD-PERSON" if state["tpv"] else "FREE ORBIT"
                mouse_str = "LOCKED (LMB Shoot | Esc Unlock)" if state["mouse_locked"] else "CLICK or M to lock aim"
                sprint_str = " | SPRINTING" if (sprint and (move_x != 0 or move_y != 0)) else ""
                pol_str = "ACTIVE" if state["policy_started"] else "PRESS ] TO START"
                top_left = (
                    f"GNDM PAINTBALL | {pol_str} | {band_str}{sprint_str}\n"
                    f"M4A1: {state['fire_mode']} (B) | Shots: {bullets.shots_fired} | Hits: {bullets.hits}\n"
                    f"Camera: {cam_str} | Mouse: {mouse_str}"
                )
                bot_left = (
                    "LMB / F: Shoot | B: Auto/Semi | WASD: Move | Shift: Sprint | Mouse: Aim | C/Space: Crouch | K: Kneel\n"
                    "Click/M: Lock Mouse | Esc: Unlock | F11: Fullscreen | V: Camera | 9: Drop | ]: Start | F1: HUD"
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
