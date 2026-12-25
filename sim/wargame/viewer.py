#!/usr/bin/env python3
"""Live top-down wargame viewer & MP4 deliverable recorder with unit-camera insets.

Renders:
  - Left pane (1024 x 864): Top-down procedural theater map (elevation hillshade, river,
    roads, forests, objectives, Blue vs Red humanoid squads, UMBTs, ISR drones with
    sensor footprints, COP contact rings, and live weapon tracers).
  - Right pane (576 x 864):
      1. Real MuJoCo offscreen unit-camera footage strip (UMBT gunner sight + X2 drone
         EO/IR camera gathered from a live MuJoCo micro-engagement bubble).
      2. Blue LLM Commander panel (model, sensor contacts, latest tactical rationale).
      3. Red LLM Commander panel (different model, sensor contacts, latest rationale).
      4. Force strength & objective control bars.

Usage:
  MUJOCO_GL=egl /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python \\
      sim/wargame/viewer.py --out /workspace/.agents/wargame_deliverable.mp4 --seconds 120
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from urllib.parse import parse_qs, urlparse

import mujoco
import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sim.drones import QuadController, add_quadrotor  # noqa: E402
from sim.mbt import MBTController, add_mbt  # noqa: E402
from sim.wargame.engine import UnitKind, WargameConfig, WargameEngine  # noqa: E402
from sim.wargame.llm_commander import LLMCommander  # noqa: E402


class UnitFootageGatherer:
    """Runs a live MuJoCo combined-arms engagement bubble (UMBT + X2 Drone on Ops Compound)
    to gather real physics-rendered unit camera feeds for the wargame viewer/deliverable."""

    def __init__(self, width: int = 174, height: int = 132) -> None:
        self.w = width
        self.h = height
        self.available = False
        scene = REPO_ROOT / "sim/mjcf/scenes/ops_compound.xml"
        if not scene.exists():
            return
        try:
            spec = mujoco.MjSpec.from_file(str(scene))
            add_mbt(spec, "mbt1", pos=(-54.0, 1.5, 0.0))
            add_quadrotor(spec, "uav1", pos=(-24.0, 14.0, 0.15))
            self.m = spec.compile()
            self.d = mujoco.MjData(self.m)
            self.m.vis.global_.offwidth = max(self.m.vis.global_.offwidth, width)
            self.m.vis.global_.offheight = max(self.m.vis.global_.offheight, height)
            self.tank = MBTController(self.m, "mbt1")
            self.uav = QuadController(self.m, "uav1")
            self.uav.orbit((-22.0, 4.0), 16.0, 18.0, omega=0.25)
            self.tank.follow([(-36.0, 1.0), (-22.0, 0.0)], speed=4.2)
            self.tank.aim_at(np.array([0.75, 9.9, 4.4]))
            self.hb = self.m.body("uav1/x2").id
            self.hull = self.m.body("mbt1/hull").id
            self.opt = mujoco.MjvOption()
            self.opt.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = False
            self.renderer = mujoco.Renderer(self.m, height, width)
            self.uav_cam = mujoco.MjvCamera()
            self.uav_cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            self.dt = float(self.m.opt.timestep)
            self.available = True
        except Exception as e:
            print(f"[UnitFootageGatherer] offscreen bubble unavailable: {e}", file=sys.stderr)
            self.available = False

    def step_and_render(self, sim_dt: float = 0.04) -> tuple[Image.Image, Image.Image, Image.Image]:
        if not self.available:
            blank = Image.new("RGB", (self.w, self.h), (18, 24, 30))
            return blank, blank.copy(), blank.copy()
        n = max(1, int(round(sim_dt / self.dt)))
        for _ in range(n):
            self.tank.aim_pod(self.d.xpos[self.hb])
            self.tank.step(self.d)
            self.uav.step(self.d)
            mujoco.mj_step(self.m, self.d)
        self.renderer.update_scene(self.d, "mbt1/cam_gunner", self.opt)
        im_mbt = Image.fromarray(self.renderer.render())
        self.renderer.update_scene(self.d, "mbt1/cam_pod", self.opt)
        im_pod = Image.fromarray(self.renderer.render())
        # Overhead X2 UAV gimbal EO/IR view tracking the UMBT
        p_t = self.d.xpos[self.hull]
        self.uav_cam.lookat[:] = p_t + np.array([0.0, 0.0, 1.2])
        self.uav_cam.distance = 22.0
        self.uav_cam.azimuth = (float(self.d.time) * 14.0) % 360.0
        self.uav_cam.elevation = -42.0
        self.renderer.update_scene(self.d, self.uav_cam, self.opt)
        im_uav = Image.fromarray(self.renderer.render())

        for im, lbl in (
            (im_mbt, "UMBT GUNNER 9°+LRF"),
            (im_pod, "UMBT POD -> UAV"),
            (im_uav, "X2 DRONE EO/IR"),
        ):
            dr = ImageDraw.Draw(im)
            cx, cy = self.w // 2, self.h // 2
            dr.line([(cx - 10, cy), (cx + 10, cy)], fill=(80, 255, 130))
            dr.line([(cx, cy - 10), (cx, cy + 10)], fill=(80, 255, 130))
            dr.rectangle([0, 0, self.w, 15], fill=(10, 14, 18))
            dr.text((4, 2), lbl, fill=(220, 240, 255))
        return im_mbt, im_pod, im_uav


class TopDownRenderer:
    """Renders the procedural theater + live units + dual-LLM command HUD."""

    def __init__(self, engine: WargameEngine, *, map_w: int = 1024, map_h: int = 864, panel_w: int = 576) -> None:
        self.eng = engine
        self.map_w = map_w
        self.map_h = map_h
        self.panel_w = panel_w
        self.W = map_w + panel_w
        self.H = map_h
        self._bg_map = self._bake_terrain_bg()

    def _bake_terrain_bg(self) -> Image.Image:
        H = self.eng.H
        h_min, h_max = float(H.min()), float(H.max())
        hn = (H - h_min) / max(h_max - h_min, 1e-3)
        # Hillshade from NW sun
        gy, gx = np.gradient(H, self.eng.cell)
        shade = np.clip(0.75 + 0.35 * (-gx - gy), 0.35, 1.15)
        r = np.clip((38 + 42 * hn) * shade, 0, 255)
        g = np.clip((52 + 48 * hn) * shade, 0, 255)
        b = np.clip((40 + 30 * hn) * shade, 0, 255)
        # Forest, road, water overlays
        r = np.where(self.eng.forest, r * 0.65, r)
        g = np.where(self.eng.forest, g * 0.92, g)
        b = np.where(self.eng.forest, b * 0.65, b)
        r = np.where(self.eng.road, 118, r)
        g = np.where(self.eng.road, 112, g)
        b = np.where(self.eng.road, 98, b)
        r = np.where(self.eng.water, 28, r)
        g = np.where(self.eng.water, 66, g)
        b = np.where(self.eng.water, 108, b)

        rgb = np.stack([r, g, b], axis=-1).astype(np.uint8)
        # Flip vertically so +Y (north) is up
        rgb = np.flipud(rgb)
        return Image.fromarray(rgb).resize((self.map_w, self.map_h), Image.BILINEAR)

    def _w2px(self, x: float, y: float) -> tuple[int, int]:
        u = (x - self.eng.ox) / (self.eng.nx * self.eng.cell)
        v = 1.0 - (y - self.eng.oy) / (self.eng.ny * self.eng.cell)
        return int(np.clip(u * self.map_w, 0, self.map_w - 1)), int(np.clip(v * self.map_h, 0, self.map_h - 1))

    def _px2w(self, px: float, py: float) -> tuple[float, float]:
        u = float(np.clip(px / self.map_w, 0.0, 1.0))
        v = 1.0 - float(np.clip(py / self.map_h, 0.0, 1.0))
        return self.eng.ox + u * self.eng.nx * self.eng.cell, self.eng.oy + v * self.eng.ny * self.eng.cell

    def pick_nearest_unit(self, px: float, py: float, max_dist_px: float = 24.0) -> int | None:
        if px < 0 or px >= self.map_w or py < 0 or py >= self.map_h:
            return None
        alive = np.flatnonzero(self.eng.alive)
        best_uid, best_d = None, max_dist_px
        for uid in alive.tolist():
            ux, uy = self._w2px(float(self.eng.pos[uid, 0]), float(self.eng.pos[uid, 1]))
            d = math.hypot(ux - px, uy - py)
            if d < best_d:
                best_d, best_uid = d, uid
        return best_uid

    def render_frame(
        self,
        blue_llm: LLMCommander,
        red_llm: LLMCommander,
        unit_cams: tuple[Image.Image, ...] | None = None,
        *,
        selected_uid: int | None = None,
        live_status: str = "",
    ) -> Image.Image:
        canvas = Image.new("RGB", (self.W, self.H), (14, 18, 24))
        canvas.paste(self._bg_map, (0, 0))
        dr = ImageDraw.Draw(canvas)

        # 1. Objectives
        owner_col = {-1: (210, 210, 210), 0: (70, 165, 255), 1: (255, 85, 85)}
        for i in range(self.eng.obj_xy.shape[0]):
            px, py = self._w2px(float(self.eng.obj_xy[i, 0]), float(self.eng.obj_xy[i, 1]))
            col = owner_col[int(self.eng.obj_owner[i])]
            dr.ellipse([px - 9, py - 9, px + 9, py + 9], outline=col, width=2)
            dr.text((px + 11, py - 6), f"O{i}", fill=col)

        # 2. Units (Infantry dots, UMBT squares, Drones + ISR footprint circles)
        px_per_m = self.map_w / (self.eng.nx * self.eng.cell)
        alive = np.flatnonzero(self.eng.alive)
        for uid in alive.tolist():
            px, py = self._w2px(float(self.eng.pos[uid, 0]), float(self.eng.pos[uid, 1]))
            tid = int(self.eng.team[uid])
            knd = int(self.eng.kind[uid])
            col = (80, 185, 255) if tid == 0 else (255, 92, 92)
            if knd == UnitKind.INFANTRY:
                dr.rectangle([px - 2, py - 2, px + 2, py + 2], fill=col)
            elif knd == UnitKind.MBT:
                dr.rectangle([px - 5, py - 5, px + 5, py + 5], fill=col, outline=(255, 255, 255))
            else:
                r_isr = max(8, int(220.0 * px_per_m))
                ring_col = (60, 140, 210) if tid == 0 else (200, 75, 75)
                dr.ellipse([px - r_isr, py - r_isr, px + r_isr, py + r_isr], outline=ring_col, width=1)
                dr.polygon([(px, py - 5), (px - 4, py + 4), (px + 4, py + 4)], fill=(255, 240, 120))

        # 2b. Live weapon tracers (120 mm UMBT rounds = thick gold, infantry rifle fire = thin cyan/orange)
        for sx0, sy0, ex1, ey1, tid, knd in self.eng.last_tracers:
            p0 = self._w2px(sx0, sy0)
            p1 = self._w2px(ex1, ey1)
            if knd == UnitKind.MBT:
                dr.line([p0, p1], fill=(255, 225, 80), width=2)
            else:
                col_t = (130, 230, 255) if tid == 0 else (255, 160, 110)
                dr.line([p0, p1], fill=col_t, width=1)

        # Highlight clicked/spectated unit on the map
        if selected_uid is not None and 0 <= selected_uid < self.eng.n_units and self.eng.alive[selected_uid]:
            spx, spy = self._w2px(float(self.eng.pos[selected_uid, 0]), float(self.eng.pos[selected_uid, 1]))
            dr.ellipse([spx - 11, spy - 11, spx + 11, spy + 11], outline=(255, 240, 80), width=2)
            kname = ("INF", "UMBT", "UAV")[int(self.eng.kind[selected_uid])]
            tname = "BLUE" if int(self.eng.team[selected_uid]) == 0 else "RED"
            hp = float(self.eng.hp[selected_uid])
            dr.text((spx + 13, spy - 7), f"{tname} {kname}#{selected_uid} HP:{hp:.0f}", fill=(255, 245, 130))

        # Top-left map header
        dr.rectangle([0, 0, self.map_w, 28], fill=(10, 14, 20))
        hdr = (
            f"GNDM COMBINED-ARMS WARGAME   t={self.eng.t:5.1f}s   "
            f"Theater {self.eng.layout.cfg.size[0]:.0f}x{self.eng.layout.cfg.size[1]:.0f} m   "
            f"Units: {int(np.sum(self.eng.alive))}/{self.eng.n_units}"
        )
        if live_status:
            hdr += f"   |   {live_status}"
        dr.text((12, 7), hdr, fill=(230, 245, 255))

        # 3. Right HUD panel
        x0 = self.map_w + 16
        y = 14
        dr.text((x0, y), "LIVE UNIT SENSOR FEEDS (MuJoCo Physics Bubble)", fill=(160, 215, 255))
        y += 22
        if unit_cams is not None:
            gap = 10
            cx_cam = x0
            for im_c in unit_cams:
                canvas.paste(im_c, (cx_cam, y))
                dr.rectangle([cx_cam - 1, y - 1, cx_cam + im_c.width, y + im_c.height], outline=(90, 130, 160))
                cx_cam += im_c.width + gap
            y += unit_cams[0].height + 16

        # Force strength summary
        def _side_str(tid: int) -> str:
            m = self.eng.alive & (self.eng.team == tid)
            return (f"INF {int(np.sum(m & (self.eng.kind == 0)))}  |  "
                    f"UMBT {int(np.sum(m & (self.eng.kind == 1)))}  |  "
                    f"UAV {int(np.sum(m & (self.eng.kind == 2)))}  |  "
                    f"OBJ {int(np.sum(self.eng.obj_owner == tid))}")

        dr.rectangle([x0, y, self.W - 16, y + 62], fill=(22, 28, 38), outline=(65, 85, 105))
        dr.text((x0 + 10, y + 8),  f"BLUE TKT {self.eng.tickets[0]:4d} | {_side_str(0)} | RSP {self.eng.respawns[0]}", fill=(95, 190, 255))
        dr.text((x0 + 10, y + 34), f"RED  TKT {self.eng.tickets[1]:4d} | {_side_str(1)} | RSP {self.eng.respawns[1]}", fill=(255, 110, 110))
        y += 78

        # Dual-LLM Commander decision boxes
        for title, llm, accent in (
            ("BLUE COMMANDER (Sensor COP -> LLM)", blue_llm, (80, 185, 255)),
            ("RED COMMANDER (Sensor COP -> LLM)", red_llm, (255, 95, 95)),
        ):
            dr.rectangle([x0, y, self.W - 16, y + 235], fill=(20, 25, 34), outline=accent)
            dr.text((x0 + 10, y + 8), f"{title}", fill=accent)
            dr.text((x0 + 10, y + 26), f"Model: {llm.label}", fill=(200, 215, 230))
            if llm.history:
                rec = llm.history[-1]
                dr.text((x0 + 10, y + 46), f"t={rec.t:5.1f}s  |  COP contacts: {rec.cop_contacts}  |  Orders: {rec.n_orders}", fill=(175, 225, 190))
                # Wrap rationale text cleanly
                words = rec.rationale.split()
                lines, cur = [], ""
                for w in words:
                    if len(cur) + len(w) + 1 > 64:
                        lines.append(cur)
                        cur = w
                    else:
                        cur = (cur + " " + w).strip()
                if cur:
                    lines.append(cur)
                ly = y + 72
                for ln in lines[:7]:
                    dr.text((x0 + 10, ly), ln, fill=(235, 240, 245))
                    ly += 19
            y += 250

        return canvas


class AsyncCommanderRunner:
    """Runs an LLMCommander on a background thread so Gemini API calls never stall the 30 fps live loop."""

    def __init__(self, commander: LLMCommander) -> None:
        self.commander = commander
        self._lock = threading.Lock()
        self._busy = False
        self._pending_orders: list | None = None

    @property
    def busy(self) -> bool:
        with self._lock:
            return self._busy

    def trigger(self, engine: WargameEngine) -> bool:
        with self._lock:
            if self._busy:
                return False
            self._busy = True

        def _worker() -> None:
            try:
                orders = self.commander.decide(engine)
            except Exception as exc:
                print(f"[AsyncCommander {self.commander.label}] error: {exc}", file=sys.stderr)
                orders = []
            with self._lock:
                self._pending_orders = orders
                self._busy = False

        threading.Thread(target=_worker, daemon=True).start()
        return True

    def pop_orders(self) -> list | None:
        with self._lock:
            out = self._pending_orders
            self._pending_orders = None
            return out


def run_live_viewer(args: argparse.Namespace) -> int:
    """Interactive real-time hybrid 100v100 + UMBTs + Drones window (OpenCV Qt5 + MuJoCo EGL, zero GL conflict)."""
    import cv2

    cfg = WargameConfig(
        seed=args.seed,
        infantry_per_side=args.infantry,
        mbt_per_side=args.mbt,
        drones_per_side=args.drones,
        dt=0.10,
        max_steps=36000,
        respawn_enabled=True,
        starting_tickets=2500,
    )
    eng = WargameEngine(cfg)
    blue = LLMCommander(0, provider=args.blue_provider, model=args.blue_model)
    red = LLMCommander(1, provider=args.red_provider, model=args.red_model)
    blue_async = AsyncCommanderRunner(blue)
    red_async = AsyncCommanderRunner(red)
    renderer = TopDownRenderer(eng)
    unit_cams = None if args.no_unit_cams else UnitFootageGatherer()

    win_name = "GNDM Real-Time 100v100 Hybrid Wargame (Gemini vs Gemini)"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, renderer.W, renderer.H)

    state = {
        "paused": False,
        "speed": 1.0,
        "selected_uid": None,
        "force_replan": True,
        "reset_seed": None,
    }

    def _on_mouse(event, x, y, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN:
            state["selected_uid"] = renderer.pick_nearest_unit(float(x), float(y))

    cv2.setMouseCallback(win_name, _on_mouse)

    last_plan_t = -999.0
    last_wall = time.perf_counter()
    sim_accum = 0.0
    fps_ema = 30.0

    print(
        f"[Wargame LIVE] {args.infantry}v{args.infantry} INF + {args.mbt}v{args.mbt} UMBT + {args.drones}v{args.drones} UAV\n"
        f"  Blue: {blue.label} | Red: {red.label}\n"
        f"  Controls: LMB=select unit | Space=pause | [/]=speed | G=replan LLM | R=new terrain | Esc/Q=quit",
        flush=True,
    )

    while True:
        now = time.perf_counter()
        wall_dt = min(now - last_wall, 0.1)
        last_wall = now
        fps_ema = 0.9 * fps_ema + 0.1 / max(wall_dt, 1e-4)

        if state["reset_seed"] is not None:
            cfg = WargameConfig(
                seed=int(state["reset_seed"]),
                infantry_per_side=args.infantry,
                mbt_per_side=args.mbt,
                drones_per_side=args.drones,
                dt=0.10,
                max_steps=1000000,
            )
            eng = WargameEngine(cfg)
            renderer = TopDownRenderer(eng)
            state["selected_uid"] = None
            state["reset_seed"] = None
            state["force_replan"] = True
            last_plan_t = -999.0

        # Apply completed async LLM orders without stalling the frame
        for runner in (blue_async, red_async):
            orders = runner.pop_orders()
            if orders:
                eng.apply_orders(orders)

        if state["force_replan"] or (eng.t - last_plan_t >= args.llm_interval):
            b_ok = blue_async.trigger(eng)
            r_ok = red_async.trigger(eng)
            if b_ok or r_ok:
                last_plan_t = eng.t
                state["force_replan"] = False

        if not state["paused"]:
            sim_accum += wall_dt * state["speed"]
            steps = 0
            while sim_accum >= cfg.dt and steps < 6:
                eng.step()
                sim_accum -= cfg.dt
                steps += 1
            cams = unit_cams.step_and_render(min(0.04, wall_dt * state["speed"])) if unit_cams is not None else None
        else:
            cams = unit_cams.step_and_render(0.0) if unit_cams is not None else None

        llm_tag = "LLM:THINKING" if (blue_async.busy or red_async.busy) else "LLM:READY"
        spd_lbl = "PAUSED" if state["paused"] else f"{state['speed']:g}x"
        live_status = f"{spd_lbl}  {fps_ema:4.1f} fps  {llm_tag}  [Space/[/]/G/R/Click]"
        frame = renderer.render_frame(
            blue,
            red,
            cams,
            selected_uid=state["selected_uid"],
            live_status=live_status,
        )
        bgr = cv2.cvtColor(np.asarray(frame, dtype=np.uint8), cv2.COLOR_RGB2BGR)
        cv2.imshow(win_name, bgr)

        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q"), ord("Q")):
            break
        elif key == ord(" "):
            state["paused"] = not state["paused"]
        elif key == ord("["):
            state["speed"] = max(0.25, state["speed"] * 0.5)
        elif key == ord("]"):
            state["speed"] = min(8.0, state["speed"] * 2.0)
        elif key in (ord("g"), ord("G")):
            state["force_replan"] = True
        elif key in (ord("r"), ord("R")):
            state["reset_seed"] = cfg.seed + 1
        try:
            if cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
                break
        except Exception:
            break

    cv2.destroyAllWindows()
    return 0


def run_stream_viewer(args: argparse.Namespace) -> int:
    """Headless EGL live HTTP/MJPEG streaming server for watching H100 wargame footage in a laptop browser."""
    os.environ.setdefault("MUJOCO_GL", "egl")

    cfg = WargameConfig(
        seed=args.seed,
        infantry_per_side=args.infantry,
        mbt_per_side=args.mbt,
        drones_per_side=args.drones,
        dt=0.10,
        max_steps=int(round(args.match_seconds / 0.10)),
        respawn_enabled=True,
        starting_tickets=args.tickets,
    )
    eng = WargameEngine(cfg)
    blue = LLMCommander(0, provider=args.blue_provider, model=args.blue_model)
    red = LLMCommander(1, provider=args.red_provider, model=args.red_model)
    blue_async = AsyncCommanderRunner(blue)
    red_async = AsyncCommanderRunner(red)
    renderer = TopDownRenderer(eng)
    unit_cams = None if args.no_unit_cams else UnitFootageGatherer()

    state: dict[str, Any] = {
        "paused": False,
        "speed": 1.0,
        "selected_uid": None,
        "force_replan": True,
        "reset_seed": None,
        "latest_jpg": b"",
        "frame_seq": 0,
    }
    state_lock = threading.Lock()
    frame_cond = threading.Condition(state_lock)
    stop_ev = threading.Event()

    HTML_PAGE = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>GNDM H100 Live Wargame Stream</title>
<style>
  body {{ margin:0; background:#0b0f14; color:#e6eef8; font-family:system-ui,sans-serif; text-align:center; }}
  .bar {{ padding:8px 14px; background:#141b24; display:flex; gap:10px; align-items:center; justify-content:center; border-bottom:1px solid #263344; }}
  button {{ background:#1f2c3d; color:#e6eef8; border:1px solid #3c536e; padding:6px 12px; border-radius:6px; cursor:pointer; font-weight:600; }}
  button:hover {{ background:#2b3e57; }}
  img {{ max-width:99vw; max-height:calc(100vh - 54px); margin-top:4px; cursor:crosshair; border:1px solid #243140; }}
</style></head><body>
<div class="bar">
  <b>GNDM 100v100 Live Stream ({args.blue_provider}:{args.blue_model} vs {args.red_provider}:{args.red_model})</b>
  <button onclick="fetch('/api/pause')">Pause / Resume</button>
  <button onclick="fetch('/api/speed?mult=0.5')">Slower</button>
  <button onclick="fetch('/api/speed?mult=2.0')">Faster</button>
  <button onclick="fetch('/api/replan')">Replan LLM</button>
  <button onclick="fetch('/api/reset')">New Map Seed</button>
</div>
<img id="feed" src="/stream.mjpg" onclick="pickUnit(event)">
<script>
function pickUnit(e) {{
  const img = e.target, r = img.getBoundingClientRect();
  const x = Math.round((e.clientX - r.left) * ({renderer.W} / r.width));
  const y = Math.round((e.clientY - r.top) * ({renderer.H} / r.height));
  fetch('/api/click?x=' + x + '&y=' + y);
}}
</script></body></html>""".encode("utf-8")

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *a: Any) -> None:
            return

        def do_GET(self) -> None:
            u = urlparse(self.path)
            qs = parse_qs(u.query)
            if u.path in ("/", "/index.html"):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(HTML_PAGE)))
                self.end_headers()
                self.wfile.write(HTML_PAGE)
            elif u.path == "/stream.mjpg":
                self.send_response(200)
                self.send_header("Age", "0")
                self.send_header("Cache-Control", "no-cache, private")
                self.send_header("Pragma", "no-cache")
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=FRAME")
                self.end_headers()
                last_seq = -1
                try:
                    while not stop_ev.is_set():
                        with frame_cond:
                            frame_cond.wait_for(lambda: state["frame_seq"] != last_seq or stop_ev.is_set(), timeout=1.0)
                            jpg = state["latest_jpg"]
                            last_seq = state["frame_seq"]
                        if not jpg:
                            continue
                        self.wfile.write(b"--FRAME\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpg)).encode() + b"\r\n\r\n")
                        self.wfile.write(jpg)
                        self.wfile.write(b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    return
            elif u.path.startswith("/api/"):
                with state_lock:
                    if u.path == "/api/pause":
                        state["paused"] = not state["paused"]
                    elif u.path == "/api/speed":
                        mult = float(qs.get("mult", ["1.0"])[0])
                        state["speed"] = float(np.clip(state["speed"] * mult, 0.25, 8.0))
                    elif u.path == "/api/replan":
                        state["force_replan"] = True
                    elif u.path == "/api/reset":
                        state["reset_seed"] = cfg.seed + 1
                    elif u.path == "/api/click":
                        px = float(qs.get("x", ["-1"])[0])
                        py = float(qs.get("y", ["-1"])[0])
                        state["selected_uid"] = renderer.pick_nearest_unit(px, py)
                self.send_response(204)
                self.end_headers()
            else:
                self.send_response(404)
                self.end_headers()

    srv = ThreadingHTTPServer(("0.0.0.0", int(args.stream_port)), _Handler)
    srv_thread = threading.Thread(target=srv.serve_forever, daemon=True)
    srv_thread.start()

    print(
        f"[Wargame STREAM] Live MJPEG server listening on http://0.0.0.0:{args.stream_port}\n"
        f"  Units: {args.infantry}v{args.infantry} INF + {args.mbt}v{args.mbt} UMBT + {args.drones}v{args.drones} UAV (respawn ON, {args.match_seconds/60:.0f}m)\n"
        f"  Blue : {blue.label} | Red: {red.label}\n"
        f"  From laptop: open http://localhost:{args.stream_port} via SSH tunnel (-L {args.stream_port}:localhost:{args.stream_port})",
        flush=True,
    )

    last_plan_t = -999.0
    last_wall = time.perf_counter()
    sim_accum = 0.0
    fps_ema = 20.0
    target_dt = 1.0 / max(args.fps, 1)

    try:
        while True:
            t_loop = time.perf_counter()
            wall_dt = min(t_loop - last_wall, 0.15)
            last_wall = t_loop
            fps_ema = 0.9 * fps_ema + 0.1 / max(wall_dt, 1e-4)

            with state_lock:
                reset_s = state["reset_seed"]
                paused = bool(state["paused"])
                speed = float(state["speed"])
                sel_uid = state["selected_uid"]
                force_rp = bool(state["force_replan"])
                if reset_s is not None:
                    state["reset_seed"] = None
                    state["selected_uid"] = None
                    state["force_replan"] = True

            if reset_s is not None:
                cfg = WargameConfig(
                    seed=int(reset_s),
                    infantry_per_side=args.infantry,
                    mbt_per_side=args.mbt,
                    drones_per_side=args.drones,
                    dt=0.10,
                    max_steps=int(round(args.match_seconds / 0.10)),
                    respawn_enabled=True,
                    starting_tickets=args.tickets,
                )
                eng = WargameEngine(cfg)
                renderer = TopDownRenderer(eng)
                last_plan_t = -999.0
                sel_uid = None

            for runner in (blue_async, red_async):
                orders = runner.pop_orders()
                if orders:
                    eng.apply_orders(orders)

            if force_rp or (eng.t - last_plan_t >= args.llm_interval):
                b_ok = blue_async.trigger(eng)
                r_ok = red_async.trigger(eng)
                if b_ok or r_ok:
                    last_plan_t = eng.t
                    with state_lock:
                        state["force_replan"] = False

            if not paused:
                sim_accum += wall_dt * speed
                steps = 0
                while sim_accum >= cfg.dt and steps < 6:
                    eng.step()
                    sim_accum -= cfg.dt
                    steps += 1
                cams = unit_cams.step_and_render(min(0.04, wall_dt * speed)) if unit_cams is not None else None
            else:
                cams = unit_cams.step_and_render(0.0) if unit_cams is not None else None

            llm_tag = "LLM:THINKING" if (blue_async.busy or red_async.busy) else "LLM:READY"
            spd_lbl = "PAUSED" if paused else f"{speed:g}x"
            live_status = f"STREAM {spd_lbl}  {fps_ema:4.1f} fps  {llm_tag}"
            frame = renderer.render_frame(blue, red, cams, selected_uid=sel_uid, live_status=live_status)

            buf = io.BytesIO()
            frame.save(buf, format="JPEG", quality=82)
            with frame_cond:
                state["latest_jpg"] = buf.getvalue()
                state["frame_seq"] += 1
                frame_cond.notify_all()

            sleep_s = target_dt - (time.perf_counter() - t_loop)
            if sleep_s > 0:
                time.sleep(sleep_s)
    except KeyboardInterrupt:
        pass
    finally:
        stop_ev.set()
        with frame_cond:
            frame_cond.notify_all()
        srv.shutdown()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--live", action="store_true", help="Launch real-time interactive window instead of MP4 recording")
    ap.add_argument("--stream-port", type=int, default=0, help="Serve live headless MJPEG/HTTP stream on this port (for H100 -> laptop browser)")
    ap.add_argument("--match-seconds", type=float, default=3600.0, help="Match duration for live/stream Conquest mode (default 3600 = 1 hour)")
    ap.add_argument("--tickets", type=int, default=2500, help="Starting Conquest tickets per side")
    ap.add_argument("--out", type=Path, default=Path("/workspace/.agents/wargame_deliverable.mp4"))
    ap.add_argument("--seconds", type=float, default=120.0, help="Simulated wargame seconds (MP4 mode)")
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--infantry", type=int, default=100)
    ap.add_argument("--mbt", type=int, default=8)
    ap.add_argument("--drones", type=int, default=6)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--llm-interval", type=float, default=5.0, help="Sim seconds between async LLM commander decisions")
    ap.add_argument("--blue-provider", default="offline_aggressive")
    ap.add_argument("--blue-model", default="gemini-2.5-flash")
    ap.add_argument("--red-provider", default="offline_defensive")
    ap.add_argument("--red-model", default="gemini-2.5-flash")
    ap.add_argument("--no-unit-cams", action="store_true")
    args = ap.parse_args()

    if args.stream_port > 0:
        return run_stream_viewer(args)
    if args.live:
        return run_live_viewer(args)

    cfg = WargameConfig(
        seed=args.seed,
        infantry_per_side=args.infantry,
        mbt_per_side=args.mbt,
        drones_per_side=args.drones,
        dt=0.25,
        max_steps=int(round(args.seconds / 0.25)),
    )
    eng = WargameEngine(cfg)
    blue = LLMCommander(0, provider=args.blue_provider, model=args.blue_model)
    red = LLMCommander(1, provider=args.red_provider, model=args.red_model)
    renderer = TopDownRenderer(eng)
    unit_cams = None if args.no_unit_cams else UnitFootageGatherer()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    ff = subprocess.Popen(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{renderer.W}x{renderer.H}", "-r", str(args.fps),
            "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
            str(args.out),
        ],
        stdin=subprocess.PIPE,
    )

    t0 = time.perf_counter()
    n_steps = cfg.max_steps
    for k in range(n_steps):
        if k % 24 == 0:
            eng.apply_orders(blue.decide(eng))
            eng.apply_orders(red.decide(eng))
        eng.step()
        # Render every 2 steps (0.5 s sim -> 10x playback at 20 fps = 12 s crisp deliverable)
        if k % 2 == 0:
            cams = unit_cams.step_and_render(0.05) if unit_cams is not None else None
            frame = renderer.render_frame(blue, red, cams)
            assert ff.stdin is not None
            ff.stdin.write(frame.tobytes())

    assert ff.stdin is not None
    ff.stdin.close()
    ff.wait()
    wall = time.perf_counter() - t0
    summary = {
        "out_mp4": str(args.out),
        "sim_seconds": eng.t,
        "wall_seconds": round(wall, 2),
        "blue_llm": blue.label,
        "red_llm": red.label,
        "blue_decisions": len(blue.history),
        "red_decisions": len(red.history),
        "objectives_held": {
            "blue": int(np.sum(eng.obj_owner == 0)),
            "red": int(np.sum(eng.obj_owner == 1)),
            "neutral": int(np.sum(eng.obj_owner == -1)),
        },
        "shots_fired": {"blue": eng.shots_fired[0], "red": eng.shots_fired[1]},
        "hits_scored": {"blue": eng.hits_scored[0], "red": eng.hits_scored[1]},
        "unit_cams_rendered": bool(unit_cams is not None and unit_cams.available),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
