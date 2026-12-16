#!/usr/bin/env python3
"""Headless (EGL) GIF capture of the General Soldier Policy process + keyframe PNG extraction.

Every frame is rendered with `mujoco.Renderer` from the *live* physics state of a real rollout:
nothing is staged, teleported or re-posed, and this script never writes `qpos`, `qvel`,
`qfrc_applied` or `xfrc_applied`. Overlays (stage, robot<->door contact force, door angle,
shots/hits) are computed from the same `MjData` with `mj_contactForce` / joint positions, and the
contact-force arrows are *visual-only* scene geoms (they are not part of the physics model).

Outputs (default `docs/assets/gifs/`):
    obstacle_course_full.gif   one full autonomous `run_soldier_course` rollout, tracking camera
    hand_door_push.gif         close-up of the same rollout: left palm pushes `door_hand_01` open
    foot_door_kick.gif         close-up of the same rollout: right foot breaches `door_kick_01`
    combat_operations.gif      close-ups of the same rollout: start + finish target engagements
    training_progression.gif   KICK-skill training progression: intermediate RSL-RL checkpoints
                               (converted by `training/scripts/export_kick_progression_onnx.py`)
                               rolled out in the MuJoCo deployment stack in front of the kick door,
                               next to the real per-iteration training curves
                               (`training/logs/soldier_kick_progression.csv`)
    keyframes/*.png            contact / stage keyframes for visual verification
    capture_manifest.json      provenance: rollout exit code, telemetry, per-GIF frame stats

Each simulation runs in its own subprocess, strictly sequentially (the GR00T sim's DDS channels
cross-talk when two simulations share a container).

Usage (inside `gndm-dev`, `.venv_sim`):
    MUJOCO_GL=egl python sim/runners/capture_gifs.py                  # everything
    MUJOCO_GL=egl python sim/runners/capture_gifs.py --only course    # the 4 course GIFs
    MUJOCO_GL=egl python sim/runners/capture_gifs.py --only training_progression
"""

from __future__ import annotations

import argparse
from collections import deque
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_OUT_DIR = REPO_ROOT / "docs" / "assets" / "gifs"
DEFAULT_POLICY_CONFIG = REPO_ROOT / "sim" / "configs" / "gndm_unified_policy_config.yaml"
# Tracked copy of the per-iteration kick training metrics (`just export-soldier-kick` writes
# training/logs/soldier_kick_progression_<run>.csv, which is git-ignored; copy/merge it here to refresh)
PROGRESSION_CSV = REPO_ROOT / "docs" / "assets" / "gifs" / "data" / "soldier_kick_progression.csv"
PROGRESSION_ONNX_DIR = REPO_ROOT / "training" / "logs" / "rsl_rl" / "gndm_g1_soldier_kick" / "progression_onnx"
DEFAULT_PROGRESSION_ITERS = (0, 100, 200, 1700, 2899)
STAGE1_LAST_ITER = 1700  # stage 1 (GNDM-Soldier-Kick-G1-v0) -> stage 2 robust fine-tune boundary

# Keyframe PNGs kept in the repo (all keyframe metadata still goes into capture_manifest.json)
KEEP_KEYFRAME_PNGS = {
    "hand_01_first_contact", "hand_02_peak_contact", "hand_03_door_open",
    "kick_02_peak_contact", "kick_03_door_open",
    "combat_start_tracer", "combat_finish_end",
    "progression_iter_0000_peak", "progression_iter_0200_peak", "progression_iter_1700_peak",
    "progression_iter_2899_peak",
}
GIF_NAMES = (
    "training_progression.gif",
    "obstacle_course_full.gif",
    "hand_door_push.gif",
    "foot_door_kick.gif",
    "combat_operations.gif",
)

FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)


# ----------------------------------------------------------------------------------------------
# Small utilities
# ----------------------------------------------------------------------------------------------
def _font(size: int):
    from PIL import ImageFont

    for p in FONT_CANDIDATES:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    try:
        import matplotlib

        return ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"), size)
    except Exception:
        return ImageFont.load_default()


def free_camera(lookat, *, pos=None, azimuth=None, elevation=None, distance=None):
    """Build an `MjvCamera` from either an explicit eye position or (azimuth, elevation, distance)."""
    import mujoco

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    la = np.asarray(lookat, dtype=np.float64)
    if pos is not None:
        v = la - np.asarray(pos, dtype=np.float64)  # viewing direction
        distance = float(np.linalg.norm(v))
        azimuth = math.degrees(math.atan2(v[1], v[0]))
        elevation = math.degrees(math.asin(v[2] / max(distance, 1e-9)))
    cam.lookat[:] = la
    cam.azimuth = float(azimuth)
    cam.elevation = float(elevation)
    cam.distance = float(distance)
    return cam


def encode_gif(frames: list[np.ndarray], out_path: Path, *, frame_ms: int) -> dict[str, Any]:
    """Encode RGB frames to an animated GIF (ffmpeg palettegen/paletteuse if present, else PIL)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not frames:
        raise ValueError(f"no frames for {out_path.name}")
    h, w = frames[0].shape[:2]
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        fps = 1000.0 / float(frame_ms)
        cmd = [
            ffmpeg, "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", f"{fps:.6f}", "-i", "-",
            "-filter_complex",
            "[0:v]split[a][b];[a]palettegen=max_colors=256:stats_mode=full[p];"
            "[b][p]paletteuse=dither=none:diff_mode=rectangle",
            "-loop", "0", str(out_path),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        assert proc.stdin is not None
        for f in frames:
            proc.stdin.write(np.ascontiguousarray(f, dtype=np.uint8).tobytes())
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError(f"ffmpeg failed encoding {out_path}")
    else:  # pragma: no cover - ffmpeg is present in gndm-dev
        from PIL import Image

        imgs = [Image.fromarray(f).quantize(colors=256, method=Image.Quantize.MEDIANCUT) for f in frames]
        imgs[0].save(out_path, save_all=True, append_images=imgs[1:], duration=frame_ms, loop=0, optimize=True)
    return {"file": out_path.name, "frames": len(frames), "width": int(w), "height": int(h),
            "frame_ms": int(frame_ms), "bytes": out_path.stat().st_size}


def save_png(frame: np.ndarray, path: Path) -> str:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(frame).save(path, optimize=True)
    return str(path.relative_to(REPO_ROOT)) if path.is_relative_to(REPO_ROOT) else str(path)


def draw_overlay(frame: np.ndarray, title: str, lines: list[str], *, footer: str | None = None,
                 badge: str | None = None, badge_rgb=(200, 40, 30)) -> np.ndarray:
    """Draw a translucent HUD (title + telemetry lines) onto an RGB frame."""
    from PIL import Image, ImageDraw

    img = Image.fromarray(frame).convert("RGBA")
    hud = Image.new("RGBA", img.size, (0, 0, 0, 0))
    dr = ImageDraw.Draw(hud)
    W, H = img.size
    fs = max(11, int(H * 0.036))
    f_title, f_txt = _font(int(fs * 1.12)), _font(fs)
    pad = int(fs * 0.45)
    line_h = int(fs * 1.28)
    box_h = pad * 2 + int(fs * 1.35) + line_h * len(lines)
    box_w = int(W * 0.58)
    dr.rectangle([0, 0, box_w, box_h], fill=(10, 12, 16, 165))
    dr.text((pad, pad), title, font=f_title, fill=(255, 214, 90, 255))
    y = pad + int(fs * 1.35)
    for ln in lines:
        dr.text((pad, y), ln, font=f_txt, fill=(235, 240, 245, 255))
        y += line_h
    if footer:
        fh = line_h + pad
        dr.rectangle([0, H - fh, W, H], fill=(10, 12, 16, 150))
        dr.text((pad, H - fh + pad // 2), footer, font=_font(int(fs * 0.85)), fill=(190, 205, 215, 255))
    if badge:
        tw = dr.textlength(badge, font=f_title)
        x0 = W - int(tw) - 3 * pad
        dr.rectangle([x0, pad, W - pad, pad + int(fs * 1.6)], fill=(*badge_rgb, 210))
        dr.text((x0 + pad, pad + int(fs * 0.2)), badge, font=f_title, fill=(255, 255, 255, 255))
    return np.asarray(Image.alpha_composite(img, hud).convert("RGB"))


# ----------------------------------------------------------------------------------------------
# Physics-derived visualisation helpers (read-only on MjData)
# ----------------------------------------------------------------------------------------------
class ContactProbe:
    """Read-only robot<->door / robot<->crate contact force extraction from `MjData.contact`."""

    def __init__(self, tel) -> None:
        self.tel = tel
        self.door_geoms = {name: set(st.geom_ids) for name, st in tel.doors.items()}
        self.crate_geoms: set[int] = set()
        for st in tel.crates.values():
            self.crate_geoms |= set(st.geom_ids)
        self.hand = set(tel.hand_geom_ids)
        self.foot = set(tel.foot_geom_ids)
        self.robot_limb = set(tel.upper_limb_geom_ids) | set(tel.lower_limb_geom_ids) | self.hand | self.foot
        self._f6 = np.zeros(6)

    def contacts(self, m, d, *, obj_geoms: set[int], limb_geoms: set[int]) -> list[tuple[np.ndarray, np.ndarray, float]]:
        """List of (world point, world force vector on the object, |F| N) for limb<->object contacts."""
        import mujoco

        out = []
        for i in range(int(d.ncon)):
            c = d.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            if g1 in obj_geoms and g2 in limb_geoms:
                sign = -1.0  # contact frame normal points geom1 -> geom2; force on geom1 (object) is -f
            elif g2 in obj_geoms and g1 in limb_geoms:
                sign = 1.0
            else:
                continue
            mujoco.mj_contactForce(m, d, i, self._f6)
            fr = np.asarray(c.frame, dtype=np.float64).reshape(3, 3)  # rows = contact axes in world
            f_world = sign * (fr.T @ self._f6[:3])
            out.append((np.asarray(c.pos, dtype=np.float64).copy(), f_world, float(np.linalg.norm(self._f6[:3]))))
        return out


def add_force_arrows(scene, contacts, *, rgba, scale_m_per_n: float = 0.0025, max_len: float = 0.35) -> None:
    """Visual-only arrows at genuine contact points (length proportional to |F|)."""
    import mujoco

    for pos, f, fn in contacts:
        if fn < 1.0 or scene.ngeom + 2 >= scene.maxgeom:
            continue
        L = min(max_len, 0.06 + scale_m_per_n * fn)
        u = f / max(np.linalg.norm(f), 1e-9)
        g = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_ARROW.value, np.zeros(3), np.zeros(3), np.eye(3).ravel(),
                            np.asarray(rgba, dtype=np.float32))
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW.value, 0.018, pos - u * L, pos)
        g.emission = 0.6
        scene.ngeom += 1
        s = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(s, mujoco.mjtGeom.mjGEOM_SPHERE.value, np.array([0.028, 0, 0]), pos, np.eye(3).ravel(),
                            np.asarray(rgba, dtype=np.float32))
        s.emission = 0.8
        scene.ngeom += 1


class SceneRenderer:
    def __init__(self, model, width: int, height: int, bullets=None) -> None:
        import mujoco

        self.renderer = mujoco.Renderer(model, height=height, width=width)
        self.opt = mujoco.MjvOption()
        self.bullets = bullets
        self.width, self.height = width, height

    def render(self, data, cam, *, arrows: list[tuple[list, tuple]] | None = None) -> np.ndarray:
        self.renderer.update_scene(data, camera=cam, scene_option=self.opt)
        scn = self.renderer.scene
        if self.bullets is not None:
            self.bullets.render_to_scene(scn, data)
        for contacts, rgba in (arrows or []):
            add_force_arrows(scn, contacts, rgba=rgba)
        return self.renderer.render().copy()

    def close(self) -> None:
        self.renderer.close()


# ----------------------------------------------------------------------------------------------
# Job 1: full autonomous course rollout -> 4 GIFs
# ----------------------------------------------------------------------------------------------
STAGE_LABELS = {
    "SETTLE": "settle",
    "ENGAGE_START_TARGETS": "combat: engage start targets",
    "ADVANCE_TO_HAND_DOOR": "advance to hand door",
    "BREACH_HAND_DOOR": "breach: one-hand PHYSICAL door push",
    "ADVANCE_TO_OBSTACLES": "advance to obstacles",
    "SLING_RIFLE": "sling rifle (COMBAT -> GENERAL)",
    "HURDLE": "hurdle",
    "CRATE_APPROACH": "crate approach",
    "CRATE_FACE": "crate: square up",
    "CRATE_PUSH": "crate: two-hand PHYSICAL shove",
    "CRATE_CLEAR": "crate cleared",
    "SLING_FOR_CLIMB": "prepare climb",
    "CLIMB_CRATES": "climb 2-tier crates",
    "KICK_ALIGN": "align for kick breach",
    "KICK_SETTLE": "kick: settle stance",
    "KICK": "breach: PHYSICAL right-foot kick",
    "ENTER_KICK_DOOR": "enter breached door",
    "ASCEND_TO_FINISH": "ascend ramp to finish deck",
    "DRAW_RIFLE": "draw rifle (GENERAL -> COMBAT)",
    "ENGAGE_FINISH_TARGETS": "combat: engage finish targets",
    "COURSE_COMPLETE": "COURSE COMPLETE",
}


class CourseCapture:
    """`run_course(step_callback=...)` hook that renders the live rollout into 4 clips."""

    def __init__(self, out_dir: Path, kf_dir: Path, *, course_w: int, course_h: int, close_w: int, close_h: int,
                 course_stride: int, combat_stride: int) -> None:
        self.out_dir, self.kf_dir = out_dir, kf_dir
        self.cw, self.ch, self.zw, self.zh = course_w, course_h, close_w, close_h
        self.course_stride, self.combat_stride = course_stride, combat_stride
        self.ready = False
        self.clips: dict[str, list[np.ndarray]] = {k: [] for k in ("course", "hand", "kick", "combat")}
        self.keyframes: dict[str, dict[str, Any]] = {}
        self.stage_first_frame: dict[str, int] = {}
        self.cam_lookat: np.ndarray | None = None
        self.prev_stage = None
        self.stage_t0 = 0.0
        self.combat_segments: list[str] = []
        self.stage_times: list[tuple[str, float]] = []
        # per-GIF-frame physics series (t, robot<->door |F| N, door angle deg) for the manifest
        self.series: dict[str, list[tuple[float, float, float]]] = {"hand": [], "kick": []}

    # lazy init (needs the live model)
    def _init(self, ctx) -> None:
        import mujoco

        m = ctx["sim_env"].mj_model
        self.m = m
        self.dt = float(m.opt.timestep)
        self.tel = ctx["telemetry"]
        self.probe = ContactProbe(self.tel)
        self.bullets = ctx["bullets"]
        self.r_course = SceneRenderer(m, self.cw, self.ch, self.bullets)
        self.r_close = SceneRenderer(m, self.zw, self.zh, self.bullets)
        self.pelvis = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.hand_door = self.tel.doors.get("door_hand_01")
        self.kick_door = self.tel.doors.get("door_kick_01")
        self.ready = True

    # --- per-step hook ---------------------------------------------------------------------------
    def __call__(self, ctx: dict[str, Any]) -> None:
        if not self.ready:
            self._init(ctx)
        step = int(ctx["step"])
        d = ctx["sim_env"].mj_data
        soldier = ctx["soldier"]
        st = soldier.stage
        t = step * self.dt
        if st != self.prev_stage:
            self.prev_stage = st
            self.stage_t0 = t
            self.stage_times.append((st, round(t, 3)))
        st_t = t - self.stage_t0
        pel = d.xpos[self.pelvis]

        # 1) full course tracking camera
        if step % self.course_stride == 0:
            self._course_frame(d, st, t)

        # 2) hand door push close-up (real time, 0.25x slow motion around every palm<->door contact)
        if (st == "ADVANCE_TO_HAND_DOOR" and pel[0] > 6.3) or st == "BREACH_HAND_DOOR" or (
            st == "ADVANCE_TO_OBSTACLES" and st_t < 1.6
        ):
            self._closeup("hand", d, st, t, step)

        # 3) foot door kick close-up (last ~1.6 s of the alignment, then the strike in slow motion)
        if st in ("KICK_ALIGN", "KICK_SETTLE", "KICK") or (st == "ENTER_KICK_DOOR" and st_t < 1.8):
            self._closeup("kick", d, st, t, step)

        # 4) combat operations close-ups
        if st in ("ENGAGE_START_TARGETS", "ENGAGE_FINISH_TARGETS") or (
            st == "COURSE_COMPLETE" and "finish" in self.combat_segments
        ) or (st == "ADVANCE_TO_HAND_DOOR" and st_t < 0.5):
            if step % self.combat_stride == 0:
                self._combat_frame(d, st, t, pel)

    # --- clip renderers --------------------------------------------------------------------------
    def _course_frame(self, d, st, t) -> None:
        pel = d.xpos[self.pelvis].copy()
        target = np.array([pel[0] + 0.6, 0.35 * pel[1], max(0.75, pel[2] - 0.05)])
        if self.cam_lookat is None:
            self.cam_lookat = target
        self.cam_lookat = 0.80 * self.cam_lookat + 0.20 * target
        cam = free_camera(self.cam_lookat, azimuth=60.0, elevation=-36.0, distance=6.5)
        img = self.r_course.render(d, cam)
        tel = self.tel
        hd = abs(float(d.qpos[self.hand_door.qpos_adr]))
        kd = abs(float(d.qpos[self.kick_door.qpos_adr]))
        lines = [
            f"stage: {STAGE_LABELS.get(st, st)}",
            f"hand door {math.degrees(hd):5.1f} deg | kick door {math.degrees(kd):5.1f} deg | "
            f"crate moved {tel.crate_max_displacement_m:.2f} m",
            f"targets hit {int(getattr(self.bullets, 'target_hits', 0))} | shots {self.bullets.shots_fired} | "
            f"qfrc/xfrc_applied max {tel.max_abs_qfrc_applied:.0f}/{tel.max_abs_xfrc_applied:.0f} N",
        ]
        img = draw_overlay(img, f"General Soldier Policy  t={t:5.1f}s", lines,
                           footer=f"live MuJoCo rollout (sim/runners/run_soldier_course.py --no-band), "
                                  f"{self.course_stride * self.dt / 0.100:.0f}x speed",
                           badge="ZERO CHEAT FORCES", badge_rgb=(30, 130, 60))
        if st not in self.stage_first_frame:
            self.stage_first_frame[st] = len(self.clips["course"])
            self.keyframes[f"course_{len(self.stage_first_frame):02d}_{st.lower()}"] = {"clip": "course",
                                                                                     "idx": len(self.clips["course"])}
        self.clips["course"].append(img)

    # Close-up clips: frames at real time (every `normal` steps), switching to 0.25x slow motion (every `fine`
    # steps) from `pre_s` before until `post_s` after any robot<->door contact. Pre-roll comes from a ring buffer
    # of already-rendered fine frames, so the slow-motion window starts *before* the first touch.
    CLOSEUP_CFG = {
        "hand": dict(normal=8, fine=2, pre_s=0.25, post_s=0.35, frame_s=0.040, rgba=(1.0, 0.15, 0.85, 1.0),
                     title="Hand door push (left palm)", door="door_hand_01", color="magenta"),
        "kick": dict(normal=8, fine=2, pre_s=0.45, post_s=0.60, frame_s=0.040, rgba=(1.0, 0.35, 0.05, 1.0),
                     title="Foot door kick breach (right foot)", door="door_kick_01", color="orange"),
    }

    def _closeup_cam(self, clip: str, d, contacts):
        if clip == "kick":
            return free_camera([27.62, -0.22, 0.6], pos=[25.55, -1.85, 1.45])
        # hand - shot 1: 3/4 view from the latch side (the leaf swings away from the camera) for palm<->pushplate
        # contact; shot 2 (door wide open, no contact): elevated rear view of the robot walking through the doorway
        if math.degrees(abs(float(d.qpos[self.hand_door.qpos_adr]))) > 80.0 and not contacts:
            self.hand_wide = True
        if getattr(self, "hand_wide", False):
            return free_camera([9.2, -0.05, 0.95], pos=[7.25, -0.85, 2.6])
        return free_camera([8.85, -0.05, 1.05], pos=[7.75, -2.35, 1.75])

    def _closeup(self, clip: str, d, st: str, t: float, step: int) -> None:
        cfg = self.CLOSEUP_CFG[clip]
        door = self.hand_door if clip == "hand" else self.kick_door
        state = self.__dict__.setdefault(f"_cu_{clip}", {"ring": deque(), "align": deque(maxlen=40),
                                                          "slow_until": -1.0, "last_step": -1, "peak": 0.0})
        contacts = self.probe.contacts(self.m, d, obj_geoms=door.geom_ids, limb_geoms=self.probe.robot_limb)
        if contacts:
            state["slow_until"] = t + cfg["post_s"]
        slow = t <= state["slow_until"]
        fine, normal = step % cfg["fine"] == 0, step % cfg["normal"] == 0
        if not (fine or normal):
            return
        f_total = sum(fn for _p, _f, fn in contacts)
        ang = math.degrees(abs(float(d.qpos[door.qpos_adr])))
        raw = self.r_close.render(d, self._closeup_cam(clip, d, contacts), arrows=[(contacts, cfg["rgba"])])
        fr = {"step": step, "t": t, "st": st, "raw": raw, "f": f_total, "n": len(contacts), "ang": ang,
              "foot_max": float(self.tel.foot_door_max_force_n)}
        if st == "KICK_ALIGN":  # keep only the end of the (possibly long) alignment walk, at real time
            while state["ring"]:  # (re-kick) commit the previous attempt's delay line first, in order
                old = state["ring"].popleft()
                if old["step"] % cfg["normal"] == 0:
                    self._emit(clip, state, old, slow=False)
            if normal:
                state["align"].append(fr)
            return
        while state["align"]:
            self._emit(clip, state, state["align"].popleft(), slow=False)
        if slow:
            # contact window: the delay line still holds the last `pre_s` of fine frames -> all go out in slow motion
            while state["ring"]:
                self._emit(clip, state, state["ring"].popleft(), slow=True)
            self._emit(clip, state, fr, slow=True)
        else:
            # delay line: frames are committed `pre_s` late, so a contact can still claim them for slow motion
            state["ring"].append(fr)
            while state["ring"] and t - state["ring"][0]["t"] > cfg["pre_s"]:
                old = state["ring"].popleft()
                if old["step"] % cfg["normal"] == 0:
                    self._emit(clip, state, old, slow=False)

    def finalize(self) -> None:
        """Commit the frames still waiting in the close-up delay lines (real time)."""
        for clip, cfg in self.CLOSEUP_CFG.items():
            state = self.__dict__.get(f"_cu_{clip}")
            if not state:
                continue
            for q in ("align", "ring"):
                while state[q]:
                    old = state[q].popleft()
                    if old["step"] % cfg["normal"] == 0:
                        self._emit(clip, state, old, slow=False)

    def _emit(self, clip: str, state: dict, fr: dict, *, slow: bool) -> None:
        cfg = self.CLOSEUP_CFG[clip]
        stride = cfg["fine"] if slow else cfg["normal"]
        speed = stride * self.dt / cfg["frame_s"]
        speed_txt = "real time" if abs(speed - 1.0) < 1e-6 else f"{speed:.2f}x SLOW MOTION (contact window)"
        lines = [
            f"stage: {STAGE_LABELS.get(fr['st'], fr['st'])}",
            f"robot<->door contact force: {fr['f']:6.1f} N  ({fr['n']} contacts)"
            + (f" | foot peak {fr['foot_max']:.0f} N" if clip == "kick" else ""),
            f"{cfg['door']} hinge angle: {fr['ang']:5.1f} deg",
        ]
        img = draw_overlay(fr["raw"], f"{cfg['title']}  t={fr['t']:5.2f}s", lines,
                           footer=f"{cfg['color']} arrows = MuJoCo contact forces on the door (mj_contactForce) | "
                                  f"{speed_txt}",
                           badge="NO qfrc/xfrc_applied", badge_rgb=(30, 130, 60))
        frames = self.clips[clip]
        idx = len(frames)
        meta = {"clip": clip, "idx": idx, "t": round(fr["t"], 3), "force_n": round(fr["f"], 1),
                "door_deg": round(fr["ang"], 1), "stage": fr["st"]}
        if fr["n"] and f"{clip}_01_first_contact" not in self.keyframes:
            self.keyframes[f"{clip}_01_first_contact"] = meta
        if fr["n"] and fr["f"] > state["peak"]:
            state["peak"] = fr["f"]
            self.keyframes[f"{clip}_02_peak_contact"] = meta
        self.keyframes[f"{clip}_03_door_open"] = meta
        frames.append(img)
        self.series[clip].append((round(fr["t"], 3), round(fr["f"], 1), round(fr["ang"], 1)))
        state["last_step"] = fr["step"]

    def _combat_frame(self, d, st, t, pel) -> None:
        if st in ("ENGAGE_START_TARGETS", "ADVANCE_TO_HAND_DOOR"):
            seg = "start"
            cam = free_camera([3.2, 0.0, 0.85], pos=[-2.0, -1.45, 1.7])
        else:
            seg = "finish"
            cam = free_camera([42.0, -0.2, 1.75], pos=[float(pel[0]) - 3.0, float(pel[1]) - 1.6, 2.85])
        if seg not in self.combat_segments:
            self.combat_segments.append(seg)
        img = self.r_close.render(d, cam)
        b = self.bullets
        lines = [
            f"stage: {STAGE_LABELS.get(st, st)}",
            f"shots fired {b.shots_fired} | impacts {b.hits} | target-plate hits {int(getattr(b, 'target_hits', 0))}",
            "M4A1 aimed with the true barrel frame, ballistic projectiles",
        ]
        img = draw_overlay(img, f"Combat operations ({seg} targets)  t={t:5.2f}s", lines,
                           footer="tracers/impacts = BulletSystem ballistic projectiles | xfrc_applied = 0 | real time")
        idx = len(self.clips["combat"])
        if (b.bullets or b.trails) and f"combat_{seg}_tracer" not in self.keyframes:
            self.keyframes[f"combat_{seg}_tracer"] = {"clip": "combat", "idx": idx, "t": round(t, 3)}
        self.keyframes[f"combat_{seg}_end"] = {"clip": "combat", "idx": idx, "t": round(t, 3),
                                                "target_hits": int(getattr(b, "target_hits", 0))}
        self.clips["combat"].append(img)

    def close(self) -> None:
        if self.ready:
            self.r_course.close()
            self.r_close.close()


def run_course_job(args) -> int:
    from sim.runners.run_soldier_course import run_course

    out_dir: Path = args.out_dir
    kf_dir: Path = args.keyframes_dir
    cap = CourseCapture(out_dir, kf_dir, course_w=args.course_width, course_h=args.course_height,
                        close_w=args.width, close_h=args.height, course_stride=args.course_stride,
                        combat_stride=10)
    t0 = time.time()
    exit_code, summary = run_course(scene="combat_obstacle_course", with_band=False, max_steps=args.max_steps,
                                    policy_config=args.policy_config, seed=args.seed, quiet=args.quiet,
                                    step_callback=cap)
    cap.finalize()
    cap.close()
    print(f"[capture_gifs] course rollout exit={exit_code} ({summary.get('exit_reason')}) "
          f"sim={summary.get('duration_s', 0):.1f}s wall={time.time() - t0:.1f}s", flush=True)
    if exit_code != 0 and not args.allow_incomplete:
        print("[capture_gifs] ERROR: course rollout did not complete; refusing to publish GIFs "
              "(use --allow-incomplete for debugging)", flush=True)
        return exit_code

    clip_files = {"course": ("obstacle_course_full.gif", 100), "hand": ("hand_door_push.gif", 40),
                  "kick": ("foot_door_kick.gif", 40), "combat": ("combat_operations.gif", 50)}
    gif_info = {}
    for clip, (fname, ms) in clip_files.items():
        frames = cap.clips[clip]
        if not frames:
            print(f"[capture_gifs] WARNING: no frames captured for {fname}", flush=True)
            continue
        if clip == "course" and frames:
            frames = frames + [frames[-1]] * 15  # hold the final frame (~1.5 s) before looping
        gif_info[fname] = encode_gif(frames, out_dir / fname, frame_ms=ms)
        print(f"[capture_gifs] wrote {fname}: {gif_info[fname]}", flush=True)
    for old in kf_dir.glob("*.png"):  # drop stale course keyframes from earlier captures
        if not old.name.startswith("progression_"):
            old.unlink()
    kf_written = {}
    for name, meta in sorted(cap.keyframes.items()):
        frames = cap.clips[meta["clip"]]
        if 0 <= meta["idx"] < len(frames):
            png = save_png(frames[meta["idx"]], kf_dir / f"{name}.png") if (name in KEEP_KEYFRAME_PNGS or name.endswith(("_course_complete", "_engage_finish_targets", "_crate_push", "_climb_crates"))) else None
            kf_written[name] = {**meta, "png": png}
    manifest = {
        "rollout": {k: summary.get(k) for k in (
            "completed", "exit_code", "exit_reason", "fell", "duration_s", "max_abs_qfrc_applied",
            "max_abs_xfrc_applied", "hand_door_max_force_n", "hand_door_max_angle_rad", "foot_door_max_force_n",
            "foot_door_max_angle_rad", "hand_crate_max_force_n", "crate_max_displacement_m", "shots_fired",
            "targets_hit", "waypoints_reached", "seed", "elastic_band")},
        "stage_times_s": cap.stage_times,
        "gifs": gif_info,
        "keyframes": kf_written,
        "contact_series": {
            clip: {"frames_with_contact": int(sum(1 for _t, f, _a in ser if f > 0.0)),
                   "peak_force_n": max((f for _t, f, _a in ser), default=0.0),
                   "final_door_deg": ser[-1][2] if ser else None,
                   "t_force_door_deg": ser}
            for clip, ser in cap.series.items()
        },
    }
    _merge_manifest(out_dir, {"course": manifest})
    return 0


# ----------------------------------------------------------------------------------------------
# Job 2: training progression (intermediate KICK checkpoints rolled out in the deployment sim)
# ----------------------------------------------------------------------------------------------
KICK_STANCE = (27.25, -0.19, 0.0, 0.0)  # x, y, floor_z, yaw: the executive's KICK_SETTLE stance


def run_progression_worker(args) -> int:
    """One rollout of one intermediate kick checkpoint. Writes frames + telemetry to --worker-out (.npz)."""
    import yaml

    from policies.general_soldier import GeneralSoldierPolicy
    from sim.runners.run_paintball_sim import create_paintball_runtime

    it = int(args.progression_worker)
    onnx_path = PROGRESSION_ONNX_DIR / f"kick_iter_{it:04d}.onnx"
    if not onnx_path.exists():
        raise FileNotFoundError(f"{onnx_path} missing: run training/scripts/export_kick_progression_onnx.py")
    cfg = yaml.safe_load(Path(args.policy_config).read_text(encoding="utf-8"))
    cfg["kick_checkpoint_path"] = str(onnx_path)
    tmp_cfg = Path(tempfile.mkdtemp(prefix="gndm_prog_")) / "policy_config.yaml"
    tmp_cfg.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    rt = create_paintball_runtime(scene="combat_obstacle_course", spawn="start", spawn_override=KICK_STANCE,
                                  no_band=True, with_rifle=True, headless=True, stair_config=tmp_cfg,
                                  enable_telemetry=True)
    sim, sim_env, router, tel = rt["sim"], rt["sim_env"], rt["stair_router"], rt["telemetry"]
    m, d = sim_env.mj_model, sim_env.mj_data
    dt = float(m.opt.timestep)
    soldier = GeneralSoldierPolicy(m, router, rt["offhand"], rt["bullets"], sim_dt=dt, log=lambda _m: None)
    probe = ContactProbe(tel)
    kdoor = tel.doors["door_kick_01"]
    render = not args.no_render
    rend = SceneRenderer(m, args.width, args.height, None) if render else None
    cam = free_camera([27.62, -0.22, 0.6], pos=[25.55, -1.85, 1.45])
    stand_h = float(router.router_cfg.get("stand_height_m", 0.74))
    decim = max(1, int(round(0.02 / dt)))
    fine_every = max(1, int(round(0.02 / dt)))    # 20 ms render cadence (0.4x slow motion at 50 ms/frame)
    normal_every = max(1, int(round(0.05 / dt)))  # 50 ms = real time at 50 ms/frame

    router.set_rifle_slung(True)
    phase, t, t_ready, t_kick, t_fell = "sling", 0.0, None, None, None
    frames, f_series, ang_series, t_series, steps_series = [], [], [], [], []
    contact_times: list[float] = []
    peak_f, kicked_ok = 0.0, False
    step = 0
    max_steps = int(12.0 / dt)
    while step < max_steps:
        if step % decim == 0:
            router.update_perception("FLAT", None, move_x=0.0, move_y=0.0, turn=0.0, sprint=False,
                                     stance_height=stand_h, aim_pitch=0.0, aim_yaw=0.0, rifle_hold=True, lean=0.0,
                                     jump=False)
        sim_env.sim_step()
        step += 1
        t = step * dt
        if phase == "sling" and router.general_mode_ready:
            phase, t_ready = "stand", t
        elif phase == "stand" and t - t_ready > float(args.stand_s):
            p = d.xpos[soldier.pelvis_id]
            face_x = soldier._kickplate_face_x(d)
            sc = soldier.cfg
            # identical to GeneralSoldierPolicy KICK_SETTLE: latch-side door point inside the trained lateral band
            tgt_y = float(np.clip(sc.kick_door_point_y, p[1] - 0.26, p[1] - 0.06))
            tgt = np.array([face_x + sc.kick_target_depth_m, tgt_y, sc.kick_target_z_m])
            tgt[0] = float(np.clip(tgt[0], p[0] + 0.50, p[0] + 0.75))
            floor_z = float(d.xpos[soldier.map.kick_door_bid][2])
            if not router.start_kick(tgt + np.array([0.0, 0.0, floor_z]), floor_z=floor_z):
                raise RuntimeError("router refused the KICK skill")
            phase, t_kick = "kick", t
        if tel.fell and t_fell is None:
            t_fell = t
        kc = probe.contacts(m, d, obj_geoms=kdoor.geom_ids, limb_geoms=probe.robot_limb)
        fk = sum(fn for _p, _f, fn in kc)
        peak_f = max(peak_f, fk)
        ang = math.degrees(abs(float(d.qpos[kdoor.qpos_adr])))
        if phase == "kick" and t - t_kick > 2.4:
            break
        if t_fell is not None and t - t_fell > 1.2:
            break
        # record from 0.45 s before the kick trigger (the end of the stand) until the end of the trial
        in_window = phase == "kick" or (phase == "stand" and t - t_ready > float(args.stand_s) - 0.45)
        if fk > 0.0:
            contact_times.append(t)
        if render and in_window and (step % fine_every == 0 or step % normal_every == 0):
            frames.append(rend.render(d, cam, arrows=[(kc, (1.0, 0.35, 0.05, 1.0))]))
            f_series.append(fk)
            ang_series.append(ang)
            t_series.append(t)
            steps_series.append(step)
    # Keep real-time frames (every 50 ms) except around robot<->door contacts, where every 20 ms frame is kept
    # (0.4x slow motion) from 0.3 s before to 0.5 s after each contact.
    t_arr, f_arr = np.asarray(t_series), np.asarray(f_series)
    t_contact = np.asarray(contact_times)  # every physics step with robot<->door contact
    keep, slow_flags = [], []
    for i, (ti, si) in enumerate(zip(t_arr, steps_series)):
        slow = bool(t_contact.size) and bool(np.any((ti >= t_contact - 0.3) & (ti <= t_contact + 0.5)))
        if (slow and si % fine_every == 0) or si % normal_every == 0:
            keep.append(i)
            slow_flags.append(slow)
    frames = [frames[i] for i in keep]
    f_series = [f_series[i] for i in keep]
    ang_series = [ang_series[i] for i in keep]
    t_series = [t_series[i] for i in keep]
    kicked_ok = bool(kdoor.max_abs_angle_rad >= 0.35)
    if rend is not None:
        rend.close()
    meta = {
        "iteration": it,
        "onnx": str(onnx_path.relative_to(REPO_ROOT)),
        "fell": bool(tel.fell),
        "foot_door_max_force_n": round(float(tel.foot_door_max_force_n), 1),
        "robot_door_peak_force_n": round(float(peak_f), 1),
        "door_max_angle_deg": round(math.degrees(kdoor.max_abs_angle_rad), 1),
        "breached": kicked_ok,
        "max_abs_qfrc_applied": float(tel.max_abs_qfrc_applied),
        "max_abs_xfrc_applied": float(tel.max_abs_xfrc_applied),
        "n_frames": len(frames),
        "stand_s": float(args.stand_s),
    }
    try:
        sim.close()
    except Exception:
        pass
    if not render:
        np.savez_compressed(args.worker_out, meta=json.dumps(meta))
        print(f"[capture_gifs] progression trial iter={it} stand={args.stand_s}: {meta}", flush=True)
        return 0
    np.savez_compressed(args.worker_out, frames=np.stack(frames), force=np.array(f_series), ang=np.array(ang_series),
                        t=np.array(t_series), slow=np.array(slow_flags, dtype=bool),
                        meta=json.dumps(meta))
    print(f"[capture_gifs] progression worker iter={it}: {meta}", flush=True)
    return 0


def _load_progression_csv() -> dict[str, np.ndarray]:
    import csv

    cols = ("iteration", "Train/mean_episode_length", "Metrics/kick/min_strike_dist",
            "Episode_Reward/kick_toe_reach_fine")
    out: dict[str, list[float]] = {c: [] for c in cols}
    with PROGRESSION_CSV.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            for c in cols:
                v = row.get(c, "")
                out[c].append(float(v) if v not in ("", None) else float("nan"))
    return {k: np.asarray(v) for k, v in out.items()}


def _curve_panel(csv_data, it: int, w: int, h: int) -> np.ndarray:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = csv_data["iteration"]
    dpi = 100
    fig, axes = plt.subplots(2, 1, figsize=(w / dpi, h / dpi), dpi=dpi, sharex=True)
    fig.patch.set_facecolor("#14171c")

    def smooth(y, k=25):
        y = np.nan_to_num(y, nan=np.nanmean(y))
        ker = np.ones(k) / k
        return np.convolve(np.pad(y, (k // 2, k - 1 - k // 2), mode="edge"), ker, mode="valid")

    series = (
        ("Metrics/kick/min_strike_dist", "min toe-target\ndist [m]", "#f2a541"),
        ("Episode_Reward/kick_toe_reach_fine", "toe-reach\nreward", "#55b3f0"),
    )
    for ax, (key, label, col) in zip(axes, series):
        ax.set_facecolor("#1d2129")
        ax.plot(x, csv_data[key], color=col, alpha=0.25, lw=0.6)
        ax.plot(x, smooth(csv_data[key]), color=col, lw=1.6)
        ax.axvspan(STAGE1_LAST_ITER, x.max(), color="#3a4a3a", alpha=0.35, lw=0)
        ax.axvline(it, color="#ff4d6d", lw=2.0)
        ax.set_ylabel(label, color="#d8dee9", fontsize=7)
        ax.tick_params(colors="#aab3c0", labelsize=7)
        for s in ax.spines.values():
            s.set_color("#4c566a")
        ax.grid(alpha=0.15)
    axes[0].text(STAGE1_LAST_ITER + 40, axes[0].get_ylim()[1] * 0.9, "stage 2\nrobust", color="#a3be8c", fontsize=7,
                 va="top")
    axes[1].set_xlabel("PPO iteration", color="#d8dee9", fontsize=7)
    axes[0].set_title(f"training curves  |  iter {it}", color="#ffd65a", fontsize=8)
    fig.tight_layout(pad=0.6)
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return img


def run_progression_job(args) -> int:
    iters = [int(i) for i in args.progression_iters]
    missing = [i for i in iters if not (PROGRESSION_ONNX_DIR / f"kick_iter_{i:04d}.onnx").exists()]
    if missing:
        print(f"[capture_gifs] ERROR: missing progression ONNX for iters {missing}. Export them first:\n"
              f"  LD_LIBRARY_PATH='' /workspace/.venv_train/bin/python training/scripts/export_kick_progression_onnx.py "
              f"--iters {' '.join(map(str, iters))}", flush=True)
        return 2
    csv_data = _load_progression_csv()
    tmpdir = Path(tempfile.mkdtemp(prefix="gndm_prog_frames_"))
    results = []
    stands = [float(x) for x in args.prog_trial_stands]
    if args.prog_shown_stand not in stands:
        stands.append(float(args.prog_shown_stand))
    for it in iters:  # strictly sequential: one simulation per subprocess
        trials, shown = [], None
        for stand in stands:
            out = tmpdir / f"iter_{it}_{stand:.2f}.npz"
            is_shown = abs(stand - args.prog_shown_stand) < 1e-9
            cmd = [sys.executable, str(Path(__file__).resolve()), "--progression-worker", str(it), "--worker-out",
                   str(out), "--width", str(args.prog_render_width), "--height", str(args.height),
                   "--policy-config", str(args.policy_config), "--stand-s", str(stand)]
            if not is_shown:
                cmd.append("--no-render")
            res = subprocess.run(cmd, cwd=str(REPO_ROOT), env=os.environ.copy(), capture_output=True, text=True)
            if res.returncode != 0 or not out.exists():
                print(res.stdout[-3000:], res.stderr[-3000:], flush=True)
                raise RuntimeError(f"progression worker failed for iter {it} stand {stand}")
            z = np.load(out, allow_pickle=False)
            meta = json.loads(str(z["meta"]))
            trials.append(meta)
            if is_shown:
                shown = (z["frames"], z["force"], z["ang"], z["slow"], meta)
        assert shown is not None
        summary = {
            "trials": len(trials),
            "latch_defeated": int(sum(1 for m in trials if m["breached"])),
            "falls": int(sum(1 for m in trials if m["fell"])),
            "mean_max_door_deg": round(float(np.mean([m["door_max_angle_deg"] for m in trials])), 1),
            "mean_peak_foot_force_n": round(float(np.mean([m["foot_door_max_force_n"] for m in trials])), 1),
            "per_trial": [{k: m[k] for k in ("stand_s", "foot_door_max_force_n", "door_max_angle_deg", "breached",
                                             "fell")} for m in trials],
        }
        shown[4]["protocol"] = summary
        results.append((it, *shown))
        print(f"[capture_gifs] iter {it}: shown={ {k: shown[4][k] for k in ('foot_door_max_force_n', 'door_max_angle_deg', 'breached')} } "
              f"protocol={ {k: v for k, v in summary.items() if k != 'per_trial'} }", flush=True)

    frames_out, kf = [], {}
    panel_w = args.prog_panel_width
    for it, frames, force, ang, slow, meta in results:
        panel = _curve_panel(csv_data, it, panel_w, frames.shape[1])
        pr = meta["protocol"]
        if meta["fell"]:
            badge, col = "FELL", (190, 40, 40)
        elif meta["breached"]:
            badge, col = "LATCH DEFEATED (>20 deg)", (30, 130, 60)
        else:
            badge, col = "NO BREACH", (170, 120, 20)
        peak_i = int(np.argmax(force)) if len(force) else 0
        for i, fr in enumerate(frames):
            last = i == len(frames) - 1
            lines = [
                f"checkpoint: model_{it}.pt -> ONNX ({'stage 1' if it <= STAGE1_LAST_ITER else 'stage 2 robust'})",
                f"robot<->door force {force[i]:6.1f} N | door {ang[i]:5.1f} deg",
                f"peak foot force {meta['foot_door_max_force_n']:.0f} N | max door {meta['door_max_angle_deg']:.0f} deg",
                f"{pr['trials']}-trial protocol: latch defeated {pr['latch_defeated']}/{pr['trials']}, "
                f"mean max door {pr['mean_max_door_deg']:.0f} deg",
            ]
            speed = "0.4x slow motion (contact)" if slow[i] else "real time"
            img = draw_overlay(fr, f"KICK training progression: iter {it}", lines,
                               footer=f"MuJoCo deployment stack, identical stance per checkpoint | {speed}",
                               badge=badge if (last or i > len(frames) * 0.6) else None, badge_rgb=col)
            frames_out.append(np.concatenate([img, panel], axis=1))
            if i == peak_i:
                kf[f"progression_iter_{it:04d}_peak"] = len(frames_out) - 1
        frames_out.extend([frames_out[-1]] * 10)  # hold the outcome ~0.5 s
        kf[f"progression_iter_{it:04d}_end"] = len(frames_out) - 1
    info = encode_gif(frames_out, args.out_dir / "training_progression.gif", frame_ms=50)
    print(f"[capture_gifs] wrote training_progression.gif: {info}", flush=True)
    for old in args.keyframes_dir.glob("progression_*.png"):
        old.unlink()
    kf_written = {k: save_png(frames_out[i], args.keyframes_dir / f"{k}.png") for k, i in kf.items()
                  if k in KEEP_KEYFRAME_PNGS}
    _merge_manifest(args.out_dir, {"training_progression": {
        "gif": info, "checkpoints": [r[-1] for r in results], "keyframes": kf_written,
        "curves": str(PROGRESSION_CSV.relative_to(REPO_ROOT))}})
    shutil.rmtree(tmpdir, ignore_errors=True)
    return 0


def _merge_manifest(out_dir: Path, patch: dict[str, Any]) -> None:
    path = out_dir / "capture_manifest.json"
    cur = {}
    if path.exists():
        try:
            cur = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            cur = {}
    cur.update(patch)
    path.write_text(json.dumps(cur, indent=2), encoding="utf-8")


# ----------------------------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=("all", "course", "training_progression"), default="all",
                    help="Which capture job to run (default: all, each simulation in its own subprocess)")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="GIF output directory")
    ap.add_argument("--keyframes-dir", type=Path, default=None, help="Keyframe PNG dir (default: <out-dir>/keyframes)")
    ap.add_argument("--policy-config", type=Path, default=DEFAULT_POLICY_CONFIG)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=36000, help="Course rollout physics step budget (dt = 5 ms)")
    ap.add_argument("--width", type=int, default=640, help="Close-up GIF width")
    ap.add_argument("--height", type=int, default=360, help="Close-up GIF height")
    ap.add_argument("--course-width", type=int, default=448)
    ap.add_argument("--course-height", type=int, default=252)
    ap.add_argument("--course-stride", type=int, default=140, help="Physics steps per course-GIF frame (140 = 0.7 s at 100 ms/frame = 7x)")
    ap.add_argument("--progression-iters", type=int, nargs="+", default=list(DEFAULT_PROGRESSION_ITERS))
    ap.add_argument("--prog-trial-stands", type=float, nargs="+", default=[0.4, 0.8, 1.2, 1.6, 2.0],
                    help="Kick-progression protocol: stand durations (s) before triggering the kick, one trial each; "
                         "the same fixed set is used for every checkpoint")
    ap.add_argument("--prog-shown-stand", type=float, default=1.2,
                    help="Which protocol trial is rendered into the GIF (same for every checkpoint)")
    ap.add_argument("--prog-render-width", type=int, default=440)
    ap.add_argument("--prog-panel-width", type=int, default=300)
    ap.add_argument("--allow-incomplete", action="store_true", help="DEBUG: write GIFs even if the course run failed")
    ap.add_argument("--quiet", action="store_true")
    # internal
    ap.add_argument("--progression-worker", type=int, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--worker-out", type=Path, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--stand-s", type=float, default=1.2, help=argparse.SUPPRESS)
    ap.add_argument("--no-render", action="store_true", help=argparse.SUPPRESS)
    return ap


def main() -> int:
    args = build_parser().parse_args()
    os.environ.setdefault("MUJOCO_GL", "egl")
    args.out_dir = Path(args.out_dir).resolve()
    args.keyframes_dir = Path(args.keyframes_dir or (args.out_dir / "keyframes")).resolve()
    args.policy_config = Path(args.policy_config).resolve()
    if args.progression_worker is not None:
        return run_progression_worker(args)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.only == "course":
        return run_course_job(args)
    if args.only == "training_progression":
        return run_progression_job(args)
    # all: course rollout in its own subprocess, then the progression workers (sequential)
    cmd = [sys.executable, str(Path(__file__).resolve()), "--only", "course", "--out-dir", str(args.out_dir),
           "--keyframes-dir", str(args.keyframes_dir), "--policy-config", str(args.policy_config),
           "--seed", str(args.seed), "--max-steps", str(args.max_steps), "--width", str(args.width),
           "--height", str(args.height), "--course-width", str(args.course_width),
           "--course-height", str(args.course_height), "--course-stride", str(args.course_stride)]
    if args.quiet:
        cmd.append("--quiet")
    if args.allow_incomplete:
        cmd.append("--allow-incomplete")
    rc = subprocess.run(cmd, cwd=str(REPO_ROOT)).returncode
    if rc != 0:
        return rc
    return run_progression_job(args)


if __name__ == "__main__":
    sys.exit(main())
