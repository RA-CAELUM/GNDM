#!/usr/bin/env python3
"""FCS & Gyro-Stabilization Proving Ground Evaluator + Bullseye Shot-Group Analyzer + MP4 Recorder.

Runs Unitree G1 (latest combat policy, zero cheat forces) through a 6-lane tank-style
gunnery & stabilization proving ground with concentric bullseye targets:
  1. static_stand      Static baseline zeroing group (11.5 m)
  2. walk_fwd          Walking forward, firing straight ahead
  3. walk_side_fire    Walking forward, broadside fire to the right (-Y)
  4. sprint_side_fire  Full-speed sprint, broadside fire to the left (+Y)
  5. bumps_fotm        Washboard uneven bumps firing-on-the-move (broadside -Y)
  6. crouch_moving     Crouch-walk engaging a lateral moving bullseye (velocity lead)

Measures per-lane & overall:
  - Accuracy (Bias / MPI): mean point of impact (u_right_cm, v_up_cm, radial_cm)
  - Precision (Grouping):  CEP50, R95, Extreme Spread, sigma_u, sigma_v
  - Ring Score (0-10) and bore stabilization RMS error (deg)
  - Recommended yaw/pitch zeroing trim (deg) to eliminate static MPI bias

Usage:
  MUJOCO_GL=egl /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python \\
      sim/runners/eval_fcs_stabilization.py --record /workspace/.agents/fcs_stabilization_course.mp4
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import mujoco
import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sim.fire_control.stabilized_fcs import HighRateStabilizedFCS  # noqa: E402
from sim.mjcf.generate_fcs_course import BOARD_HALF_M, RING_RADII_M, generate_fcs_course  # noqa: E402
from sim.runners.eval_combat_locomotion import Harness  # noqa: E402
from sim.runners.gameplay_viewer import BulletSystem  # noqa: E402
from sim.sensors.localizer import _wrap_angle  # noqa: E402

DEFAULT_STACK = REPO_ROOT / "sim" / "configs" / "stacks" / "soldier_2026-12-22e.yaml"
COURSE_JSON = REPO_ROOT / "sim" / "mjcf" / "scenes" / "fcs_stabilization_course.json"


@dataclass
class ShotImpact:
    t: float
    lane: str
    target_name: str
    u_m: float           # horizontal offset on target plane (+right)
    v_m: float           # vertical offset on target plane (+up)
    radial_m: float
    on_board: bool
    ring_score: float
    range_m: float
    shooter_speed_mps: float
    bore_err_deg: float


def ring_score_from_radius(r_m: float) -> float:
    """Concentric ring score: X=10.5, 10, 9, 8, 7, 6, outside=0."""
    scores = (10.5, 10.0, 9.0, 8.0, 7.0, 6.0)
    for rad, sc in zip(RING_RADII_M, scores):
        if r_m <= rad:
            return sc
    return 0.0


def compute_group_metrics(impacts: list[ShotImpact]) -> dict[str, Any]:
    """Compute standard accuracy (MPI bias) and precision (CEP50, R95, ES, sigma) metrics."""
    if not impacts:
        return {"shots": 0}
    u = np.array([s.u_m for s in impacts], dtype=np.float64)
    v = np.array([s.v_m for s in impacts], dtype=np.float64)
    r_center = np.hypot(u, v)
    mu_u = float(np.mean(u))
    mu_v = float(np.mean(v))
    mpi_rad = float(math.hypot(mu_u, mu_v))

    # Precision around Mean Point of Impact (MPI)
    r_mpi = np.hypot(u - mu_u, v - mu_v)
    cep50 = float(np.percentile(r_mpi, 50))
    r95 = float(np.percentile(r_mpi, 95))
    sig_u = float(np.std(u, ddof=1)) if u.size > 1 else 0.0
    sig_v = float(np.std(v, ddof=1)) if v.size > 1 else 0.0

    # Extreme spread (max pairwise distance)
    if u.size > 1:
        pts = np.stack([u, v], axis=-1)
        dmat = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
        es = float(np.max(dmat))
    else:
        es = 0.0

    mean_rng = float(np.mean([s.range_m for s in impacts]))
    # Convert linear cm at mean_range_m -> MOA (1 MOA = 1/60 deg = 0.000290888 rad)
    rad_to_moa = 60.0 * 180.0 / math.pi
    cep50_moa = (cep50 / max(mean_rng, 1.0)) * rad_to_moa
    r95_moa = (r95 / max(mean_rng, 1.0)) * rad_to_moa
    mpi_moa = (mpi_rad / max(mean_rng, 1.0)) * rad_to_moa
    es_moa = (es / max(mean_rng, 1.0)) * rad_to_moa
    # US Army TC 3-22.9 zeroing standard: 4 cm circle @ 25 m = 5.50 MOA diameter (2.75 MOA radius)
    beats_army_zero = bool(mpi_moa <= 2.75 and cep50_moa <= 2.75)

    # Suggested trim to zero out MPI bias:
    sug_yaw_deg = math.degrees(math.atan2(mu_u, max(mean_rng, 1.0)))
    sug_pitch_deg = math.degrees(math.atan2(mu_v, max(mean_rng, 1.0)))

    return {
        "shots": int(u.size),
        "board_hits": int(sum(1 for s in impacts if s.on_board)),
        "hit_pct": round(100.0 * sum(1 for s in impacts if s.on_board) / u.size, 1),
        "mean_ring_score": round(float(np.mean([s.ring_score for s in impacts])), 2),
        "mean_range_m": round(mean_rng, 2),
        "mean_speed_mps": round(float(np.mean([s.shooter_speed_mps for s in impacts])), 2),
        "beats_us_army_zero_moa": beats_army_zero,
        "accuracy_mpi": {
            "u_right_cm": round(mu_u * 100.0, 2),
            "v_up_cm": round(mu_v * 100.0, 2),
            "radial_bias_cm": round(mpi_rad * 100.0, 2),
            "radial_bias_moa": round(mpi_moa, 2),
            "mean_radial_from_center_cm": round(float(np.mean(r_center)) * 100.0, 2),
        },
        "precision_group": {
            "cep50_cm": round(cep50 * 100.0, 2),
            "cep50_moa": round(cep50_moa, 2),
            "r95_cm": round(r95 * 100.0, 2),
            "r95_moa": round(r95_moa, 2),
            "extreme_spread_cm": round(es * 100.0, 2),
            "extreme_spread_moa": round(es_moa, 2),
            "sigma_u_cm": round(sig_u * 100.0, 2),
            "sigma_v_cm": round(sig_v * 100.0, 2),
        },
        "suggested_zero_trim_deg": {
            "yaw_deg": round(sug_yaw_deg, 3),
            "pitch_deg": round(sug_pitch_deg, 3),
        },
    }


def render_bullseye_card(
    lane_name: str,
    impacts: list[ShotImpact],
    *,
    size: int = 240,
) -> Image.Image:
    """Draw a crisp live concentric bullseye target card with plotted shot impacts & MPI."""
    img = Image.new("RGB", (size, size), (18, 22, 28))
    dr = ImageDraw.Draw(img)
    cx = cy = size // 2
    scale = (size * 0.44) / BOARD_HALF_M

    rings = [
        (0.38, (232, 230, 222), (55, 55, 60)),
        (0.31, (42, 46, 54),    (190, 190, 195)),
        (0.23, (46, 118, 196),  (220, 235, 250)),
        (0.16, (205, 48, 42),   (255, 225, 225)),
        (0.09, (240, 195, 45),  (30, 25, 15)),
        (0.04, (255, 245, 125), (180, 30, 20)),
    ]
    for r_m, fill, out in rings:
        rp = int(round(r_m * scale))
        dr.ellipse([cx - rp, cy - rp, cx + rp, cy + rp], fill=fill, outline=out, width=1)
    dr.line([(cx, 18), (cx, size - 10)], fill=(100, 100, 105), width=1)
    dr.line([(10, cy), (size - 10, cy)], fill=(100, 100, 105), width=1)

    # Plot each impact (+u right -> +x, +v up -> -y)
    for s in impacts:
        px = int(np.clip(round(cx + s.u_m * scale), 6, size - 6))
        py = int(np.clip(round(cy - s.v_m * scale), 18, size - 6))
        col = (60, 255, 110) if s.on_board else (255, 120, 40)
        dr.ellipse([px - 4, py - 4, px + 4, py + 4], fill=col, outline=(10, 10, 10))

    # Plot MPI crosshair if >= 2 impacts
    if len(impacts) >= 2:
        mu_u = float(np.mean([s.u_m for s in impacts]))
        mu_v = float(np.mean([s.v_m for s in impacts]))
        mx = int(np.clip(round(cx + mu_u * scale), 8, size - 8))
        my = int(np.clip(round(cy - mu_v * scale), 20, size - 8))
        dr.line([(mx - 7, my), (mx + 7, my)], fill=(0, 255, 255), width=2)
        dr.line([(mx, my - 7), (mx, my + 7)], fill=(0, 255, 255), width=2)

    dr.rectangle([0, 0, size, 17], fill=(10, 14, 20))
    dr.text((5, 3), f"BULLSEYE: {lane_name} ({len(impacts)} rds)", fill=(235, 245, 255))
    return img


class StabilizedFCS:
    """Traditional closed-loop ballistic + gyro-stabilized fire-control loop."""

    def __init__(
        self,
        *,
        yaw_trim_deg: float = 0.0,
        pitch_trim_deg: float = 0.0,
        muzzle_vel: float = 120.0,
        aim_yaw_bias: float = -0.33,
        aim_pitch_bias: float = -0.55,
    ) -> None:
        self.yaw_trim_rad = math.radians(yaw_trim_deg)
        self.pitch_trim_rad = math.radians(pitch_trim_deg)
        self.muzzle_vel = float(muzzle_vel)
        self.aim_yaw_bias = float(aim_yaw_bias)
        self.aim_pitch_bias = float(aim_pitch_bias)
        self.int_yaw = 0.0
        self.int_pitch = 0.0
        self._last_tgt_name: str | None = None
        self._prev_tgt_pos: np.ndarray | None = None
        self._prev_t: float | None = None
        self._tgt_vel = np.zeros(3, dtype=np.float64)

    def reset_integrator(self) -> None:
        self.int_yaw = 0.0
        self.int_pitch = 0.0

    def compute_aim(
        self,
        t: float,
        tgt_name: str,
        tgt_pos: np.ndarray,
        muzzle_pos: np.ndarray,
        muzzle_fwd: np.ndarray,
        shooter_vel: np.ndarray,
        pelvis_yaw: float,
        *,
        dt: float = 0.02,
    ) -> tuple[float, float, float, float]:
        """Return (aim_yaw_cmd, aim_pitch_cmd, bore_err_deg, range_m)."""
        if tgt_name != self._last_tgt_name:
            self._last_tgt_name = tgt_name
            self._prev_tgt_pos = tgt_pos.copy()
            self._prev_t = t
            self._tgt_vel[:] = 0.0
            self.reset_integrator()
        elif self._prev_tgt_pos is not None and self._prev_t is not None and (t - self._prev_t) > 1e-4:
            inst_v = (tgt_pos - self._prev_tgt_pos) / (t - self._prev_t)
            self._tgt_vel = 0.70 * self._tgt_vel + 0.30 * inst_v
            self._prev_tgt_pos = tgt_pos.copy()
            self._prev_t = t

        rel = tgt_pos - muzzle_pos
        rng = float(np.linalg.norm(rel))
        tof = rng / max(self.muzzle_vel, 20.0)

        # Ballistic lead (target motion - shooter motion) + gravity drop holdover
        aim_pt = tgt_pos + (self._tgt_vel - shooter_vel) * tof
        aim_pt[2] += 0.5 * 9.81 * tof * tof
        v = aim_pt - muzzle_pos
        horiz = math.hypot(float(v[0]), float(v[1]))

        # World desired yaw & pitch (+up)
        des_yaw_w = math.atan2(float(v[1]), float(v[0]))
        des_pitch_w = math.atan2(float(v[2]), max(horiz, 0.5))

        # Actual bore world yaw & pitch
        bore_yaw_w = math.atan2(float(muzzle_fwd[1]), float(muzzle_fwd[0]))
        bore_pitch_w = math.atan2(float(muzzle_fwd[2]), max(math.hypot(float(muzzle_fwd[0]), float(muzzle_fwd[1])), 1e-6))

        # Muzzle-frame angular errors (+trim shifts aim point)
        err_yaw = _wrap_angle(des_yaw_w - bore_yaw_w) + self.yaw_trim_rad
        err_pitch = (des_pitch_w - bore_pitch_w) + self.pitch_trim_rad  # + = need barrel up
        bore_err_deg = math.degrees(math.hypot(err_yaw, err_pitch))

        # Non-leaky PI loop matching StairPolicyRouter's rifle hold frame
        self.int_yaw = float(np.clip(self.int_yaw + 0.08 * err_yaw, -0.45, 0.45))
        self.int_pitch = float(np.clip(self.int_pitch - 0.08 * err_pitch, -0.45, 0.45))

        # Feed-forward + closed-loop PI command for StairPolicyRouter:
        #   aim_yaw: + = left (CCW), nominal hold bias = -0.33 rad
        #   aim_pitch: + = barrel DOWN, nominal hold bias = -0.55 rad
        yaw_ff = _wrap_angle(des_yaw_w - pelvis_yaw) + self.aim_yaw_bias
        pitch_ff = self.aim_pitch_bias - des_pitch_w
        aim_yaw_cmd = float(np.clip(yaw_ff + 0.30 * err_yaw + self.int_yaw, -0.52, 0.52))
        aim_pitch_cmd = float(np.clip(pitch_ff - 0.30 * err_pitch + self.int_pitch, -0.62, 0.62))
        return aim_yaw_cmd, aim_pitch_cmd, bore_err_deg, rng


def run_proving_ground(
    config: Path,
    *,
    yaw_trim_deg: float = 0.0,
    pitch_trim_deg: float = 0.0,
    record_mp4: Path | None = None,
    fps: int = 25,
    seed: int = 0,
) -> dict[str, Any]:
    if not COURSE_JSON.exists():
        generate_fcs_course()
    meta = json.loads(COURSE_JSON.read_text(encoding="utf-8"))
    scene_xml = Path(meta["scene_xml"])

    from sim.runners import run_paintball_sim as rps
    rps.SCENE_FILES["fcs_course"] = scene_xml

    h = Harness(config, backend="mujoco", scene="fcs_course", spawn=(4.0, 0.0, 0.0, 0.0), seed=seed)
    h.router.upper_gravity_comp = True  # model-based arm/rifle gravity feedforward (zero cheat forces)
    rifle_cfg = rps.load_rifle_config(rps.DEFAULT_RIFLE_CONFIG_YAML)
    bullets = BulletSystem(h.m, rifle_cfg)
    muzzle_vel = float(rifle_cfg["firing"]["muzzle_velocity_mps"])
    fcs = HighRateStabilizedFCS(
        h.m, muzzle_vel=muzzle_vel, yaw_trim_deg=yaw_trim_deg, pitch_trim_deg=pitch_trim_deg,
    )

    # Initialize the moving bullseye spring slider with initial displacement
    targets_by_lane: dict[str, dict] = {}
    target_gids: dict[int, dict] = {}
    for t_info in meta["targets"]:
        gid = mujoco.mj_name2id(h.m, mujoco.mjtObj.mjOBJ_GEOM, t_info["name"])
        t_info = dict(t_info)
        t_info["gid"] = gid
        t_info["normal_np"] = np.asarray(t_info["normal"], dtype=np.float64)
        t_info["u_np"] = np.asarray(t_info["u_axis"], dtype=np.float64)
        t_info["v_np"] = np.asarray(t_info["v_axis"], dtype=np.float64)
        targets_by_lane[t_info["lane"]] = t_info
        target_gids[gid] = t_info
        if t_info.get("moving") and t_info.get("joint"):
            jid = mujoco.mj_name2id(h.m, mujoco.mjtObj.mjOBJ_JOINT, t_info["joint"])
            if jid >= 0:
                h.d.qpos[h.m.jnt_qposadr[jid]] = float(t_info.get("init_q", 2.0))
    mujoco.mj_forward(h.m, h.d)

    # Capture real BulletSystem hits on bullseye boards
    impacts_by_lane: dict[str, list[ShotImpact]] = {k: [] for k in targets_by_lane}
    pending_shot_meta: list[dict[str, Any]] = []

    def _on_bullet_hit(gid: int, hit_pos: np.ndarray) -> None:
        if gid in target_gids:
            ti = target_gids[gid]
            center = h.d.geom_xpos[gid]
            diff = hit_pos - center
            u_m = float(np.dot(diff, ti["u_np"]))
            v_m = float(np.dot(diff, ti["v_np"]))
            rad = math.hypot(u_m, v_m)
            smeta = pending_shot_meta.pop(0) if pending_shot_meta else {"range_m": 12.0, "spd": 0.0, "err": 0.0}
            impacts_by_lane[ti["lane"]].append(
                ShotImpact(
                    t=h.t,
                    lane=ti["lane"],
                    target_name=ti["name"],
                    u_m=u_m,
                    v_m=v_m,
                    radial_m=rad,
                    on_board=True,
                    ring_score=ring_score_from_radius(rad),
                    range_m=smeta["range_m"],
                    shooter_speed_mps=smeta["spd"],
                    bore_err_deg=smeta["err"],
                )
            )

    bullets.hit_callbacks.append(_on_bullet_hit)

    # Proving ground schedule:
    # (lane_name, stance, move_speed_norm, sprint, x_end, max_dur_s, target_rounds, fire_tol_deg, max_rate_deg_s, max_crab_rad)
    lanes = [
        ("static_stand",     "STAND",  0.00, False,  5.0,  6.5, 5, 0.22, 22.0, 0.00),
        ("walk_fwd",         "STAND",  0.85, False, 14.0,  8.5, 5, 0.40, 42.0, 0.22),
        ("walk_side_fire",   "STAND",  0.75, False, 24.5, 10.0, 5, 0.55, 52.0, 0.55),
        ("sprint_side_fire", "STAND",  1.00, True,  41.0,  9.5, 5, 0.70, 65.0, 0.22),
        ("bumps_fotm",       "STAND",  0.75, False, 55.0, 12.5, 5, 0.65, 58.0, 0.55),
        ("crouch_moving",    "CROUCH", 0.55, False, 61.0,  9.5, 5, 0.50, 40.0, 0.35),
    ]

    # Optional MP4 video encoder (1280 x 720)
    ff = None
    main_r = None
    gun_r = None
    gun_cam_id = mujoco.mj_name2id(h.m, mujoco.mjtObj.mjOBJ_CAMERA, "fc_gun_camera")
    W, H_px = 1280, 720
    if record_mp4 is not None:
        h.m.vis.global_.offwidth = max(h.m.vis.global_.offwidth, W)
        h.m.vis.global_.offheight = max(h.m.vis.global_.offheight, H_px)
        main_r = mujoco.Renderer(h.m, H_px, W)
        gun_r = mujoco.Renderer(h.m, 176, 240)
        record_mp4.parent.mkdir(parents=True, exist_ok=True)
        ff = subprocess.Popen(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "rgb24",
                "-s", f"{W}x{H_px}", "-r", str(fps),
                "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "19",
                str(record_mp4),
            ],
            stdin=subprocess.PIPE,
        )

    render_every = max(1, int(round(1.0 / (fps * h.dt))))
    step_i = 0
    max_qfrc = 0.0
    max_xfrc = 0.0
    bore_errs_by_lane: dict[str, list[float]] = {ln[0]: [] for ln in lanes}

    # Initial settle (0.9 s)
    h.stance = "STAND"
    h.heading_hold = False
    h.cmd.update(move_x=0.0, move_y=0.0, turn=0.0, sprint=False, aim_yaw=0.0, aim_pitch=0.0)
    for _ in range(int(round(0.9 / h.dt))):
        h.step()
        bullets.step(h.d, h.dt)
        max_qfrc = max(max_qfrc, float(np.abs(h.d.qfrc_applied).max()))
        max_xfrc = max(max_xfrc, float(np.abs(h.d.xfrc_applied).max()))
        if h.check_fall():
            break

    # Execute all 6 proving-ground lanes continuously
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    opt = mujoco.MjvOption()
    opt.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = False

    for lane_name, stance, move_speed, sprint, x_end, max_dur_s, target_rounds, fire_tol_deg, max_rate_deg_s, max_crab in lanes:
        if h.fell:
            break
        ti = targets_by_lane[lane_name]
        gid = ti["gid"]
        lane_t0 = h.t
        shots_this_lane = 0
        last_shot_t = -10.0
        aim_yaw_cmd = 0.0
        aim_pitch_cmd = 0.0
        cur_bore_err = 99.0
        cur_range = 12.0

        while (h.t - lane_t0) < max_dur_s and not h.fell:
            p_pel = h.d.xpos[h.pelvis_id]
            pel_x, pel_y = float(p_pel[0]), float(p_pel[1])
            pel_yaw = h.heading()

            # Stop lane once we've reached x_end AND fired our group (or for static_stand, once group fired)
            if lane_name == "static_stand" and shots_this_lane >= target_rounds and (h.t - last_shot_t) > 0.35:
                break
            if lane_name != "static_stand" and pel_x >= x_end and (shots_this_lane >= target_rounds or (h.t - lane_t0) > max_dur_s * 0.7):
                break

            # 200 Hz (every physics step!) Cascaded EKF + Gyro-Stabilized Micro-Gimbal + Variable 1x-10x Optics
            tgt_pos = h.d.geom_xpos[gid].copy()
            aim_yaw_cmd, aim_pitch_cmd, delta_17, diag = fcs.step_high_rate(
                h.d, ti["name"], tgt_pos, h.dt,
                fire_tol_deg=fire_tol_deg, max_barrel_rate_deg_s=max_rate_deg_s,
            )
            h.router.fcs_upper_delta_17 = delta_17
            cur_bore_err = diag.bore_err_deg
            cur_range = diag.range_m

            # Coincidence Fire Gate evaluated at full 200 Hz!
            if (
                shots_this_lane < target_rounds
                and (h.t - last_shot_t) >= 0.45
                and (h.t - lane_t0) >= 0.45
                and diag.fire_ready
            ):
                shots_this_lane += 1
                last_shot_t = h.t
                spd = h.planar_speed()
                pending_shot_meta.append({"range_m": cur_range, "spd": spd, "err": cur_bore_err})
                bullets.spawn_shot(h.d)

            # 50 Hz locomotion + coarse outer-loop command update
            if step_i % 4 == 0:
                to_t = tgt_pos[:2] - p_pel[:2]
                tgt_bearing = math.atan2(float(to_t[1]), float(to_t[0]))
                if move_speed > 0.05:
                    ideal_pel_yaw = _wrap_angle(tgt_bearing - 0.15)
                    des_body_yaw = float(np.clip(ideal_pel_yaw, -max_crab, max_crab))
                    vx_w = move_speed
                    vy_w = float(np.clip(-0.22 * pel_y, -0.35, 0.35))
                    cy, sy = math.cos(pel_yaw), math.sin(pel_yaw)
                    cmd_mx = float(np.clip(cy * vx_w + sy * vy_w, -0.5, 1.0))
                    cmd_my = float(np.clip((-sy * vx_w + cy * vy_w) * (0.0 if sprint else 1.2), -0.9, 0.9))
                else:
                    des_body_yaw = tgt_bearing
                    cmd_mx, cmd_my = 0.0, 0.0

                turn_lim = 0.45 if sprint else 0.75
                turn_cmd = float(np.clip(1.4 * _wrap_angle(des_body_yaw - pel_yaw), -turn_lim, turn_lim))
                bore_errs_by_lane[lane_name].append(cur_bore_err)

                h.stance = stance
                h.heading_hold = False
                h.cmd.update(
                    move_x=cmd_mx,
                    move_y=cmd_my,
                    turn=turn_cmd,
                    sprint=(sprint and abs(_wrap_angle(des_body_yaw - pel_yaw)) < 0.45),
                    aim_yaw=aim_yaw_cmd,
                    aim_pitch=aim_pitch_cmd,
                )

            h.step()
            bullets.step(h.d, h.dt)
            max_qfrc = max(max_qfrc, float(np.abs(h.d.qfrc_applied).max()))
            max_xfrc = max(max_xfrc, float(np.abs(h.d.xfrc_applied).max()))
            step_i += 1
            h.check_fall()

            # Render MP4 frame
            if ff is not None and (step_i % render_every == 0):
                p_pel = h.d.xpos[h.pelvis_id]
                tgt_pos = h.d.geom_xpos[gid]
                # Dynamic over-the-shoulder / 3/4 tracking camera showing G1 + target line
                mid = 0.72 * p_pel + 0.28 * tgt_pos
                cam.lookat[:] = [mid[0], mid[1], 1.05]
                cam.distance = 6.2
                # Position camera behind and slightly opposite the target side so both G1 and bullseye are visible
                cam.azimuth = 148.0 if (tgt_pos[1] < -2.0) else (212.0 if tgt_pos[1] > 2.0 else 160.0)
                cam.elevation = -14.0
                assert main_r is not None and gun_r is not None
                main_r.update_scene(h.d, camera=cam, scene_option=opt)
                bullets.render_to_scene(main_r.scene, h.d)
                im = Image.fromarray(main_r.render())

                # Top-right live bullseye target card
                card = render_bullseye_card(lane_name, impacts_by_lane[lane_name], size=240)
                x_card = W - 240 - 14
                im.paste(card, (x_card, 40))
                dr = ImageDraw.Draw(im)
                dr.rectangle([x_card - 1, 39, x_card + 240, 280], outline=(230, 240, 255))

                # Bottom-right live variable 1x-10x zoomed bore-aligned gun camera
                if gun_cam_id >= 0:
                    gun_r.update_scene(h.d, camera="fc_gun_camera", scene_option=opt)
                    gim = Image.fromarray(gun_r.render())
                    gdr = ImageDraw.Draw(gim)
                    gcx, gcy = 120, 88
                    r_col = (60, 255, 110) if fcs.diag.fire_ready else (255, 210, 70)
                    gdr.line([(gcx - 16, gcy), (gcx + 16, gcy)], fill=r_col)
                    gdr.line([(gcx, gcy - 16), (gcx, gcy + 16)], fill=r_col)
                    gdr.ellipse([gcx - 6, gcy - 6, gcx + 6, gcy + 6], outline=r_col)
                    gdr.rectangle([0, 0, 240, 17], fill=(10, 14, 20))
                    gdr.text((4, 2), f"OPTIC {fcs.diag.zoom_x:4.1f}x ({fcs.diag.fovy_deg:4.1f}°) | {fcs.diag.barrel_rate_deg_s:4.1f}°/s", fill=(180, 255, 200))
                    im.paste(gim, (x_card, 294))
                    dr.rectangle([x_card - 1, 293, x_card + 240, 294 + 176], outline=r_col)

                # Top HUD bar
                dr.rectangle([0, 0, W, 30], fill=(12, 16, 22))
                gm = compute_group_metrics(impacts_by_lane[lane_name])
                mpi_s = f"MPI ({gm['accuracy_mpi']['u_right_cm']:+.1f},{gm['accuracy_mpi']['v_up_cm']:+.1f})cm CEP50 {gm['precision_group']['cep50_cm']:.1f}cm" if gm["shots"] else "acquiring..."
                hud = (
                    f"GNDM FCS & GYRO-STAB PROVING GROUND   t={h.t:5.1f}s   LANE: {lane_name}   "
                    f"speed {h.planar_speed():4.2f} m/s   stance {stance}   range {cur_range:4.1f} m   "
                    f"bore err {cur_bore_err:4.2f} deg   {mpi_s}"
                )
                dr.text((12, 8), hud, fill=(235, 245, 255))
                assert ff.stdin is not None
                ff.stdin.write(im.tobytes())

    # Let final in-flight bullets land (0.4 s)
    for _ in range(int(round(0.4 / h.dt))):
        h.step()
        bullets.step(h.d, h.dt)

    if ff is not None:
        assert ff.stdin is not None
        ff.stdin.close()
        ff.wait()

    all_impacts = [s for lst in impacts_by_lane.values() for s in lst]
    per_lane = {}
    for ln in lanes:
        lname = ln[0]
        berrs = bore_errs_by_lane[lname]
        gm = compute_group_metrics(impacts_by_lane[lname])
        gm["bore_stab_rms_deg"] = round(float(np.sqrt(np.mean(np.square(berrs)))), 2) if berrs else None
        per_lane[lname] = gm

    return {
        "config": str(config),
        "yaw_trim_deg": yaw_trim_deg,
        "pitch_trim_deg": pitch_trim_deg,
        "sim_seconds": round(h.t, 2),
        "fell": h.fell,
        "fall_reason": h.fall_reason,
        "max_abs_qfrc_applied": max_qfrc,
        "max_abs_xfrc_applied": max_xfrc,
        "total_shots_fired": bullets.shots_fired,
        "overall": compute_group_metrics(all_impacts),
        "by_lane": per_lane,
        "record_mp4": str(record_mp4) if record_mp4 else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=DEFAULT_STACK)
    ap.add_argument("--yaw-trim-deg", type=float, default=0.0)
    ap.add_argument("--pitch-trim-deg", type=float, default=0.0)
    ap.add_argument("--record", type=Path, default=None)
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    t0 = time.perf_counter()
    res = run_proving_ground(
        args.config,
        yaw_trim_deg=args.yaw_trim_deg,
        pitch_trim_deg=args.pitch_trim_deg,
        record_mp4=args.record,
        fps=args.fps,
        seed=args.seed,
    )
    res["wall_time_s"] = round(time.perf_counter() - t0, 2)
    print(json.dumps(res, indent=2))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return 0 if (not res["fell"] and res["max_abs_qfrc_applied"] == 0.0 and res["max_abs_xfrc_applied"] == 0.0) else 1


if __name__ == "__main__":
    sys.exit(main())
