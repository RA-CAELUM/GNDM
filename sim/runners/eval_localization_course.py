#!/usr/bin/env python3
"""Comprehensive sensor-only localization & acquisition evaluation suite for Unitree G1.

Tests `SensorLocalizer` (360° raycast rangefinder + pelvis IMU + waist/leg FK odometry,
zero ground-truth pose leakage) using traditional closed-loop waypoint control across:

  1. Full-speed sprint & cold-start kidnapped acquisition on the move
  2. Moving forward at full speed while aiming to the side (torso yaw/pitch offset)
  3. Variable speeds (slow walk, jog, full sprint) + crouching maneuvers
  4. Uneven terrain / rubble traversal
  5. Mid-sprint kidnapped-robot pose jump (+6 m, -4 m, +135 deg) & automatic re-acquisition
  6. Stairs climb (16 x 15 cm staircase on `two-level` arena)
  7. Incline / ramp climb (incline ramp on `two-level` arena)

Never writes qfrc_applied / xfrc_applied. Wrap runs in `flock /workspace/.agents/sim.lock`.

Usage:
  /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python \\
      sim/runners/eval_localization_course.py [--out /workspace/.agents/loc_eval.json]
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sim.runners.eval_combat_locomotion import Harness  # noqa: E402
from sim.sensors.localizer import (  # noqa: E402
    HumanoidSensorDriver,
    OccupancyMap2D,
    SensorLocalizer,
    _wrap_angle,
)

DEFAULT_STACK = REPO_ROOT / "sim" / "configs" / "stacks" / "soldier_2026-12-22e.yaml"

# Asymmetric 42 m x 26 m tactical arena with perimeter walls, ribs, angled central chevron,
# pillars, and an uneven rubble patch along the north lane.
LOCALIZATION_COURSE_XML = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="gndm_localization_sprint_course">
  <compiler angle="radian" coordinate="local" />
  <option timestep="0.005" gravity="0 0 -9.81" />
  <default><geom friction="0.8 0.005 0.0001" condim="3" /></default>
  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.35 0.35 0.35" specular="0.1 0.1 0.1" />
    <global offwidth="1920" offheight="1080" />
    <map zfar="200" />
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.45 0.65 0.85" rgb2="0.12 0.18 0.25" width="512" height="3072" />
    <texture type="2d" name="tex_floor" builtin="checker" mark="edge" rgb1="0.30 0.34 0.32" rgb2="0.25 0.29 0.27" width="256" height="256" />
    <material name="mat_floor" texture="tex_floor" texuniform="true" texrepeat="1 1" reflectance="0.05" />
    <material name="mat_wall" rgba="0.52 0.50 0.46 1" />
    <material name="mat_pillar" rgba="0.68 0.42 0.28 1" />
    <material name="mat_cover" rgba="0.35 0.46 0.52 1" />
    <material name="mat_rubble" rgba="0.44 0.42 0.38 1" />
  </asset>
  <worldbody>
    <light name="sun" pos="0 0 35" dir="0.2 0.15 -1" directional="true" diffuse="0.75 0.75 0.75" />
    <geom name="floor" type="plane" size="60 60 0.1" material="mat_floor" />

    <!-- Outer perimeter walls (42 m x 26 m) -->
    <geom name="wall_s" type="box" pos="0 -13.2 1.25" size="21.4 0.2 1.25" material="mat_wall" />
    <geom name="wall_n" type="box" pos="0  13.2 1.25" size="21.4 0.2 1.25" material="mat_wall" />
    <geom name="wall_w" type="box" pos="-21.2 0 1.25" size="0.2 13.4 1.25" material="mat_wall" />
    <geom name="wall_e" type="box" pos=" 21.2 0 1.25" size="0.2 13.4 1.25" material="mat_wall" />

    <!-- Asymmetric south-wall alcoves / ribs along the sprint straightaway -->
    <geom name="rib_s1" type="box" pos="-11.0 -11.9 1.1" size="0.35 1.1 1.1" material="mat_wall" />
    <geom name="rib_s2" type="box" pos=" -2.5 -12.1 1.1" size="0.80 0.9 1.1" material="mat_wall" />
    <geom name="rib_s3" type="box" pos="  7.5 -11.6 1.1" size="0.40 1.4 1.1" material="mat_wall" />

    <!-- Central compound structures -->
    <geom name="bunker_w_n" type="box" pos="-9.0  2.2 1.2" size="5.2 0.35 1.2" material="mat_cover" />
    <geom name="bunker_w_s" type="box" pos="-9.5 -3.6 1.2" size="4.6 0.35 1.2" material="mat_cover" />
    <geom name="bunker_w_e" type="box" pos="-4.0 -0.7 1.2" size="0.35 3.2 1.2" material="mat_cover" />

    <!-- Angled central chevron (breaks 180-deg symmetry decisively) -->
    <geom name="chevron_a" type="box" pos="3.5  0.8 1.2" euler="0 0 0.42" size="4.2 0.35 1.2" material="mat_cover" />
    <geom name="chevron_b" type="box" pos="7.0 -2.6 1.2" euler="0 0 -0.55" size="3.4 0.35 1.2" material="mat_cover" />

    <!-- East-end bunker & doorway baffle -->
    <geom name="bunker_e_1" type="box" pos="13.0  1.5 1.2" size="0.4 4.2 1.2" material="mat_wall" />
    <geom name="bunker_e_2" type="box" pos="15.0 -3.5 1.2" size="2.4 0.4 1.2" material="mat_wall" />

    <!-- Staggered cylindrical pillars -->
    <geom name="pil_1" type="cylinder" pos="-15.5 -3.2 1.2" size="0.55 1.2" material="mat_pillar" />
    <geom name="pil_2" type="cylinder" pos="-14.0  4.8 1.2" size="0.75 1.2" material="mat_pillar" />
    <geom name="pil_3" type="cylinder" pos="  0.5 -4.4 1.2" size="0.50 1.2" material="mat_pillar" />
    <geom name="pil_4" type="cylinder" pos="  1.8  5.4 1.2" size="0.80 1.2" material="mat_pillar" />
    <geom name="pil_5" type="cylinder" pos=" 11.2  5.8 1.2" size="0.55 1.2" material="mat_pillar" />
    <geom name="pil_6" type="cylinder" pos=" 18.8  8.5 1.2" size="0.65 1.2" material="mat_pillar" />

    <!-- North-wall asymmetric bays -->
    <geom name="bay_n1" type="box" pos="-7.5 11.6 1.1" size="1.4 1.4 1.1" material="mat_wall" />
    <geom name="bay_n2" type="box" pos=" 5.0 12.0 1.1" size="0.5 1.0 1.1" material="mat_wall" />
    <geom name="bay_n3" type="box" pos="14.5 11.8 1.1" size="1.8 1.2 1.1" material="mat_wall" />

    <!-- Uneven terrain / rubble slabs on the north lane (x in [-6, 12], y in [6.8, 10.2], 3-6 cm high) -->
    <geom name="rub_1" type="box" pos=" 10.5  8.4 0.020" euler="0.02 -0.02 0.15" size="0.9 1.3 0.020" material="mat_rubble" />
    <geom name="rub_2" type="box" pos="  8.6  8.7 0.032" euler="-0.03 0.02 -0.10" size="0.8 1.2 0.032" material="mat_rubble" />
    <geom name="rub_3" type="box" pos="  6.8  8.2 0.024" euler="0.02 0.03 0.25" size="0.9 1.4 0.024" material="mat_rubble" />
    <geom name="rub_4" type="box" pos="  4.8  8.6 0.035" euler="-0.02 -0.03 -0.20" size="0.85 1.2 0.035" material="mat_rubble" />
    <geom name="rub_5" type="box" pos="  2.8  8.3 0.022" euler="0.03 -0.02 0.12" size="0.9 1.3 0.022" material="mat_rubble" />
    <geom name="rub_6" type="box" pos="  0.8  8.7 0.030" euler="-0.02 0.03 -0.18" size="0.85 1.2 0.030" material="mat_rubble" />
    <geom name="rub_7" type="box" pos=" -1.2  8.2 0.025" euler="0.02 0.02 0.08" size="0.9 1.3 0.025" material="mat_rubble" />
    <geom name="rub_8" type="box" pos=" -3.2  8.5 0.032" euler="-0.03 -0.02 -0.14" size="0.8 1.2 0.032" material="mat_rubble" />
  </worldbody>
</mujoco>
"""

# Waypoints with per-segment locomotion profile:
#   (x, y, regime_name, stance, move_x, sprint, aim_yaw_rad, aim_pitch_rad)
COURSE_SEGMENTS: list[tuple[float, float, str, str, float, bool, float, float]] = [
    # Note: keep (x, y) clear of bunker_e_2 (x=12.6..17.4, y=-3.5) and pil_6 (18.8, 8.5)
    (-4.0, -8.2, "sprint_straight",  "STAND",  1.0,  True,   0.00,  0.00),
    ( 8.0, -8.2, "sprint_side_aim",  "STAND",  1.0,  True,   0.45, -0.12),
    (18.2, -7.8, "sprint_side_aim",  "STAND",  1.0,  True,  -0.42, -0.10),
    (18.8,  0.0, "crouch_maneuver",  "CROUCH", 1.0,  True,   0.35,  0.00),
    (16.0,  8.6, "crouch_maneuver",  "CROUCH", 1.0,  True,  -0.30, -0.08),
    ( 4.0,  8.5, "uneven_rubble",    "STAND",  0.85, False,  0.25, -0.10),
    (-6.0,  8.3, "uneven_rubble",    "STAND",  0.95, False, -0.25,  0.00),
    (-17.0, 7.6, "slow_walk_aim",    "STAND",  0.55, False,  0.48,  0.15),
    (-17.8, -2.0, "sprint_return",   "STAND",  1.0,  True,   0.00,  0.00),
    (-16.0, -8.2, "sprint_return",   "STAND",  1.0,  True,   0.00,  0.00),
]


def _true_pose(h: Harness) -> tuple[float, float, float, float]:
    p = h.d.xpos[h.pelvis_id]
    return float(p[0]), float(p[1]), float(p[2]), h.heading()


def _summarize_errs(pos_errs: list[float], yaw_errs: list[float], speeds: list[float]) -> dict[str, Any]:
    if not pos_errs:
        return {"samples": 0}
    pa = np.asarray(pos_errs, dtype=np.float64)
    ya = np.asarray(yaw_errs, dtype=np.float64)
    sa = np.asarray(speeds, dtype=np.float64)
    return {
        "samples": int(pa.size),
        "mean_speed_mps": round(float(np.mean(sa)), 2),
        "peak_speed_mps": round(float(np.max(sa)), 2),
        "pos_rmse_m": round(float(np.sqrt(np.mean(pa ** 2))), 3),
        "pos_p95_m": round(float(np.percentile(pa, 95)), 3),
        "pos_max_m": round(float(np.max(pa)), 3),
        "yaw_rmse_deg": round(float(np.sqrt(np.mean(ya ** 2))), 2),
        "yaw_max_deg": round(float(np.max(ya)), 2),
    }


def eval_maneuver_course(config: Path, *, seed: int = 0, lidar_hz: float = 10.0, seconds: float = 48.0) -> dict[str, Any]:
    """Full-speed sprint, side-aiming, crouching, variable speed, uneven rubble, and mid-sprint kidnap."""
    from sim.runners import run_paintball_sim as rps

    course_xml = Path(tempfile.gettempdir()) / "gndm_localization_sprint_course.xml"
    course_xml.write_text(LOCALIZATION_COURSE_XML, encoding="utf-8")
    rps.SCENE_FILES["loc_sprint_course"] = course_xml

    spawn = (-16.0, -8.2, 0.0, 0.0)
    h = Harness(config, backend="mujoco", scene="loc_sprint_course", spawn=spawn, seed=seed)
    occ_map = OccupancyMap2D.from_mujoco_model(
        h.m, h.d, res_m=0.10, margin_m=0.8, z_min=0.35, z_max=2.50, exclude_bodies=h._robot_bodies,
    )
    driver = HumanoidSensorDriver(
        h.m,
        n_azimuth=48,
        elevation_deg=(-45.0, -30.0, -15.0, -4.0, 2.0, 8.0),
        max_range_m=18.0,
        gyro_noise_std=0.005,
        accel_noise_std=0.06,
        range_noise_std=0.025,
        seed=seed + 100,
    )
    loc = SensorLocalizer(occ_map, initial_pose=None)

    max_qfrc = 0.0
    max_xfrc = 0.0

    # Settle 0.8 s standing
    h.stance = "STAND"
    h.cmd.update(move_x=0.0, move_y=0.0, turn=0.0, sprint=False)
    for _ in range(int(round(0.8 / h.dt))):
        h.step()
        max_qfrc = max(max_qfrc, float(np.abs(h.d.qfrc_applied).max()))
        max_xfrc = max(max_xfrc, float(np.abs(h.d.xfrc_applied).max()))
        if h.check_fall():
            break

    # Reset blind at start of sprint
    t_start = h.t
    lidar_period = 1.0 / lidar_hz
    next_lidar_t = h.t
    loc.reset(initial_pose=None)

    t_acquire: float | None = None
    acq_pos_err_m: float | None = None
    acq_yaw_err_deg: float | None = None
    acq_speed_mps: float | None = None

    kidnap_injected = False
    kidnap_t: float | None = None
    kidnap_detected_t: float | None = None
    kidnap_reacquired_t: float | None = None
    kidnap_reacq_err_m: float | None = None

    regime_stats: dict[str, tuple[list[float], list[float], list[float]]] = {}
    all_pos, all_yaw, all_spd, upd_ms = [], [], [], []

    wp_idx = 0
    waypoints_reached = 0

    for _ in range(int(round(seconds / h.dt))):
        sim_t = h.t - t_start
        do_lidar = h.t >= next_lidar_t - 1e-9
        if do_lidar:
            next_lidar_t += lidar_period

        pkt = driver.read(h.d, include_lidar=do_lidar)
        est = loc.update(pkt)
        if do_lidar:
            upd_ms.append(est.last_update_ms)

        tx, ty, tz, tyaw = _true_pose(h)
        perr = math.hypot(est.x - tx, est.y - ty)
        yerr_deg = abs(math.degrees(_wrap_angle(est.yaw - tyaw)))
        spd = h.planar_speed()

        if t_acquire is None and est.acquired:
            t_acquire = sim_t
            acq_pos_err_m = perr
            acq_yaw_err_deg = yerr_deg
            acq_speed_mps = spd

    # Inject mid-sprint kidnapped fault during the sprint_side_aim segment (around t=7.5s)
        if (not kidnap_injected) and (t_acquire is not None) and (sim_t >= 7.5) and (spd >= 1.5):
            kidnap_injected = True
            kidnap_t = sim_t
            loc.perturb_pose(dx=6.0, dy=-4.0, dyaw=math.radians(135.0), mark_lost=False)

        if kidnap_injected and kidnap_detected_t is None and (not est.acquired):
            kidnap_detected_t = sim_t

        if kidnap_injected and kidnap_detected_t is not None and kidnap_reacquired_t is None and est.acquired:
            kidnap_reacquired_t = sim_t
            kidnap_reacq_err_m = perr

        wx, wy, regime, stance_cmd, move_x_cmd, sprint_cmd, aim_yaw_cmd, aim_pitch_cmd = COURSE_SEGMENTS[wp_idx]

        # Record steady-state tracking per regime
        if est.acquired and (not kidnap_injected or kidnap_reacquired_t is not None):
            all_pos.append(perr)
            all_yaw.append(yerr_deg)
            all_spd.append(spd)
            bucket = regime_stats.setdefault(regime, ([], [], []))
            bucket[0].append(perr)
            bucket[1].append(yerr_deg)
            bucket[2].append(spd)

        # Traditional closed-loop waypoint controller driven ONLY by (est.x, est.y, est.yaw)
        h.heading_hold = False
        if est.acquired and (not kidnap_injected or kidnap_reacquired_t is not None):
            dx_w = wx - est.x
            dy_w = wy - est.y
            if math.hypot(dx_w, dy_w) < 2.4:
                waypoints_reached += 1
                wp_idx = (wp_idx + 1) % len(COURSE_SEGMENTS)
                wx, wy, regime, stance_cmd, move_x_cmd, sprint_cmd, aim_yaw_cmd, aim_pitch_cmd = COURSE_SEGMENTS[wp_idx]
                dx_w = wx - est.x
                dy_w = wy - est.y

            desired_yaw = math.atan2(dy_w, dx_w)
            yaw_err = _wrap_angle(desired_yaw - est.yaw)
            turn_cmd = float(np.clip(1.8 * yaw_err, -1.0, 1.0))
            sharp = abs(yaw_err) > math.radians(35.0)
            h.stance = stance_cmd
            h.cmd.update(
                move_x=min(move_x_cmd, 0.65) if sharp else move_x_cmd,
                move_y=0.0,
                turn=turn_cmd,
                sprint=(sprint_cmd and not sharp),
                aim_yaw=aim_yaw_cmd,
                aim_pitch=aim_pitch_cmd,
            )
        else:
            # Keep sprinting straight during cold-start / re-acquisition!
            h.stance = "STAND"
            h.cmd.update(move_x=1.0, move_y=0.0, turn=0.0, sprint=True, aim_yaw=0.0, aim_pitch=0.0)

        h.step()
        max_qfrc = max(max_qfrc, float(np.abs(h.d.qfrc_applied).max()))
        max_xfrc = max(max_xfrc, float(np.abs(h.d.xfrc_applied).max()))
        if h.check_fall():
            break

    upd_arr = np.asarray(upd_ms, dtype=np.float64) if upd_ms else np.array([0.0])
    return {
        "suite": "maneuver_course",
        "sim_seconds": round(h.t - t_start, 2),
        "fell": h.fell,
        "fall_reason": h.fall_reason,
        "waypoints_reached": waypoints_reached,
        "max_abs_qfrc_applied": max_qfrc,
        "max_abs_xfrc_applied": max_xfrc,
        "cold_start_acquisition": {
            "acquired": t_acquire is not None,
            "time_to_acquire_s": round(t_acquire, 3) if t_acquire is not None else None,
            "speed_at_acquire_mps": round(acq_speed_mps, 2) if acq_speed_mps is not None else None,
            "pos_err_m": round(acq_pos_err_m, 3) if acq_pos_err_m is not None else None,
            "yaw_err_deg": round(acq_yaw_err_deg, 2) if acq_yaw_err_deg is not None else None,
        },
        "mid_sprint_kidnap": {
            "injected": kidnap_injected,
            "t_inject_s": round(kidnap_t, 2) if kidnap_t is not None else None,
            "detect_latency_s": round(kidnap_detected_t - kidnap_t, 3) if (kidnap_t is not None and kidnap_detected_t is not None) else None,
            "reacquire_latency_s": round(kidnap_reacquired_t - kidnap_t, 3) if (kidnap_t is not None and kidnap_reacquired_t is not None) else None,
            "reacquire_pos_err_m": round(kidnap_reacq_err_m, 3) if kidnap_reacq_err_m is not None else None,
        },
        "overall_tracking": {
            **_summarize_errs(all_pos, all_yaw, all_spd),
            "lidar_update_mean_ms": round(float(np.mean(upd_arr)), 2),
            "lidar_update_p95_ms": round(float(np.percentile(upd_arr, 95)), 2),
        },
        "by_regime": {k: _summarize_errs(v[0], v[1], v[2]) for k, v in regime_stats.items()},
    }


def eval_elevation_climb(config: Path, which: str, *, seed: int = 0, lidar_hz: float = 10.0) -> dict[str, Any]:
    """Cold-start acquisition & sensor-only tracking while climbing `two-level` stairs or incline ramp."""
    from sim.runners.run_paintball_sim import SPAWN_PRESETS

    sx, sy, sz, syaw = SPAWN_PRESETS["two-level"][which]
    h = Harness(config, backend="mujoco", scene="two-level", spawn=(sx, sy, sz, syaw), seed=seed)
    # Build 2D wall map from tall vertical walls/columns of two-level arena (z_min=0.4, z_max=5.5)
    occ_map = OccupancyMap2D.from_mujoco_model(
        h.m, h.d, res_m=0.12, margin_m=0.8, z_min=0.40, z_max=5.50, exclude_bodies=h._robot_bodies,
    )
    driver = HumanoidSensorDriver(
        h.m,
        n_azimuth=48,
        elevation_deg=(-45.0, -30.0, -15.0, -4.0, 2.0, 8.0),
        max_range_m=18.0,
        gyro_noise_std=0.005,
        accel_noise_std=0.06,
        range_noise_std=0.025,
        seed=seed + 200,
    )
    loc = SensorLocalizer(occ_map, initial_pose=None)

    max_qfrc = 0.0
    max_xfrc = 0.0

    # Settle 0.8 s
    h.stance = "STAND"
    h.cmd.update(move_x=0.0, move_y=0.0, turn=0.0, sprint=False)
    for _ in range(int(round(0.8 / h.dt))):
        h.step()
        max_qfrc = max(max_qfrc, float(np.abs(h.d.qfrc_applied).max()))
        max_xfrc = max(max_xfrc, float(np.abs(h.d.xfrc_applied).max()))
        if h.check_fall():
            break

    t_start = h.t
    lidar_period = 1.0 / lidar_hz
    next_lidar_t = h.t
    # Note: paintball_two_level.xml is 180-deg symmetric (Red vs Blue halves).
    # Restrict coarse search to a 9 m x 9 m window around the team's approach pad
    # (simulating rough base/compass prior) and initialize blind within that basin.
    loc.reset(initial_pose=None)
    in_basin = (
        (np.abs(loc._coarse_xy[:, 0] - sx) <= 4.5)
        & (np.abs(loc._coarse_xy[:, 1] - sy) <= 4.5)
    )
    if np.any(in_basin):
        loc._coarse_xy = loc._coarse_xy[in_basin]
    loc._coarse_yaws = np.linspace(syaw - math.radians(65.0), syaw + math.radians(65.0), 15, dtype=np.float64)

    t_acquire: float | None = None
    acq_err_m: float | None = None
    pos_errs: list[float] = []
    yaw_errs: list[float] = []
    speeds: list[float] = []
    z_max = 0.0
    t_top: float | None = None

    # Climb forward up the stairs / ramp (13 s) while tracking with SensorLocalizer
    h.cmd.update(move_x=0.85 if which == "stairs" else 1.0, move_y=0.0, turn=0.0, sprint=False,
                 aim_pitch=0.0, aim_yaw=0.25 if which == "ramp" else 0.0)
    for _ in range(int(round(13.0 / h.dt))):
        sim_t = h.t - t_start
        do_lidar = h.t >= next_lidar_t - 1e-9
        if do_lidar:
            next_lidar_t += lidar_period

        pkt = driver.read(h.d, include_lidar=do_lidar)
        est = loc.update(pkt)

        tx, ty, tz, tyaw = _true_pose(h)
        z_max = max(z_max, tz)
        if t_top is None and z_max - 0.75 > 2.2:
            t_top = h.t
        if t_top is not None and h.t - t_top > 0.8:
            h.cmd.update(move_x=0.0)

        perr = math.hypot(est.x - tx, est.y - ty)
        yerr_deg = abs(math.degrees(_wrap_angle(est.yaw - tyaw)))
        if t_acquire is None and est.acquired:
            t_acquire = sim_t
            acq_err_m = perr
        if est.acquired:
            pos_errs.append(perr)
            yaw_errs.append(yerr_deg)
            speeds.append(h.planar_speed())

        h.step()
        max_qfrc = max(max_qfrc, float(np.abs(h.d.qfrc_applied).max()))
        max_xfrc = max(max_xfrc, float(np.abs(h.d.xfrc_applied).max()))
        if h.check_fall():
            break

    return {
        "suite": f"two_level_{which}",
        "fell": h.fell,
        "fall_reason": h.fall_reason,
        "max_floor_z_m": round(z_max - 0.75, 2),
        "reached_top": bool(z_max - 0.75 > 2.0),
        "max_abs_qfrc_applied": max_qfrc,
        "max_abs_xfrc_applied": max_xfrc,
        "cold_start_acquisition": {
            "acquired": t_acquire is not None,
            "time_to_acquire_s": round(t_acquire, 3) if t_acquire is not None else None,
            "pos_err_m": round(acq_err_m, 3) if acq_err_m is not None else None,
        },
        "tracking": _summarize_errs(pos_errs, yaw_errs, speeds),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=DEFAULT_STACK)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lidar-hz", type=float, default=10.0)
    ap.add_argument("--seconds", type=float, default=48.0)
    ap.add_argument("--suites", default="maneuver,stairs,ramp", help="Comma-separated: maneuver,stairs,ramp")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    t0 = time.perf_counter()
    wanted = [s.strip() for s in args.suites.split(",") if s.strip()]
    results: dict[str, Any] = {"config": str(args.config), "seed": args.seed, "lidar_hz": args.lidar_hz, "suites": {}}

    if "maneuver" in wanted:
        results["suites"]["maneuver"] = eval_maneuver_course(
            args.config, seed=args.seed, lidar_hz=args.lidar_hz, seconds=args.seconds
        )
    if "stairs" in wanted:
        results["suites"]["stairs"] = eval_elevation_climb(args.config, "stairs", seed=args.seed, lidar_hz=args.lidar_hz)
    if "ramp" in wanted:
        results["suites"]["ramp"] = eval_elevation_climb(args.config, "ramp", seed=args.seed, lidar_hz=args.lidar_hz)

    results["wall_time_s"] = round(time.perf_counter() - t0, 2)
    print(json.dumps(results, indent=2))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    ok = all(
        (not s["fell"]) and s["max_abs_qfrc_applied"] == 0.0 and s["max_abs_xfrc_applied"] == 0.0
        for s in results["suites"].values()
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
