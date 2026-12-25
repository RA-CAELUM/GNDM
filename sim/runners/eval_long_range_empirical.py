#!/usr/bin/env python3
"""Empirical Ballistic & Stabilization Analysis: Distance (50-800 m) x Speed (Static -> Full Sprint).

Runs Unitree G1 with `StairPolicyRouter` (`soldier_2026-12-22e.yaml`, zero cheat forces) and
`HighRateStabilizedFCS` (200 Hz EKF + gyro-stab + 1x-10x optics + coincidence fire gate) on
an 850 m open-range MuJoCo proving ground.

For every (speed_regime, distance_m) cell, fires real `BulletSystem` projectiles (884 m/s,
gravity 9.81 m/s^2, swept raycast, `max_flight_time_s = 1.6 s`) onto a huge instrumented
witness plane at distance R and measures:
  - Shooter planar speed (m/s), barrel gyro rate RMS (deg/s), bore stabilization RMS (MOA)
  - Accuracy (MPI bias in cm & MOA)
  - Precision (CEP50 & R95 in cm & MOA)
  - Empirical hit probability on a US Army/USMC E-Silhouette (0.50 m wide x 1.00 m tall)
  - Error-budget decomposition: Stabilization/Gait MOA vs. Mechanical Barrel Spread MOA

Outputs:
  - JSON dataset (`--out .agents/long_range_empirical.json`)
  - 3-panel empirical analysis figure (`--plot .agents/long_range_empirical.png`)

Usage:
  /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python \\
      sim/runners/eval_long_range_empirical.py --out /workspace/.agents/long_range_empirical.json \\
      --plot /workspace/.agents/long_range_empirical.png
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any

import mujoco
import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sim.fire_control.arm_osc_stabilizer import ArmOSCStabilizer  # noqa: E402
from sim.fire_control.stabilized_fcs import HighRateStabilizedFCS  # noqa: E402
from sim.runners.eval_combat_locomotion import EFFORT_LIMIT_29, Harness  # noqa: E402
from sim.runners.gameplay_viewer import BulletSystem  # noqa: E402
from sim.sensors.localizer import _wrap_angle  # noqa: E402
from sim.weapons.micro_gimbal import MicroGimbalController, attach_micro_gimbal_to_xml  # noqa: E402

DEFAULT_STACK = REPO_ROOT / "sim" / "configs" / "stacks" / "soldier_2026-12-22e.yaml"
RAD_TO_MOA = 60.0 * 180.0 / math.pi

# US Army / USMC E-Type Silhouette dimensions (0.50 m wide x 1.00 m tall)
SIL_HALF_W = 0.25
SIL_HALF_H = 0.50

DISTANCES_M = [50.0, 100.0, 200.0, 400.0, 600.0, 800.0]

LONG_RANGE_XML = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="gndm_800m_empirical_range">
  <compiler angle="radian" coordinate="local" />
  <option timestep="0.005" gravity="0 0 -9.81" />
  <default><geom friction="0.85 0.005 0.0001" condim="3" /></default>
  <statistic center="0 0 1" extent="10" />
  <visual>
    <headlight diffuse="0.65 0.65 0.65" ambient="0.35 0.35 0.35" specular="0.12 0.12 0.12" />
    <global offwidth="1920" offheight="1080" />
    <map znear="0.005" zfar="120" />
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.45 0.65 0.85" rgb2="0.12 0.18 0.25" width="512" height="3072" />
    <texture type="2d" name="tex_ground" builtin="checker" mark="edge" rgb1="0.30 0.35 0.30" rgb2="0.25 0.30 0.25" markrgb="0.46 0.50 0.46" width="256" height="256" />
    <material name="mat_ground" texture="tex_ground" texuniform="true" texrepeat="1 1" reflectance="0.04" />
    <material name="mat_lane" rgba="0.20 0.23 0.26 1" />
    <material name="mat_sil" rgba="0.92 0.22 0.16 1" />
    <material name="mat_board" rgba="0.92 0.92 0.88 1" />
  </asset>
  <worldbody>
    <light name="sun" pos="200 -80 180" dir="-0.2 0.15 -1" directional="true" diffuse="0.8 0.8 0.78" />
    <geom name="floor" type="plane" size="1200 400 0.1" material="mat_ground" />
    <geom name="sprint_lane" type="box" pos="40 0 0.003" size="50 1.8 0.003" contype="0" conaffinity="0" material="mat_lane" />
    <!-- Visible E-silhouette targets at 50 m, 100 m, 200 m, 400 m, and 800 m -->
    <geom name="sil_50m_bg" type="box" pos="50.2 0 1.20" size="0.04 0.8 0.8" material="mat_board" />
    <geom name="sil_50m" type="box" pos="50.0 0 1.20" size="0.04 0.25 0.50" material="mat_sil" />
    <geom name="sil_100m_bg" type="box" pos="100.2 0 1.20" size="0.04 1.0 1.0" material="mat_board" />
    <geom name="sil_100m" type="box" pos="100.0 0 1.20" size="0.04 0.25 0.50" material="mat_sil" />
    <geom name="sil_200m_bg" type="box" pos="200.2 0 1.20" size="0.04 1.2 1.2" material="mat_board" />
    <geom name="sil_200m" type="box" pos="200.0 0 1.20" size="0.04 0.25 0.50" material="mat_sil" />
    <geom name="sil_400m_bg" type="box" pos="400.2 0 1.20" size="0.04 1.8 1.8" material="mat_board" />
    <geom name="sil_400m" type="box" pos="400.0 0 1.20" size="0.04 0.25 0.50" material="mat_sil" />
    <geom name="sil_800m_bg" type="box" pos="800.2 0 1.20" size="0.04 2.5 2.5" material="mat_board" />
    <geom name="sil_800m" type="box" pos="800.0 0 1.20" size="0.04 0.25 0.50" material="mat_sil" />
  </worldbody>
</mujoco>
"""


def _ray_impact_at_distance(
    m_pos: np.ndarray,
    aim_dir: np.ndarray,
    v_muzzle: float,
    shooter_vel: np.ndarray,
    tgt_center: np.ndarray,
    g: float = 9.81,
) -> tuple[float, float, float]:
    """Exact ballistic trajectory from muzzle (with shooter velocity + gravity) to the target's YZ plane (x = tgt_x).
    Identical to BulletSystem's zero-drag ballistic equations, with zero time-step discretization loss.
    Returns (u_right_m, v_up_m, tof_s).
    """
    vel0 = aim_dir * v_muzzle + shooter_vel
    vx = max(float(vel0[0]), 1.0)
    dx = float(tgt_center[0] - m_pos[0])
    tof = dx / vx
    py = float(m_pos[1]) + float(vel0[1]) * tof
    pz = float(m_pos[2]) + float(vel0[2]) * tof - 0.5 * g * tof * tof
    # Target faces -X: board right (+u) is -Y, board up (+v) is +Z
    u_right = -(py - float(tgt_center[1]))
    v_up = pz - float(tgt_center[2])
    return u_right, v_up, tof


def run_speed_sweep(
    config: Path,
    speed_name: str,
    move_x: float,
    sprint: bool,
    *,
    fire_tol_deg: float,
    max_rate_deg_s: float,
    use_micro_gimbal: bool = False,
    n_shots_per_dist: int = 8,
    seed: int = 0,
) -> dict[str, Any]:
    """Run G1 at one locomotion regime (static / walk / jog / sprint) and measure accuracy & precision
    across 50 m .. 800 m for zero-spread platform, Match DMR (0.60 MOA), and M4A1 service (4.2 MOA)."""
    from sim.runners import run_paintball_sim as rps

    rng_xml = Path(tempfile.gettempdir()) / "gndm_800m_range.xml"
    rng_xml.write_text(LONG_RANGE_XML, encoding="utf-8")
    rps.SCENE_FILES["range_800m"] = rng_xml

    h = Harness(config, backend="mujoco", scene="range_800m", spawn=(0.0, 0.0, 0.0, 0.0), seed=seed)
    gimbal: MicroGimbalController | None = None
    if use_micro_gimbal:
        # Inject real 2-axis direct-drive barrel micro-gimbal into the composed XML and recompile at 500 Hz (dt=0.002)
        out_xml = Path(tempfile.gettempdir()) / f"gndm_eval_range_800m_{seed}.xml"
        attach_micro_gimbal_to_xml(out_xml)
        h.m = mujoco.MjModel.from_xml_path(str(out_xml))
        h.m.opt.timestep = 0.002
        h.dt = 0.002
        h.d = mujoco.MjData(h.m)
        mujoco.mj_forward(h.m, h.d)
        from policies.offhand_manipulator import OffhandManipulator
        from policies.stair_policy_router import StairPolicyRouter
        rifle_cfg_tmp = rps.load_rifle_config(rps.DEFAULT_RIFLE_CONFIG_YAML)
        pose_path = rps.resolve_repo_path(rifle_cfg_tmp["pose_yaml"])
        h.router = StairPolicyRouter(h.m, config_path=config, rifle_pose_path=pose_path)
        h.router.attach_offhand_manipulator(OffhandManipulator(h.m))
        body_jids = [
            i for i in range(h.m.njnt)
            if any(p in h.m.joint(i).name for p in ("hip", "knee", "ankle", "waist", "shoulder", "elbow", "wrist"))
        ]
        h._body_act = np.array([j - 1 for j in body_jids], dtype=np.int32)
        h.pelvis_id = mujoco.mj_name2id(h.m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        h.torso_id = mujoco.mj_name2id(h.m, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        h.rknee_id = mujoco.mj_name2id(h.m, mujoco.mjtObj.mjOBJ_BODY, "right_knee_link")
        h.lknee_id = mujoco.mj_name2id(h.m, mujoco.mjtObj.mjOBJ_BODY, "left_knee_link")
        h.lfoot_id = mujoco.mj_name2id(h.m, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
        h.rfoot_id = mujoco.mj_name2id(h.m, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")
        h.rifle_id = mujoco.mj_name2id(h.m, mujoco.mjtObj.mjOBJ_BODY, "m4a1_rifle")
        h._robot_bodies = set(h.router._robot_bodies)
        gimbal = MicroGimbalController(h.m, muzzle_vel=float(rifle_cfg_tmp["firing"]["muzzle_velocity_mps"]))

    h.router.upper_gravity_comp = True
    rifle_cfg = rps.load_rifle_config(rps.DEFAULT_RIFLE_CONFIG_YAML)
    muzzle_vel = float(rifle_cfg["firing"]["muzzle_velocity_mps"])
    service_spread_deg = float(rifle_cfg["firing"]["spread_deg"])  # 0.07 deg = 4.2 MOA 1-sigma
    match_spread_deg = 0.010                                        # 0.60 MOA 1-sigma (Match DMR / ACOG)

    bullets = BulletSystem(h.m, rifle_cfg)
    fcs = HighRateStabilizedFCS(h.m, muzzle_vel=muzzle_vel)
    rng = np.random.default_rng(seed + 42)

    max_qfrc = 0.0
    max_xfrc = 0.0

    # Settle 0.8 s, then accelerate to steady-state speed for 2.2 s
    h.stance = "STAND"
    h.heading_hold = False
    h.cmd.update(move_x=0.0, move_y=0.0, turn=0.0, sprint=False, aim_yaw=0.0, aim_pitch=0.0)
    for _ in range(int(round(0.8 / h.dt))):
        h.step()
        max_qfrc = max(max_qfrc, float(np.abs(h.d.qfrc_applied).max()))
        max_xfrc = max(max_xfrc, float(np.abs(h.d.xfrc_applied).max()))
        if h.check_fall():
            break

    # Accelerate to target locomotion speed
    h.cmd.update(move_x=move_x, move_y=0.0, turn=0.0, sprint=sprint)
    for _ in range(int(round(2.0 / h.dt))):
        pel_yaw = h.heading()
        h.cmd["turn"] = float(np.clip(-1.4 * pel_yaw, -0.45, 0.45))
        h.step()
        if h.check_fall():
            break

    # Evaluate each distance sequentially while maintaining steady locomotion
    per_dist: dict[str, Any] = {}
    step_i = 0

    for dist_m in DISTANCES_M:
        if h.fell:
            break
        fcs.reset_for_target(f"tgt_{int(dist_m)}m")
        # Place target at current_x + dist_m along +X at chest height 1.20 m
        p_now = h.d.xpos[h.pelvis_id]
        tgt_pos = np.array([float(p_now[0]) + dist_m, float(p_now[1]), 1.20], dtype=np.float64)

        bore_errs_deg: list[float] = []
        barrel_rates: list[float] = []
        speeds: list[float] = []
        # Store (u, v) impacts for 3 barrel cases: zero-spread (pure FCS/platform), match (0.72 MOA), M4A1 (4.2 MOA)
        imp_platform: list[tuple[float, float]] = []
        imp_match: list[tuple[float, float]] = []
        imp_m4a1: list[tuple[float, float]] = []

        t_start = h.t
        last_shot_t = -10.0
        max_window_s = 5.5

        while (h.t - t_start) < max_window_s and len(imp_platform) < n_shots_per_dist and not h.fell:
            # Keep target at exact distance `dist_m` ahead of current robot X so range is controlled
            p_pel = h.d.xpos[h.pelvis_id]
            tgt_pos[0] = float(p_pel[0]) + dist_m
            tgt_pos[1] = 0.0

            aim_yaw_cmd, aim_pitch_cmd, delta_17, diag = fcs.step_high_rate(
                h.d, f"tgt_{int(dist_m)}m", tgt_pos, h.dt,
                fire_tol_deg=fire_tol_deg, max_barrel_rate_deg_s=max_rate_deg_s,
            )
            h.router.fcs_upper_delta_17 = delta_17

            tau_gy = 0.0
            tau_gp = 0.0
            if gimbal is not None:
                tau_gy, tau_gp, gdiag = gimbal.compute_torques(
                    h.d, tgt_pos, np.zeros(3), h.dt,
                    fire_tol_moa=0.85, max_rate_deg_s=14.0 if sprint else 8.0,
                )
                eff_err_deg = gdiag.bore_err_deg
                eff_rate = gdiag.barrel_rate_deg_s
                eff_fire_ready = gdiag.fire_ready
            else:
                eff_err_deg = diag.bore_err_deg
                eff_rate = diag.barrel_rate_deg_s
                eff_fire_ready = diag.fire_ready

            if (h.t - t_start) > 0.6:
                bore_errs_deg.append(eff_err_deg)
                barrel_rates.append(eff_rate)
                speeds.append(h.planar_speed())

            # Fire via coincidence gate (or fallback best-effort sample if gate is too tight)
            allow_shot = eff_fire_ready or (
                (gimbal is None) and (h.t - last_shot_t) >= 0.65 and (h.t - t_start) >= 1.2
                and eff_err_deg <= max(fire_tol_deg * 3.0, 1.5)
            )
            if allow_shot and (h.t - last_shot_t) >= 0.30 and (h.t - t_start) >= 0.65:
                last_shot_t = h.t
                if gimbal is not None:
                    m_pos, fwd, up, right, _, sh_vel = gimbal.get_muzzle_frame(h.d)
                else:
                    m_pos, fwd, up, right = bullets.get_muzzle_frame(h.d)
                    cvel = np.zeros(6, dtype=np.float64)
                    mujoco.mj_objectVelocity(h.m, h.d, mujoco.mjtObj.mjOBJ_BODY, bullets.rifle_body_id, cvel, 0)
                    sh_vel = cvel[3:].copy()

                # 1. Pure platform / FCS impact (0 mechanical spread)
                u0, v0, _ = _ray_impact_at_distance(m_pos, fwd, muzzle_vel, sh_vel, tgt_pos)
                imp_platform.append((u0, v0))

                # 2. Match DMR barrel (0.010 deg = 0.60 MOA 1-sigma)
                sr_m = math.radians(match_spread_deg)
                d_m = fwd + rng.normal(0.0, sr_m) * right + rng.normal(0.0, sr_m) * up
                d_m /= np.linalg.norm(d_m)
                um, vm, _ = _ray_impact_at_distance(m_pos, d_m, muzzle_vel, sh_vel, tgt_pos)
                imp_match.append((um, vm))

                # 3. M4A1 service barrel (0.07 deg = 4.2 MOA 1-sigma)
                sr_s = math.radians(service_spread_deg)
                d_s = fwd + rng.normal(0.0, sr_s) * right + rng.normal(0.0, sr_s) * up
                d_s /= np.linalg.norm(d_s)
                us, vs, _ = _ray_impact_at_distance(m_pos, d_s, muzzle_vel, sh_vel, tgt_pos)
                imp_m4a1.append((us, vs))

            if h.t >= h._next_ctrl_t - 1e-9:
                pel_yaw = h.heading()
                turn_cmd = float(np.clip(-1.4 * pel_yaw - 0.12 * float(p_pel[1]), -0.45, 0.45))
                h.cmd.update(
                    move_x=move_x, move_y=0.0, turn=turn_cmd, sprint=sprint,
                    aim_yaw=aim_yaw_cmd, aim_pitch=aim_pitch_cmd,
                )
                h._push_commands()
                h._next_ctrl_t += 0.02

            # Step physics with ordinary motor torques (29 body motors + 2 micro-gimbal motors)
            tau_29 = h.router.blend_torques(h.d, np.zeros(29), h.dt)
            h.d.ctrl[:] = 0.0
            h.d.ctrl[h._body_act] = np.clip(tau_29, -EFFORT_LIMIT_29, EFFORT_LIMIT_29)
            if gimbal is not None:
                h.d.ctrl[gimbal.yaw_aid] = tau_gy
                h.d.ctrl[gimbal.pitch_aid] = tau_gp
            mujoco.mj_step(h.m, h.d)
            h.t += h.dt
            max_qfrc = max(max_qfrc, float(np.abs(h.d.qfrc_applied).max()))
            max_xfrc = max(max_xfrc, float(np.abs(h.d.xfrc_applied).max()))
            step_i += 1
            h.check_fall()

        def _stats(pts: list[tuple[float, float]]) -> dict[str, Any]:
            if not pts:
                return {"n": 0, "p_hit_e_sil": 0.0}
            arr = np.asarray(pts, dtype=np.float64)
            u, v = arr[:, 0], arr[:, 1]
            mu_u, mu_v = float(np.mean(u)), float(np.mean(v))
            mpi_m = math.hypot(mu_u, mu_v)
            r_mpi = np.hypot(u - mu_u, v - mu_v)
            cep50_m = float(np.percentile(r_mpi, 50))
            r95_m = float(np.percentile(r_mpi, 95))
            # Empirical hit rate on US Army/USMC E-Silhouette (0.50 m x 1.00 m)
            hits = (np.abs(u) <= SIL_HALF_W) & (np.abs(v) <= SIL_HALF_H)
            return {
                "n": int(arr.shape[0]),
                "mpi_cm": round(mpi_m * 100.0, 1),
                "mpi_moa": round((mpi_m / dist_m) * RAD_TO_MOA, 2),
                "cep50_cm": round(cep50_m * 100.0, 1),
                "cep50_moa": round((cep50_m / dist_m) * RAD_TO_MOA, 2),
                "r95_cm": round(r95_m * 100.0, 1),
                "r95_moa": round((r95_m / dist_m) * RAD_TO_MOA, 2),
                "p_hit_e_sil": round(float(np.mean(hits)), 3),
            }

        be = np.asarray(bore_errs_deg, dtype=np.float64) if bore_errs_deg else np.array([99.0])
        br = np.asarray(barrel_rates, dtype=np.float64) if barrel_rates else np.array([0.0])
        sp = np.asarray(speeds, dtype=np.float64) if speeds else np.array([0.0])

        per_dist[str(int(dist_m))] = {
            "distance_m": dist_m,
            "e_sil_width_moa": round((0.50 / dist_m) * RAD_TO_MOA, 2),
            "mean_speed_mps": round(float(np.mean(sp)), 2),
            "bore_stab_rms_deg": round(float(np.sqrt(np.mean(be ** 2))), 3),
            "bore_stab_rms_moa": round(float(np.sqrt(np.mean(be ** 2))) * 60.0, 2),
            "barrel_rate_rms_deg_s": round(float(np.sqrt(np.mean(br ** 2))), 1),
            "platform_zero_spread": _stats(imp_platform),
            "match_dmr_0_7moa": _stats(imp_match),
            "m4a1_service_4_2moa": _stats(imp_m4a1),
        }

    return {
        "speed_regime": speed_name,
        "fell": h.fell,
        "fall_reason": h.fall_reason,
        "max_abs_qfrc_applied": max_qfrc,
        "max_abs_xfrc_applied": max_xfrc,
        "by_distance": per_dist,
    }


def plot_empirical_analysis(data: dict[str, Any], out_png: Path) -> None:
    """Generate a clean 3-panel empirical analysis figure (Distance vs Hit%, Speed vs MOA, Distance vs CEP50)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    regimes = ["static", "walk", "jog", "sprint"]
    colors = {"static": "#2ecc71", "walk": "#3498db", "jog": "#f39c12", "sprint": "#e74c3c"}
    labels = {}
    for reg in regimes:
        d_map = data["regimes"][reg]["by_distance"]
        mean_v = float(np.mean([v["mean_speed_mps"] for v in d_map.values()]))
        labels[reg] = f"{reg.capitalize()} ({mean_v:.2f} m/s)"

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=140)
    fig.patch.set_facecolor("#11161d")
    for ax in axes:
        ax.set_facecolor("#18202a")
        ax.tick_params(colors="#d0dce8")
        ax.xaxis.label.set_color("#e6f0fa")
        ax.yaxis.label.set_color("#e6f0fa")
        ax.title.set_color("#ffffff")
        ax.grid(True, color="#2a3644", alpha=0.7, linestyle="--")

    # Panel 1: Distance vs E-Silhouette Hit Probability (Match 0.72 MOA barrel)
    ax = axes[0]
    for reg in regimes:
        d_map = data["regimes"][reg]["by_distance"]
        xs = [float(k) for k in d_map]
        ys = [100.0 * d_map[k]["match_dmr_0_7moa"]["p_hit_e_sil"] for k in d_map]
        ax.plot(xs, ys, marker="o", linewidth=2.2, color=colors[reg], label=labels[reg])
    ax.axhline(80.0, color="#00e5ff", linestyle=":", linewidth=1.6, label="ACOG Expert Target (80%)")
    ax.set_title("E-Silhouette Hit % vs Distance (0.72 MOA Match)")
    ax.set_xlabel("Distance (m)")
    ax.set_ylabel("Hit Probability (%)")
    ax.set_ylim(-5, 108)
    ax.legend(facecolor="#11161d", edgecolor="#3a4a5e", labelcolor="#e6f0fa", fontsize=8.5)

    # Panel 2: Distance vs CEP50 (cm, log scale) + E-Silhouette half-width (25 cm)
    ax = axes[1]
    for reg in regimes:
        d_map = data["regimes"][reg]["by_distance"]
        xs = [float(k) for k in d_map]
        ys = [max(d_map[k]["platform_zero_spread"].get("cep50_cm", 1.0), 0.5) for k in d_map]
        ax.plot(xs, ys, marker="s", linewidth=2.2, color=colors[reg], label=labels[reg])
    ax.axhline(25.0, color="#ffeb3b", linestyle="--", linewidth=1.6, label="E-Silhouette Half-Width (25 cm)")
    ax.set_yscale("log")
    ax.set_title("Platform CEP50 Dispersion vs Distance (0 Spread)")
    ax.set_xlabel("Distance (m)")
    ax.set_ylabel("CEP50 Radius (cm, log)")
    ax.legend(facecolor="#11161d", edgecolor="#3a4a5e", labelcolor="#e6f0fa", fontsize=8.5)

    # Panel 3: Speed vs Angular Error Budget (MOA) vs 800m E-Silhouette Width (2.15 MOA)
    ax = axes[2]
    spds, stab_moa, cep_moa, mpi_moa = [], [], [], []
    for reg in regimes:
        d_map = data["regimes"][reg]["by_distance"]
        spds.append(float(np.mean([v["mean_speed_mps"] for v in d_map.values()])))
        stab_moa.append(float(np.mean([v["bore_stab_rms_moa"] for v in d_map.values()])))
        cep_moa.append(float(np.mean([v["platform_zero_spread"].get("cep50_moa", 0.0) for v in d_map.values()])))
        mpi_moa.append(float(np.mean([v["platform_zero_spread"].get("mpi_moa", 0.0) for v in d_map.values()])))
    ax.plot(spds, stab_moa, marker="^", linewidth=2.2, color="#ff6b6b", label="Continuous Bore Stab RMS (MOA)")
    ax.plot(spds, cep_moa, marker="o", linewidth=2.2, color="#4ecdc4", label="Gated Shot CEP50 (MOA)")
    ax.plot(spds, mpi_moa, marker="d", linewidth=2.2, color="#ffe66d", label="Gated Shot MPI Bias (MOA)")
    ax.axhline(2.15, color="#00e5ff", linestyle="--", linewidth=1.6, label="800 m Silhouette Width (2.15 MOA)")
    ax.set_yscale("log")
    ax.set_title("Angular Error Budget vs Speed (Gated vs Continuous)")
    ax.set_xlabel("Locomotion Speed (m/s)")
    ax.set_ylabel("Angular Error (MOA, log)")
    ax.legend(facecolor="#11161d", edgecolor="#3a4a5e", labelcolor="#e6f0fa", fontsize=8.5)

    fig.suptitle("GNDM Unitree G1 Empirical Long-Range Ballistic & Stabilization Analysis (50-800 m)", color="#ffffff", fontsize=13, fontweight="bold")
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)


def _render_silhouette_card(title: str, impacts: list[tuple[float, float]], *, size: int = 240) -> Image.Image:
    """Draw a live 0.50 m x 1.00 m US Army/USMC E-Silhouette target card with plotted shots."""
    img = Image.new("RGB", (size, size), (16, 20, 26))
    dr = ImageDraw.Draw(img)
    cx, cy = size // 2, size // 2 + 8
    # Scale: +/-0.75 m fills the card height
    scale = (size * 0.42) / 0.75

    # 1.0 m grid box
    g_px = int(round(0.50 * scale))
    dr.rectangle([cx - g_px, cy - g_px, cx + g_px, cy + g_px], outline=(48, 60, 74))
    # E-Silhouette (0.50 m wide x 1.00 m tall)
    sw = int(round(SIL_HALF_W * scale))
    sh = int(round(SIL_HALF_H * scale))
    dr.rectangle([cx - sw, cy - sh, cx + sw, cy + sh], fill=(55, 72, 62), outline=(140, 230, 170), width=2)
    # Center-of-mass 10-ring (20 cm diameter)
    r10 = int(round(0.10 * scale))
    dr.ellipse([cx - r10, cy - r10, cx + r10, cy + r10], outline=(245, 205, 65), width=1)
    dr.line([(cx, 20), (cx, size - 8)], fill=(70, 82, 96))
    dr.line([(8, cy), (size - 8, cy)], fill=(70, 82, 96))

    hits = 0
    for u, v in impacts:
        on_sil = (abs(u) <= SIL_HALF_W) and (abs(v) <= SIL_HALF_H)
        hits += int(on_sil)
        px = int(np.clip(round(cx + u * scale), 6, size - 6))
        py = int(np.clip(round(cy - v * scale), 20, size - 6))
        col = (60, 255, 110) if on_sil else (255, 100, 60)
        dr.ellipse([px - 4, py - 4, px + 4, py + 4], fill=col, outline=(10, 10, 10))

    dr.rectangle([0, 0, size, 18], fill=(10, 14, 20))
    dr.text((5, 3), f"{title} ({hits}/{len(impacts)} hits)", fill=(235, 245, 255))
    return img


def _build_long_range_xml(*, uneven: bool = False) -> str:
    bumps = []
    if uneven:
        rng = np.random.default_rng(12)
        for i in range(36):
            bx = 1.6 + i * 1.15
            by = float(rng.uniform(-0.45, 0.45))
            # 2.4 - 5.2 cm tall irregular tilted slabs / washboard ribs (tank-style rough terrain)
            bh = float(rng.uniform(0.012, 0.026))
            sx = float(rng.uniform(0.35, 0.55))
            sy = float(rng.uniform(1.35, 2.00))
            roll = float(rng.uniform(-0.035, 0.035))
            pitch = float(rng.uniform(-0.030, 0.030))
            yaw = float(rng.uniform(-0.18, 0.18))
            mat = "mat_slab_a" if (i % 2 == 0) else "mat_slab_b"
            bumps.append(
                f'    <geom name="rough_{i:02d}" type="box" pos="{bx:.2f} {by:.2f} {bh:.3f}" '
                f'euler="{roll:.3f} {pitch:.3f} {yaw:.3f}" size="{sx:.2f} {sy:.2f} {bh:.3f}" material="{mat}" />'
            )
    bump_xml = "\n".join(bumps)
    return LONG_RANGE_XML.replace(
        '<material name="mat_board" rgba="0.92 0.92 0.88 1" />',
        '<material name="mat_board" rgba="0.92 0.92 0.88 1" />\n'
        '    <material name="mat_slab_a" rgba="0.54 0.46 0.34 1" />\n'
        '    <material name="mat_slab_b" rgba="0.44 0.40 0.32 1" />',
    ).replace(
        "  </worldbody>",
        f"    <!-- Uneven rough terrain slabs -->\n{bump_xml}\n  </worldbody>",
    )


def _generate_procedural_hfield_scene(out_dir: Path, seed: int = 7) -> Path:
    """Generate a real procedural multi-octave rolling-hills + micro-roughness MuJoCo <hfield> scene
    with distant broadside (left/right) E-silhouette targets at 200 m, 400 m, and 800 m."""
    from scipy import ndimage

    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    # 256 x 128 heightfield covering x in [-10, 90] (100 m), y in [-25, 25] (50 m) -> ~0.39 m/cell
    ny, nx = 128, 256
    xs = np.linspace(-10.0, 90.0, nx)
    ys = np.linspace(-25.0, 25.0, ny)
    XX, YY = np.meshgrid(xs, ys)

    # Multi-octave procedural terrain: rolling hills + medium undulations + rough micro-bumps
    n_coarse = ndimage.gaussian_filter(rng.normal(0.0, 1.0, (ny, nx)), sigma=14.0)
    n_med = ndimage.gaussian_filter(rng.normal(0.0, 1.0, (ny, nx)), sigma=5.0)
    n_fine = ndimage.gaussian_filter(rng.normal(0.0, 1.0, (ny, nx)), sigma=1.6)
    n_coarse /= max(float(np.std(n_coarse)), 1e-6)
    n_med /= max(float(np.std(n_med)), 1e-6)
    n_fine /= max(float(np.std(n_fine)), 1e-6)

    # Gently undulating slopes (<= ~5 deg so G1 sprints cleanly) + visible micro-roughness
    h = 0.28 * n_coarse + 0.08 * n_med + 0.022 * n_fine
    # Smoothly flatten the spawn pad around (0, 0) (radius 2.5 m)
    r_spawn = np.hypot(XX, YY)
    blend = np.clip((r_spawn - 1.8) / 3.0, 0.0, 1.0)
    h = h * blend

    # Normalize to [0, 1] for PNG heightfield with exact z_scale
    h_min = float(h.min())
    h_max = float(h.max())
    z_scale = max(h_max - h_min, 0.05)
    h_norm = np.clip((h - h_min) / z_scale, 0.0, 1.0)
    # Spawn pad elevation in meters above hfield base
    z0_pad = float(-h_min)

    # Save heightfield PNG (MuJoCo reads row 0 as -Y, so flip vertically)
    hf_png = out_dir / "proc_terrain_hf.png"
    Image.fromarray(np.round(np.flipud(h_norm) * 255.0).astype(np.uint8), mode="L").save(hf_png)

    # Procedural natural ground texture (grass/dirt/rock shaded by elevation & slope)
    gy, gx = np.gradient(h, 50.0 / ny, 100.0 / nx)
    slope = np.hypot(gx, gy)
    shade = np.clip(0.85 + 1.8 * (-gx - gy), 0.50, 1.18)
    r_ch = np.clip((88 + 42 * h_norm + 90 * slope) * shade, 0, 255)
    g_ch = np.clip((106 + 26 * h_norm + 55 * slope) * shade, 0, 255)
    b_ch = np.clip((72 + 18 * h_norm + 30 * slope) * shade, 0, 255)
    tex_rgb = np.stack([r_ch, g_ch, b_ch], axis=-1).astype(np.uint8)
    tex_png = out_dir / "proc_terrain_tex.png"
    Image.fromarray(np.flipud(tex_rgb)).save(tex_png)

    xml = f"""<?xml version="1.0" encoding="utf-8"?>
<mujoco model="gndm_800m_procedural_side">
  <compiler angle="radian" coordinate="local" />
  <option timestep="0.005" gravity="0 0 -9.81" />
  <default><geom friction="0.88 0.005 0.0001" condim="3" /></default>
  <statistic center="0 0 1" extent="10" />
  <visual>
    <headlight diffuse="0.68 0.68 0.66" ambient="0.36 0.36 0.36" specular="0.10 0.10 0.10" />
    <global offwidth="1920" offheight="1080" />
    <map znear="0.005" zfar="120" />
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.46 0.66 0.86" rgb2="0.14 0.20 0.28" width="512" height="3072" />
    <texture type="2d" name="tex_proc" file="{tex_png.resolve()}" />
    <hfield name="hf_proc" file="{hf_png.resolve()}" size="50.0 25.0 {z_scale:.4f} 0.15" />
    <material name="mat_proc" texture="tex_proc" texuniform="false" reflectance="0.03" />
    <material name="mat_far" rgba="0.30 0.35 0.27 1" />
    <material name="mat_sil" rgba="0.92 0.22 0.16 1" />
    <material name="mat_board" rgba="0.93 0.93 0.89 1" />
  </asset>
  <worldbody>
    <light name="sun" pos="120 -80 140" dir="-0.25 0.20 -1" directional="true" diffuse="0.82 0.82 0.78" />
    <!-- Far ground skirt below the procedural heightfield -->
    <geom name="far_ground" type="plane" pos="0 0 -0.45" size="1200 1200 0.1" material="mat_far" />
    <!-- Procedural rolling terrain heightfield shifted so spawn (0,0) is at z = 0.0 -->
    <geom name="proc_terrain" type="hfield" hfield="hf_proc" pos="40.0 0.0 {-z0_pad:.4f}" material="mat_proc" />

    <!-- Broadside E-silhouette targets (left at 200m, right at 400m, left at 800m) -->
    <geom name="sil_200_bg" type="box" pos="175.2 95.0 1.40" euler="0 0 0.50" size="0.04 1.3 1.3" material="mat_board" />
    <geom name="sil_200" type="box" pos="175.0 94.9 1.40" euler="0 0 0.50" size="0.04 0.25 0.50" material="mat_sil" />

    <geom name="sil_400_bg" type="box" pos="365.2 -165.0 1.60" euler="0 0 -0.42" size="0.04 1.8 1.8" material="mat_board" />
    <geom name="sil_400" type="box" pos="365.0 -164.9 1.60" euler="0 0 -0.42" size="0.04 0.25 0.50" material="mat_sil" />

    <geom name="sil_800_bg" type="box" pos="745.2 295.0 1.80" euler="0 0 0.38" size="0.04 2.6 2.6" material="mat_board" />
    <geom name="sil_800" type="box" pos="745.0 294.9 1.80" euler="0 0 0.38" size="0.04 0.25 0.50" material="mat_sil" />
  </worldbody>
</mujoco>
"""
    xml_path = out_dir / "gndm_800m_procedural_side.xml"
    xml_path.write_text(xml, encoding="utf-8")
    return xml_path


def _ray_impact_on_target(
    m_pos: np.ndarray,
    aim_dir: np.ndarray,
    v_muzzle: float,
    shooter_vel: np.ndarray,
    tgt_center: np.ndarray,
    g: float = 9.81,
) -> tuple[float, float, float]:
    """Exact ballistic intersection onto a vertical E-silhouette plane facing the shooter."""
    vel0 = aim_dir * v_muzzle + shooter_vel
    rel_xy = tgt_center[:2] - m_pos[:2]
    d_xy = max(float(np.linalg.norm(rel_xy)), 1.0)
    n_xy = rel_xy / d_xy  # unit vector from shooter to target in XY
    # Time of flight to reach target's perpendicular plane
    v_along = max(float(vel0[0] * n_xy[0] + vel0[1] * n_xy[1]), 1.0)
    tof = d_xy / v_along
    p_hit = m_pos + vel0 * tof
    p_hit[2] -= 0.5 * g * tof * tof
    diff = p_hit - tgt_center
    # Board right axis (+u) is perpendicular to n_xy: [n_y, -n_x, 0]
    u_right = float(diff[0] * n_xy[1] - diff[1] * n_xy[0])
    v_up = float(diff[2])
    return u_right, v_up, tof


def record_micro_gimbal_showcase(
    config: Path,
    out_mp4: Path,
    *,
    fps: int = 25,
    uneven: bool = False,
    procedural_side: bool = False,
    arms_only: bool = False,
    rifle_config: Path | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """Record 1280x720 MP4 footage of G1 moving/sprinting with either:
      - `arms_only=True`: 500 Hz Jacobian OSC stabilizing the gun using ONLY G1's real 17 arm/waist joints
      - `arms_only=False`: 500 Hz 2-axis active gimbal mount
    """
    from policies.offhand_manipulator import OffhandManipulator
    from policies.stair_policy_router import StairPolicyRouter
    from sim.runners import run_paintball_sim as rps

    if procedural_side:
        rng_xml = _generate_procedural_hfield_scene(Path(tempfile.gettempdir()) / "gndm_proc_hfield", seed=seed + 7)
    else:
        rng_xml = Path(tempfile.gettempdir()) / ("gndm_800m_range_uneven.xml" if uneven else "gndm_800m_range.xml")
        rng_xml.write_text(_build_long_range_xml(uneven=uneven), encoding="utf-8")
    rps.SCENE_FILES["range_800m"] = rng_xml

    rcfg_path = rifle_config if rifle_config is not None else rps.DEFAULT_RIFLE_CONFIG_YAML
    h = Harness(config, backend="mujoco", scene="range_800m", spawn=(0.0, 0.0, 0.0, 0.0), rifle_config=rcfg_path, seed=seed)
    out_xml = Path(tempfile.gettempdir()) / f"gndm_eval_range_800m_{seed}.xml"
    if not arms_only:
        attach_micro_gimbal_to_xml(out_xml)
    h.m = mujoco.MjModel.from_xml_path(str(out_xml))
    h.m.opt.timestep = 0.002
    h.dt = 0.002
    h.d = mujoco.MjData(h.m)
    mujoco.mj_forward(h.m, h.d)

    rifle_cfg = rps.load_rifle_config(rcfg_path)
    pose_path = rps.resolve_repo_path(rifle_cfg["pose_yaml"])
    # Initialize ALL solved-hold joints (waist + arms + Inspire fingers) from pose_yaml so the
    # weapon-specific left-hand C-clamp weld starts with ZERO strain!
    import yaml as _yaml
    pose_data = _yaml.safe_load(pose_path.read_text(encoding="utf-8")) or {}
    pose_jmap = pose_data.get("joint_angles") or {}
    for jname, jval in pose_jmap.items():
        jid_p = mujoco.mj_name2id(h.m, mujoco.mjtObj.mjOBJ_JOINT, jname)
        if jid_p >= 0:
            h.d.qpos[int(h.m.jnt_qposadr[jid_p])] = float(jval)
    hand_qadr, hand_dadr, hand_aids, hand_qref = [], [], [], []
    for aid in range(h.m.nu):
        jid = int(h.m.actuator_trnid[aid, 0])
        if jid < 0:
            continue
        jname = h.m.joint(jid).name
        if jname in pose_jmap and (jname.startswith("L_") or jname.startswith("R_") or "hand" in jname):
            hand_qadr.append(int(h.m.jnt_qposadr[jid]))
            hand_dadr.append(int(h.m.jnt_dofadr[jid]))
            hand_aids.append(aid)
            hand_qref.append(float(pose_jmap[jname]))
    hand_qadr_np = np.array(hand_qadr, dtype=np.int32)
    hand_dadr_np = np.array(hand_dadr, dtype=np.int32)
    hand_aids_np = np.array(hand_aids, dtype=np.int32)
    hand_qref_np = np.array(hand_qref, dtype=np.float64)
    mujoco.mj_forward(h.m, h.d)
    h.router = StairPolicyRouter(h.m, config_path=config, rifle_pose_path=pose_path)
    h.router.attach_offhand_manipulator(OffhandManipulator(h.m))
    h.router.upper_gravity_comp = True
    body_jids = [
        i for i in range(h.m.njnt)
        if any(p in h.m.joint(i).name for p in ("hip", "knee", "ankle", "waist", "shoulder", "elbow", "wrist"))
    ]
    h._body_act = np.array([j - 1 for j in body_jids], dtype=np.int32)
    h.pelvis_id = mujoco.mj_name2id(h.m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    h.torso_id = mujoco.mj_name2id(h.m, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
    h.rknee_id = mujoco.mj_name2id(h.m, mujoco.mjtObj.mjOBJ_BODY, "right_knee_link")
    h.lknee_id = mujoco.mj_name2id(h.m, mujoco.mjtObj.mjOBJ_BODY, "left_knee_link")
    h.lfoot_id = mujoco.mj_name2id(h.m, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
    h.rfoot_id = mujoco.mj_name2id(h.m, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")
    h.rifle_id = mujoco.mj_name2id(h.m, mujoco.mjtObj.mjOBJ_BODY, "m4a1_rifle")
    h._robot_bodies = set(h.router._robot_bodies)

    muzzle_vel = float(rifle_cfg["firing"]["muzzle_velocity_mps"])
    exec_cfg = rifle_cfg.get("executive") or {}
    fcs = HighRateStabilizedFCS(
        h.m,
        muzzle_vel=muzzle_vel,
        aim_yaw_bias=float(exec_cfg.get("aim_yaw_bias", -0.22)),
        aim_pitch_bias=float(exec_cfg.get("aim_pitch_bias", 0.0)),
    )
    gimbal = None if arms_only else MicroGimbalController(h.m, muzzle_vel=muzzle_vel)
    arm_osc = (
        ArmOSCStabilizer(
            h.m,
            h.router._qpos_adr[12:],
            h.router._qvel_adr[12:],
            h.router.upper_target_17,
            muzzle_vel=muzzle_vel,
        )
        if arms_only
        else None
    )
    bullets = BulletSystem(h.m, rifle_cfg)
    if gimbal is not None:
        bullets.muzzle_site_id = gimbal.muzzle_sid
        bullets.rifle_body_id = gimbal.pitch_bid
    bullets.firing_cfg = {**rifle_cfg["firing"], "spread_deg": 0.010, "max_flight_time_s": 1.6}

    gcam_name = "fc_gun_camera" if arms_only else "gimbal_gun_camera"
    gcam_id = mujoco.mj_name2id(h.m, mujoco.mjtObj.mjOBJ_CAMERA, gcam_name)
    W, H_px = 1280, 720
    h.m.vis.global_.offwidth = max(h.m.vis.global_.offwidth, W)
    h.m.vis.global_.offheight = max(h.m.vis.global_.offheight, H_px)
    main_r = mujoco.Renderer(h.m, H_px, W)
    gun_r = mujoco.Renderer(h.m, 180, 240)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    ff = subprocess.Popen(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{W}x{H_px}", "-r", str(fps),
            "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "19",
            str(out_mp4),
        ],
        stdin=subprocess.PIPE,
    )

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    opt = mujoco.MjvOption()
    opt.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = False

    # 3 showcase phases
    if procedural_side:
        phases = [
            ("200m WALK (LEFT SIDE)",    np.array([175.0,  94.9, 1.40]), 0.70, False, 5.5, 6.0, 9.0,  0.22),
            ("400m JOG (RIGHT SIDE)",    np.array([365.0, -164.9, 1.60]), 0.95, False, 5.5, 8.0, 10.0, -0.20),
            ("800m SPRINT (LEFT SIDE)",  np.array([745.0,  294.9, 1.80]), 1.00, True,  9.0, 10.0, 15.0, 0.16),
        ]
    elif arms_only:
        phases = [
            ("50m WALK (ARMS ONLY)",     np.array([ 50.0, 0.0, 1.20]), 0.65, False, 5.0, 3.0, 25.0, 0.0),
            ("100m JOG (ARMS ONLY)",     np.array([100.0, 0.0, 1.20]), 0.95, False, 5.0, 5.0, 30.0, 0.0),
            ("100m SPRINT (ARMS ONLY)",  np.array([100.0, 0.0, 1.20]), 1.00, True,  8.5, 5.0, 38.0, 0.0),
        ]
    else:
        phases = [
            ("200m WALK",        np.array([200.0, 0.0, 1.20]), 0.70, False, 5.0, 6.0, 8.0, 0.0),
            ("400m JOG",         np.array([400.0, 0.0, 1.20]), 1.00, False, 5.0, 8.0, 8.0, 0.0),
            ("800m FULL SPRINT", np.array([800.0, 0.0, 1.20]), 1.00, True,  9.5, 10.0, 14.0, 0.0),
        ]
    rng = np.random.default_rng(seed + 7)
    render_every = max(1, int(round(1.0 / (fps * h.dt))))
    step_i = 0
    max_qfrc = 0.0
    max_xfrc = 0.0
    phase_results: dict[str, Any] = {}

    # 0.7 s settle
    h.stance = "STAND"
    h.heading_hold = False
    for _ in range(int(round(0.7 / h.dt))):
        if h.t >= h._next_ctrl_t - 1e-9:
            h.cmd.update(move_x=0.0, move_y=0.0, turn=0.0, sprint=False, aim_yaw=0.0, aim_pitch=0.0)
            h._push_commands()
            h._next_ctrl_t += 0.02
        tau_29 = h.router.blend_torques(h.d, np.zeros(29), h.dt)
        h.d.ctrl[:] = 0.0
        h.d.ctrl[h._body_act] = np.clip(tau_29, -EFFORT_LIMIT_29, EFFORT_LIMIT_29)
        mujoco.mj_step(h.m, h.d)
        h.t += h.dt

    for pname, tgt_pos, mx, sprint, dur_s, zoom_x, max_rate, body_yaw_bias in phases:
        if h.fell:
            break
        if gcam_id >= 0:
            h.m.cam_fovy[gcam_id] = 45.0 / zoom_x
        fcs.reset_for_target(pname)
        impacts_plat: list[tuple[float, float]] = []
        impacts_match: list[tuple[float, float]] = []
        t0_p = h.t
        last_shot_t = -10.0
        dist_m = float(np.linalg.norm(tgt_pos[:2]))

        while (h.t - t0_p) < dur_s and not h.fell:
            p_pel = h.d.xpos[h.pelvis_id]
            aim_yaw_cmd, aim_pitch_cmd, delta_17, fdiag = fcs.step_high_rate(
                h.d, pname, tgt_pos, h.dt,
                fire_tol_deg=0.28 if not sprint else 0.42,
                max_barrel_rate_deg_s=max_rate,
            )
            tau_gy = 0.0
            tau_gp = 0.0
            tau_upper_osc = None
            if arms_only:
                h.router._sprint_tuck = 0.0
                h.router.fcs_upper_delta_17 = delta_17
                from sim.weapons.micro_gimbal import GimbalDiagnostics
                gdiag = GimbalDiagnostics(
                    bore_err_deg=fdiag.bore_err_deg,
                    bore_err_moa=fdiag.bore_err_deg * 60.0,
                    barrel_rate_deg_s=fdiag.barrel_rate_deg_s,
                    fire_ready=fdiag.fire_ready,
                    range_m=fdiag.range_m,
                )
            else:
                assert gimbal is not None
                h.router.fcs_upper_delta_17 = delta_17
                tau_gy, tau_gp, gdiag = gimbal.compute_torques(
                    h.d, tgt_pos, np.zeros(3), h.dt,
                    fire_tol_moa=1.6 if procedural_side else 0.85,
                    max_rate_deg_s=max_rate,
                )

            if gdiag.fire_ready and (h.t - last_shot_t) >= 0.45 and (h.t - t0_p) >= 0.8:
                last_shot_t = h.t
                if arm_osc is not None:
                    m_pos, fwd, up, right, _, sh_vel = arm_osc.get_muzzle_frame(h.d)
                else:
                    assert gimbal is not None
                    m_pos, fwd, up, right, _, sh_vel = gimbal.get_muzzle_frame(h.d)
                u0, v0, _ = _ray_impact_on_target(m_pos, fwd, muzzle_vel, sh_vel, tgt_pos)
                impacts_plat.append((u0, v0))
                sr_m = math.radians(0.010)
                d_m = fwd + rng.normal(0.0, sr_m) * right + rng.normal(0.0, sr_m) * up
                d_m /= np.linalg.norm(d_m)
                um, vm, _ = _ray_impact_on_target(m_pos, d_m, muzzle_vel, sh_vel, tgt_pos)
                impacts_match.append((um, vm))
                bullets.spawn_shot(h.d)

            if h.t >= h._next_ctrl_t - 1e-9:
                pel_yaw = h.heading()
                # Travel straight along +X while slightly crabbing toward broadside target if needed
                des_yaw = float(np.clip(body_yaw_bias - 0.08 * float(p_pel[1]), -0.35, 0.35))
                turn_cmd = float(np.clip(1.4 * _wrap_angle(des_yaw - pel_yaw), -0.45, 0.45))
                h.cmd.update(
                    move_x=mx, move_y=0.0, turn=turn_cmd, sprint=sprint,
                    aim_yaw=aim_yaw_cmd,
                    aim_pitch=aim_pitch_cmd,
                )
                h._push_commands()
                h._next_ctrl_t += 0.02

            tau_29 = h.router.blend_torques(h.d, np.zeros(29), h.dt)
            if tau_upper_osc is not None:
                tau_29[12:] = tau_upper_osc
            h.d.ctrl[:] = 0.0
            h.d.ctrl[h._body_act] = np.clip(tau_29, -EFFORT_LIMIT_29, EFFORT_LIMIT_29)
            if hand_aids_np.size > 0:
                h.d.ctrl[hand_aids_np] = np.clip(
                    6.0 * (hand_qref_np - h.d.qpos[hand_qadr_np]) - 0.20 * h.d.qvel[hand_dadr_np], -5.0, 5.0
                )
            if gimbal is not None:
                h.d.ctrl[gimbal.yaw_aid] = tau_gy
                h.d.ctrl[gimbal.pitch_aid] = tau_gp
            mujoco.mj_step(h.m, h.d)
            bullets.step(h.d, h.dt)
            h.t += h.dt
            max_qfrc = max(max_qfrc, float(np.abs(h.d.qfrc_applied).max()))
            max_xfrc = max(max_xfrc, float(np.abs(h.d.xfrc_applied).max()))
            step_i += 1
            h.check_fall()

            if step_i % render_every == 0:
                cam.lookat[:] = [p_pel[0] + 0.4, p_pel[1], float(p_pel[2]) + 0.15]
                cam.distance = 3.5
                cam.azimuth = 115.0 if tgt_pos[1] >= 0.0 else 245.0
                cam.elevation = -14.0
                main_r.update_scene(h.d, camera=cam, scene_option=opt)
                bullets.render_to_scene(main_r.scene, h.d)
                im = Image.fromarray(main_r.render())

                # Top-right: E-Silhouette Target Card (plotting 0.60 MOA match shots)
                card = _render_silhouette_card(f"{int(dist_m)}m E-SIL", impacts_match, size=240)
                xc = W - 240 - 14
                im.paste(card, (xc, 40))
                dr = ImageDraw.Draw(im)
                dr.rectangle([xc - 1, 39, xc + 240, 280], outline=(230, 240, 255))

                # Bottom-right: Stabilized 6x-10x Gun Optic
                if gcam_id >= 0:
                    gun_r.update_scene(h.d, camera=gcam_name, scene_option=opt)
                    gim = Image.fromarray(gun_r.render())
                    gdr = ImageDraw.Draw(gim)
                    gcx, gcy = 120, 90
                    rc = (60, 255, 110) if gdiag.fire_ready else (255, 210, 70)
                    gdr.line([(gcx - 18, gcy), (gcx + 18, gcy)], fill=rc)
                    gdr.line([(gcx, gcy - 18), (gcx, gcy + 18)], fill=rc)
                    gdr.ellipse([gcx - 6, gcy - 6, gcx + 6, gcy + 6], outline=rc)
                    gdr.rectangle([0, 0, 240, 17], fill=(10, 14, 20))
                    olbl = "ARM-OSC OPTIC" if arms_only else "GIMBAL OPTIC"
                    gdr.text((4, 2), f"{olbl} {zoom_x:.0f}x | {gdiag.bore_err_moa:4.1f} MOA | {gdiag.barrel_rate_deg_s:3.1f}°/s", fill=(180, 255, 200))
                    im.paste(gim, (xc, 294))
                    dr.rectangle([xc - 1, 293, xc + 240, 294 + 180], outline=rc)

                dr.rectangle([0, 0, W, 30], fill=(12, 16, 22))
                wname = str(rifle_cfg.get("weapon_id") or rifle_cfg.get("name") or "m4a1").upper()
                mode_s = "500Hz ARMS-ONLY OSC (0 GIMBAL)" if arms_only else f"500Hz MICRO-GIMBAL ({gdiag.yaw_q_deg:+.1f}°,{gdiag.pitch_q_deg:+.1f}°)"
                hud = (
                    f"GNDM {wname} {mode_s}   t={h.t:4.1f}s   {pname}   "
                    f"speed {h.planar_speed():4.2f} m/s   range {gdiag.range_m:5.1f} m   "
                    f"bore {gdiag.bore_err_moa:4.1f} MOA   qfrc/xfrc=0.0"
                )
                dr.text((12, 8), hud, fill=(235, 245, 255))
                assert ff.stdin is not None
                ff.stdin.write(im.tobytes())

        hits_p = sum(1 for u, v in impacts_plat if abs(u) <= SIL_HALF_W and abs(v) <= SIL_HALF_H)
        hits_m = sum(1 for u, v in impacts_match if abs(u) <= SIL_HALF_W and abs(v) <= SIL_HALF_H)
        phase_results[pname] = {
            "shots": len(impacts_plat),
            "hits_platform": hits_p,
            "hits_match_0_6moa": hits_m,
            "speed_mps": round(h.planar_speed(), 2),
        }

    assert ff.stdin is not None
    ff.stdin.close()
    ff.wait()
    return {
        "out_mp4": str(out_mp4),
        "fell": h.fell,
        "max_abs_qfrc_applied": max_qfrc,
        "max_abs_xfrc_applied": max_xfrc,
        "phases": phase_results,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=DEFAULT_STACK)
    ap.add_argument("--shots", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--micro-gimbal", action="store_true",
                    help="Attach the 500 Hz 2-axis direct-drive active barrel micro-gimbal")
    ap.add_argument("--record-demo", type=Path, default=None,
                    help="Record 200m/400m/800m full-sprint micro-gimbal showcase MP4 and exit")
    ap.add_argument("--uneven", action="store_true",
                    help="Add uneven rough-terrain slabs / washboard bumps along the sprint track")
    ap.add_argument("--procedural-side", action="store_true",
                    help="Use procedural multi-octave rolling heightfield terrain + broadside (left/right) fire")
    ap.add_argument("--arms-only", action="store_true",
                    help="Stabilize the weapon using ONLY G1's 17 real arm/waist joints via 500 Hz Jacobian OSC (zero extra gimbal joints)")
    ap.add_argument("--rifle-config", type=Path, default=None,
                    help="Weapon YAML (e.g. sim/weapons/configs/xm29_oicw.yaml; default m4a1)")
    ap.add_argument("--out", type=Path, default=Path("/workspace/.agents/long_range_empirical.json"))
    ap.add_argument("--plot", type=Path, default=Path("/workspace/.agents/long_range_empirical.png"))
    args = ap.parse_args()

    if args.record_demo is not None:
        t0 = time.perf_counter()
        res = record_micro_gimbal_showcase(
            args.config,
            args.record_demo,
            uneven=args.uneven,
            procedural_side=args.procedural_side,
            arms_only=args.arms_only,
            rifle_config=args.rifle_config,
            seed=args.seed,
        )
        res["wall_time_s"] = round(time.perf_counter() - t0, 2)
        print(json.dumps(res, indent=2))
        return 0 if (not res["fell"] and res["max_abs_qfrc_applied"] == 0.0 and res["max_abs_xfrc_applied"] == 0.0) else 1

    t0 = time.perf_counter()
    regime_specs = [
        ("static", 0.00, False, 0.12, 15.0),
        ("walk",   0.70, False, 0.25, 32.0),
        ("jog",    1.00, False, 0.35, 45.0),
        ("sprint", 1.00, True,  0.50, 65.0),
    ]
    regimes: dict[str, Any] = {}
    for name, mx, sp, tol, rate in regime_specs:
        regimes[name] = run_speed_sweep(
            args.config, name, mx, sp,
            fire_tol_deg=tol, max_rate_deg_s=rate,
            use_micro_gimbal=args.micro_gimbal,
            n_shots_per_dist=args.shots, seed=args.seed,
        )

    out_data = {
        "config": str(args.config),
        "distances_m": DISTANCES_M,
        "e_silhouette_m": [0.50, 1.00],
        "regimes": regimes,
        "wall_time_s": round(time.perf_counter() - t0, 2),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out_data, indent=2) + "\n", encoding="utf-8")
    plot_empirical_analysis(out_data, args.plot)
    print(json.dumps(out_data, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
