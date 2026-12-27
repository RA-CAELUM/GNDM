#!/usr/bin/env python3
"""1-Hand Glock 17 Parkour FCS Optuna Optimizer, Matplotlib Report & Dense FFA Arena MP4 Recorder.

Zero cheat forces (`qfrc_applied == 0`, `xfrc_applied == 0`).
All plots are generated with `matplotlib` + `optuna` (zero custom PIL overlays).
Test video is recorded inside the dense 3-tier `parkour_ffa.xml` arena, tracks ONLY the
robot pelvis while rotating camera perspectives (never tracks the gun), and has zero HUD.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

PYDEPS = REPO_ROOT / ".agents" / "pydeps"
if PYDEPS.exists() and str(PYDEPS) not in sys.path:
    sys.path.append(str(PYDEPS))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
import optuna
import yaml

from sim.fire_control.stabilized_fcs import HighRateStabilizedFCS
from sim.runners.eval_combat_locomotion import Harness

optuna.logging.set_verbosity(optuna.logging.WARNING)

# 5 demanding 1-hand parkour FCS stages:
# (name, move_x, move_y, sprint, yaw_deg, pitch_deg, dur_s, settle_s, weight, push_pulse)
PARKOUR_1H_STAGES = [
    ("sprint_level",  1.00,  0.00, True,    0.0,   0.0, 2.0, 0.6, 0.22, False),
    ("strafe_L_hi",   0.00,  1.00, False, +22.0, +24.0, 2.0, 0.6, 0.22, False),
    ("strafe_R_lo",   0.00, -1.00, False, -22.0, -14.0, 2.0, 0.6, 0.20, False),
    ("diag_cut_up",   0.75,  0.75, False, -18.0, +20.0, 2.0, 0.6, 0.20, False),
    ("push_recover",  0.80, -0.60, False, +25.0, +10.0, 2.2, 1.1, 0.16, True),
]

DEFAULT_1H_PARAMS = {
    "kp_inner": 5.5,
    "kd_inner": 0.42,
    "ki_outer": 2.0,
    "w_waist_yaw": 0.50,
    "w_sh_pitch": 0.68,
    "w_wrist": 0.36,
    "alpha_rate": 0.35,
}


class Parkour1HFCSEvaluator:
    def __init__(self, policy_cfg: Path, weapon_id: str = "halo_ce_magnum_1h") -> None:
        from sim.runners import run_paintball_sim as rps

        self.policy_cfg = policy_cfg
        self.weapon_id = weapon_id
        self.wpath = REPO_ROOT / "sim" / "weapons" / "configs" / f"{weapon_id}.yaml"
        self.rcfg = rps.load_rifle_config(self.wpath)
        self.muzzle_vel = float(self.rcfg["firing"]["muzzle_velocity_mps"])
        exec_cfg = self.rcfg.get("executive") or {}
        self.aim_yaw_bias = float(exec_cfg.get("aim_yaw_bias", -0.04))
        self.aim_pitch_bias = float(exec_cfg.get("aim_pitch_bias", 0.02))
        pose_path = rps.resolve_repo_path(self.rcfg["pose_yaml"])
        self.pose_jmap = (yaml.safe_load(pose_path.read_text(encoding="utf-8")) or {}).get("joint_angles") or {}

    def _make_harness_and_fcs(
        self,
        params: dict[str, float],
        *,
        scene: str = "open",
        spawn: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
    ) -> tuple[Harness, HighRateStabilizedFCS]:
        from sim.runners import run_paintball_sim as rps

        if scene == "parkour_ffa":
            rps.SCENE_FILES["parkour_ffa"] = REPO_ROOT / "sim" / "mjcf" / "scenes" / "parkour_ffa.xml"

        h = Harness(
            self.policy_cfg,
            backend="mujoco",
            scene=scene,
            spawn=spawn,
            rifle_config=self.wpath,
            seed=0,
        )
        h.router.upper_gravity_comp = True
        h.router.router_cfg["max_aim_yaw_rad"] = 0.68
        h.router.router_cfg["max_aim_pitch_rad"] = 0.56
        for jn, jv in self.pose_jmap.items():
            jid = mujoco.mj_name2id(h.m, mujoco.mjtObj.mjOBJ_JOINT, jn)
            if jid >= 0:
                h.d.qpos[int(h.m.jnt_qposadr[jid])] = float(jv)
        mujoco.mj_forward(h.m, h.d)
        fcs = HighRateStabilizedFCS(
            h.m,
            muzzle_vel=self.muzzle_vel,
            aim_yaw_bias=self.aim_yaw_bias,
            aim_pitch_bias=self.aim_pitch_bias,
            kp_inner=params["kp_inner"],
            kd_inner=params["kd_inner"],
            ki_outer=params["ki_outer"],
            w_waist_yaw=params["w_waist_yaw"],
            w_sh_pitch=params["w_sh_pitch"],
            w_wrist=params["w_wrist"],
            alpha_rate=params["alpha_rate"],
            max_aim_yaw_rad=0.68,
            max_aim_pitch_rad=0.56,
        )
        h.stance = "STAND"
        h.heading_hold = False
        return h, fcs

    def evaluate(
        self,
        params: dict[str, float],
        *,
        trial: optuna.Trial | None = None,
        record_trace: bool = False,
    ) -> dict[str, Any]:
        h, fcs = self._make_harness_and_fcs(params, scene="open")
        for _ in range(int(round(0.45 / h.dt))):
            h.cmd.update(move_x=0.0, move_y=0.0, turn=0.0, sprint=False, aim_yaw=0.0, aim_pitch=0.0)
            h.step()
            if h.check_fall():
                break

        stages_out: dict[str, dict[str, float]] = {}
        trace: list[dict[str, float]] = []
        step_i = 0
        weighted_score = 0.0
        total_w = 0.0
        max_cheat_qfrc = 0.0
        max_cheat_xfrc = 0.0

        for s_idx, (sname, mx, my, sp, y_deg, p_deg, dur, settle, wt, push_pulse) in enumerate(PARKOUR_1H_STAGES):
            if h.fell:
                break
            y_rad, p_rad = math.radians(y_deg), math.radians(p_deg)
            cp = math.cos(p_rad)
            errs_deg, rates, speeds, zs = [], [], [], []
            t0 = h.t
            while (h.t - t0) < dur and not h.fell:
                el = h.t - t0
                p_pel = h.d.xpos[h.pelvis_id]
                tgt_pos = np.array(
                    [
                        float(p_pel[0]) + 100.0 * cp * math.cos(y_rad),
                        float(p_pel[1]) + 100.0 * cp * math.sin(y_rad),
                        float(p_pel[2]) + 0.42 + 100.0 * math.sin(p_rad),
                    ],
                    dtype=np.float64,
                )
                rh_push = bool(push_pulse and (0.35 <= el <= 0.75))
                aim_y, aim_p, d17, diag = fcs.step_high_rate(
                    h.d,
                    sname,
                    tgt_pos,
                    h.dt,
                    one_handed_parkour=True,
                    right_hand_push=rh_push,
                )
                h.router._sprint_tuck = 0.0
                h.router.fcs_upper_delta_17 = d17

                max_cheat_qfrc = max(max_cheat_qfrc, float(np.max(np.abs(h.d.qfrc_applied))))
                max_cheat_xfrc = max(max_cheat_xfrc, float(np.max(np.abs(h.d.xfrc_applied))))

                spd = float(np.hypot(h.d.qvel[0], h.d.qvel[1]))
                if el >= settle:
                    errs_deg.append(float(diag.bore_err_deg))
                    rates.append(float(diag.barrel_rate_deg_s))
                    speeds.append(spd)
                    zs.append(float(p_pel[2]))
                if record_trace and step_i % 4 == 0:
                    trace.append({
                        "t": round(float(h.t), 3),
                        "speed_mps": round(spd, 3),
                        "err_deg": round(float(diag.bore_err_deg), 3),
                        "rate_deg_s": round(float(diag.barrel_rate_deg_s), 2),
                    })
                if step_i % 4 == 0:
                    turn_cmd = float(np.clip(-1.5 * h.heading(), -0.45, 0.45))
                    h.cmd.update(move_x=mx, move_y=my, turn=turn_cmd, sprint=sp, aim_yaw=aim_y, aim_pitch=aim_p)
                h.step()
                step_i += 1
                h.check_fall()

            rms_deg = float(np.sqrt(np.mean(np.square(errs_deg)))) if errs_deg else 30.0
            p95_deg = float(np.percentile(errs_deg, 95)) if errs_deg else 45.0
            rms_rate = float(np.sqrt(np.mean(np.square(rates)))) if rates else 999.0
            spd_mean = float(np.mean(speeds)) if speeds else 0.0
            spd_peak = float(np.max(speeds)) if speeds else 0.0
            bob_cm = float(np.std(zs) * 100.0) if zs else 0.0
            stages_out[sname] = {
                "speed_mean_mps": round(spd_mean, 3),
                "speed_peak_mps": round(spd_peak, 3),
                "rms_deg": round(rms_deg, 3),
                "rms_moa": round(rms_deg * 60.0, 1),
                "p95_deg": round(p95_deg, 3),
                "barrel_rate_deg_s": round(rms_rate, 2),
                "bob_cm": round(bob_cm, 2),
            }
            stage_obj = rms_deg * 60.0 + 0.35 * rms_rate
            weighted_score += wt * stage_obj
            total_w += wt
            if trial is not None and not h.fell and s_idx in (1, 2, 3):
                trial.report(weighted_score / max(total_w, 1e-6), step=s_idx)
                if trial.should_prune():
                    raise optuna.TrialPruned()

        obj = (weighted_score / max(total_w, 1e-6)) if (not h.fell and total_w > 0) else 2500.0
        return {
            "objective": round(float(obj), 3),
            "fell": bool(h.fell),
            "max_cheat_qfrc": max_cheat_qfrc,
            "max_cheat_xfrc": max_cheat_xfrc,
            "stages": stages_out,
            "trace": trace if record_trace else [],
        }

    def record_parkour_ffa_video(
        self,
        params: dict[str, float],
        mp4_path: Path,
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
    ) -> dict[str, Any]:
        """Record clean HUD-free MP4 inside dense `parkour_ffa.xml`, tracking ONLY robot pelvis with rotating perspectives."""
        meta_path = REPO_ROOT / "sim" / "mjcf" / "scenes" / "parkour_ffa_meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        bullseyes = {b["id"]: np.array(b["pos"], dtype=np.float64) for b in meta["bullseyes"]}
        # Extract ground-level obstacles (z_min < 1.35 m) for fast numpy 2D SDF repulsion steering
        obs_c = np.array([[o[0], o[1]] for o in meta["obstacles"] if (o[2] - o[5]) < 1.35], dtype=np.float64)
        obs_h = np.array([[o[3], o[4]] for o in meta["obstacles"] if (o[2] - o[5]) < 1.35], dtype=np.float64)

        def _sdf_repulsion_world(px: float, py: float, margin: float = 1.75) -> tuple[float, float]:
            rx, ry = 0.0, 0.0
            # Outer boundary walls at +/- 16.0 m
            if px < -14.2:
                rx += (-14.2 - px) * 1.8
            elif px > 14.2:
                rx -= (px - 14.2) * 1.8
            if py < -14.2:
                ry += (-14.2 - py) * 1.8
            elif py > 14.2:
                ry -= (py - 14.2) * 1.8
            if len(obs_c):
                dx = px - obs_c[:, 0]
                dy = py - obs_c[:, 1]
                qx = np.abs(dx) - obs_h[:, 0]
                qy = np.abs(dy) - obs_h[:, 1]
                ox = np.maximum(qx, 0.0)
                oy = np.maximum(qy, 0.0)
                dist = np.hypot(ox, oy) + np.minimum(np.maximum(qx, qy), 0.0)
                close = np.where(dist < margin)[0]
                for idx in close:
                    d_i = max(float(dist[idx]), 0.05)
                    w = ((margin - d_i) / margin) ** 1.35
                    if qx[idx] > qy[idx]:
                        nx, ny = math.copysign(1.0, dx[idx]), 0.0
                    else:
                        nx, ny = 0.0, math.copysign(1.0, dy[idx])
                    rx += 2.2 * w * nx
                    ry += 2.2 * w * ny
            return rx, ry

        # Spawn in clear Tier-0 SW pocket (-12.8, -13.5) facing +0.55 rad directly into the dense 3-tier arena!
        spawn_yaw = 0.55
        h, fcs = self._make_harness_and_fcs(
            params,
            scene="parkour_ffa",
            spawn=(-12.8, -13.5, 0.0, spawn_yaw),
        )
        h.m.vis.global_.offwidth = max(h.m.vis.global_.offwidth, width)
        h.m.vis.global_.offheight = max(h.m.vis.global_.offheight, height)
        renderer = mujoco.Renderer(h.m, height, width)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE

        mp4_path.parent.mkdir(parents=True, exist_ok=True)
        ff = subprocess.Popen(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "rgb24",
                "-s", f"{width}x{height}", "-r", str(fps),
                "-i", "-", "-c:v", "libx264", "-preset", "medium", "-pix_fmt", "yuv420p", "-crf", "19",
                str(mp4_path),
            ],
            stdin=subprocess.PIPE,
        )

        # 16s dense-arena Gun-Fu maneuver showcase with SDF obstacle avoidance:
        # Actively engages real Tier-0 (T05), Tier-1 (T13, T17), and Tier-2 (T19, T22) bullseyes!
        schedule = [
            # (t0, t1, mx, my, sprint, target_id, rh_push)
            ( 0.0,  0.6,  0.00,  0.00, False, "T13", False),
            ( 0.6,  3.6,  0.85,  0.20, True,  "T13", False),  # Fast approach tracking Tier-1 deck target
            ( 3.6,  6.8,  0.00,  1.00, False, "T19", False),  # Fast left strafe snapping UP to Tier-2 citadel
            ( 6.8, 10.0,  0.00, -1.00, False, "T05", False),  # Fast right strafe snapping DOWN to Tier-0 alley
            (10.0, 13.0, -0.45,  0.80, False, "T17", False),  # Diagonal retreat-cut engaging Tier-1 jump pad
            (13.0, 16.0,  0.55, -0.75, False, "T22", False),  # Forward-right cut snapping UP to Tier-2 skybridge
        ]
        total_s = 16.0
        n_frames = int(round(total_s * fps))
        substeps_per_frame = max(1, int(round((1.0 / fps) / h.dt)))
        step_i = 0
        max_cheat_qfrc = 0.0
        max_cheat_xfrc = 0.0
        peak_speed = 0.0
        errs_all = []

        # Smooth pelvis tracker (NEVER tracks the gun!)
        lookat = h.d.xpos[h.pelvis_id].copy() + np.array([0.0, 0.0, 0.15])
        for _ in range(n_frames):
            t_now = h.t
            mx = my = 0.0
            sp = False
            tgt_id = "T13"
            rh_push = False
            for t0, t1, _mx, _my, _sp, _tid, _rh in schedule:
                if t0 <= t_now < t1:
                    mx, my, sp, tgt_id, rh_push = _mx, _my, _sp, _tid, _rh
                    break
            tgt_pos = bullseyes[tgt_id]

            for _ in range(substeps_per_frame):
                aim_y, aim_p, d17, diag = fcs.step_high_rate(
                    h.d,
                    tgt_id,
                    tgt_pos,
                    h.dt,
                    one_handed_parkour=True,
                    right_hand_push=rh_push,
                )
                h.router._sprint_tuck = 0.0
                h.router.fcs_upper_delta_17 = d17
                max_cheat_qfrc = max(max_cheat_qfrc, float(np.max(np.abs(h.d.qfrc_applied))))
                max_cheat_xfrc = max(max_cheat_xfrc, float(np.max(np.abs(h.d.xfrc_applied))))
                if h.t >= 0.8:
                    errs_all.append(float(diag.bore_err_deg))
                peak_speed = max(peak_speed, float(np.hypot(h.d.qvel[0], h.d.qvel[1])))

                if step_i % 4 == 0:
                    p_pel = h.d.xpos[h.pelvis_id]
                    hdg = h.heading()
                    rx_w, ry_w = _sdf_repulsion_world(float(p_pel[0]), float(p_pel[1]))
                    # Rotate world repulsion vector into robot body frame
                    ch, sh = math.cos(hdg), math.sin(hdg)
                    rx_b = ch * rx_w + sh * ry_w
                    ry_b = -sh * rx_w + ch * ry_w
                    cmd_mx = float(np.clip(mx + rx_b, -0.75, 1.0))
                    cmd_my = float(np.clip(my + ry_b, -1.0, 1.0))
                    # Keep torso oriented smoothly toward the active target's azimuth
                    des_yaw = math.atan2(tgt_pos[1] - p_pel[1], tgt_pos[0] - p_pel[0])
                    yaw_err = math.atan2(math.sin(des_yaw - hdg), math.cos(des_yaw - hdg))
                    turn_c = float(np.clip(1.6 * yaw_err, -0.65, 0.65))
                    h.cmd.update(move_x=cmd_mx, move_y=cmd_my, turn=turn_c, sprint=sp and (abs(rx_b) < 0.35), aim_yaw=aim_y, aim_pitch=aim_p)
                h.step()
                step_i += 1
                h.check_fall()

            # Track ONLY the robot pelvis and smoothly rotate camera perspective!
            pel_target = h.d.xpos[h.pelvis_id] + np.array([0.0, 0.0, 0.15])
            lookat = 0.80 * lookat + 0.20 * pel_target
            cam.lookat[:] = lookat
            cam.azimuth = (20.0 + h.t * 26.0) % 360.0
            cam.elevation = -16.0 - 7.0 * math.sin(h.t * 0.48)
            cam.distance = 3.1 + 0.55 * math.cos(h.t * 0.38)
            renderer.update_scene(h.d, cam)
            rgb = renderer.render()
            assert ff.stdin is not None
            ff.stdin.write(rgb.tobytes())

        assert ff.stdin is not None
        ff.stdin.close()
        ff.wait()
        return {
            "mp4": str(mp4_path),
            "frames": n_frames,
            "duration_s": round(total_s, 1),
            "peak_planar_speed_mps": round(peak_speed, 3),
            "mean_bore_err_deg": round(float(np.mean(errs_all)), 3) if errs_all else 0.0,
            "fell": bool(h.fell),
            "max_cheat_qfrc": max_cheat_qfrc,
            "max_cheat_xfrc": max_cheat_xfrc,
        }


def make_matplotlib_report(
    study: optuna.Study,
    baseline: dict[str, Any],
    tuned: dict[str, Any],
    out_png: Path,
) -> dict[str, float]:
    """Generate a clean 4-panel matplotlib scientific figure (zero custom PIL overlays)."""
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.5), dpi=160)
    fig.suptitle(
        "GNDM 1-Hand Glock 17 Parkour FCS — Optuna TPE Multi-Elevation Quantification",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: Optuna convergence curve
    ax = axes[0, 0]
    trials_ok = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE and t.value is not None and t.value < 2000]
    xs = [t.number for t in trials_ok]
    ys = [float(t.value) for t in trials_ok]
    best_so_far = np.minimum.accumulate(ys) if ys else []
    ax.scatter(xs, ys, s=36, alpha=0.65, color="#3b82f6", label="Trial objective")
    if len(best_so_far):
        ax.plot(xs, best_so_far, color="#dc2626", linewidth=2.2, label=f"Best = {best_so_far[-1]:.1f}")
    ax.axhline(baseline["objective"], color="#64748b", linestyle="--", linewidth=1.4, label=f"Baseline = {baseline['objective']:.1f}")
    ax.set_title("A. Optuna TPE Convergence (MOA + 0.35·Rate)")
    ax.set_xlabel("Trial #")
    ax.set_ylabel("Composite Objective (lower is better)")
    ax.legend(frameon=True, fontsize=9)

    # Panel B: Parameter importances (fANOVA)
    ax = axes[0, 1]
    try:
        imp = optuna.importance.get_param_importances(study)
    except Exception:
        imp = {k: 1.0 / len(DEFAULT_1H_PARAMS) for k in DEFAULT_1H_PARAMS}
    names = list(imp.keys())[::-1]
    vals = [imp[k] for k in names]
    ax.barh(names, vals, color="#0ea5e9", edgecolor="#0369a1", alpha=0.85)
    ax.set_title("B. Hyperparameter Importance (Optuna fANOVA)")
    ax.set_xlabel("Relative Importance")
    ax.set_xlim(0.0, max(vals) * 1.18 if vals else 1.0)
    for idx_b, v_b in enumerate(vals):
        ax.text(v_b + 0.01, idx_b, f"{v_b*100:.1f}%", va="center", fontsize=9)

    # Panel C: Before vs. After RMS aiming error (MOA) across all 5 parkour regimes
    ax = axes[1, 0]
    stage_names = [s[0] for s in PARKOUR_1H_STAGES]
    b_moa = [baseline["stages"].get(s, {}).get("rms_moa", 0.0) for s in stage_names]
    t_moa = [tuned["stages"].get(s, {}).get("rms_moa", 0.0) for s in stage_names]
    x_pos = np.arange(len(stage_names))
    w_bar = 0.36
    bars_b = ax.bar(x_pos - w_bar / 2, b_moa, w_bar, label="Baseline 1H FCS", color="#94a3b8")
    bars_t = ax.bar(x_pos + w_bar / 2, t_moa, w_bar, label="Optuna-Tuned 1H FCS", color="#16a34a")
    ax.set_title("C. Multi-Elevation Aiming Dispersion Before vs. After (MOA)")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(stage_names, rotation=12, ha="right")
    ax.set_ylabel("RMS Bore Error (MOA, lower is better)")
    ax.legend(frameon=True, fontsize=9)
    for bar in list(bars_b) + list(bars_t):
        h_v = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h_v + 1.5, f"{h_v:.0f}", ha="center", va="bottom", fontsize=8)

    # Panel D: Time-series bore error & planar speed across the 5 parkour maneuvers
    ax = axes[1, 1]
    tb = [p["t"] for p in baseline["trace"]]
    eb = [p["err_deg"] for p in baseline["trace"]]
    tt = [p["t"] for p in tuned["trace"]]
    et = [p["err_deg"] for p in tuned["trace"]]
    sp = [p["speed_mps"] for p in tuned["trace"]]
    ax.plot(tb, eb, color="#94a3b8", alpha=0.75, linewidth=1.3, label="Baseline Bore Error (deg)")
    ax.plot(tt, et, color="#16a34a", linewidth=1.6, label="Tuned Bore Error (deg)")
    ax.set_title("D. Live Bore Error & Robot Speed Across Parkour Regimes")
    ax.set_xlabel("Simulation Time (s)")
    ax.set_ylabel("Bore Error (deg)")
    ax2 = ax.twinx()
    ax2.plot(tt, sp, color="#2563eb", linestyle=":", linewidth=1.5, alpha=0.85, label="Robot Speed (m/s)")
    ax2.set_ylabel("Planar Speed (m/s)", color="#2563eb")
    ax2.tick_params(axis="y", labelcolor="#2563eb")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper right", frameon=True, fontsize=8)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)
    return {k: round(float(v), 4) for k, v in imp.items()}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=REPO_ROOT / ".agents" / "stack_apex_v7.yaml")
    ap.add_argument("--weapon", type=str, default="halo_ce_magnum_1h")
    ap.add_argument("--trials", type=int, default=24)
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / ".agents")
    ap.add_argument("--record-only", action="store_true", help="Reuse best_params from existing report JSON and re-record MP4")
    args = ap.parse_args()

    ev = Parkour1HFCSEvaluator(args.config, weapon_id=args.weapon)
    out_json = args.out_dir / "glock_1h_parkour_fcs_report.json"
    mp4_path = args.out_dir / "parkour_ffa_glock_1h_test.mp4"
    if args.record_only and out_json.exists():
        report = json.loads(out_json.read_text(encoding="utf-8"))
        best_params = report["best_params"]
        print(f"[Parkour1H-FCS] --record-only: filming dense FFA parkour MP4 -> {mp4_path}", flush=True)
        vid_info = ev.record_parkour_ffa_video(best_params, mp4_path)
        report["video"] = vid_info
        out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(
            f"[Parkour1H-FCS] Video: peak_speed={vid_info['peak_planar_speed_mps']} m/s | "
            f"mean_bore_err={vid_info['mean_bore_err_deg']} deg | fell={vid_info['fell']} | "
            f"cheat_qfrc={vid_info['max_cheat_qfrc']} cheat_xfrc={vid_info['max_cheat_xfrc']}",
            flush=True,
        )
        return 0
    print(f"[Parkour1H-FCS] Evaluating baseline 1-hand FCS on {args.config.name} ({args.weapon})...", flush=True)
    baseline = ev.evaluate(DEFAULT_1H_PARAMS, record_trace=True)
    print(f"[Parkour1H-FCS] Baseline obj={baseline['objective']:.2f} stages={baseline['stages']}", flush=True)

    sampler = optuna.samplers.TPESampler(seed=42)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=6, n_warmup_steps=1)
    study = optuna.create_study(direction="minimize", sampler=sampler, pruner=pruner)
    study.enqueue_trial(DEFAULT_1H_PARAMS)

    def _objective(trial: optuna.Trial) -> float:
        p = {
            "kp_inner": trial.suggest_float("kp_inner", 2.5, 11.0),
            "kd_inner": trial.suggest_float("kd_inner", 0.12, 1.10),
            "ki_outer": trial.suggest_float("ki_outer", 0.5, 5.0),
            "w_waist_yaw": trial.suggest_float("w_waist_yaw", 0.25, 0.85),
            "w_sh_pitch": trial.suggest_float("w_sh_pitch", 0.35, 0.92),
            "w_wrist": trial.suggest_float("w_wrist", 0.15, 0.60),
            "alpha_rate": trial.suggest_float("alpha_rate", 0.15, 0.65),
        }
        res = ev.evaluate(p, trial=trial)
        return float(res["objective"])

    print(f"[Parkour1H-FCS] Running {args.trials} Optuna TPE trials...", flush=True)
    study.optimize(_objective, n_trials=args.trials, show_progress_bar=False)
    best_params = {k: round(float(v), 4) for k, v in study.best_params.items()}
    print(f"[Parkour1H-FCS] Best trial #{study.best_trial.number}: obj={study.best_value:.2f} params={best_params}", flush=True)

    tuned = ev.evaluate(best_params, record_trace=True)
    out_png = args.out_dir / "glock_1h_parkour_fcs_analysis.png"
    importances = make_matplotlib_report(study, baseline, tuned, out_png)

    mp4_path = args.out_dir / "parkour_ffa_glock_1h_test.mp4"
    print(f"[Parkour1H-FCS] Recording rotating-camera dense FFA parkour footage -> {mp4_path}", flush=True)
    vid_info = ev.record_parkour_ffa_video(best_params, mp4_path)

    report = {
        "policy_config": str(args.config),
        "weapon": args.weapon,
        "one_handed_parkour": True,
        "n_trials": args.trials,
        "baseline": {k: v for k, v in baseline.items() if k != "trace"},
        "tuned": {k: v for k, v in tuned.items() if k != "trace"},
        "best_params": best_params,
        "param_importances": importances,
        "video": vid_info,
        "plot_png": str(out_png),
    }
    out_json = args.out_dir / "glock_1h_parkour_fcs_report.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[Parkour1H-FCS] COMPLETE! Report={out_json} Plot={out_png} Video={mp4_path}", flush=True)
    print(
        f"[Parkour1H-FCS] Video: peak_speed={vid_info['peak_planar_speed_mps']} m/s | "
        f"mean_bore_err={vid_info['mean_bore_err_deg']} deg | fell={vid_info['fell']} | "
        f"cheat_qfrc={vid_info['max_cheat_qfrc']} cheat_xfrc={vid_info['max_cheat_xfrc']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
