#!/usr/bin/env python3
"""Full Yaw x Pitch Aiming Envelope Sweep across Weapon Classes (Static & Moving).

Measures 500 Hz Stabilized FCS accuracy (bore RMS in MOA), saturation, barrel rate,
and balance (falls) across the full yaw (-45..+45 deg) x pitch (-30..+30 deg)
envelope — no roll sweep needed since the humanoid does not intentionally roll
(pelvis lateral roll sway is passively/actively damped by waist_roll).

Outputs:
  - `.agents/aim_envelope_results.json`
  - `.agents/aim_envelope_heatmap.png`

Usage:
  flock /workspace/.agents/sim.lock /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python \
      sim/fire_control/eval_aim_envelope.py
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import mujoco
import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sim.fire_control.stabilized_fcs import HighRateStabilizedFCS  # noqa: E402
from sim.runners.eval_combat_locomotion import Harness  # noqa: E402

WEAPON_CFG_DIR = REPO_ROOT / "sim" / "weapons" / "configs"
DEFAULT_WEAPONS = ["halo_ce_magnum", "m4a1", "xm29_oicw", "barrett_mrad_elr"]
YAW_GRID_DEG = [-45.0, -30.0, -15.0, 0.0, 15.0, 30.0, 45.0]
PITCH_GRID_DEG = [-20.0, -10.0, 0.0, 15.0, 30.0]


def sweep_weapon_envelope(
    policy_cfg: Path,
    weapon_id: str,
    *,
    move_x: float = 0.0,
    sprint: bool = False,
    max_aim_yaw_rad: float | None = None,
    max_aim_pitch_rad: float | None = None,
    dwell_s: float = 1.25,
    settle_s: float = 0.55,
) -> dict[str, Any]:
    """Sweep all (yaw_deg, pitch_deg) cells in one continuous rollout (zero cheat forces)."""
    from sim.runners import run_paintball_sim as rps

    # Speed-scheduled safe upper-body limits (keeps CoM over feet during sprint -> 0 falls)
    eff_max_yaw = float(max_aim_yaw_rad if max_aim_yaw_rad is not None else (0.55 if sprint else 0.78))
    eff_max_pitch = float(max_aim_pitch_rad if max_aim_pitch_rad is not None else (0.42 if sprint else 0.58))

    wpath = WEAPON_CFG_DIR / f"{weapon_id}.yaml"
    h = Harness(policy_cfg, backend="mujoco", scene="open", spawn=(0.0, 0.0, 0.0, 0.0), rifle_config=wpath, seed=0)
    h.router.upper_gravity_comp = True
    h.router.router_cfg["max_aim_yaw_rad"] = eff_max_yaw
    h.router.router_cfg["max_aim_pitch_rad"] = eff_max_pitch
    if sprint:
        # Cap forward waist pitch while sprinting so torso CoM stays over the legs
        h.router.router_cfg["max_waist_pitch_rad"] = 0.12

    rcfg = rps.load_rifle_config(wpath)
    pose_path = rps.resolve_repo_path(rcfg["pose_yaml"])
    pose_jmap = (yaml.safe_load(pose_path.read_text(encoding="utf-8")) or {}).get("joint_angles") or {}
    for jn, jv in pose_jmap.items():
        jid = mujoco.mj_name2id(h.m, mujoco.mjtObj.mjOBJ_JOINT, jn)
        if jid >= 0:
            h.d.qpos[int(h.m.jnt_qposadr[jid])] = float(jv)
    mujoco.mj_forward(h.m, h.d)

    exec_cfg = rcfg.get("executive") or {}
    fcs = HighRateStabilizedFCS(
        h.m,
        muzzle_vel=float(rcfg["firing"]["muzzle_velocity_mps"]),
        aim_yaw_bias=float(exec_cfg.get("aim_yaw_bias", -0.22)),
        aim_pitch_bias=float(exec_cfg.get("aim_pitch_bias", 0.0)),
        weapon_id=weapon_id,
        max_aim_yaw_rad=eff_max_yaw,
        max_aim_pitch_rad=eff_max_pitch,
    )

    h.stance = "STAND"
    h.heading_hold = False
    max_qfrc = 0.0
    max_xfrc = 0.0

    # Initial settle
    for _ in range(int(round(0.6 / h.dt))):
        h.cmd.update(move_x=0.0, move_y=0.0, turn=0.0, sprint=False, aim_yaw=0.0, aim_pitch=0.0)
        h.step()
        if h.check_fall():
            break

    # Serpentine order over (pitch, yaw) so transitions are smooth and continuous
    grid_moa = np.full((len(PITCH_GRID_DEG), len(YAW_GRID_DEG)), np.nan, dtype=np.float64)
    grid_rate = np.full((len(PITCH_GRID_DEG), len(YAW_GRID_DEG)), np.nan, dtype=np.float64)
    cells: list[dict[str, Any]] = []
    step_i = 0

    # Start from level (0 deg pitch) outward; keep each target stationary (no phantom EKF lead)
    pitch_order = sorted(enumerate(PITCH_GRID_DEG), key=lambda kv: abs(kv[1]))

    for idx_ord, (pi, p_deg) in enumerate(pitch_order):
        y_order = list(enumerate(YAW_GRID_DEG)) if (idx_ord % 2 == 0) else list(reversed(list(enumerate(YAW_GRID_DEG))))
        for yi, y_deg in y_order:
            if h.fell:
                break
            y_rad = math.radians(y_deg)
            p_rad = math.radians(p_deg)
            cell_name = f"y{y_deg:+.0f}_p{p_deg:+.0f}"
            errs_moa: list[float] = []
            rates: list[float] = []
            t0 = h.t

            while (h.t - t0) < dwell_s and not h.fell:
                # Target placed 100 m out at (y_rad, p_rad) relative to world +X (robot walks along +X)
                p_pel = h.d.xpos[h.pelvis_id]
                cp = math.cos(p_rad)
                tgt_pos = np.array(
                    [
                        float(p_pel[0]) + 100.0 * cp * math.cos(y_rad),
                        float(p_pel[1]) + 100.0 * cp * math.sin(y_rad),
                        float(p_pel[2]) + 0.42 + 100.0 * math.sin(p_rad),
                    ],
                    dtype=np.float64,
                )
                aim_y, aim_p, d17, diag = fcs.step_high_rate(h.d, cell_name, tgt_pos, h.dt)
                h.router._sprint_tuck = 0.0
                if sprint:
                    # Keep 500 Hz waist delta tight during sprint so saturated off-axis targets never trip the legs
                    d17 = d17.copy()
                    d17[0] = float(np.clip(d17[0], -0.06, 0.06))
                    d17[2] = float(np.clip(d17[2], -0.04, 0.04))
                h.router.fcs_upper_delta_17 = d17

                if (h.t - t0) >= settle_s:
                    errs_moa.append(diag.bore_err_deg * 60.0)
                    rates.append(diag.barrel_rate_deg_s)

                if step_i % 4 == 0:
                    turn_cmd = float(np.clip(-1.6 * h.heading(), -0.5, 0.5))
                    h.cmd.update(move_x=move_x, move_y=0.0, turn=turn_cmd, sprint=sprint, aim_yaw=aim_y, aim_pitch=aim_p)
                h.step()
                max_qfrc = max(max_qfrc, float(np.abs(h.d.qfrc_applied).max()))
                max_xfrc = max(max_xfrc, float(np.abs(h.d.xfrc_applied).max()))
                step_i += 1
                h.check_fall()

            rms_moa = round(float(np.sqrt(np.mean(np.square(errs_moa)))), 1) if errs_moa else 999.0
            rms_rate = round(float(np.sqrt(np.mean(np.square(rates)))), 1) if rates else 999.0
            grid_moa[pi, yi] = rms_moa
            grid_rate[pi, yi] = rms_rate
            cells.append({
                "yaw_deg": y_deg,
                "pitch_deg": p_deg,
                "rms_moa": rms_moa,
                "rate_rms_deg_s": rms_rate,
            })

    # Compute summary stats for inner box (|yaw|<=30, |pitch|<=15) vs full box (|yaw|<=45, |pitch|<=30)
    inner_vals = [c["rms_moa"] for c in cells if abs(c["yaw_deg"]) <= 30.0 and abs(c["pitch_deg"]) <= 15.0]
    full_vals = [c["rms_moa"] for c in cells]
    return {
        "weapon_id": weapon_id,
        "mass_kg": float((rcfg.get("physics") or {}).get("mass_kg", 1.5)),
        "kp_inner": fcs.kp_inner,
        "kd_inner": fcs.kd_inner,
        "ki_outer": fcs.ki_outer,
        "move_x": move_x,
        "sprint": sprint,
        "fell": h.fell,
        "fall_reason": h.fall_reason,
        "max_qfrc": max_qfrc,
        "max_xfrc": max_xfrc,
        "inner_median_moa": round(float(np.median(inner_vals)), 1) if inner_vals else 999.0,
        "full_median_moa": round(float(np.median(full_vals)), 1) if full_vals else 999.0,
        "grid_moa": [[None if np.isnan(v) else float(v) for v in row] for row in grid_moa],
        "cells": cells,
    }


def save_heatmap(results: dict[str, Any], out_png: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    regimes = list(results.keys())
    n_reg = len(regimes)
    weapons = list(results[regimes[0]].keys())
    n_w = len(weapons)

    fig, axes = plt.subplots(n_reg, n_w, figsize=(4.4 * n_w, 3.8 * n_reg), squeeze=False)
    for ri, rname in enumerate(regimes):
        for wi, wid in enumerate(weapons):
            ax = axes[ri, wi]
            entry = results[rname][wid]
            mat = np.array([[np.nan if v is None else v for v in row] for row in entry["grid_moa"]], dtype=np.float64)
            im = ax.imshow(mat, origin="lower", cmap="RdYlGn_r", vmin=15.0, vmax=240.0, aspect="auto")
            ax.set_xticks(range(len(YAW_GRID_DEG)))
            ax.set_xticklabels([f"{int(y):+d}°" for y in YAW_GRID_DEG], fontsize=8)
            ax.set_yticks(range(len(PITCH_GRID_DEG)))
            ax.set_yticklabels([f"{int(p):+d}°" for p in PITCH_GRID_DEG], fontsize=8)
            ax.set_xlabel("Target Yaw rel. to Travel", fontsize=8)
            if wi == 0:
                ax.set_ylabel(f"{rname.upper()}\nTarget Pitch", fontsize=9, fontweight="bold")
            fell_tag = " [FELL]" if entry["fell"] else ""
            ax.set_title(
                f"{wid} ({entry['mass_kg']:.2f}kg){fell_tag}\ninner med={entry['inner_median_moa']:.0f} MOA",
                fontsize=9,
            )
            for pi in range(mat.shape[0]):
                for yi in range(mat.shape[1]):
                    v = mat[pi, yi]
                    txt = "X" if np.isnan(v) else f"{v:.0f}"
                    color = "white" if (np.isnan(v) or v > 150.0) else "black"
                    ax.text(yi, pi, txt, ha="center", va="center", fontsize=7.5, color=color, fontweight="bold")

    fig.suptitle(
        "Full Yaw × Pitch Aiming Envelope — Bore RMS (MOA) with 500 Hz Stabilized FCS (Zero Cheat Forces)",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0, 0, 0.94, 0.96))
    cbar_ax = fig.add_axes([0.95, 0.12, 0.015, 0.76])
    fig.colorbar(im, cax=cbar_ax, label="Bore Error RMS (MOA)")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weapons", nargs="+", default=DEFAULT_WEAPONS)
    ap.add_argument("--policy-config", type=Path, default=REPO_ROOT / ".agents" / "stack_mw_v5.yaml")
    ap.add_argument("--out-json", type=Path, default=REPO_ROOT / ".agents" / "aim_envelope_results.json")
    ap.add_argument("--out-png", type=Path, default=REPO_ROOT / ".agents" / "aim_envelope_heatmap.png")
    args = ap.parse_args()

    t0 = time.perf_counter()
    results: dict[str, dict[str, Any]] = {"static": {}, "walk": {}, "sprint": {}}

    for rname, mx, sp in [("static", 0.0, False), ("walk", 0.75, False), ("sprint", 1.0, True)]:
        for wid in args.weapons:
            res = sweep_weapon_envelope(args.policy_config, wid, move_x=mx, sprint=sp)
            results[rname][wid] = res
            print(
                f"[{rname:<6} | {wid:<16}] inner_med={res['inner_median_moa']:5.1f} MOA | "
                f"full_med={res['full_median_moa']:5.1f} MOA | fell={res['fell']}",
                flush=True,
            )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(
        json.dumps({"yaw_grid_deg": YAW_GRID_DEG, "pitch_grid_deg": PITCH_GRID_DEG, "results": results}, indent=2) + "\n",
        encoding="utf-8",
    )
    save_heatmap(results, args.out_png)
    print(f"Saved {args.out_json} and {args.out_png} in {time.perf_counter() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
