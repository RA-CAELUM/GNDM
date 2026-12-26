#!/usr/bin/env python3
"""Headless pure-MuJoCo strafing benchmark: speed, left/right symmetry, heading hold, and smoothness.

Evaluates any `StairPolicyRouter` stack config across:
  - Pure Left Strafe (+0.6, +1.0, +1.25 m/s)
  - Pure Right Strafe (-0.6, -1.0, -1.25 m/s)
  - Diagonal Strafe (vx=+0.6, vy=+/-0.8 m/s)
  - Circle Strafe (vy=+/-0.8 m/s, wz=-/+0.4 rad/s)

Zero cheat forces: drives `StairPolicyRouter` via `EvalHarness(backend="mujoco")`.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sim.runners.eval_combat_locomotion import Harness as EvalHarness


def _body_vel_xy(h: EvalHarness) -> tuple[float, float, float, float, float]:
    """Return (vx_b, vy_b, yaw, roll_deg, pitch_deg, z) from pelvis state."""
    R = h.d.xmat[h.router._pelvis_id].reshape(3, 3)
    vw = h.d.qvel[:3]
    vb = R.T @ vw
    yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
    roll = math.degrees(math.atan2(float(R[2, 1]), float(R[2, 2])))
    pitch = math.degrees(math.asin(float(np.clip(-R[2, 0], -1.0, 1.0))))
    return float(vb[0]), float(vb[1]), yaw, roll, pitch


def run_strafe_trial(
    config: Path,
    name: str,
    vx_cmd: float,
    vy_cmd: float,
    wz_cmd: float,
    dur_s: float = 4.0,
    settle_s: float = 1.0,
) -> dict[str, Any]:
    h = EvalHarness(config=config, scene="open", backend="mujoco", seed=42)
    h.heading_hold = False
    max_vx = float(h.router.pol_cfg.get("max_lin_vel_x", 0.5))
    max_vy = float(h.router.pol_cfg.get("max_lin_vel_y", 0.5))
    max_wz = float(h.router.pol_cfg.get("max_ang_vel_z", 0.65))
    mx = float(np.clip(vx_cmd / max(max_vx, 1e-3), -1.0, 1.0))
    my = float(np.clip(vy_cmd / max(max_vy, 1e-3), -1.0, 1.0))
    mt = float(np.clip(wz_cmd / max(max_wz, 1e-3), -1.0, 1.0))

    # Settle upright for 1.0s
    h.cmd.update(move_x=0.0, move_y=0.0, turn=0.0, sprint=False)
    h.run(settle_s)
    _, _, yaw0, _, _ = _body_vel_xy(h)

    vxs, vys, rolls, pitches, zs, yaws = [], [], [], [], [], []
    h.cmd.update(move_x=mx, move_y=my, turn=mt, sprint=False)
    t_start = h.t

    def _rec(hh: EvalHarness) -> None:
        if hh.t - t_start >= 0.8:
            vx_b, vy_b, yw, rl, pt = _body_vel_xy(hh)
            vxs.append(vx_b)
            vys.append(vy_b)
            rolls.append(rl)
            pitches.append(pt)
            zs.append(float(hh.d.xpos[hh.router._pelvis_id][2]))
            dy = math.atan2(math.sin(yw - yaw0), math.cos(yw - yaw0))
            yaws.append(math.degrees(dy))

    ok = h.run(dur_s, on_step=_rec)
    fell = not ok

    if not vys:
        return {"name": name, "fell": True, "vy_cmd": vy_cmd, "vy_mean": 0.0, "vy_track_pct": 0.0}

    vy_mean = float(np.mean(vys))
    vy_std = float(np.std(vys))
    vx_mean = float(np.mean(vxs))
    rp_rms = float(math.sqrt(np.mean(np.square(rolls)) + np.mean(np.square(pitches))))
    bob_cm = float(np.std(zs) * 100.0)
    yaw_drift = float(abs(yaws[-1])) if abs(wz_cmd) < 1e-3 else float(np.max(np.abs(yaws)))
    track_pct = (100.0 * vy_mean / vy_cmd) if abs(vy_cmd) > 1e-3 else 100.0
    return {
        "name": name,
        "fell": fell,
        "vx_cmd": round(vx_cmd, 2),
        "vy_cmd": round(vy_cmd, 2),
        "wz_cmd": round(wz_cmd, 2),
        "vy_mean": round(vy_mean, 3),
        "vy_std": round(vy_std, 3),
        "vx_mean": round(vx_mean, 3),
        "vy_track_pct": round(track_pct, 1),
        "rp_rms_deg": round(rp_rms, 2),
        "bob_rms_cm": round(bob_cm, 2),
        "yaw_drift_deg": round(yaw_drift, 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    trials = [
        ("strafe_L_0.6",   0.0,  0.60,  0.0),
        ("strafe_R_0.6",   0.0, -0.60,  0.0),
        ("strafe_L_1.0",   0.0,  1.00,  0.0),
        ("strafe_R_1.0",   0.0, -1.00,  0.0),
        ("strafe_L_1.25",  0.0,  1.25,  0.0),
        ("strafe_R_1.25",  0.0, -1.25,  0.0),
        ("diag_FL_0.8",    0.5,  0.80,  0.0),
        ("diag_FR_0.8",    0.5, -0.80,  0.0),
        ("circle_L_0.8",   0.0,  0.80, -0.35),
        ("circle_R_0.8",   0.0, -0.80,  0.35),
    ]
    results = []
    print(f"=== Strafe Benchmark: {args.config} ===", flush=True)
    print(f"{'Trial':<15} {'CmdVy':>6} {'ActVy':>6} {'Track%':>7} {'VyStd':>6} {'RP_RMS':>7} {'Bob_cm':>7} {'YawDrf':>7} {'Fell':>5}", flush=True)
    for name, vx, vy, wz in trials:
        r = run_strafe_trial(args.config, name, vx, vy, wz)
        results.append(r)
        print(
            f"{r['name']:<15} {r['vy_cmd']:>6.2f} {r['vy_mean']:>6.3f} {r['vy_track_pct']:>6.1f}% "
            f"{r.get('vy_std',0):>6.3f} {r.get('rp_rms_deg',0):>6.2f}d {r.get('bob_rms_cm',0):>6.2f} "
            f"{r.get('yaw_drift_deg',0):>6.1f}d {str(r['fell']):>5}",
            flush=True,
        )
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
