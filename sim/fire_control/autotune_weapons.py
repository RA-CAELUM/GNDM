#!/usr/bin/env python3
"""Multi-Weapon Empirical FCS Data Collector & PID Auto-Tuner.

Sweeps PID stabilization gains (kp_inner, kd_inner, ki_outer) across weapons in
`sim/weapons/configs/*.yaml` (pistols, SMGs, carbines, XM29, shotguns, LMGs, snipers)
using pure MuJoCo + multi-weapon COMBAT policy (`gndm_mw_stride_v5`) with zero cheat
forces, measuring:
  - Bore stabilization RMS (MOA) during static, walk, and sprint
  - Barrel angular rate RMS (deg/s)
  - Stability (0 falls)
  - Empirically optimal per-weapon gains saved to `sim/fire_control/weapon_fcs_gains.yaml`

Usage:
  flock /workspace/.agents/sim.lock /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python \\
      sim/fire_control/autotune_weapons.py [--weapons m4a1 xm29_oicw glock_17 bt_apc9 sig_sauer_mg338 barrett_mrad_elr]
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
from sim.runners.eval_combat_locomotion import EFFORT_LIMIT_29, Harness  # noqa: E402
from sim.sensors.localizer import _wrap_angle  # noqa: E402

WEAPON_CFG_DIR = REPO_ROOT / "sim" / "weapons" / "configs"
DEFAULT_GAINS_YAML = REPO_ROOT / "sim" / "fire_control" / "weapon_fcs_gains.yaml"

# Representative weapons spanning all classes & masses (0.3 kg pistol -> 3.0 kg sniper/LMG)
DEFAULT_WEAPONS = [
    "halo_ce_magnum",
    "bt_apc9",
    "m4a1",
    "sig_mcx_spear",
    "xm29_oicw",
    "uts_15",
    "sig_sauer_mg338",
    "barrett_mrad_elr",
]

# Gain grid to sweep empirically per weapon: (name, kp_inner, kd_inner, ki_outer)
GAIN_CANDIDATES = [
    ("nominal",   1.10, 0.085,  4.5),
    ("stiff",     2.05, 0.160,  7.5),
    ("high",      3.20, 0.220, 10.0),
    ("very_high", 4.50, 0.280, 12.0),
    ("ultra",     6.00, 0.340, 14.0),
]


def eval_weapon_gains(
    policy_cfg: Path,
    weapon_yaml: Path,
    *,
    kp_inner: float,
    kd_inner: float,
    ki_outer: float,
    seed: int = 0,
) -> dict[str, Any]:
    """Run a fast 5.0 s (1.5 s static + 1.5 s walk + 2.0 s sprint) empirical probe for one weapon + gain set."""
    from sim.runners import run_paintball_sim as rps

    h = Harness(policy_cfg, backend="mujoco", scene="open", spawn=(0.0, 0.0, 0.0, 0.0), rifle_config=weapon_yaml, seed=seed)
    h.router.upper_gravity_comp = True
    rcfg = rps.load_rifle_config(weapon_yaml)
    pose_path = rps.resolve_repo_path(rcfg["pose_yaml"])
    pose_jmap = (yaml.safe_load(pose_path.read_text(encoding="utf-8")) or {}).get("joint_angles") or {}

    # Initialize solved hold joints (zero initial weld strain)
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
        kp_inner=kp_inner,
        kd_inner=kd_inner,
        ki_outer=ki_outer,
    )

    tgt_pos = np.array([100.0, 0.0, 1.20], dtype=np.float64)
    h.stance = "STAND"
    h.heading_hold = False
    max_qfrc = 0.0
    max_xfrc = 0.0

    # Settle 0.6 s
    for _ in range(int(round(0.6 / h.dt))):
        h.cmd.update(move_x=0.0, move_y=0.0, turn=0.0, sprint=False, aim_yaw=0.0, aim_pitch=0.0)
        h.step()
        if h.check_fall():
            break

    # 3 short evaluation phases: static (1.4 s), walk (1.6 s), sprint (2.2 s)
    phases = [("static", 0.0, False, 1.4), ("walk", 0.75, False, 1.6), ("sprint", 1.0, True, 2.2)]
    errs: dict[str, list[float]] = {p[0]: [] for p in phases}
    rates: dict[str, list[float]] = {p[0]: [] for p in phases}
    step_i = 0

    for pname, mx, sp, dur in phases:
        if h.fell:
            break
        t0 = h.t
        while (h.t - t0) < dur and not h.fell:
            p_pel = h.d.xpos[h.pelvis_id]
            tgt_pos[0] = float(p_pel[0]) + 100.0
            aim_y, aim_p, d17, diag = fcs.step_high_rate(h.d, pname, tgt_pos, h.dt)
            h.router._sprint_tuck = 0.0
            h.router.fcs_upper_delta_17 = d17
            if (h.t - t0) >= 0.45:
                errs[pname].append(diag.bore_err_deg * 60.0)  # MOA
                rates[pname].append(diag.barrel_rate_deg_s)

            if step_i % 4 == 0:
                turn_cmd = float(np.clip(-1.4 * h.heading(), -0.45, 0.45))
                h.cmd.update(move_x=mx, move_y=0.0, turn=turn_cmd, sprint=sp, aim_yaw=aim_y, aim_pitch=aim_p)
            h.step()
            max_qfrc = max(max_qfrc, float(np.abs(h.d.qfrc_applied).max()))
            max_xfrc = max(max_xfrc, float(np.abs(h.d.xfrc_applied).max()))
            step_i += 1
            h.check_fall()

    def _rms(v: list[float]) -> float:
        return round(float(np.sqrt(np.mean(np.square(v)))), 2) if v else 999.0

    st_moa = _rms(errs["static"])
    wk_moa = _rms(errs["walk"])
    sp_moa = _rms(errs["sprint"])
    # Composite objective: weighted static + walk + sprint RMS (penalize falls heavily)
    score = 9999.0 if h.fell else round(0.25 * st_moa + 0.35 * wk_moa + 0.40 * sp_moa, 2)
    return {
        "fell": h.fell,
        "fall_reason": h.fall_reason,
        "max_qfrc": max_qfrc,
        "max_xfrc": max_xfrc,
        "static_rms_moa": st_moa,
        "walk_rms_moa": wk_moa,
        "sprint_rms_moa": sp_moa,
        "sprint_rate_rms_deg_s": _rms(rates["sprint"]),
        "composite_moa": score,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weapons", nargs="+", default=DEFAULT_WEAPONS)
    ap.add_argument("--all", action="store_true", help="Sweep all 17 weapons in sim/weapons/configs/")
    ap.add_argument("--policy-config", type=Path, default=REPO_ROOT / ".agents" / "stack_mw_v5.yaml")
    ap.add_argument("--out-json", type=Path, default=REPO_ROOT / ".agents" / "weapon_fcs_tuning.json")
    ap.add_argument("--out-yaml", type=Path, default=DEFAULT_GAINS_YAML)
    args = ap.parse_args()

    # Ensure multi-weapon policy stack config exists
    if not args.policy_config.exists():
        cfg = yaml.safe_load((REPO_ROOT / "sim/configs/stacks/soldier_2026-12-22e.yaml").read_text(encoding="utf-8"))
        cfg["checkpoint_path"] = "policies/checkpoints/gndm_mw_stride_v5/policy.onnx"
        args.policy_config.parent.mkdir(parents=True, exist_ok=True)
        args.policy_config.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    wids = (
        sorted(p.stem for p in WEAPON_CFG_DIR.glob("*.yaml") if not p.stem.endswith("_pose"))
        if args.all
        else args.weapons
    )

    t0 = time.perf_counter()
    full_data: dict[str, Any] = {}
    gains_table: dict[str, Any] = {}

    for wid in wids:
        wpath = WEAPON_CFG_DIR / f"{wid}.yaml"
        if not wpath.exists():
            continue
        wcfg = yaml.safe_load(wpath.read_text(encoding="utf-8")) or {}
        mass_kg = float((wcfg.get("physics") or {}).get("mass_kg", 1.5))
        cat = str(wcfg.get("weapon_category", "unknown"))

        trials = []
        for gname, kp, kd, ki in GAIN_CANDIDATES:
            r = eval_weapon_gains(args.policy_config, wpath, kp_inner=kp, kd_inner=kd, ki_outer=ki)
            r.update({"gain_set": gname, "kp_inner": kp, "kd_inner": kd, "ki_outer": ki})
            trials.append(r)

        best = min(trials, key=lambda x: x["composite_moa"])
        full_data[wid] = {"mass_kg": mass_kg, "category": cat, "best": best, "trials": trials}
        gains_table[wid] = {
            "mass_kg": mass_kg,
            "category": cat,
            "gain_set": best["gain_set"],
            "kp_inner": best["kp_inner"],
            "kd_inner": best["kd_inner"],
            "ki_outer": best["ki_outer"],
            "static_rms_moa": best["static_rms_moa"],
            "walk_rms_moa": best["walk_rms_moa"],
            "sprint_rms_moa": best["sprint_rms_moa"],
            "fell": best["fell"],
        }
        print(
            f"[{wid:<18}] {mass_kg:4.2f}kg ({cat:<14}) -> best={best['gain_set']:<7} "
            f"kp={best['kp_inner']:.2f} kd={best['kd_inner']:.3f} | "
            f"stat={best['static_rms_moa']:5.1f} walk={best['walk_rms_moa']:5.1f} sprint={best['sprint_rms_moa']:5.1f} MOA | fell={best['fell']}",
            flush=True,
        )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps({"wall_s": round(time.perf_counter() - t0, 1), "weapons": full_data}, indent=2) + "\n", encoding="utf-8")
    args.out_yaml.write_text(
        "# Empirically auto-tuned 500 Hz Stabilized FCS gains per weapon (generated by sim/fire_control/autotune_weapons.py)\n"
        + yaml.safe_dump(gains_table, sort_keys=False),
        encoding="utf-8",
    )
    print(f"Saved {args.out_json} and {args.out_yaml} in {time.perf_counter() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
