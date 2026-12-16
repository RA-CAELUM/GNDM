#!/usr/bin/env python3
"""Reviewer adversarial locomotion tests (pure MuJoCo backend, no lock needed)."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/workspace")
from sim.runners.eval_combat_locomotion import Harness  # noqa: E402

V2 = Path("/workspace/sim/configs/gndm_unified_v2_policy_config.yaml")


def mk(cfg, seed, yaw=None):
    rng = np.random.default_rng(seed)
    y0 = float(rng.uniform(-math.pi, math.pi)) if yaw is None else yaw
    h = Harness(cfg, scene="open", spawn=(0.0, 0.0, 0.0, y0), seed=seed)
    h.run(1.0)
    return h, rng


def sprint_up(h, s=4.0):
    h.cmd.update(move_x=1.0, sprint=True)
    return h.run(s)


def rec_speed(h, s):
    sp = []
    ok = h.run(s, lambda hh: sp.append(hh.planar_speed()))
    return ok, float(np.mean(sp)) if sp else 0.0


def sc_turn_key(cfg, seed):
    """Sprint, hold raw turn key (heading hold off) both directions."""
    h, rng = mk(cfg, seed)
    h.heading_hold = False
    ok = sprint_up(h)
    for d in (1.0, -1.0, 1.0):
        h.cmd.update(turn=d)
        ok = ok and h.run(2.0)
        h.cmd.update(turn=0.0)
        ok = ok and h.run(1.0)
    ok2, v = rec_speed(h, 2.0)
    return dict(ok=ok and ok2, fell=h.fell, reason=h.fall_reason, v_after=round(v, 2))


def sc_zigzag(cfg, seed):
    h, rng = mk(cfg, seed)
    ok = sprint_up(h, 3.0)
    sp = []
    for i in range(8):
        h.target_yaw += (0.8 if i % 2 == 0 else -0.8) * (1 if i else 0.5)
        ok = ok and h.run(1.5, lambda hh: sp.append(hh.planar_speed()))
    return dict(ok=ok, fell=h.fell, reason=h.fall_reason, mean_v=round(float(np.mean(sp)), 2))


def sc_sprint_to_kneel(cfg, seed):
    """Press K mid-sprint, keep W released."""
    h, rng = mk(cfg, seed)
    ok = sprint_up(h, 5.0)
    h.cmd.update(move_x=0.0, sprint=False)
    h.stance = "KNEEL"
    kn = []
    ok = ok and h.run(4.0, lambda hh: kn.append(hh.contacts()["rknee"]))
    ph = h.pelvis_height()
    h.stance = "STAND"
    ok = ok and h.run(2.0)
    return dict(ok=ok, fell=h.fell, reason=h.fall_reason, kneel_pelvis=round(ph, 3),
                knee_frac_last2s=round(float(np.mean(kn[-400:])), 2))


def sc_sprint_reverse(cfg, seed):
    h, rng = mk(cfg, seed)
    ok = sprint_up(h, 5.0)
    h.cmd.update(move_x=-1.0, sprint=False)
    ok = ok and h.run(2.5)
    h.cmd.update(move_x=1.0, sprint=True)
    ok = ok and h.run(3.0)
    h.cmd.update(move_x=0.0, sprint=False)
    ok = ok and h.run(2.0)
    return dict(ok=ok, fell=h.fell, reason=h.fall_reason)


def sc_sprint_strafe(cfg, seed):
    h, rng = mk(cfg, seed)
    ok = sprint_up(h, 4.0)
    for my in (1.0, -1.0, 0.0):
        h.cmd.update(move_y=my)
        ok = ok and h.run(2.0)
    return dict(ok=ok, fell=h.fell, reason=h.fall_reason)


def sc_sprint_push(cfg, seed, dv=0.6):
    """Lateral velocity kicks (test-only perturbation via qvel) during sprint."""
    h, rng = mk(cfg, seed)
    ok = sprint_up(h, 4.0)
    for i in range(4):
        hd = h.heading()
        sgn = 1 if i % 2 == 0 else -1
        h.d.qvel[0] += sgn * dv * -math.sin(hd)
        h.d.qvel[1] += sgn * dv * math.cos(hd)
        ok = ok and h.run(2.0)
    return dict(ok=ok, fell=h.fell, reason=h.fall_reason, dv=dv)


def sc_crouch_run_turns(cfg, seed):
    h, rng = mk(cfg, seed)
    h.stance = "CROUCH"
    ok = h.run(1.5)
    h.cmd.update(move_x=1.0, sprint=True)
    sp, hs = [], []
    ok = ok and h.run(2.0)

    def r(hh):
        sp.append(hh.planar_speed()); hs.append(hh.pelvis_height())
    for i in range(4):
        h.target_yaw += 0.7 if i % 2 == 0 else -0.7
        ok = ok and h.run(1.5, r)
    h.cmd.update(move_x=0.0, sprint=False)
    h.stance = "KNEEL"
    ok = ok and h.run(3.0)
    kn = h.contacts()["rknee"]
    return dict(ok=ok, fell=h.fell, reason=h.fall_reason, v=round(float(np.mean(sp)), 2),
                pelvis=round(float(np.mean(hs)), 3), pelvis_max=round(float(np.max(hs)), 3), knee_after=kn)


def sc_kneel_aim(cfg, seed):
    """Long kneel with extreme aim sweeps + sustained recoil; track drift/knee contact."""
    h, rng = mk(cfg, seed)
    h.stance = "KNEEL"
    ok = h.run(3.0)
    p0 = h.d.xpos[h.pelvis_id][:2].copy()
    y0 = h.heading()
    kn, lf, hs = [], [], []

    def r(hh):
        c = hh.contacts(); kn.append(c["rknee"]); lf.append(c["lfoot"]); hs.append(hh.pelvis_height())
    h.heading_hold = False
    for _ in range(10):
        h.cmd.update(aim_pitch=float(rng.uniform(-0.6, 0.5)), aim_yaw=float(rng.uniform(-0.52, 0.52)))
        for _ in range(8):
            h.router.trigger_recoil_kick()
            ok = ok and h.run(0.1, r)
        ok = ok and h.run(0.4, r)
    drift = float(np.linalg.norm(h.d.xpos[h.pelvis_id][:2] - p0))
    dyaw = math.degrees(math.atan2(math.sin(h.heading() - y0), math.cos(h.heading() - y0)))
    return dict(ok=ok, fell=h.fell, reason=h.fall_reason, drift_m=round(drift, 3), dyaw_deg=round(dyaw, 1),
                knee_frac=round(float(np.mean(kn)), 3), lfoot_frac=round(float(np.mean(lf)), 3),
                pelvis=round(float(np.mean(hs)), 3), pelvis_std=round(float(np.std(hs)), 3))


def sc_idle(cfg, seed, stance="STAND", hold=True):
    h, rng = mk(cfg, seed)
    if not hold:
        h.router.router_cfg.pop("idle_hold", None)
    h.heading_hold = False
    h.stance = stance
    ok = h.run(2.0)
    p0 = h.d.xpos[h.pelvis_id][:2].copy(); y0 = h.heading()
    h.cmd.update(aim_pitch=0.2, aim_yaw=0.3)
    for _ in range(4):
        h.router.trigger_recoil_kick(); ok = ok and h.run(0.15)
    ok = ok and h.run(9.4)
    drift = float(np.linalg.norm(h.d.xpos[h.pelvis_id][:2] - p0))
    dyaw = math.degrees(math.atan2(math.sin(h.heading() - y0), math.cos(h.heading() - y0)))
    return dict(ok=ok, fell=h.fell, stance=stance, idle_hold=hold, drift_10s_m=round(drift, 3), dyaw_deg=round(dyaw, 1))


def sc_crouch_static(cfg, seed):
    h, rng = mk(cfg, seed)
    h.stance = "CROUCH"
    ok = h.run(2.0)
    hs, kn, lk, lf, rf = [], [], [], [], []

    def r(hh):
        c = hh.contacts(); hs.append(hh.pelvis_height()); kn.append(c["rknee"]); lk.append(c["lknee"])
        lf.append(c["lfoot"]); rf.append(c["rfoot"])
    ok = ok and h.run(3.0, r)
    return dict(ok=ok, pelvis=round(float(np.mean(hs)), 3), rknee=float(np.mean(kn)), lknee=float(np.mean(lk)),
                both_feet=float(np.mean(np.array(lf) & np.array(rf))))


SC = dict(turn_key=sc_turn_key, zigzag=sc_zigzag, sprint_kneel=sc_sprint_to_kneel, reverse=sc_sprint_reverse,
          strafe=sc_sprint_strafe, push=sc_sprint_push, crouch_run_turns=sc_crouch_run_turns, kneel_aim=sc_kneel_aim,
          crouch_static=sc_crouch_static)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=V2)
    ap.add_argument("--scen", default=",".join(SC))
    ap.add_argument("--seeds", default="501,502")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--idle", action="store_true")
    a = ap.parse_args()
    res = []
    seeds = [int(s) for s in a.seeds.split(",")]
    if a.idle:
        for st in ("STAND", "CROUCH"):
            for hold in (True, False):
                r = sc_idle(a.config, seeds[0], st, hold); print(r, flush=True); res.append(r)
    else:
        for name in a.scen.split(","):
            for s in seeds:
                try:
                    r = SC[name](a.config, s)
                except Exception as e:  # noqa: BLE001
                    r = dict(error=repr(e))
                r.update(scen=name, seed=s)
                print(json.dumps(r), flush=True)
                res.append(r)
    a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
