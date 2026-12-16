#!/usr/bin/env python3
"""Kneel stability per aim setting (5 s hold each, fresh robot), with/without recoil, heading_hold on/off."""
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/workspace")
from sim.runners.eval_combat_locomotion import Harness  # noqa: E402

cfg = Path(sys.argv[1])
out = Path(sys.argv[2])
mode = sys.argv[3] if len(sys.argv) > 3 else "grid"
res = []


def kneel_h(seed, hh=True):
    h = Harness(cfg, scene="open", spawn=(0.0, 0.0, 0.0, 0.0), seed=seed)
    h.heading_hold = hh
    h.run(1.0)
    h.stance = "KNEEL"
    h.run(3.0)
    return h


if mode == "grid":
    for recoil in (False, True):
        for ap in (-0.6, -0.3, 0.0, 0.3, 0.5):
            for ay in (-0.5, 0.0, 0.5):
                h = kneel_h(7)
                h.heading_hold = False
                p0 = h.d.xpos[h.pelvis_id][:2].copy(); y0 = h.heading()
                h.cmd.update(aim_pitch=ap, aim_yaw=ay)
                kn = []
                ok = True
                for i in range(50):
                    if recoil and i % 2 == 0 and i < 40:
                        h.router.trigger_recoil_kick()
                    ok = ok and h.run(0.1, lambda x: kn.append(x.contacts()["rknee"]))
                r = dict(recoil=recoil, ap=ap, ay=ay, fell=h.fell, t_fall=round(h.t, 2) if h.fell else None,
                         drift=round(float(np.linalg.norm(h.d.xpos[h.pelvis_id][:2] - p0)), 3),
                         dyaw=round(math.degrees(math.atan2(math.sin(h.heading() - y0), math.cos(h.heading() - y0))), 1),
                         knee=round(float(np.mean(kn)), 2))
                print(json.dumps(r), flush=True)
                res.append(r)
else:
    # gameplay-like: heading_hold on, crosshair flicks within +-0.4 rad, pitch within +-0.35, bursts of 4
    for seed in range(20, 26):
        rng = np.random.default_rng(seed)
        h = kneel_h(seed, True)
        p0 = h.d.xpos[h.pelvis_id][:2].copy(); y0 = h.heading(); ty0 = h.target_yaw
        kn = []
        for k in range(8):
            h.target_yaw = ty0 + float(rng.uniform(-0.4, 0.4))
            h.cmd.update(aim_pitch=float(rng.uniform(-0.35, 0.35)))
            for _ in range(4):
                h.router.trigger_recoil_kick()
                h.run(0.12, lambda x: kn.append(x.contacts()["rknee"]))
            h.run(0.8, lambda x: kn.append(x.contacts()["rknee"]))
            if h.fell:
                break
        r = dict(seed=seed, fell=h.fell, reason=h.fall_reason,
                 drift=round(float(np.linalg.norm(h.d.xpos[h.pelvis_id][:2] - p0)), 3),
                 dyaw=round(math.degrees(math.atan2(math.sin(h.heading() - y0), math.cos(h.heading() - y0))), 1),
                 knee=round(float(np.mean(kn)), 2))
        print(json.dumps(r), flush=True)
        res.append(r)
out.write_text(json.dumps(res, indent=1))
