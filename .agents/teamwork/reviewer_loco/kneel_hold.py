import json, math, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/workspace")
from sim.runners.eval_combat_locomotion import Harness
cfg = Path(sys.argv[1])
for seed in (40, 41, 42, 43):
    rng = np.random.default_rng(seed)
    y0 = float(rng.uniform(-3, 3))
    h = Harness(cfg, scene="open", spawn=(0, 0, 0, y0), seed=seed)
    h.run(1.0); h.stance = "KNEEL"; h.run(3.0)
    p0 = h.d.xpos[h.pelvis_id][:2].copy(); hd0 = h.heading()
    kn, yerr = [], []
    def r(x):
        kn.append(x.contacts()["rknee"])
        yerr.append(abs(math.atan2(math.sin(x.target_yaw - x.heading()), math.cos(x.target_yaw - x.heading()))))
    for k in range(10):
        h.cmd.update(aim_pitch=float(rng.uniform(-0.4, 0.4)))
        for _ in range(5):
            h.router.trigger_recoil_kick(); h.run(0.1, r)
        h.run(1.0, r)
        if h.fell: break
    print(json.dumps(dict(cfg=cfg.name, seed=seed, fell=h.fell, reason=h.fall_reason,
        drift_15s=round(float(np.linalg.norm(h.d.xpos[h.pelvis_id][:2]-p0)),3),
        dyaw=round(math.degrees(math.atan2(math.sin(h.heading()-hd0), math.cos(h.heading()-hd0))),1),
        max_heading_err_deg=round(math.degrees(max(yerr)),1), knee=round(float(np.mean(kn)),2))), flush=True)
