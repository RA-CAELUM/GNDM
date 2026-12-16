import json, math, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/workspace")
from sim.runners.eval_combat_locomotion import Harness
cfg = Path(sys.argv[1]); falls = 0; n = 0
for seed in range(70, 76):
    rng = np.random.default_rng(seed)
    h = Harness(cfg, scene="open", spawn=(0, 0, 0, float(rng.uniform(-3, 3))), seed=seed)
    h.heading_hold = False
    h.run(1.5)
    p0 = h.d.xpos[h.pelvis_id][:2].copy()
    for k in range(6):
        tr = float(rng.choice([-1, 1])) * float(rng.uniform(0.3, 0.8))
        h.cmd.update(turn=tr, aim_pitch=float(rng.uniform(-0.3, 0.3)), aim_yaw=float(np.sign(tr) * rng.uniform(0, 0.5)))
        h.run(float(rng.uniform(0.5, 2.0)))
        h.cmd.update(turn=0.0)
        for _ in range(3): h.router.trigger_recoil_kick(); h.run(0.15)
        h.run(1.0)
        if h.fell: break
    n += 1; falls += h.fell
    print(json.dumps(dict(cfg=cfg.name, seed=seed, fell=h.fell, reason=h.fall_reason, t=round(h.t,1),
          drift=round(float(np.linalg.norm(h.d.xpos[h.pelvis_id][:2]-p0)),2))), flush=True)
print("falls", falls, "/", n)
