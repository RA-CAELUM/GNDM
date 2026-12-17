import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/workspace")
from sim.runners.eval_combat_locomotion import Harness
cfg = Path(sys.argv[1]); mx = float(sys.argv[2])
res = {}
for tr in (-0.6, 0.6):
    out = []
    for seed in range(4):
        y0 = float(np.random.default_rng(seed).uniform(-3, 3))
        h = Harness(cfg, scene="open", spawn=(0, 0, 0, y0), seed=seed)
        h.heading_hold = False
        h.run(1.5)
        h.cmd.update(turn=tr, move_x=mx)
        ys = []
        h.run(4.0, lambda x: ys.append(x.heading()))
        yr = np.unwrap(np.array(ys)); out.append(round(float((yr[-1]-yr[0])/(len(yr)*h.dt)), 2))
    res[tr] = out
print(json.dumps(dict(cfg=cfg.name, move_x=mx, right=res[-0.6], left=res[0.6])), flush=True)
