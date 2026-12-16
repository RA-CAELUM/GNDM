import sys, math, numpy as np
sys.path.insert(0, "/workspace")
from pathlib import Path
from sim.runners.eval_combat_locomotion import Harness, _settle
cfg = Path(sys.argv[1])
for st in ("CROUCH", "STAND"):
    for tr in (-0.6, -1.0, 0.6):
        h = Harness(cfg, scene="open", spawn=(0, 0, 0, 0.0), seed=1); h.heading_hold = False
        _settle(h, 1.0); h.stance = st; h.run(1.5)
        ys = []; h.cmd.update(turn=tr); h.run(3.0, lambda x: ys.append(x.heading()))
        yr = np.unwrap(ys)
        print(f"CTURN {st} turn={tr}: yaw_rate={(yr[-1]-yr[0])/3:.2f} fell={h.fell}", flush=True)
