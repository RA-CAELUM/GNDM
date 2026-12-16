import sys, math, numpy as np
sys.path.insert(0, "/workspace")
from pathlib import Path
from sim.runners.eval_combat_locomotion import Harness
cfg = Path(sys.argv[1])
for seed in (40, 41, 42, 43):
    rng = np.random.default_rng(seed); y0 = float(rng.uniform(-3, 3))
    h = Harness(cfg, scene="open", spawn=(0, 0, 0, y0), seed=seed)
    h.run(1.0); a = h.heading(); h.stance = "KNEEL"; hs = []
    h.run(3.0, lambda x: hs.append(x.heading()))
    d = lambda u, v: math.degrees(math.atan2(math.sin(u - v), math.cos(u - v)))
    print(f"KENTRY seed={seed} spawn_vs_target={d(y0, h.target_yaw):+.0f} stand1s={d(a, y0):+.0f} after_kneel={d(hs[-1], y0):+.0f} max_during={max(abs(d(x, y0)) for x in hs):.0f}", flush=True)
