import sys, math, numpy as np
sys.path.insert(0, "/workspace")
from pathlib import Path
from sim.runners.eval_combat_locomotion import Harness
cfg = Path(sys.argv[1]); seed = int(sys.argv[2]) if len(sys.argv) > 2 else 40
rng = np.random.default_rng(seed); y0 = float(rng.uniform(-3, 3))
h = Harness(cfg, scene="open", spawn=(0, 0, 0, y0), seed=seed)
d = lambda u, v: math.degrees(math.atan2(math.sin(u - v), math.cos(u - v)))
out = []
for k in range(4):
    h.run(0.25); out.append(f"{d(h.heading(), y0):+.0f}/{h.router._stance_height:.2f}/{h.router._cmd_vel[2]:+.2f}")
h.stance = "KNEEL"
for k in range(12):
    h.run(0.25); out.append(f"{d(h.heading(), y0):+.0f}/{h.router._stance_height:.2f}/{h.router._cmd_vel[2]:+.2f}")
print("TS", " ".join(out))
