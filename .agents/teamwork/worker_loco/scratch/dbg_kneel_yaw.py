import sys, math, numpy as np
sys.path.insert(0, "/workspace")
from pathlib import Path
from sim.runners.eval_combat_locomotion import Harness, _settle
cfg = Path(sys.argv[1])
for yaw in [0.0, 1.0, 2.0, 2.5, 3.0, -3.0, -2.0, -1.0]:
    h = Harness(cfg, scene="open", spawn=(0, 0, 0, yaw), seed=0)
    _settle(h, 1.0)
    h.stance = "KNEEL"
    hd0 = h.heading()
    ok = h.run(5.0)
    print(f"yaw={yaw:+.1f} hd0={hd0:+.2f} ok={ok} {h.fall_reason} pelvis={h.pelvis_height():.3f}", flush=True)
