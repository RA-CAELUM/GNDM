import sys, math, numpy as np
sys.path.insert(0, "/workspace")
from pathlib import Path
from sim.runners.eval_combat_locomotion import Harness, _settle
cfg = Path(sys.argv[1])
for sgn, yaw0 in ((-1, 0.3), (1, 0.3), (-1, 2.0), (1, -2.0)):
    h = Harness(cfg, scene="open", spawn=(0, 0, 0, yaw0), seed=3)
    _settle(h, 1.0)
    h.cmd.update(move_x=1.0, sprint=True); h.run(4.0)
    h.target_yaw += sgn * math.pi / 2
    out = []
    for k in range(8):
        ok = h.run(1.0)
        e = math.degrees(math.atan2(math.sin(h.target_yaw - h.heading()), math.cos(h.target_yaw - h.heading())))
        out.append(f"{e:+.0f}/{h.fwd_speed():.1f}")
        if not ok: break
    print(("RIGHT" if sgn < 0 else "LEFT "), f"yaw0={yaw0:+.1f}", " ".join(out), "fell" if h.fell else "", flush=True)
