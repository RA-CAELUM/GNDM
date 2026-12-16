import sys, math, numpy as np
sys.path.insert(0, "/workspace")
from pathlib import Path
from sim.runners.eval_combat_locomotion import Harness, _settle
cfg = Path(sys.argv[1])
res = []
for ay, ap, turn in [tuple(map(float, s.split(","))) for s in sys.argv[2:]] or ((-0.52, -0.6, 0.0),):
    h = Harness(cfg, scene="open", spawn=(0, 0, 0, 0.0), seed=1)
    h.heading_hold = False
    _settle(h, 1.0)
    p0 = h.d.xpos[h.pelvis_id][:2].copy(); y0 = h.heading()
    h.cmd.update(aim_yaw=ay, aim_pitch=ap, turn=turn)
    ok = h.run(6.0)
    dp = h.d.xpos[h.pelvis_id][:2] - p0
    dy = math.atan2(math.sin(h.heading() - y0), math.cos(h.heading() - y0))
    print(f"AIMC aim_yaw={ay:+.2f} aim_pitch={ap:+.2f} turn={turn:+.2f}: body yaw change {math.degrees(dy):+.0f} deg / 6 s, drift {np.linalg.norm(dp):.2f} m, ok={ok}", flush=True)
