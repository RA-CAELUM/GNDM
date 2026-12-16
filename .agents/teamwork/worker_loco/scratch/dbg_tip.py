import sys, math, numpy as np
sys.path.insert(0, "/workspace")
from pathlib import Path
from sim.runners.eval_combat_locomotion import Harness, _settle
cfg = Path(sys.argv[1])
for ap, ay, tr in ((0.0, 0.0, 0.6), (0.0, 0.0, -0.6), (-0.62, -0.52, -0.6), (-0.62, -0.52, 0.0)):
    h = Harness(cfg, scene="open", spawn=(0, 0, 0, 0.0), seed=1); h.heading_hold = False
    _settle(h, 1.5); p0 = h.d.xpos[h.pelvis_id][:2].copy(); y0 = h.heading()
    h.cmd.update(aim_pitch=ap, aim_yaw=ay, turn=tr)
    ys = []; cv = []
    h.run(6.0, lambda x: (ys.append(x.heading()), cv.append(x.router._cmd_vel.copy())))
    yr = np.unwrap(ys); cv = np.array(cv)
    print(f"TIP aim=({ap},{ay}) turn={tr}: yaw_rate={(yr[-1]-yr[0])/6:.2f} cmd_vel_mean={cv.mean(0).round(2)} drift={np.linalg.norm(h.d.xpos[h.pelvis_id][:2]-p0):.2f}", flush=True)
