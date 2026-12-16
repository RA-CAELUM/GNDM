import json, math, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/workspace")
from sim.runners.eval_combat_locomotion import Harness
cfg = Path(sys.argv[1])
for ap, ay, tr in [(-0.62, -0.52, -0.6), (-0.62, 0.52, 0.6), (-0.62, -0.52, 0.0), (-0.62, 0.52, 0.0), (0.4, -0.52, -0.6), (0.0, -0.52, -0.6)]:
    h = Harness(cfg, scene="open", spawn=(0, 0, 0, 0.0), seed=1)
    h.heading_hold = False
    h.run(1.5)
    p0 = h.d.xpos[h.pelvis_id][:2].copy(); y0 = h.heading()
    h.cmd.update(aim_pitch=ap, aim_yaw=ay, turn=tr)
    yaws = []
    h.run(6.0, lambda x: yaws.append(x.heading()))
    yr = np.unwrap(np.array(yaws))
    print(json.dumps(dict(cfg=cfg.name[:14], aim=(ap, ay), turn=tr, fell=h.fell, yaw_rate_cmd=round(tr*0.85,2),
        yaw_rate_meas=round(float((yr[-1]-yr[0])/(len(yr)*h.dt)),2),
        drift=round(float(np.linalg.norm(h.d.xpos[h.pelvis_id][:2]-p0)),2))), flush=True)
