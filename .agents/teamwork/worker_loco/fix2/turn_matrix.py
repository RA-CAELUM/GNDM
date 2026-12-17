import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/workspace")
from sim.runners.eval_combat_locomotion import Harness
cfg = Path(sys.argv[1])
for ay in ((0.0,) if len(sys.argv) > 2 else (-0.52, 0.0, 0.52)):
    for tr in (-0.6, 0.6):
        h = Harness(cfg, scene="open", spawn=(0, 0, 0, 0.0), seed=1)
        h.heading_hold = False
        h.run(1.5)
        h.cmd.update(aim_pitch=0.0, aim_yaw=ay, turn=tr)
        ys = []; cw = []
        h.run(4.0, lambda x: (ys.append(x.heading()), cw.append(float(x.router._cmd_vel[2]))))
        yr = np.unwrap(np.array(ys))
        print(json.dumps(dict(aim_yaw=ay, turn=tr, router_wz=round(float(np.mean(cw[-100:])),2),
              meas=round(float((yr[-1]-yr[0])/(len(yr)*h.dt)),2), fell=h.fell)), flush=True)
