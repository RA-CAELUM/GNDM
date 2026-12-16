import sys, math
sys.path.insert(0, "/workspace")
from pathlib import Path
from sim.runners.eval_combat_locomotion import Harness, _settle
cfg = Path(sys.argv[1])
for yaw0 in (0.3, 2.0, -1.5):
    h = Harness(cfg, scene="open", spawn=(0, 0, 0, yaw0), seed=5)
    _settle(h, 1.0); h.cmd.update(move_x=1.0, sprint=True); out = []
    for k in range(10):
        h.run(1.0)
        e = math.degrees(math.atan2(math.sin(h.target_yaw - h.heading()), math.cos(h.target_yaw - h.heading())))
        out.append(f"{e:+.0f}")
    print("STRAIGHT", yaw0, " ".join(out), "fell" if h.fell else "", flush=True)
