import sys, math, numpy as np
sys.path.insert(0, "/workspace")
from pathlib import Path
from sim.runners.eval_combat_locomotion import Harness, _settle
cfg = Path(sys.argv[1])
for sprint in (False, True):
    h = Harness(cfg, scene="open", spawn=(0, 0, 0, 0.0), seed=2); _settle(h, 1.0)
    h.cmd.update(move_x=1.0, sprint=sprint); h.run(4.0)
    h.cmd.update(move_x=0.0, sprint=False)
    xs = []
    for k in range(6):
        h.run(1.0); xs.append(float(h.d.xpos[h.pelvis_id][0]))
    print("STOP", "sprint" if sprint else "walk", " ".join(f"{x:.2f}" for x in xs), "fell" if h.fell else "", flush=True)
