import sys, math, numpy as np
sys.path.insert(0, "/workspace")
from sim.runners.eval_combat_locomotion import Harness, _settle
from sim.runners.run_paintball_sim import SPAWN_PRESETS
from pathlib import Path
cfg = Path(sys.argv[1]); which = sys.argv[2]; mx = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
sx, sy, sz, syaw = SPAWN_PRESETS["two-level"][which]
h = Harness(cfg, scene="two-level", spawn=(sx, sy, sz, syaw))
_settle(h, 1.0)
h.cmd.update(move_x=mx)
for i in range(28):
    ok = h.run(0.5)
    p = h.d.xpos[h.pelvis_id]
    print(f"t={h.t:5.1f} x={p[0]:6.2f} y={p[1]:5.2f} z={p[2]:5.2f} hdg={h.heading():+.2f} v={h.fwd_speed():.2f} ph={h.pelvis_height():.2f} {h.fall_reason}")
    if not ok: break
