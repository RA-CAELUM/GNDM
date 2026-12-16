import sys, math, numpy as np
sys.path.insert(0, "/workspace")
from pathlib import Path
from sim.runners.eval_combat_locomotion import Harness, _settle
cfg = Path(sys.argv[1]); n = int(sys.argv[2]) if len(sys.argv) > 2 else 24
rng = np.random.default_rng(123); fails = 0
for k in range(n):
    pre = ["none", "crouch", "walk", "strafeR", "strafeL", "crouchrun", "sprint"][k % 7]
    h = Harness(cfg, scene="open", spawn=(0, 0, 0, float(rng.uniform(-math.pi, math.pi))), seed=100 + k)
    _settle(h, float(rng.uniform(0.5, 1.5)))
    if pre == "crouch": h.stance = "CROUCH"; h.run(1.5)
    if pre == "walk": h.cmd.update(move_x=1.0); h.run(2.0)
    if pre == "strafeR": h.stance = "CROUCH"; h.cmd.update(move_y=-1.0); h.run(2.0)
    if pre == "strafeL": h.stance = "CROUCH"; h.cmd.update(move_y=1.0); h.run(2.0)
    if pre == "crouchrun": h.stance = "CROUCH"; h.cmd.update(move_x=1.0, sprint=True); h.run(2.5)
    if pre == "sprint": h.cmd.update(move_x=1.0, sprint=True); h.run(3.0)
    h.cmd.update(move_x=0.0, move_y=0.0, sprint=False)
    h.stance = "KNEEL"
    ok = h.run(5.0)
    if ok:  # aim + recoil, then exit via crouch to stand
        ok = h.run(1.0)
        h.stance = "STAND"; ok = ok and h.run(3.0)
    fails += (not ok)
    print(f"k={k:02d} pre={pre:<9} ok={ok} {h.fall_reason}", flush=True)
print(f"KNEEL_RAND fails={fails}/{n}")
