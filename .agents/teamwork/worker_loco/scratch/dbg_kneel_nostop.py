import sys, math, numpy as np
sys.path.insert(0, "/workspace")
from pathlib import Path
from sim.runners.eval_combat_locomotion import Harness, _settle
cfg = Path(sys.argv[1])
res = []
import sim.runners.eval_combat_locomotion as E
_orig = E.Harness.check_fall
def _cf(self):
    _orig(self)
    R = self.d.xmat[self.torso_id].reshape(3,3)
    self.min_tzz = min(getattr(self, "min_tzz", 1.0), float(R[2,2]))
    return False
E.Harness.check_fall = _cf
for k, pre in enumerate(["none", "crouch", "walk", "strafeR", "strafeL", "crouchrun", "none", "walk"]):
    h = Harness(cfg, scene="open", spawn=(0, 0, 0, 0.5 * k), seed=k)
    _settle(h, 1.0)
    if pre == "crouch": h.stance = "CROUCH"; h.run(2.0)
    if pre == "walk": h.cmd.update(move_x=1.0); h.run(2.0)
    if pre == "strafeR": h.stance = "CROUCH"; h.cmd.update(move_y=-1.0); h.run(2.5)
    if pre == "strafeL": h.stance = "CROUCH"; h.cmd.update(move_y=1.0); h.run(2.5)
    if pre == "crouchrun": h.stance = "CROUCH"; h.cmd.update(move_x=1.0, sprint=True); h.run(3.0)
    h.cmd.update(move_x=0.0, move_y=0.0, sprint=False)
    h.stance = "KNEEL"
    kn = []
    ok = h.run(5.0, lambda hh: kn.append(hh.contacts()["rknee"]))
    print(f"pre={pre:<10} min_torso_zz={h.min_tzz:.2f} ok={ok} fell={h.fell} {h.fall_reason} pelvis={h.pelvis_height():.3f} knee_frac={np.mean(kn):.2f}", flush=True)
