"""Segment probe: hand door + crate push. Logs palm-normal/push alignment and which hand colliders touch."""
import sys, math, atexit, collections; sys.path.insert(0, '/workspace'); sys.path.insert(0, '/workspace/sim/runners')
import numpy as np, mujoco
from policies import offhand_manipulator as om
stats = collections.defaultdict(list); contacts = collections.Counter()
orig = om.OffhandManipulator._palm_push_ik
def wrapped(self, d, side, c, pdir, dt, **kw):
    e = orig(self, d, side, c, pdir, dt, **kw)
    bid = self._lhand_body_id if side == 'left' else self._rhand_body_id
    R = d.xmat[bid].reshape(3, 3); n = self._palm_normal_sign[side] * R[:, 1]
    p = np.array([pdir[0], pdir[1], 0.0]); p /= np.linalg.norm(p)
    stats[(self.mode, side, 'normal_deg')].append(math.degrees(math.acos(np.clip(n @ p, -1, 1))))
    stats[(self.mode, side, 'finger_up')].append(float(R[2, 0]))
    stats[(self.mode, side, 'pos_err')].append(e)
    m = self.mj_model
    for i in range(d.ncon):
        for g in (d.contact[i].geom1, d.contact[i].geom2):
            nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ''
            if nm.startswith(side + '_hand_'):
                contacts[(self.mode, nm)] += 1
    return e
om.OffhandManipulator._palm_push_ik = wrapped
import os
if os.environ.get('LEGACY_CRATE'):
    _init = om.OffhandManipulator.__init__
    def _i(self, *a, **k):
        _init(self, *a, **k); self.legacy_crate_push = True
    om.OffhandManipulator.__init__ = _i
def report():
    for k, v in sorted(stats.items()):
        v = np.array(v); print(f'{k}: n={len(v)} mean={v.mean():.3f} p10={np.percentile(v,10):.3f} p90={np.percentile(v,90):.3f} last={v[-1]:.3f}')
    for k, c in sorted(contacts.items()): print('contact', k, c)
atexit.register(report)
import run_training_complex
sys.argv = ['x'] + sys.argv[1:]
run_training_complex.main()
