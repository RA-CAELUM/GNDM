"""Log robot contacts with non-floor geoms during the crate task (what blocks the approach)."""
import sys, collections, atexit; sys.path.insert(0, '/workspace'); sys.path.insert(0, '/workspace/sim/runners')
import mujoco
from policies import route_soldier as rs
cnt = collections.Counter(); last = [0.0]
orig = rs.RouteSoldierPolicy._run_crate
def wrapped(self, d, task):
    m = self.router.mj_model if hasattr(self.router, 'mj_model') else None
    if m is not None and self.t - last[0] > 0.25:
        last[0] = self.t
        for i in range(d.ncon):
            c = d.contact[i]
            b1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[c.geom1]) or 'world'
            b2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[c.geom2]) or 'world'
            g1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, c.geom1) or '?'
            g2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, c.geom2) or '?'
            if 'ankle' in b1 + b2 and ('world' in (b1, b2)):
                continue
            cnt[(b1, g1, b2, g2)] += 1
    if m is not None and int(self.t * 2) != int(getattr(self, '_lv', -1)):
        self._lv = int(self.t * 2)
        import numpy as np
        pid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'pelvis')
        R = d.xmat[pid].reshape(3, 3); v = np.zeros(6); mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, pid, v, 1)
        r = self.router
        print(f'VEL t={self.t:6.2f} v_body=({v[3]:+.2f},{v[4]:+.2f}) wz={v[2]:+.2f} cmd_vel={np.round(r._cmd_vel,2)} slung={r.rifle_slung} general={getattr(r, "is_general_mode", None)} off={r._offhand.mode if r._offhand else None}', flush=True)
    return orig(self, d, task)
rs.RouteSoldierPolicy._run_crate = wrapped
atexit.register(lambda: [print('CONTACT', k, v) for k, v in cnt.most_common(15)])
import os
from policies import offhand_manipulator as om
if os.environ.get('NO_ORIENT'):
    _init = om.OffhandManipulator.__init__
    def _i(self, *a, **k):
        _init(self, *a, **k); self.legacy_crate_palm_orient = False
    om.OffhandManipulator.__init__ = _i
import run_training_complex
sys.argv = ['x'] + sys.argv[1:]
run_training_complex.main()
