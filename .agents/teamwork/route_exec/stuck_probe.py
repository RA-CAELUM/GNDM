"""Kick-door replay that prints, once per second while a realign back-off (ALIGN3) is active, every contact
between robot bodies and the world, plus the commanded vs measured body velocity."""
import math
import sys

sys.path.insert(0, '/workspace'); sys.path.insert(0, '/workspace/sim/runners')
import mujoco
import numpy as np
from policies import route_soldier as rs

orig = rs.RouteSoldierPolicy._run_kick_door
st = {'n': -1}


def wrapped(self, d, task):
    r = orig(self, d, task)
    ph = self._sv.get('ph')
    k = int(self.t)
    if ph == 'ALIGN3' and k != st['n']:
        st['n'] = k
        m = self.m
        R = d.xmat[self.pelvis_id].reshape(3, 3)
        v = R.T @ d.qvel[0:3]
        rt = self.router
        print(f"t={self.t:6.2f} ph={ph} exec_mx={self._mx:+.2f} router_cmd={np.round(rt._cmd_vel, 2)} "
              f"v_body=({v[0]:+.2f},{v[1]:+.2f}) mode={rt.status_summary()[:30]}", flush=True)
        root = m.body_rootid[self.pelvis_id]
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            r1, r2 = m.body_rootid[b1] == root, m.body_rootid[b2] == root
            if r1 == r2:
                continue
            rb, ob = (b1, b2) if r1 else (b2, b1)
            f = np.zeros(6)
            mujoco.mj_contactForce(m, d, i, f)
            print(f"    {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, rb)} <-> "
                  f"{mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, ob) or ob} "
                  f"geom={mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, c.geom1 if not r1 else c.geom2)} fn={f[0]:.0f}",
                  flush=True)
    return r


rs.RouteSoldierPolicy._run_kick_door = wrapped

import os  # noqa: E402
if os.environ.get('FLAT'):
    from policies import stair_policy_router as spr
    _ghs = spr.StairPolicyRouter._get_height_scan if hasattr(spr, 'StairPolicyRouter') else None
    cls = spr.StairPolicyRouter

    def flat_scan(self, d):
        hs = _ghs(self, d)
        if st.get('flat_on'):
            ref = float(np.median(hs.reshape(11, 17)[4:7, 7:10]))
            return np.full_like(hs, ref)
        return hs
    cls._get_height_scan = flat_scan
    _w = rs.RouteSoldierPolicy._run_kick_door

    def w2(self, d, task):
        st['flat_on'] = self._sv.get('ph') == 'ALIGN3'
        return _w(self, d, task)
    rs.RouteSoldierPolicy._run_kick_door = w2
import run_training_complex  # noqa: E402

sys.argv = ['x'] + sys.argv[1:]
run_training_complex.main()
