"""Measure COMBAT strafing: override the route command with pure lateral motion (env SVY, default 0.4 m/s) left then
right (4 s each, after a 3 s settle), optionally with an aim yaw offset (env AIMY rad). Prints body-frame displacement
per phase and yaw drift."""
import math
import os
import sys

sys.path.insert(0, '/workspace'); sys.path.insert(0, '/workspace/sim/runners')
import numpy as np
from policies import route_soldier as rs

SVY = float(os.environ.get('SVY', 0.4)); AIMY = float(os.environ.get('AIMY', 0.0))
PH = [(3.0, 7.0, +SVY), (7.0, 11.0, -SVY)]
orig = rs.RouteSoldierPolicy._run_leg
st = {}


def wrapped(self, d, task):
    r = orig(self, d, task)
    p, yaw = self._pose(d)
    for i, (a, b, vy) in enumerate(PH):
        if a <= self.t < b:
            if i not in st:
                st[i] = (p.copy(), yaw)
            self._mx, self._my, self._turn = 0.0, vy, 0.0
            if False:
                st["_lp"] = int(self.t * 4); print(f"  t={self.t:5.2f} stage={self.stage} router_cmd={np.round(self.router._cmd_vel, 2)} yaw={yaw:+.2f}", flush=True)
            if AIMY:
                self.router._aim_yaw = AIMY
        elif self.t >= b and i in st and len(st[i]) == 2:
            p0, y0 = st[i]
            dw = p[:2] - p0[:2]
            c, s = math.cos(y0), math.sin(y0)
            fwd, left = c * dw[0] + s * dw[1], -s * dw[0] + c * dw[1]
            print(f'STRAFE vy={vy:+.2f} aim_yaw={AIMY:+.2f}: body dx={fwd:+.2f} dy={left:+.2f} m in {b - a:.0f} s '
                  f'(target {vy * (b - a):+.2f}), yaw drift {math.degrees(yaw - y0):+.0f} deg, z={p[2]:.2f}', flush=True)
            st[i] = st[i] + (True,)
    return r


rs.RouteSoldierPolicy._run_leg = wrapped
import run_training_complex  # noqa: E402

sys.argv = ['x'] + sys.argv[1:]
run_training_complex.main()
