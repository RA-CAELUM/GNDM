"""Dump the COMBAT height scan (11x17 grid, as fed to the policy before the 0.2 obs scale) once at t ~= T."""
import sys, os; sys.path.insert(0, '/workspace'); sys.path.insert(0, '/workspace/sim/runners')
import numpy as np
from policies import route_soldier as rs
T = float(os.environ.get('ST', 5.0)); done = [False]
orig = rs.RouteSoldierPolicy._run_leg
def wrapped(self, d, task):
    if not done[0] and self.t >= T:
        done[0] = True
        hs = self.router._get_height_scan(d)
        np.set_printoptions(precision=2, suppress=True, linewidth=200)
        print('SCAN shape', hs.shape, 'min', hs.min(), 'max', hs.max())
        g = hs.reshape(11, 17) if hs.shape[0] == 187 else hs
        print(g)
    return orig(self, d, task)
rs.RouteSoldierPolicy._run_leg = wrapped
import run_training_complex
sys.argv = ['x'] + sys.argv[1:]
run_training_complex.main()
