"""Print the router's final velocity command + key obs pieces while a leg runs."""
import sys; sys.path.insert(0, '/workspace'); sys.path.insert(0, '/workspace/sim/runners')
import numpy as np
from policies import route_soldier as rs
orig = rs.RouteSoldierPolicy._run_leg
def wrapped(self, d, task):
    r = self.router
    if int(self.t * 2) != int(getattr(self, '_lv', -1)):
        self._lv = int(self.t * 2)
        print(f'CMD t={self.t:5.2f} cmd_vel={np.round(r._cmd_vel, 2)} tgt={np.round(getattr(r, "_cmd_target", np.zeros(3)), 2)} '
              f'label={getattr(r, "_terrain_label", None)} jumpq={getattr(r, "_pending_jump_req", None)} '
              f'hmode={getattr(r, "_stance_height_target", None)}', flush=True)
    if 3.0 <= self.t <= 3.65:
        r._jump_active = True
    elif self.t > 3.65 and self.t < 3.7:
        r._jump_active = False
    return orig(self, d, task)
rs.RouteSoldierPolicy._run_leg = wrapped
import run_training_complex
sys.argv = ['x'] + sys.argv[1:]
run_training_complex.main()
