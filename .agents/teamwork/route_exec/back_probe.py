"""Measure GENERAL (athletic) backward walking: when the kick-door task starts (rifle slung, ~2 m from the door),
override the executive with a pure back-up command (env BMX, normalised, default -0.40 -> -0.34 m/s at
max_lin_vel_x .85) for 5 s, holding turn 0. Prints body-frame displacement and yaw drift, then lets the task run."""
import math
import os
import sys

sys.path.insert(0, '/workspace'); sys.path.insert(0, '/workspace/sim/runners')
from policies import route_soldier as rs

BMX = float(os.environ.get('BMX', -0.40))
A, B = 0.5, 5.5
orig = rs.RouteSoldierPolicy._run_kick_door
st = {}


def wrapped(self, d, task):
    ts = self._stage_time()
    p, yaw = self._pose(d)
    if ts < A:
        return orig(self, d, task)
    if ts < B:
        if 'p0' not in st:
            st['p0'], st['y0'] = p.copy(), yaw
        self._stop()
        self._mx, self._my, self._turn = BMX, 0.0, 0.0
        return False
    if 'done' not in st:
        dw = p[:2] - st['p0'][:2]
        c, s = math.cos(st['y0']), math.sin(st['y0'])
        print(f"BACK mx={BMX:+.2f} cmd_vx={BMX * self.max_vx:+.2f} m/s: body dx={c * dw[0] + s * dw[1]:+.2f} "
              f"dy={-s * dw[0] + c * dw[1]:+.2f} m in {B - A:.0f} s (target {BMX * self.max_vx * (B - A):+.2f}), "
              f"yaw drift {math.degrees(yaw - st['y0']):+.0f} deg, z={p[2]:.2f}", flush=True)
        st['done'] = True
        raise SystemExit(0)
    return orig(self, d, task)


rs.RouteSoldierPolicy._run_kick_door = wrapped
import run_training_complex  # noqa: E402

sys.argv = ['x'] + sys.argv[1:]
run_training_complex.main()
