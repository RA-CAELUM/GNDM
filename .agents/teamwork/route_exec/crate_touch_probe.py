"""Count which robot geoms touch the crate (per physics step) during the crate task."""
import sys, collections, atexit; sys.path.insert(0, '/workspace'); sys.path.insert(0, '/workspace/sim/runners')
import mujoco
from policies import route_soldier as rs
cnt = collections.Counter(); n = [0]
orig = rs.RouteSoldierPolicy._run_crate
def wrapped(self, d, task):
    m = self.m; n[0] += 1
    for i in range(d.ncon):
        c = d.contact[i]
        g = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, x) or f'#{x}' for x in (c.geom1, c.geom2)]
        b = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[x]) or 'world' for x in (c.geom1, c.geom2)]
        if any('crate' in x for x in b):
            other = 0 if 'crate' not in b[0] else 1
            if b[other] != 'world':
                cnt[f'{b[other]}:{g[other]}'] += 1
    return orig(self, d, task)
rs.RouteSoldierPolicy._run_crate = wrapped
atexit.register(lambda: [print('TOUCH', k, round(v / max(n[0], 1), 3)) for k, v in cnt.most_common(12)])
import run_training_complex
sys.argv = ['x'] + sys.argv[1:]
run_training_complex.main()
