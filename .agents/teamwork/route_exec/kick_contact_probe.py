"""Log robot contacts (excluding foot-floor) during the kick-door task within [T0, T1] (env KT0/KT1)."""
import sys, os; sys.path.insert(0, '/workspace'); sys.path.insert(0, '/workspace/sim/runners')
import mujoco
from policies import route_soldier as rs
T0, T1 = float(os.environ.get('KT0', 42.0)), float(os.environ.get('KT1', 43.5))
orig = rs.RouteSoldierPolicy._run_kick_door
seen = set()
def wrapped(self, d, task):
    m = self.m
    if T0 <= self.t <= T1:
        for i in range(d.ncon):
            c = d.contact[i]
            b1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[c.geom1]) or 'world'
            b2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[c.geom2]) or 'world'
            g1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, c.geom1) or '?'
            g2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, c.geom2) or '?'
            if 'ankle' in b1 + b2 and 'world' in (b1, b2) and ('floor' in g1 + g2 or g1 == '?' or g2 == '?'):
                continue
            key = (g1, g2)
            if key not in seen or int(self.t * 20) % 4 == 0:
                seen.add(key)
                print(f'CON t={self.t:6.2f} {b1}:{g1} <-> {b2}:{g2} pos={c.pos.round(2)}', flush=True)
    return orig(self, d, task)
rs.RouteSoldierPolicy._run_kick_door = wrapped
import run_training_complex
sys.argv = ['x'] + sys.argv[1:]
run_training_complex.main()
