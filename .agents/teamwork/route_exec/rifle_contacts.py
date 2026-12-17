"""Run the S2A segment and log contacts of rifle geoms (in-hand + slung) and arm geoms with the world."""
import sys, collections
sys.path.insert(0, "/workspace")
import mujoco, numpy as np
from sim.runners import run_training_complex as R
args = R.build_parser().parse_args(["--policy-config", sys.argv[1], "--seed", "1", "--spawn", "l2", "--spawn-pose",
                                    "20.25,-0.3,3.0,-1.5708", "--start-wp", "wp_31", "--max-steps", "9000", "--quiet"])
orig = R.CourseMetrics.step
cnt = collections.Counter(); first = {}
def step(self, d):
    orig(self, d)
    m = self.m
    if d.time < 8.5 or d.time > 16.5:
        return
    for i in range(d.ncon):
        c = d.contact[i]
        for g, o in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
            b = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g])) or ""
            ob = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[o])) or ""
            on = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, int(o)) or str(o)
            if ("rifle" in b or "slung" in b or "shoulder" in b or "elbow" in b or "wrist" in b or "hand" in b) \
                    and int(m.geom_bodyid[o]) not in self.router._robot_bodies:
                k = (b, on.split("_0")[0] if on else ob); cnt[k] += 1; first.setdefault(k, round(float(d.time), 2))
R.CourseMetrics.step = step
R.run(args)
for k, v in cnt.most_common(15):
    print(f"{v:6d}  first t={first[k]:6.2f}  {k[0]:28s} <-> {k[1]}")
print("hand rifle contype/conaffinity:", end=" ")
