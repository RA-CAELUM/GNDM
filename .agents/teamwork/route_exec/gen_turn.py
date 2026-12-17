"""GENERAL (slung) yaw response probe on flat ground: forward 0.3-0.5 with turn +-1, +-0.5."""
import math, sys
import numpy as np, mujoco
sys.path.insert(0, "/workspace")
from sim.runners.run_paintball_sim import SCENE_FILES, _resolve_spawn, create_paintball_runtime
sx, sy, sz, syaw = _resolve_spawn("training-complex", SCENE_FILES["training-complex"], "start")
rt = create_paintball_runtime(scene="training-complex", spawn="start", spawn_override=(sx, sy, sz, syaw),
                              no_band=True, with_rifle=True, headless=True, stair_config=sys.argv[1] if len(sys.argv) > 1 else None,
                              enable_telemetry=True) if len(sys.argv) > 1 else \
     create_paintball_runtime(scene="training-complex", spawn="start", spawn_override=(sx, sy, sz, syaw),
                              no_band=True, with_rifle=True, headless=True, enable_telemetry=True)
env, r = rt["sim_env"], rt["stair_router"]
m, d = env.mj_model, env.mj_data
pel = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
dt = m.opt.timestep
def yaw():
    R = d.xmat[pel].reshape(3, 3); return math.atan2(R[1, 0], R[0, 0])
def run(sec, mx, turn, label):
    n = int(sec / dt); y0 = yaw(); acc = 0.0; prev = y0
    for i in range(n):
        r.update_perception("flat", None, move_x=mx, move_y=0.0, turn=turn, sprint=False, stance_height=None,
                            aim_pitch=0.0, aim_yaw=0.0, rifle_hold=True, lean=0.0, jump=False)
        env.sim_step()
        y = yaw(); acc += math.atan2(math.sin(y - prev), math.cos(y - prev)); prev = y
    p = d.xpos[pel]
    print(f"{label:28s} mean wz={acc/sec:+.3f} rad/s  pel=({p[0]:.2f},{p[1]:.2f},{p[2]:.2f}) slung={r.rifle_slung}", flush=True)
run(2.0, 0.0, 0.0, "settle COMBAT")
r.set_rifle_slung(True)
run(3.0, 0.0, 0.0, "sling")
for mx, t in [(0.0, 0.0), (0.4, 0.0), (0.4, 1.0), (0.4, -1.0), (0.4, 0.5), (0.4, -0.5), (0.0, 1.0), (0.0, -1.0)]:
    run(4.0, mx, t, f"GENERAL mx={mx} turn={t:+.1f}")
