"""GENERAL straight-up-S1 probe: turn=0, forward 0.5; optional mirrored height-scan grid (argv[2]=='mirror')."""
import math, sys
import numpy as np, mujoco
sys.path.insert(0, "/workspace")
from sim.runners.run_paintball_sim import SCENE_FILES, _resolve_spawn, create_paintball_runtime
sx, sy, sz, syaw = _resolve_spawn("training-complex", SCENE_FILES["training-complex"], "stairs")
sy += 0.6  # start just before the first step
rt = create_paintball_runtime(scene="training-complex", spawn="stairs", spawn_override=(sx, sy, sz, syaw),
                              no_band=True, with_rifle=True, headless=True, stair_config=sys.argv[1], enable_telemetry=True)
env, r = rt["sim_env"], rt["stair_router"]
mode = sys.argv[2] if len(sys.argv) > 2 else "normal"
if mode == "mirror":
    r._ray_grid_xy[:, 1] *= -1.0
m, d = env.mj_model, env.mj_data
pel = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
dt = m.opt.timestep
def yaw():
    R = d.xmat[pel].reshape(3, 3); return math.atan2(R[1, 0], R[0, 0])
def run(sec, mx, label, lbl="FLAT", every=1.0):
    n = int(sec / dt)
    for i in range(1, n + 1):
        r.update_perception(lbl, None, move_x=mx, move_y=0.0, turn=0.0, sprint=False, stance_height=None,
                            aim_pitch=0.0, aim_yaw=0.0, rifle_hold=True, lean=0.0, jump=False)
        env.sim_step()
        if i % int(every / dt) == 0:
            p = d.xpos[pel]
            print(f"{mode} {label} t={i*dt:5.1f} pel=({p[0]:.2f},{p[1]:.2f},{p[2]:.2f}) yaw={yaw():+.2f}", flush=True)
run(1.5, 0.0, "settle", every=10)
r.set_rifle_slung(True)
run(2.5, 0.0, "sling", every=10)
run(14.0, 0.45, "climb", lbl="STAIRS_UP", every=1.0)
# after the (mirrored-scan) fall: idle, let the router's GET-UP skill act
r._ray_grid_xy[:, 1] = np.abs(r._ray_grid_xy[:, 1]) * np.sign(r._ray_grid_xy[:, 1]) * (-1.0 if mode == "mirror" else 1.0)
for k in range(24):
    run(1.0, 0.0, f"after getup={r.is_getup_mode} falls={r.falls_detected} ok={r.getups_completed}", every=1.0)
