import sys, time, math
sys.path.insert(0, "/workspace")
import numpy as np, mujoco
from pathlib import Path
from sim.runners.run_paintball_sim import create_paintball_runtime
rt = create_paintball_runtime(scene="course", spawn="start", no_band=True, with_rifle=True, headless=True,
    stair_config=Path("/workspace/sim/configs/gndm_unified_policy_config.yaml"), enable_telemetry=True)
env = rt["sim_env"]; m = env.mj_model; d = env.mj_data; sr = rt["stair_router"]
pel = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
print("timestep", m.opt.timestep, "qpos0 z", d.qpos[2], "nq", m.nq)
t0 = time.time()
for i in range(int(sys.argv[1]) if len(sys.argv)>1 else 3000):
    if i % 10 == 0:
        mx = 0.0 if i < 500 else 1.0
        sr.update_perception("FLAT", None, move_x=mx, stance_height=0.74)
    env.sim_step()
    if i % 250 == 0:
        p = d.xpos[pel]; print(i, f"t={time.time()-t0:.1f}s pel=({p[0]:.2f},{p[1]:.2f},{p[2]:.2f})", sr.status_summary(), rt["offhand"].mode, flush=True)
print("wall", time.time()-t0)
s = rt["telemetry"].summary(); print({k: s[k] for k in ["hand_door_max_force_n","hand_door_max_angle_rad","fell","min_pelvis_z_m","waypoints_reached"]})
