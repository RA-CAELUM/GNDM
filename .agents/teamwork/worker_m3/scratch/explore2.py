import sys, time, math, argparse
sys.path.insert(0, "/workspace")
import numpy as np, mujoco
from pathlib import Path
from sim.runners.run_paintball_sim import create_paintball_runtime
ap = argparse.ArgumentParser()
ap.add_argument("--x", type=float, default=12.4); ap.add_argument("--y", type=float, default=0.0); ap.add_argument("--z", type=float, default=0.0)
ap.add_argument("--slung", type=int, default=1); ap.add_argument("--mx", type=float, default=0.8)
ap.add_argument("--sprint", type=int, default=0)
ap.add_argument("--goalx", type=float, default=26.0); ap.add_argument("--goaly", type=float, default=0.0)
ap.add_argument("--kt", type=float, default=2.0); ap.add_argument("--steps", type=int, default=6000); ap.add_argument("--jumpx", type=float, default=-99)
a = ap.parse_args()
rt = create_paintball_runtime(scene="course", spawn_override=(a.x, a.y, a.z, 0.0), no_band=True, with_rifle=True, headless=True,
    stair_config=Path("/workspace/sim/configs/gndm_unified_policy_config.yaml"), enable_telemetry=True)
env = rt["sim_env"]; m = env.mj_model; d = env.mj_data; sr = rt["stair_router"]
pel = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
t0 = time.time(); jumped=False
for i in range(a.steps):
    p = d.xpos[pel]; R = d.xmat[pel].reshape(3,3); yaw = math.atan2(R[1,0], R[0,0])
    if i == 100 and a.slung: sr.set_rifle_slung(True)
    if i % 4 == 0:
        des = math.atan2(a.goaly - p[1], a.goalx - p[0]); err = math.atan2(math.sin(des-yaw), math.cos(des-yaw))
        mx = 0.0 if i < 300 else a.mx
        if p[0] > a.goalx: mx = 0.0
        jump = False
        if (not jumped) and p[0] > a.jumpx: jump = True; jumped = True
        sr.update_perception("FLAT", None, move_x=mx, turn=float(np.clip(a.kt*err,-1,1)), sprint=bool(a.sprint), stance_height=0.74, jump=jump)
    env.sim_step()
    if i % 200 == 0:
        print(i, f"pel=({p[0]:.2f},{p[1]:.2f},{p[2]:.2f}) yaw={yaw:.2f} up={R[2,2]:.2f}", sr.status_summary(), rt["offhand"].mode, flush=True)
print("wall", time.time()-t0)
s = rt["telemetry"].summary(); print({k: s[k] for k in ["hand_crate_max_force_n","crate_max_displacement_m","fell","min_pelvis_z_m","waypoints_reached"]})
