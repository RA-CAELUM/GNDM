import sys, math
sys.path.insert(0, "/workspace")
import numpy as np, mujoco
from pathlib import Path
from sim.runners.run_paintball_sim import create_paintball_runtime
rt = create_paintball_runtime(scene="course", spawn="start", no_band=True, with_rifle=True, headless=True,
    stair_config=Path("/workspace/sim/configs/gndm_unified_policy_config.yaml"), enable_telemetry=True)
env = rt["sim_env"]; d = env.mj_data; sr = rt["stair_router"]; b = rt["bullets"]
pel = mujoco.mj_name2id(env.mj_model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
for ap in [0.0, -0.2, -0.4, -0.6, 0.2, 0.4]:
  for ay in [0.0, 0.3, -0.3]:
    for i in range(300):
        if i % 4 == 0: sr.update_perception("FLAT", None, aim_pitch=ap, aim_yaw=ay, stance_height=0.74)
        env.sim_step()
    pos, fwd, up, right = b.get_muzzle_frame(d)
    R = d.xmat[pel].reshape(3,3); yaw = math.atan2(R[1,0],R[0,0])
    print(f"cmd pitch={ap:+.2f} yaw={ay:+.2f} -> barrel pitch={math.degrees(math.atan2(fwd[2], math.hypot(fwd[0],fwd[1]))):+.1f}deg yaw_rel={math.degrees(math.atan2(fwd[1],fwd[0])-yaw):+.1f}deg muzzle_z={pos[2]:.2f} pel=({d.xpos[pel][0]:.2f},{d.xpos[pel][1]:.2f})", flush=True)
