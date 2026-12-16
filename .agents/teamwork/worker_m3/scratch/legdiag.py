import sys
sys.path.insert(0, "/workspace"); sys.path.insert(0, "/workspace/sim/runners")
import run_paintball_sim as R
import os
if os.environ.get("HEADCOPY"):
    sys.path.insert(0, "/workspace/.agents/teamwork/worker_m3/scratch/headcopy")
import mujoco
rt = R.create_paintball_runtime(scene=sys.argv[1], spawn=sys.argv[2], no_band=True, with_rifle=True, headless=True, enable_telemetry=True)
import policies.stair_policy_router as SR; print("router from", SR.__file__)
env = rt["sim_env"]; m = env.mj_model; d = env.mj_data
print("first joint:", mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, 0), "spawn", rt["spawn_xyz"])
pid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
for i in range(300):
    env.sim_step()
    if i % 20 == 0:
        print(i, "qpos[:3]", d.qpos[:3].round(3), "pelvis", d.xpos[pid].round(3), flush=True)
rt["sim"].close()
