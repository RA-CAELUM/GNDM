import sys, numpy as np, mujoco
sys.path.insert(0, "/workspace")
from sim.runners.run_soldier_course import run_course
seed = int(sys.argv[1]); jit = float(sys.argv[2])
st = {"events": []}
def cb(ctx):
    se = ctx["sim_env"]; m = se.mj_model; d = se.mj_data
    if "db" not in st:
        st["db"] = {b for b in range(m.nbody) if "door_kick" in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "")}
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "door_kick_01_hinge"); st["q"] = m.jnt_qposadr[jid]
    f6 = np.zeros(6)
    for i in range(d.ncon):
        c = d.contact[i]; b1 = m.geom_bodyid[c.geom1]; b2 = m.geom_bodyid[c.geom2]
        if (b1 in st["db"]) == (b2 in st["db"]): continue
        o = b2 if b1 in st["db"] else b1
        nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, o)
        if nm == "world": continue
        mujoco.mj_contactForce(m, d, i, f6); f = float(np.linalg.norm(f6[:3]))
        if f > 20 and (not st["events"] or st["events"][-1][1] != nm):
            st["events"].append((round(ctx["step"]*0.005, 2), nm, round(f), round(float(d.qpos[st["q"]]), 2), ctx["soldier"].stage))
code, summ = run_course(seed=seed, spawn_jitter=jit, quiet=True, step_callback=cb)
for e in st["events"][:20]: print(e)
print("exit", code)
