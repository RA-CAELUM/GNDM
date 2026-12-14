import sys, math, numpy as np, mujoco
sys.path.insert(0, "/workspace")
from sim.runners.run_soldier_course import run_course
mx, my, tn = (float(v) for v in sys.argv[1].split(","))
st = {}
def cb(ctx):
    se = ctx["sim_env"]; m = se.mj_model; d = se.mj_data; sol = ctx["soldier"]
    t = ctx["step"] * m.opt.timestep
    if "init" not in st:
        st["init"] = True
        def upd(dd):
            tt = sol.t
            if tt < 1.0: sol._stop()
            else:
                sol._stop(); sol._mx = mx; sol._my = my; sol._turn = tn
        sol._update = upd
        st["pel"] = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    if ctx["step"] % 200 == 0:
        R = d.xmat[st["pel"]].reshape(3,3); p = d.xpos[st["pel"]]
        print(f"t={t:.1f} p=({p[0]:.2f},{p[1]:.2f},{p[2]:.2f}) yaw={math.atan2(R[1,0],R[0,0]):+.2f}", flush=True)
code, summ = run_course(max_steps=1400, dev_start_stage="CLIMB_CRATES", dev_spawn=(12.4, 0.0, 0.0), quiet=True, step_callback=cb)
print("fell", summ.get("fell"))
