import sys, math, numpy as np, mujoco
sys.path.insert(0, "/workspace")
from sim.runners.run_soldier_course import run_course
args = sys.argv[1:]
spawn = tuple(float(v) for v in (args[0] if args else "12.4,0,0").split(","))
nk = int(args[1]) if len(args) > 1 else 3
rx = float(args[2]) if len(args) > 2 else 0.60
st = {"n": 0, "next": 2.0, "log": []}
def cb(ctx):
    se = ctx["sim_env"]; m = se.mj_model; d = se.mj_data; r = ctx["router"]; sol = ctx["soldier"]
    t = ctx["step"] * m.opt.timestep
    if "init" not in st:
        st["init"] = True
        def upd(dd):
            sol._stop()
        sol._update = upd
        st["pel"] = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        st["ab"] = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")
    pel = d.xpos[st["pel"]]; R = d.xmat[st["pel"]].reshape(3,3); yaw = math.atan2(R[1,0], R[0,0])
    if not r.is_kick_mode and t >= st["next"] and st["n"] < nk:
        tgt = pel + np.array([math.cos(yaw)*rx - math.sin(yaw)*(-0.16), math.sin(yaw)*rx + math.cos(yaw)*(-0.16), 0])
        tgt[2] = 0.30
        if r.start_kick(tgt, floor_z=0.0, pre_s=float(args[3]) if len(args) > 3 else 0.35):
            st["n"] += 1; st["next"] = 1e9; st["k0"] = (pel.copy(), yaw, t); st["mind"] = 9.0; st["active"] = True
    if r.is_kick_mode:
        toe = d.xpos[st["ab"]] + d.xmat[st["ab"]].reshape(3,3) @ np.array([0.13,0,-0.02])
        if r.kick_phase > 0 and r.kick_phase < 1:
            st["mind"] = min(st["mind"], float(np.linalg.norm(toe - r._kick_target_w)))
            st["maxfwd"] = max(st.get("maxfwd", -9), float(toe[0]-st["k0"][0][0]))
    elif st.get("active"):
        st["active"] = False
        p0, y0, t0 = st["k0"]
        print(f"KICK#{st['n']} t0={t0:.2f} mind={st['mind']:.3f} dyaw={yaw-y0:+.2f} dxy=({pel[0]-p0[0]:+.2f},{pel[1]-p0[1]:+.2f}) maxfwd_toe={st.get('maxfwd',0):.2f} z={pel[2]:.2f}", flush=True)
        st["maxfwd"] = -9
        st["next"] = t + 1.5
code, summ = run_course(max_steps=int(2.0/0.005 + nk*4.6/0.005), dev_start_stage="KICK_SETTLE", dev_spawn=spawn, quiet=True, step_callback=cb)
print("exit", code, summ.get("exit_reason"), summ.get("min_pelvis_z_m"))
