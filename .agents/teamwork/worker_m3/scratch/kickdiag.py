import sys, json, numpy as np, mujoco
sys.path.insert(0, "/workspace")
from sim.runners.run_soldier_course import run_course
args = sys.argv[1:]
spawn = tuple(float(v) for v in (args[0] if args else "25.6,0,0").split(","))
stage = args[1] if len(args) > 1 else "KICK_ALIGN"
steps = int(args[2]) if len(args) > 2 else 2600
state = {}
def cb(ctx):
    se = ctx["sim_env"]; m = se.mj_model; d = se.mj_data
    if "door_bodies" not in state:
        state["door_bodies"] = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in ("door_kick_01",)}
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "door_kick_01_hinge")
        state["qadr"] = m.jnt_qposadr[jid] if jid >= 0 else None
        # door body and children
        db = set()
        for b in range(m.nbody):
            nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or ""
            if "door_kick" in nm: db.add(b)
        state["db"] = db
    r = ctx["router"]
    if r.is_kick_mode and ctx["step"] % 8 == 0:
        ab = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")
        toe = d.xpos[ab] + d.xmat[ab].reshape(3,3) @ np.array([0.13, 0, -0.02])
        pel = d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")]
        tg = r._kick_target_w
        print(f"  KICK t={ctx['step']*m.opt.timestep:6.2f} ph={r.kick_phase:.2f} toe=({toe[0]:.2f},{toe[1]:.2f},{toe[2]:.2f}) tgt=({tg[0]:.2f},{tg[1]:.2f},{tg[2]:.2f}) d={np.linalg.norm(toe-tg):.3f} pel=({pel[0]:.2f},{pel[1]:.2f},{pel[2]:.2f})", flush=True)
    f6 = np.zeros(6)
    agg = {}
    for i in range(d.ncon):
        c = d.contact[i]
        b1 = m.geom_bodyid[c.geom1]; b2 = m.geom_bodyid[c.geom2]
        if (b1 in state["db"]) == (b2 in state["db"]): continue
        other = b2 if b1 in state["db"] else b1
        nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, other)
        mujoco.mj_contactForce(m, d, i, f6)
        agg[nm] = max(agg.get(nm, 0), float(np.linalg.norm(f6[:3])))
    t = ctx["step"] * m.opt.timestep
    if agg and ctx["step"] % 4 == 0:
        q = d.qpos[state["qadr"]] if state["qadr"] is not None else float("nan")
        print(f"t={t:6.2f} q={q:+.2f} " + " ".join(f"{k}:{v:.0f}" for k, v in sorted(agg.items())), flush=True)
code, summ = run_course(max_steps=steps, dev_start_stage=stage, dev_spawn=spawn, quiet=False, step_callback=cb, debug_every=float(args[3]) if len(args) > 3 else 0.0)
print("exit", code, summ.get("exit_reason"), summ.get("fell"), summ.get("min_pelvis_z_m")); print("foot", summ.get("foot_door_max_force_n"), summ.get("foot_door_max_angle_rad"))
