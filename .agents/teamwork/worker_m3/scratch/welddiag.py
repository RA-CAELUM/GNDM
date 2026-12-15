import sys, numpy as np, mujoco
sys.path.insert(0, "/workspace")
from sim.runners.run_soldier_course import run_course
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
jit = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
steps = int(sys.argv[3]) if len(sys.argv) > 3 else 36000
st = {"prev": None, "maxpen": 0.0}
def cb(ctx):
    se = ctx["sim_env"]; m = se.mj_model; d = se.mj_data
    if "eq" not in st:
        st["eq"] = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, "left_hand_handguard")
        st["s1"] = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "left_palm_site")
        st["s2"] = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "rifle_handguard_grasp_site")
    a = int(d.eq_active[st["eq"]])
    gap = float(np.linalg.norm(d.site_xpos[st["s1"]] - d.site_xpos[st["s2"]]))
    t = ctx["step"] * m.opt.timestep
    if st["prev"] is not None and a != st["prev"]:
        print(f"WELD t={t:7.3f} {st['prev']}->{a} gap={gap:.3f} stage={ctx['soldier'].stage}", flush=True)
    st["prev"] = a
    off = ctx["router"]._offhand
    if off is not None and off._seating and 23.0 < t < 25.0 and ctx["step"] % 20 == 0:
        pb = d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")]
        print(f"  HG t={t:.3f} hg={np.round(d.site_xpos[st['s2']]-pb,3)} palm={np.round(d.site_xpos[st['s1']]-pb,3)} ref={None if off._hg_ref_pelvis is None else np.round(off._hg_ref_pelvis,3)} rq={np.round(d.qpos[off._rqpos_adr],2)} rqt={np.round(off._right_q_target,2)}")
    if off is not None and off._seating and ctx["step"] % 100 == 0:
        g, an = off.weld_seat_error(d)
        cons = set()
        for i in range(d.ncon):
            c = d.contact[i]
            for ga, gb in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                bn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[ga]) or ""
                if bn.startswith("left_") and ("wrist" in bn or "hand" in bn or "elbow" in bn):
                    cons.add(bn + "<>" + (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[gb]) or "?"))
        dq = off._left_q_target - d.qpos[off._qpos_adr]
        print("   dbg", [np.round(x,3) for x in getattr(off, "_dbg_seat", ())], "sdq", np.round(off._seat_dq,2), "lo", np.round(off._q_low,2), "hi", np.round(off._q_high,2))
        print("   cons", sorted(cons), "qerr", np.round(dq, 2), "tgt", np.round(off._left_q_target, 2))
        print(f"SEAT t={t:7.3f} gap={g:.3f} ang={an:.2f} mode={off.mode} slung={ctx['router'].rifle_slung} stage={ctx['soldier'].stage}", flush=True)
code, s = run_course(max_steps=steps, seed=seed, spawn_jitter=jit, quiet=True, step_callback=cb)
print("exit", code, s.get("exit_reason"), "crate", s.get("hand_crate_max_force_n"), "pen", s.get("max_robot_object_penetration_m"))
