import json, math, numpy as np, mujoco
m = mujoco.MjModel.from_xml_path("/workspace/sim/mjcf/scenes/training_complex.xml")
d = mujoco.MjData(m)
R = json.load(open("/workspace/sim/mjcf/scenes/training_complex_route.json"))
W = {w["name"]: np.array(w["pos"], float) for w in R["waypoints"]}
def gname(i): return mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or f"#{i}"
doors = ["door_hand_tc_g1","door_kick_tc_g1","door_hand_tc_l2","door_kick_tc_l2"]
legs = [(f"wp_{i:02d}", f"wp_{i+1:02d}") for i in range(8, 33)]
for dn in doors:
    jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, dn + "_hinge")
    bid = m.jnt_bodyid[jid]
    for q in (1.0, 1.57, 2.15, -1.0, -1.57):
        if q < m.jnt_range[jid][0] or q > m.jnt_range[jid][1]: continue
        mujoco.mj_resetData(m, d); d.qpos[m.jnt_qposadr[jid]] = q; mujoco.mj_forward(m, d)
        hits = []
        for a, b in legs:
            pa, pb = W[a], W[b]
            if abs(pa[2]-pb[2]) > 0.01 or abs(pa[2]-m.body_pos[bid][2])>0.01: continue
            v = pb - pa; L = np.linalg.norm(v[:2]); u = v / np.linalg.norm(v); side = np.array([-u[1], u[0], 0])
            for h in (0.35, 0.9, 1.35):
                for off in (-0.3, 0.0, 0.3):
                    g = np.array([-1], dtype=np.int32)
                    dist = mujoco.mj_ray(m, d, pa + [0, 0, h] + side*off, u, None, 1, -1, g)
                    if 0 <= dist < L and int(m.geom_bodyid[g[0]]) == bid:
                        hits.append(f"{a}->{b} off={off:+.1f} h={h} at {dist:.2f}m")
        print(f"{dn} q={q:+.2f}: {'clear' if not hits else 'BLOCKS ' + '; '.join(sorted(set(hits))[:6])}")
