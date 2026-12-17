"""Dump rifle body mounts (pos/quat in parent frame) and mesh vertex extents in the rifle body frame."""
import sys, json
sys.path.insert(0, "/workspace")
import numpy as np, mujoco
from sim.runners.run_paintball_sim import SCENE_FILES, _resolve_spawn, create_paintball_runtime
sx, sy, sz, syaw = _resolve_spawn("training-complex", SCENE_FILES["training-complex"], "start")
rt = create_paintball_runtime(scene="training-complex", spawn="start", spawn_override=(sx, sy, sz, syaw), no_band=True,
                              with_rifle=True, headless=True, stair_config="/workspace/sim/configs/gndm_unified_policy_config.yaml")
m = rt["sim_env"].mj_model
out = {}
for bname in ("m4a1_rifle", "m4a1_rifle_slung"):
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, bname)
    parent = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.body_parentid[b]))
    pts = []
    for g in range(m.ngeom):
        if int(m.geom_bodyid[g]) != b or int(m.geom_type[g]) != 7:
            continue
        mid = int(m.geom_dataid[g])
        v = m.mesh_vert[m.mesh_vertadr[mid]: m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
        R = np.zeros(9); mujoco.mju_quat2Mat(R, m.geom_quat[g]); R = R.reshape(3, 3)
        pts.append(v @ R.T + m.geom_pos[g])
    P = np.concatenate(pts)
    out[bname] = {"parent": parent, "pos": m.body_pos[b].tolist(), "quat": m.body_quat[b].tolist(),
                  "min": P.min(0).round(4).tolist(), "max": P.max(0).round(4).tolist()}
    # histogram of the lowest vertex along the long axis (magazine / grip locate where it drops)
    ax = int(np.argmax(P.max(0) - P.min(0)))
    edges = np.linspace(P[:, ax].min(), P[:, ax].max(), 11)
    prof = []
    for i in range(10):
        s = P[(P[:, ax] >= edges[i]) & (P[:, ax] <= edges[i + 1])]
        prof.append([round(float(edges[i]), 3), round(float(edges[i + 1]), 3)] + (s.min(0).round(3).tolist() + s.max(0).round(3).tolist() if len(s) else []))
    out[bname]["long_axis"] = ax
    out[bname]["profile"] = prof
print(json.dumps(out, indent=1))
