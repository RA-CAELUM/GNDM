"""Solve crouch & kneel reference leg poses on the composed G1+M4A1 deployment model via FK + mj_geomDistance."""
import sys, math, numpy as np, mujoco, tempfile
from pathlib import Path
sys.path.insert(0, "/workspace")
from scipy.optimize import minimize
from sim.runners import run_paintball_sim as rps
from sim.runners.eval_combat_locomotion import OPEN_FIELD_XML
from policies.stair_policy_router import BODY_29_MUJOCO_NAMES
import yaml

arena = Path(tempfile.gettempdir()) / "pose_open.xml"; arena.write_text(OPEN_FIELD_XML)
rc = rps.load_rifle_config(rps.DEFAULT_RIFLE_CONFIG_YAML); pose = rps.resolve_repo_path(rc["pose_yaml"])
out = Path(tempfile.gettempdir()) / "pose_model.xml"
rps.compose_g1_arena_xml(arena, (0, 0, 0.9), 0.0, out, with_rifle=True, pose_yaml_path=pose, rifle_cfg=rc)
m = mujoco.MjModel.from_xml_path(str(out)); d = mujoco.MjData(m)
qadr = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in BODY_29_MUJOCO_NAMES]
ang = (yaml.safe_load(pose.read_text()) or {}).get("joint_angles", {})
upper = [float(ang.get(n, 0.0)) for n in BODY_29_MUJOCO_NAMES[12:]]
floor = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
def body_geoms(bname):
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, bname)
    return [g for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_contype[g] | m.geom_conaffinity[g]]
G = {k: body_geoms(k) for k in ("left_knee_link", "right_knee_link", "left_ankle_roll_link", "right_ankle_roll_link")}
lim = np.array([m.jnt_range[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in BODY_29_MUJOCO_NAMES[:12]])
fromto = np.zeros(6)
_corners = np.array([[sx,sy,sz] for sx in (-1,1) for sy in (-1,1) for sz in (-1,1)], dtype=float)
def _gpts(g):
    if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
        mid = m.geom_dataid[g]; a = m.mesh_vertadr[mid]; n = m.mesh_vertnum[mid]
        return m.mesh_vert[a:a+n].astype(float)
    if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
        return _corners * m.geom_size[g]
    return None
def gdist(gs):
    best = 9.0
    for g in gs:
        P = _gpts(g)
        if P is None:
            best = min(best, mujoco.mj_geomDistance(m, d, g, floor, 1.0, fromto)); continue
        R = d.geom_xmat[g].reshape(3,3); z = (P @ R.T)[:,2] + d.geom_xpos[g][2]
        best = min(best, float(z.min()))
    return best
def setq(x, pel_z, waist_pitch=0.0):
    pitch, px = x[0], x[1]
    q = x[2:14]
    d.qpos[:] = 0
    d.qpos[0:3] = [px, 0, pel_z]
    d.qpos[3:7] = [math.cos(pitch/2), 0, math.sin(pitch/2), 0]
    for i in range(12): d.qpos[qadr[i]] = q[i]
    for i in range(17): d.qpos[qadr[12+i]] = upper[i]
    d.qpos[qadr[14]] += waist_pitch
    mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
def com_xy():
    return d.subtree_com[bid("pelvis")][:2].copy()
def foot_pitch(side):
    R = d.xmat[bid(f"{side}_ankle_roll_link")].reshape(3,3)
    return math.atan2(-R[2,0], R[2,2]), math.atan2(R[2,1], R[2,2])
def lim_pen(q):
    return np.sum(np.clip(lim[:,0]-q,0,None)**2 + np.clip(q-lim[:,1],0,None)**2)

def solve_kneel(pel_z, x0):
    def f(x):
        setq(x, pel_z)
        q = x[2:14]
        c = 0.0
        c += 400*gdist(G["right_knee_link"])**2
        c += 400*gdist(G["right_ankle_roll_link"])**2
        c += 400*gdist(G["left_ankle_roll_link"])**2
        lp, lr = foot_pitch("left"); c += 20*(lp**2 + lr**2)
        # left foot forward, right knee behind; com between them (closer to the middle)
        lf = d.xpos[bid("left_ankle_roll_link")][:2]; rk = d.xpos[bid("right_knee_link")][:2]; rf = d.xpos[bid("right_ankle_roll_link")][:2]
        mid = (lf + rk) / 2
        cx = com_xy(); c += 30*np.sum((cx - mid)**2)
        c += 3*(lf[1]-0.13)**2 + 3*(rk[1]+0.12)**2 + 3*(rf[1]+0.13)**2
        c += 2*x[0]**2  # upright pelvis
        c += 0.5*np.sum(q[[1,2,5,7,8,11]]**2)
        c += 1000*lim_pen(q)
        return c
    r = minimize(f, x0, method="Powell", options={"maxiter": 60000, "xtol":1e-5, "ftol":1e-9})
    return r

def solve_crouch(pel_z, x0, pitch_target=0.25):
    def f(x):
        setq(x, pel_z)
        q = x[2:14]
        c = 0.0
        c += 400*gdist(G["left_ankle_roll_link"])**2 + 400*gdist(G["right_ankle_roll_link"])**2
        for s in ("left","right"):
            p_, r_ = foot_pitch(s); c += 20*(p_**2+r_**2)
        lf = d.xpos[bid("left_ankle_roll_link")][:2]; rf = d.xpos[bid("right_ankle_roll_link")][:2]
        cx = com_xy(); c += 30*np.sum((cx - (lf+rf)/2 - np.array([0.03,0]))**2)
        c += 3*(lf[1]-0.13)**2 + 3*(rf[1]+0.13)**2 + 3*(lf[0]-rf[0])**2
        # symmetric
        c += 5*np.sum((q[:6]-q[6:]*np.array([1,-1,-1,1,1,-1]))**2)
        c += 1.0*(x[0]-pitch_target)**2
        c += 0.5*np.sum(q[[1,2,5,7,8,11]]**2)
        # knees well clear of floor
        kd = min(gdist(G["left_knee_link"]), gdist(G["right_knee_link"])); c += 50*max(0, 0.15-kd)**2
        c += 1000*lim_pen(q)
        return c
    return minimize(f, x0, method="Powell", options={"maxiter": 60000, "xtol":1e-5, "ftol":1e-9})

def report(tag, x, pel_z):
    setq(x, pel_z)
    lp, lr = foot_pitch("left"); rp, rr = foot_pitch("right")
    print(f"== {tag} pel_z={pel_z} pelvis_pitch={math.degrees(x[0]):.1f}deg px={x[1]:.3f}")
    print("   q12 =", "(" + ", ".join(f"{v:+.3f}" for v in x[2:14]) + ")")
    for k,gs in G.items(): print(f"   dist {k}: {gdist(gs):.4f}")
    print(f"   foot pitch L={math.degrees(lp):.1f} R={math.degrees(rp):.1f}; com={com_xy()}, lf={d.xpos[bid('left_ankle_roll_link')][:2]}, rk={d.xpos[bid('right_knee_link')][:2]}, rf={d.xpos[bid('right_ankle_roll_link')][:2]}")
    tz = d.xmat[bid("torso_link")].reshape(3,3); print(f"   torso pitch {math.degrees(math.atan2(-tz[2,0], tz[2,2])):.1f} deg")

old_kneel = np.array([-1.50, 0.04, 0.00, 1.50, 0.00, -0.04, +0.15, -0.04, 0.00, 1.55, -0.13, +0.04])
for z in (0.483, 0.45, 0.43):
    best=None
    for seed in range(3):
        x0 = np.concatenate([[0.05, 0.0], old_kneel + np.random.default_rng(seed).normal(0, 0.1, 12)])
        r = solve_kneel(z, x0)
        if best is None or r.fun < best.fun: best = r
    print("kneel cost", best.fun); report("KNEEL", best.x, z)
default = np.array([-0.312,0,0,0.669,-0.363,0]*2)
for z in (0.60, 0.57, 0.55):
    best=None
    for pt in (0.15, 0.25, 0.35):
        x0 = np.concatenate([[pt, 0.0], np.array([-1.0,0,0,1.6,-0.6,0]*2)])
        r = solve_crouch(z, x0, pt)
        if best is None or r.fun < best.fun: best = r; bpt = pt
    print("crouch cost", best.fun, "pitch tgt", bpt); report("CROUCH", best.x, z)
