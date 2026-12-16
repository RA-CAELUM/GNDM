import sys, math, numpy as np, mujoco
from pathlib import Path
sys.path.insert(0, "/workspace/sim/runners"); sys.path.insert(0, "/workspace")
import run_paintball_sim as R
out = Path("/workspace/.agents/teamwork/reviewer_course/composed.xml")
R.compose_g1_arena_xml(R.SCENE_FILES["training-complex"], (15.0, 6.0, 6.0), math.pi, out, with_rifle=True)
m = mujoco.MjModel.from_xml_path(str(out))
print("composed timestep", m.opt.timestep, "integrator", m.opt.integrator, "nu", m.nu)
for j in range(m.njnt):
    n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
    if n.startswith("target_mover") or "door" in n or "crate" in n:
        dof = m.jnt_dofadr[j]
        print(f"{n:40s} damp={m.dof_damping[dof]:.3f} floss={m.dof_frictionloss[dof]:.3f} arm={m.dof_armature[dof]:.3f} stiff={m.jnt_stiffness[j]:.3f}")
# long-run arena-only mover sim
a = mujoco.MjModel.from_xml_path("/workspace/sim/mjcf/scenes/training_complex.xml")
for integ in (0, 3):  # Euler, implicitfast
    a.opt.integrator = integ
    d = mujoco.MjData(a)
    js = [j for j in range(a.njnt) if mujoco.mj_id2name(a, mujoco.mjtObj.mjOBJ_JOINT, j).startswith("target_mover")]
    win = {}
    T = 600.0
    for k in range(int(T / a.opt.timestep)):
        mujoco.mj_step(a, d)
        t = d.time
        if t > T - 30:
            for j in js:
                q = d.qpos[a.jnt_qposadr[j]]
                lo, hi = win.get(j, (1e9, -1e9)); win[j] = (min(lo, q), max(hi, q))
    print("integrator", integ, {mujoco.mj_id2name(a, mujoco.mjtObj.mjOBJ_JOINT, j)[13:18]: tuple(round(v, 3) for v in win[j]) for j in js})
