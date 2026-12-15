import sys, glob, numpy as np, mujoco
sys.path.insert(0,"/workspace")
from policies.offhand_manipulator import LEFT_ARM_7_JOINTS
m = mujoco.MjModel.from_xml_path(sys.argv[1]); d = mujoco.MjData(m)
mujoco.mj_resetData(m, d)
if m.nkey: mujoco.mj_resetDataKeyframe(m, d, 0)
mujoco.mj_forward(m, d)
s1 = m.site("left_palm_site").id; s2 = m.site("rifle_handguard_grasp_site").id
qa = np.array([m.jnt_qposadr[m.joint(n).id] for n in LEFT_ARM_7_JOINTS]); da = np.array([m.jnt_dofadr[m.joint(n).id] for n in LEFT_ARM_7_JOINTS])
print("initial gap", np.linalg.norm(d.site_xpos[s1]-d.site_xpos[s2]), "q", np.round(d.qpos[qa],2))
jp = np.zeros((3,m.nv)); jr = np.zeros((3,m.nv))
lo = m.jnt_range[[m.joint(n).id for n in LEFT_ARM_7_JOINTS],0]; hi = m.jnt_range[[m.joint(n).id for n in LEFT_ARM_7_JOINTS],1]
# perturb arm and re-solve
d.qpos[qa] += np.array([0.3,0.2,-0.2,-0.3,0.2,0.2,-0.2]); mujoco.mj_kinematics(m,d); mujoco.mj_comPos(m,d)
for it in range(400):
    e = d.site_xpos[s2]-d.site_xpos[s1]
    mujoco.mj_jacSite(m,d,jp,jr,s1); J = jp[:,da]
    dq = J.T @ np.linalg.solve(J@J.T + 1e-3*np.eye(3), e)
    d.qpos[qa] = np.clip(d.qpos[qa] + 0.3*dq, lo, hi); mujoco.mj_kinematics(m,d); mujoco.mj_comPos(m,d)
    if it % 50 == 0: print(it, np.linalg.norm(e), np.round(d.qpos[qa],2))
