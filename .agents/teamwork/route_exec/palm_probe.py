import sys; sys.path.insert(0,'/workspace')
import mujoco, numpy as np, yaml
from sim.runners.run_paintball_sim import RIFLE_POSE_XML
m=mujoco.MjModel.from_xml_path(str(RIFLE_POSE_XML)); d=mujoco.MjData(m)
cfg=yaml.safe_load(open('/workspace/sim/configs/rifle_stance_pose.yaml'))
ja={}
for g in cfg['groups'].values(): ja.update(g)
def fk(open_):
    mujoco.mj_resetData(m,d)
    for j,a in ja.items():
        jid=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_JOINT,j)
        if jid>=0 and not (open_ and j[:2] in('L_','R_')): d.qpos[m.jnt_qposadr[jid]]=a
    mujoco.mj_forward(m,d)
    out={}
    for side,pre in (('left','L_'),('right','R_')):
        w=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,f'{side}_wrist_yaw_link'); R=d.xmat[w].reshape(3,3)
        for b in range(m.nbody):
            n=mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_BODY,b) or ''
            if n.startswith(pre) and ('distal' in n or 'intermediate' in n or 'tip' in n):
                out[(side,n)]=R.T@(d.xpos[b]-d.xpos[w])
    return out
a=fk(False); b=fk(True)
for k in a:
    print(k, 'grip',np.round(a[k],3),'open',np.round(b[k],3))
print([mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_JOINT,j) for j in range(m.njnt) if 'index' in (mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_JOINT,j) or '')], m.jnt_range[[j for j in range(m.njnt) if 'index' in (mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_JOINT,j) or '')]])
