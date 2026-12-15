import sys, time, numpy as np, mujoco
sys.path.insert(0,'/workspace/sim')
from levolution import LevolutionSystem
m=mujoco.MjModel.from_xml_path('/workspace/sim/mjcf/scenes/siege_of_santa_clara.xml'); d=mujoco.MjData(m)
mujoco.mj_forward(m,d)
bn=lambda b: mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_BODY,b) or ''
gn=lambda g: mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,g) or f'g{g}'
print('ncon at t0',d.ncon)
pen=[(d.contact[i].dist,gn(d.contact[i].geom1),gn(d.contact[i].geom2)) for i in range(d.ncon)]
pen.sort(); print('worst initial contacts', pen[:12])
# joints
jt={}
for j in range(m.njnt): jt.setdefault(int(m.jnt_type[j]),[]).append(j)
print({k:len(v) for k,v in jt.items()})
hinges=[j for j in jt.get(3,[])]
print('hinge names', [mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_JOINT,j) for j in hinges][:40])
# free bodies
free=[m.jnt_bodyid[j] for j in jt.get(0,[])]
weld=[bn(b) for b in free if bn(b).startswith('lev_')]
nonweld=[bn(b) for b in free if not bn(b).startswith('lev_')]
print('free bodies',len(free),'lev',len(weld),'other',nonweld[:20])
x0=d.xpos.copy(); q0=d.qpos.copy()
t=time.time(); n=int(10/m.opt.timestep)
maxncon=0
for i in range(n):
    mujoco.mj_step(m,d); maxncon=max(maxncon,d.ncon)
el=time.time()-t
print(f'10s settle: {n} steps in {el:.1f}s -> {n/el:.0f} steps/s, realtime x{10/el:.1f}, max ncon {maxncon}')
dr=np.linalg.norm(d.xpos-x0,axis=1)
worst=np.argsort(-dr)[:8]; print('worst drift', [(bn(b),float(dr[b])) for b in worst])
print('hinge qpos max abs', max(abs(d.qpos[m.jnt_qposadr[j]]) for j in hinges) if hinges else None)
print('qfrc_applied',abs(d.qfrc_applied).max(),'xfrc',abs(d.xfrc_applied).max(), 'nan?',np.isnan(d.qpos).any())
print('energy-ish max qvel',abs(d.qvel).max())
# Levolution
lv=LevolutionSystem.from_model(m)
s=lv.summary(); print(s['destructibles'])
cols=[k for k in lv.items if k.startswith('lev_column_trellis')]
tiles=[k for k in lv.items if k.startswith('lev_tile_trellis')]
tb=[lv.items[k].body for k in tiles]
z0=np.mean([d.xpos[b][2] for b in tb])
lv.destroy(cols[0],'test'); print('after 1 col released?',lv.released_groups)
lv.destroy(cols[1],'test'); print('after 2 col released?',lv.released_groups)
rack=[k for k in lv.items if k.startswith('lev_rack')][5]; rb=lv.items[rack].body; rz0=d.xpos[rb].copy()
glass=[k for k in lv.items if k.startswith('lev_glass')]
# pick an exterior endeavor pane
gi=lv.items[glass[0]].geoms[0]
print('glass sample', glass[0], d.geom_xpos[gi])
c=d.geom_xpos[gi].copy(); R=d.geom_xmat[gi].reshape(3,3); nrm=R[:,1]
st=c+nrm*1.0; g=np.array([-1],dtype=np.int32)
r1=mujoco.mj_ray(m,d,st,-nrm,lv.ray_geomgroup(),1,-1,g); print('ray before hits',gn(g[0]),r1)
lv.destroy(glass[0],'test'); lv.destroy(rack,'test')
g=np.array([-1],dtype=np.int32); r2=mujoco.mj_ray(m,d,st,-nrm,lv.ray_geomgroup(),1,-1,g); print('ray after hits',gn(g[0]),r2)
zs=[]
for i in range(int(6/m.opt.timestep)):
    lv.step(d,m.opt.timestep); mujoco.mj_step(m,d)
    if i%500==0: zs.append(round(float(np.mean([d.xpos[b][2] for b in tb])),2))
print('tile mean z trace',z0,zs)
print('tile z final min/max',min(d.xpos[b][2] for b in tb),max(d.xpos[b][2] for b in tb))
print('rack moved',np.linalg.norm(d.xpos[rb]-rz0), 'rack eq active',d.eq_active[lv.items[rack].eq])
print('destroyed', {k:v for k,v in lv.summary()['destructibles'].items()})
print('qfrc_applied',abs(d.qfrc_applied).max(),'xfrc',abs(d.xfrc_applied).max(),'nan',np.isnan(d.qpos).any())
# any body fell below ground
low=[(bn(b),d.xpos[b][2]) for b in range(1,m.nbody) if d.xpos[b][2]< -0.5]; print('below ground',low[:5])
# levolution events causes other than test
ev=[e for e in lv.events if not e.cause.startswith('test') and not e.cause.startswith('levolution')]
print('collateral events',len(ev),[ (e.name,e.cause) for e in ev[:15]])
