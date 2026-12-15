import json, numpy as np, mujoco
R='/workspace/.agents/siege_review/'
m=mujoco.MjModel.from_xml_path('/workspace/sim/mjcf/scenes/siege_of_santa_clara.xml'); d=mujoco.MjData(m); mujoco.mj_forward(m,d)
P={k:np.array(v) for k,v in json.load(open(R+'my_polys.json')).items()}
def inside(p,poly):
    x,y=p; c=False; n=len(poly)
    for i in range(n):
        x1,y1=poly[i]; x2,y2=poly[(i+1)%n]
        if (y1>y)!=(y2>y) and x < x1+(y-y1)*(x2-x1)/(y2-y1): c=not c
    return c
gn=lambda i: mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,i) if i>=0 else None
# tile volumes
tot=0
for b in range(m.nbody):
    n=mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_BODY,b) or ''
    if n.startswith('lev_tile'):
        g=[g for g in range(m.ngeom) if m.geom_bodyid[g]==b][0]; mid=m.geom_dataid[g]
        V=m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid]+m.mesh_vertnum[mid]].astype(float); F=m.mesh_face[m.mesh_faceadr[mid]:m.mesh_faceadr[mid]+m.mesh_facenum[mid]]
        vol=sum(np.dot(V[f[0]],np.cross(V[f[1]],V[f[2]])) for f in F)/6; tot+=abs(vol)/0.4
print('tile plan area ~',round(tot,1))
for i in range(m.nsite):
    n=mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_SITE,i)
    if not n.startswith('spawn_'): continue
    p=d.site_xpos[i].copy()
    g=np.array([-1],dtype=np.int32); start=p+np.array([0,0,0.5]); dist=mujoco.mj_ray(m,d,start,np.array([0,0,-1.0]),None,1,-1,g)
    gu=np.array([-1],dtype=np.int32); up=mujoco.mj_ray(m,d,p+np.array([0,0,0.05]),np.array([0,0,1.0]),None,1,-1,gu)
    cl=[]
    for a in np.linspace(0,2*np.pi,24,endpoint=False):
        for z in (0.3,0.9,1.5):
            gg=np.array([-1],dtype=np.int32); r=mujoco.mj_ray(m,d,p+np.array([0,0,z]),np.array([np.cos(a),np.sin(a),0]),None,1,-1,gg); cl.append((r if r>=0 else 99,gn(gg[0])))
    mc=min(cl)
    print(n,p.round(2),'floor z',round(start[2]-dist,3),gn(g[0]),'| headroom',round(up,2),gn(gu[0]),'| min horiz clr',round(mc[0],2),mc[1],
          '| inEndOSM',inside(p[:2],P['endeavor']),'inVoy',inside(p[:2],P['voyager']))
