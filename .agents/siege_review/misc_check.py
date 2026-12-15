import json, numpy as np, mujoco, collections, re
R='/workspace/.agents/siege_review/'
m=mujoco.MjModel.from_xml_path('/workspace/sim/mjcf/scenes/siege_of_santa_clara.xml'); d=mujoco.MjData(m); mujoco.mj_forward(m,d)
P={k:np.array(v) for k,v in json.load(open(R+'my_polys.json')).items()}
def inside(p,poly):
    x,y=p; c=False; n=len(poly)
    for i in range(n):
        x1,y1=poly[i]; x2,y2=poly[(i+1)%n]
        if (y1>y)!=(y2>y) and x < x1+(y-y1)*(x2-x1)/(y2-y1): c=not c
    return c
gn=lambda g: mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,g) or f'g{g}'
cnt=collections.Counter()
for g in range(m.ngeom):
    if m.geom_type[g] in (mujoco.mjtGeom.mjGEOM_PLANE,mujoco.mjtGeom.mjGEOM_MESH): continue
    p=d.geom_xpos[g][:2]
    if not (inside(p,P['endeavor']) or inside(p,P['voyager_roof'])):
        cnt[re.sub(r'_?\d+.*$','',gn(g))]+=1
print('geoms outside building outlines by prefix:',dict(cnt))
# geoms outside endeavor wall line but inside OSM outline (between soffit edge and wall) other than facade parts
# DC doors: find hinge bodies near DC origins
for j in range(m.njnt):
    if m.jnt_type[j]!=3: continue
    b=m.jnt_bodyid[j]; p=d.xpos[b]
    # rays in 8 dirs at 1m from hinge anchor
    a=d.xanchor[j]; 
    res=[]
    for ang in np.linspace(0,2*np.pi,8,endpoint=False):
        g=np.array([-1],dtype=np.int32); dirv=np.array([np.cos(ang),np.sin(ang),0])
        r=mujoco.mj_ray(m,d,a+np.array([0,0,1.0])+0.0*dirv,dirv,None,1,b,g); res.append(round(r,1))
    print(mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_JOINT,j),a.round(1),'range',m.jnt_range[j].round(2),'clear rays',res)
