import json, math, numpy as np, mujoco, time
R='/workspace/.agents/siege_review/'
m=mujoco.MjModel.from_xml_path('/workspace/sim/mjcf/scenes/siege_of_santa_clara.xml')
d=mujoco.MjData(m)
print('nbody',m.nbody,'ngeom',m.ngeom,'neq',m.neq,'njnt',m.njnt,'nmesh',m.nmesh,'nv',m.nv)
P=json.load(open(R+'my_polys.json')); P={k:np.array(v) for k,v in P.items()}
def segdist(p,a,b):
    ab=b-a; t=np.clip(np.dot(p-a,ab)/np.dot(ab,ab),0,1); return np.linalg.norm(p-(a+t*ab))
def bdist(p,poly): return min(segdist(p,poly[i],poly[(i+1)%len(poly)]) for i in range(len(poly)))
def inside(p,poly):
    x,y=p; c=False; n=len(poly)
    for i in range(n):
        x1,y1=poly[i]; x2,y2=poly[(i+1)%n]
        if (y1>y)!=(y2>y) and x < x1+(y-y1)*(x2-x1)/(y2-y1): c=not c
    return c
def area(Pp):
    x,y=Pp[:,0],Pp[:,1]; return 0.5*np.sum(x*np.roll(y,-1)-np.roll(x,-1)*y)
mujoco.mj_forward(m,d)
def mesh_of(gname):
    g=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,gname)
    mid=m.geom_dataid[g]; va=m.mesh_vertadr[mid]; nv=m.mesh_vertnum[mid]; fa=m.mesh_faceadr[mid]; nf=m.mesh_facenum[mid]
    V=m.mesh_vert[va:va+nv].astype(float); F=m.mesh_face[fa:fa+nf]
    R_=d.geom_xmat[g].reshape(3,3); V=V@R_.T+d.geom_xpos[g]
    return V,F
names=[mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,i) or '' for i in range(m.ngeom)]
print('meshes:',[names[i] for i in range(m.ngeom) if m.geom_type[i]==mujoco.mjtGeom.mjGEOM_MESH][:40])
for tag,osm in (('endeavor','endeavor'),('voyager','voyager_roof')):
    V,F=mesh_of(f'{tag}_roof')
    poly=P[osm]
    # projected area of upward faces
    A=0; zs=[]
    for f in F:
        a,b,c=V[f]; n=np.cross(b-a,c-a)
        if n[2]>0: A+=n[2]/2
    db=np.array([bdist(v[:2],poly) for v in V]); ins=np.array([inside(v[:2],poly) for v in V])
    outside=[(v,db_) for v,db_,i in zip(V,db,ins) if not i and db_>0.05]
    # vertex coverage: each osm vertex has a mesh vertex within
    cov=max(min(np.linalg.norm(V[:,:2]-p,axis=1)) for p in poly)
    edge=V[db<0.05]
    print(tag,'roof up-area',round(A,1),'osm',round(area(poly),1),'n outside >5cm',len(outside),'max osm vertex->mesh',round(cov,3),
          'zmax',V[:,2].max().round(3),'edge z range',edge[:,2].min().round(2),edge[:,2].max().round(2))
    Vs,Fs=mesh_of(f'{tag}_skylights'); print('  skylights tris',len(Fs), 'all inside', all(inside(v[:2],poly) for v in Vs))
# walls: mullions
for tag,poly in (('endeavor',P['endeavor']),('voyager',P['voyager'])):
    idx=[i for i,n in enumerate(names) if n.startswith(f'{tag}_mullion')]
    pts=d.geom_xpos[idx][:,:2]
    db=np.array([bdist(p,poly) for p in pts]); ins=np.array([inside(p,poly) for p in pts])
    print(tag,'mullions',len(idx),'dist to OSM min/max',db.min().round(3),db.max().round(3),'all inside',ins.all())
# trellis
cols=[i for i in range(m.nbody) if (mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_BODY,i) or '').startswith('lev_column_trellis')]
tiles=[i for i in range(m.nbody) if (mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_BODY,i) or '').startswith('lev_tile_trellis')]
print('trellis cols',len(cols),[d.xpos[b].round(2).tolist() for b in cols])
tz=[d.xpos[b][2] for b in tiles]; print('tiles',len(tiles),'z',min(tz),max(tz))
A=0
for b in tiles:
    gi=[g for g in range(m.ngeom) if m.geom_bodyid[g]==b][0]
    mid=m.geom_dataid[gi]; V=m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid]+m.mesh_vertnum[mid]]
    top=V[V[:,2]>0][:, :2]
    # convex hull area
    c=top.mean(0); ang=np.arctan2(top[:,1]-c[1],top[:,0]-c[0]); top=top[np.argsort(ang)]
    A+=abs(area(top))
    if not all(inside(d.xpos[b][:2]+0*v,P['trellis']) for v in top): print('tile centroid outside',b)
print('tile area', round(A,1), 'osm', round(area(P['trellis']),1))
# top of tiles
cz=[]
for b in tiles:
    gi=[g for g in range(m.ngeom) if m.geom_bodyid[g]==b][0]; cz.append(d.geom_xpos[gi][2])
print('tile top z ~', max(cz)+0.2)
# spawns
print('--spawns')
for i,n in enumerate(names):
    if n.startswith('spawn_'):
        p=d.geom_xpos[i].copy()
        # ray down from p+1.0
        gid=np.array([-1],dtype=np.int32)
        start=p+np.array([0,0,1.0])
        dist=mujoco.mj_ray(m,d,start,np.array([0,0,-1.0]),None,1,-1,gid)
        up=mujoco.mj_ray(m,d,p+np.array([0,0,0.05]),np.array([0,0,1.0]),None,1,-1,gid.copy())
        gu=np.array([-1],dtype=np.int32); up=mujoco.mj_ray(m,d,p+np.array([0,0,0.05]),np.array([0,0,1.0]),None,1,-1,gu)
        # horizontal clearance
        cl=[]
        for a in np.linspace(0,2*np.pi,16,endpoint=False):
            gg=np.array([-1],dtype=np.int32)
            r=mujoco.mj_ray(m,d,p+np.array([0,0,0.9]),np.array([np.cos(a),np.sin(a),0]),None,1,-1,gg); cl.append(r if r>=0 else 99)
        print(n,p.round(2),'contype',m.geom_contype[i],'ground hit z',(start[2]-dist).round(3),names[gid[0]] if gid[0]>=0 else None,
              'headroom',round(up,2),names[gu[0]] if gu[0]>=0 else None,'min horiz clr',round(min(cl),2),
              'in END osm',inside(p[:2],P['endeavor']),'in VOY',inside(p[:2],P['voyager']))
