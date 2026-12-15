import numpy as np, mujoco
from scipy.spatial import ConvexHull
m=mujoco.MjModel.from_xml_path('/workspace/sim/mjcf/scenes/siege_of_santa_clara.xml')
for g in range(m.ngeom):
    if m.geom_type[g]!=mujoco.mjtGeom.mjGEOM_MESH: continue
    n=mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,g); mid=m.geom_dataid[g]
    V=m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid]+m.mesh_vertnum[mid]].astype(float); F=m.mesh_face[m.mesh_faceadr[mid]:m.mesh_faceadr[mid]+m.mesh_facenum[mid]]
    vol=abs(sum(np.dot(V[f[0]],np.cross(V[f[1]],V[f[2]])) for f in F)/6)
    try: hv=ConvexHull(V).volume
    except Exception as e: hv=float('nan')
    if n.startswith('lev_tile'): continue
    print(f'{n:28s} con {m.geom_contype[g]}/{m.geom_conaffinity[g]} grp {m.geom_group[g]} body {m.geom_bodyid[g]} vol {vol:10.1f} hull {hv:12.1f} z {V[:,2].min()+0:.2f}..{V[:,2].max():.2f}')
