import math, json, numpy as np, mujoco
m = mujoco.MjModel.from_xml_path("/workspace/sim/mjcf/scenes/training_complex.xml")
d = mujoco.MjData(m); mujoco.mj_forward(m, d)
def gname(i): return mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or f"#{i}"
def ray(p, v):
    g = np.array([-1], dtype=np.int32); v = np.asarray(v, float); v = v/np.linalg.norm(v)
    return mujoco.mj_ray(m, d, np.asarray(p, float), v, None, 1, -1, g), int(g[0])
def floor_at(x, y, zref):
    dist, g = ray((x, y, zref + 0.6), (0, 0, -1))
    return (zref + 0.6 - dist if dist >= 0 else -99), gname(g)
# walkable surfaces: name -> (x0,x1,y0,y1,z)
S = {}
for n in ["deck_l2","deck_l3","landing_s2","landing_s2_top","deck_north_landing","deck_mezz","beam_platform_start","beam_platform_end"]:
    gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n)
    c = m.geom_pos[gid]; s = m.geom_size[gid]
    S[n] = (c[0]-s[0], c[0]+s[0], c[1]-s[1], c[1]+s[1], c[2]+s[2])
print("== unguarded drop edges (>0.4 m drop, no rail/wall/parapet hit at 0.3/0.55/0.9 m within 0.5 m) ==")
for n,(x0,x1,y0,y1,z) in S.items():
    if z < 0.5: continue
    flagged=[]
    for side,(ox,oy) in {"W":(-1,0),"E":(1,0),"S":(0,-1),"N":(0,1)}.items():
        if side in "WE":
            xs=[x0+0.12 if side=="W" else x1-0.12]; pts=[(xs[0],y) for y in np.arange(y0+0.05,y1-0.04,0.05)]
        else:
            ys=[y0+0.12 if side=="S" else y1-0.12]; pts=[(x,ys[0]) for x in np.arange(x0+0.05,x1-0.04,0.05)]
        for (px,py) in pts:
            # is it really walkable here (top surface = z)?
            fz,_ = floor_at(px,py,z)
            if abs(fz - z) > 0.03: continue
            bz,bn = floor_at(px+0.40*ox, py+0.40*oy, z)
            if z - bz < 0.4: continue
            guarded=False
            for h in np.arange(0.05,1.1,0.05):
                dist,g = ray((px,py,z+h),(ox,oy,0))
                if 0<=dist<0.55: guarded=True;break
            if not guarded: flagged.append((side,round(px,2),round(py,2),round(z-bz,2)))
    # group
    if flagged:
        groups=[]; 
        for f in flagged:
            if groups and groups[-1][-1][0]==f[0] and math.hypot(groups[-1][-1][1]-f[1],groups[-1][-1][2]-f[2])<0.11: groups[-1].append(f)
            else: groups.append([f])
        for gp in groups:
            print(f"  {n:20s} side {gp[0][0]} from ({gp[0][1]},{gp[0][2]}) to ({gp[-1][1]},{gp[-1][2]}) len~{0.05*(len(gp)-1):.2f} m drop {gp[0][3]} m")
print("== stair profiles ==")
R = json.load(open("/workspace/sim/mjcf/scenes/training_complex_route.json"))
flights = {"s1":((29,16),(0,-1),0.0,3.0),"s2a":((19.5,-3.0),(-1,0),3,4.5),"s2b":((16.5,-1.8),(1,0),4.5,6),"s3":((18.5,23),(-1,0),1.5,3.0)}
for k,(st,u,zb,zt) in flights.items():
    for lat in ((-0.45,0.0,0.45) if k.startswith("s2") else (-0.6,0.0,0.6)):
        px,py=-u[1],u[0]
        prev=None; risers=[]; treads=[]; minhead=99; last_edge=0
        for s in np.arange(-0.5, (zt-zb)/0.15*0.3+0.5, 0.01):
            x=st[0]+u[0]*s+px*lat; y=st[1]+u[1]*s+py*lat
            dist,g=ray((x,y,zt+1.0),(0,0,-1)); fz=zt+1.0-dist
            up,_=ray((x,y,fz+0.02),(0,0,1)); minhead=min(minhead, up if up>=0 else 99)
            if prev is not None and abs(fz-prev)>0.01:
                risers.append(round(fz-prev,3)); treads.append(round(s-last_edge,2)); last_edge=s
            prev=fz
        print(f"  {k} lat {lat:+.1f}: n_risers={len(risers)} risers={sorted(set(risers))} treads(inner)={sorted(set(treads[1:-1]))} min_headroom={minhead:.2f}")
print("== ramps: headroom + slope ==")
for name in ["ramp15_deck","ramp8_deck","ramp12_deck"]:
    gid=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,name)
    R_=d.geom_xmat[gid].reshape(3,3); n_=R_[:,2]
    print(f"  {name} slope={math.degrees(math.acos(abs(n_[2]))):.2f} deg half-length={m.geom_size[gid][0]:.2f}")
