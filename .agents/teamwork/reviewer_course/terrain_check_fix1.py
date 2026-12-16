import sys, math, numpy as np, mujoco, inspect
sys.path.insert(0, "/workspace/training")
from gndm_train.terrains.training_complex_terrains import *
from gndm_train.terrains.training_complex_terrains import training_complex_sub_terrains, training_complex_terrain_generator_cfg
from mjlab.terrains import TerrainGenerator, BoxSteppingStonesTerrainCfg
def build(sub, diff, seed=0):
    sub.size=(12.0,12.0)
    spec=mujoco.MjSpec(); spec.worldbody.add_body(name="terrain")
    out=sub.function(diff,spec,np.random.default_rng(seed)); m=spec.compile(); d=mujoco.MjData(m); mujoco.mj_forward(m,d); return m,d,out
def ray(m,d,p,v):
    g=np.array([-1],dtype=np.int32); return mujoco.mj_ray(m,d,np.array(p,float),np.array(v,float),None,1,-1,g)
subs=training_complex_sub_terrains()
# stairs: profile along +x through origin
for k in ("tc_stairs_up","tc_stairs_down"):
    m,d,out=build(subs[k],1.0); o=out.origin; prev=None; ris=[]
    for x in np.arange(0.05,11.95,0.01):
        z=5-ray(m,d,(x,o[1],5),(0,0,-1))
        if prev is not None and abs(z-prev)>0.01: ris.append(round(z-prev,3))
        prev=z
    print(k,"n_risers",len(ris),"range",min(ris),max(ris))
# ramp angles at diff 1, 0.5
for diff in (0.0,0.5,0.7,1.0):
    m,d,out=build(subs["tc_ramp_up"],diff); o=out.origin
    zs=[(x,5-ray(m,d,(x,6,5),(0,0,-1))) for x in np.arange(0.1,11.9,0.05)]
    sl=max(abs(zs[i+1][1]-zs[i][1])/0.05 for i in range(len(zs)-1))
    print("ramp diff",diff,"max slope deg",round(math.degrees(math.atan(sl)),2),"peak",round(max(z for _,z in zs),2))
# beam widths
m,d,out=build(subs["tc_beam"],1.0)
for x in (3.0,9.0):
    ys=[y for y in np.arange(5,7,0.005) if 5-ray(m,d,(x,y,5),(0,0,-1))>0.1]
    print("beam width at x",x,round(ys[-1]-ys[0]+0.005,3))
# switchback: inner gap / cliff
m,d,out=build(subs["tc_switchback"],1.0); o=out.origin
print("switchback origin",o)
for x in np.arange(2,11,1.0):
    prof=[round(5-ray(m,d,(x,y,5),(0,0,-1)),2) for y in np.arange(4.0,8.0,0.1)]
    print(f"  x={x:4.1f} z(y=4.4..7.5 step .1):",prof)
# stepping stones mjlab semantics
src=inspect.getsource(BoxSteppingStonesTerrainCfg.function)
print([l.strip() for l in src.splitlines() if "difficulty" in l][:10])
cfg=training_complex_terrain_generator_cfg(num_rows=4,seed=0)
gen=TerrainGenerator(cfg,device="cpu") if "device" in inspect.signature(TerrainGenerator).parameters else TerrainGenerator(cfg)
spec=mujoco.MjSpec(); gen.compile(spec); mm=spec.compile(); print("full gen ngeom",mm.ngeom)
