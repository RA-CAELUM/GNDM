import numpy as np, mujoco
from PIL import Image
O='/workspace/.agents/siege_review/img/'
m=mujoco.MjModel.from_xml_path('/workspace/sim/mjcf/scenes/siege_of_santa_clara.xml'); d=mujoco.MjData(m); mujoco.mj_forward(m,d)
for n in ('voyager_mtn_tierB','voyager_mtn_tierC'):
    g=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,n); m.geom_group[g]=2
m.vis.global_.offwidth=1600; m.vis.global_.offheight=1200
r=mujoco.Renderer(m,1200,1600)
def shot(name,lookat,dist,az,el):
    cam=mujoco.MjvCamera(); cam.lookat[:]=lookat; cam.distance=dist; cam.azimuth=az; cam.elevation=el
    opt=mujoco.MjvOption(); opt.geomgroup[2]=0
    r.update_scene(d,cam,opt); Image.fromarray(r.render()).save(O+name+'.png'); print(name)
shot('voy_dc_top2',(-18.7,113.5,0),40,-90,-89.9)
shot('voy_dc_persp2',(-18.7,113.5,1),24,150,-35)
shot('voy_podium',(-5.7,107.8,0),95,-90,-89.9)
