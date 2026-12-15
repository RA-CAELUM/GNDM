import numpy as np, mujoco
from PIL import Image
O='/workspace/.agents/siege_review/img/'
m=mujoco.MjModel.from_xml_path('/workspace/sim/mjcf/scenes/siege_of_santa_clara.xml'); d=mujoco.MjData(m); mujoco.mj_forward(m,d)
r=mujoco.Renderer(m,720,1280)
def shot(name,lookat,dist,az,el,hide=False):
    cam=mujoco.MjvCamera(); cam.lookat[:]=lookat; cam.distance=dist; cam.azimuth=az; cam.elevation=el
    opt=mujoco.MjvOption(); 
    if hide: opt.geomgroup[2]=0
    r.update_scene(d,cam,opt); Image.fromarray(r.render()).save(O+name+'.png'); print(name)
# voyager W face outside: wall x ~ -83; look from west
shot('voy_w_facade_close',(-83.5,110,5),12,0,-5)
shot('end_ne_facade_close',(25,-50,5.5),12,120,-5)
