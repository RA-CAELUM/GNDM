import numpy as np, mujoco, sys
from PIL import Image
O='/workspace/.agents/siege_review/img/'
m=mujoco.MjModel.from_xml_path('/workspace/sim/mjcf/scenes/siege_of_santa_clara.xml'); d=mujoco.MjData(m); mujoco.mj_forward(m,d)
m.vis.global_.offwidth=1600; m.vis.global_.offheight=1200
r=mujoco.Renderer(m,1200,1600)
def shot(name,lookat,dist,az,el,hide_roof=True,fovy=None):
    cam=mujoco.MjvCamera(); cam.lookat[:]=lookat; cam.distance=dist; cam.azimuth=az; cam.elevation=el
    opt=mujoco.MjvOption()
    if hide_roof: opt.geomgroup[2]=0
    r.update_scene(d,cam,opt); Image.fromarray(r.render()).save(O+name+'.png'); print(name)
views=dict(
 end_top=((-3.5,-126.6,0),230,-90,-89.9),
 voy_top=((-5.7,107.8,0),230,-90,-89.9),
 end_dc_top=((4.5,-123.8,0),38,-90,-89.9),
 voy_dc_top=((-18.7,113.5,0),38,-90,-89.9),
 end_dc_persp=((4.5,-123.8,1),22,30,-35),
 voy_dc_persp=((-18.7,113.5,1),22,200,-35),
 end_core=((-3.5,-126.6,0),90,60,-45),
 voy_mtn=((-5.7,107.8,4),90,240,-35),
)
for k,(la,ds,az,el) in views.items(): shot(k,la,ds,az,el)
shot('ext_end_ne_eye',(21,-46,5),45,-120,-8,False)
shot('ext_voy_se_eye',(-20.6,8,6),55,-60,-8,False)
