import sys, numpy as np, mujoco
from PIL import Image
sys.path.insert(0, "/workspace/training")
from gndm_train.terrains.training_complex_terrains import training_complex_sub_terrains
subs = training_complex_sub_terrains()
imgs = []
for name in ("tc_switchback", "tc_ramp_up", "tc_ramp_down", "tc_stones", "tc_beam"):
    sub = subs[name]; sub.size = (12.0, 12.0)
    spec = mujoco.MjSpec(); b = spec.worldbody.add_body(name="terrain")
    out = sub.function(1.0, spec, np.random.default_rng(0))
    for i, tg in enumerate(out.geometries):
        tg.geom.rgba = tg.color if tg.color is not None else (0.5, 0.5, 0.5, 1)
    o = out.origin
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=(0.15, 0, 0), pos=(o[0], o[1], o[2] + 0.15), rgba=(1, 0, 0, 1), contype=0, conaffinity=0)
    spec.worldbody.add_light(pos=(6, 6, 10), dir=(0, 0, -1))
    m = spec.compile(); d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    r = mujoco.Renderer(m, 360, 480)
    cam = mujoco.MjvCamera(); cam.lookat[:] = (6, 6, 1); cam.distance = 15; cam.azimuth = 200; cam.elevation = -40
    r.update_scene(d, camera=cam); imgs.append(r.render())
Image.fromarray(np.concatenate(imgs, axis=1)).save("/workspace/.agents/teamwork/course_complex/tc_terrains_preview.png")
print("ok")
