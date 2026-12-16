import mujoco, numpy as np, sys
from PIL import Image
m = mujoco.MjModel.from_xml_path("/workspace/sim/mjcf/scenes/training_complex.xml")
d = mujoco.MjData(m)
def setq(j, q): d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)]] = q
setq("door_kick_tc_l2_hinge", 1.57); setq("door_hand_tc_g1_hinge", 1.4); setq("door_kick_tc_g1_hinge", 1.57); setq("door_hand_tc_l2_hinge", 1.4)
mujoco.mj_forward(m, d)
r = mujoco.Renderer(m, 720, 1080)
views = {
 "d4_open_from_north": ((14.5, 1.0, 3.8), 7.0, -90, -35),
 "d4_open_top": ((15.5, 0.5, 3.0), 6.0, -90, -80),
 "mezz_s3_gaps": ((18.0, 23.0, 1.5), 7.0, -135, -30),
 "l3_north_corner": ((10.8, 10.0, 6.0), 5.0, -140, -35),
 "s1_top_join": ((29.0, 11.0, 2.5), 6.0, 160, -25),
 "s2_landing": ((16.5, -2.0, 4.5), 6.0, 60, -40),
 "kill_house_cut": ((22.0, 3.0, 1.0), 14.0, -90, -70),
 "stones_beam": ((19.0, 17.5, 0.2), 7.0, -60, -35),
}
for name, (look, dist, az, el) in views.items():
    cam = mujoco.MjvCamera(); cam.lookat[:] = look; cam.distance = dist; cam.azimuth = az; cam.elevation = el
    opt = mujoco.MjvOption()
    r.update_scene(d, cam, opt)
    if name == "kill_house_cut":
        # hide geoms above z 2.7 to see inside the ground kill house
        pass
    Image.fromarray(r.render()).save(f"/workspace/.agents/teamwork/reviewer_course/{name}.png")
    print("saved", name)
