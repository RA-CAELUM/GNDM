"""Exercise the three levels and ramps of the fictional Skylight Court scene."""
import unittest
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from sim.mjcf.generate_skylight import RISE, SCENE, build


class SkylightTest(unittest.TestCase):
    def test_surfaces(self):
        self.assertEqual(SCENE.read_text(), build())
        m = mj.MjModel.from_xml_path(str(SCENE))
        d = mj.MjData(m)
        mj.mj_forward(m, d)
        mask = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)

        def surface(x, y, z):
            for _ in range(wing):
                x, y = -y, x
            p = np.array([x, y, z+.4])
            for sign in (-1., 1.):
                dist = mj.mj_ray(m, d, p, np.array([0., 0., sign]), mask, True, -1,
                                 np.zeros(1, dtype=np.int32))
                if sign < 0:
                    self.assertAlmostEqual(dist, .4, delta=.002, msg=str(p))
                else:
                    self.assertTrue(dist < 0 or dist > 1.7, str(p))

        for wing in range(4):
            for level in range(3):
                z = level * RISE
                for x in range(-30, 31, 12):
                    for dx in (-4., 4.):
                        for y in (30, 37, 38, 39, 46):
                            surface(x+dx, y, z)
                    surface(x+6, 46, z)
                for x in (-18, 18):
                    for y in (19, 21.99, 22, 22.01, 24, 27, 30):
                        surface(x, y, z)
                if level < 2:
                    for x in np.linspace(-14.99, 14.99, 41):
                        for y in (17, 19, 21):
                            surface(x, y, z+RISE*(x+15)/30)
            surface(12, 19, 0)

    def test_static_crowd(self):
        root = ET.parse(SCENE).getroot()
        world = root.find("worldbody")
        for i in range(512):
            k, wing = divmod(i, 4)
            x, y = (k % 32 - 15.5)*1.7, 25+(k//32)*2
            for _ in range(wing):
                x, y = -y, x
            b = ET.SubElement(world, "body", pos=f"{x} {y} {.91+(k%3)*RISE}")
            ET.SubElement(b, "freejoint")
            ET.SubElement(b, "geom", type="capsule", size=".33 .56")
        model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        data = mj.MjData(model)
        mj.mj_step(model, data, 500)
        self.assertFalse(data.warning.number.any())
        self.assertEqual(data.ncon, 512)
        np.testing.assert_allclose(data.xpos[1:, 2], model.body_pos[1:, 2]-.02, atol=.01)
