"""Check both the published park and a fresh build without overwriting the scene."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

import mujoco
import numpy as np


MJCF = Path(__file__).resolve().parents[1] / "sim" / "mjcf"


class ParkTerrainTest(unittest.TestCase):
    def check_galleries(self, model, data):
        """Check load-bearing surfaces and headroom independently of decorative meshes."""
        # Isolate colliders in a test-only render group for MuJoCo's ray queries.
        groups = model.geom_group.copy()
        model.geom_group[:] = ((model.geom_contype != 0) | (model.geom_conaffinity != 0))
        mask = np.array([0, 1, 0, 0, 0, 0], dtype=np.uint8)
        hit = np.zeros(1, dtype=np.int32)

        def check_surface(xy, height):
            for direction in (-1., 1.):
                distance = mujoco.mj_ray(model, data, np.array([*xy, height + .3]),
                                         np.array([0., 0., direction]), mask, True, -1, hit)
                label = (tuple(xy), model.geom(int(hit[0])).name if hit[0] >= 0 else "no hit")
                if direction < 0:
                    self.assertAlmostEqual(distance, .3, delta=.006, msg=label)
                else:
                    self.assertTrue(distance < 0 or distance > 1.65, label)

        try:
            # Sample across both pavilion openings and all three elevated spans.
            points = [model.geom(f"gallery_basket_{i}_{part}").pos[:2]
                      for i, part in ((0, "landing"), (0, "floor"), (1, "floor"), (1, "landing"))]
            for a, c in zip(points, points[1:]):
                side = np.array([a[1] - c[1], c[0] - a[0]]) / np.linalg.norm(c - a)
                for xy in np.linspace(a, c, 101):
                    for offset in (-.55, 0., .55):
                        check_surface(xy + offset * side, 4.4)

            flights = [(f"basket_{i}_{j}", 15, 4.4 - 2.2 * j, 2.2) for i in range(2) for j in range(2)]
            flights.extend((f"atrium_{i}", 35, 5.2, 5.2) for i in (-1, 1))
            for name, count, high, rise in flights:
                for step in range(count):
                    tread = model.geom(f"gallery_{name}_tread_{step}")
                    check_surface(tread.pos[:2], high - step * rise / count)
            for i in range(2):
                check_surface(model.geom(f"gallery_basket_{i}_rest").pos[:2], 2.2)
            check_surface(data.geom("gallery_brow").xpos[:2], 5.2)
        finally:
            model.geom_group[:] = groups

    def check_park(self, path):
        root = ET.parse(path).getroot()
        terrain = root.find("./asset/hfield[@name='park_grade']")
        self.assertIsNotNone(terrain)
        # Drop a probe onto the highest sample. The floor plane alone cannot support it there.
        rows = np.fromstring(terrain.get("elevation"), sep=" ").reshape(
            int(terrain.get("nrow")), int(terrain.get("ncol")))
        j, i = np.unravel_index(rows.argmax(), rows.shape)
        x, y, z = np.fromstring(root.find("./worldbody/geom[@name='park_banks']").get("pos"), sep=" ")
        sx, sy, rise, _ = np.fromstring(terrain.get("size"), sep=" ")
        x += sx * (2 * i / (rows.shape[1] - 1) - 1)
        y += sy * (1 - 2 * j / (rows.shape[0] - 1))
        peak = z + rise
        self.assertGreater(peak, 2)
        probe = ET.SubElement(root.find("worldbody"), "body", name="probe", pos=f"{x} {y} {peak + .6}")
        ET.SubElement(probe, "freejoint")
        ET.SubElement(probe, "geom", type="sphere", size=".1", mass="1", name="probe_ball")
        model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        # Keep the city backdrop out of physics in both published and regenerated scenes.
        for material in ("window", "bay", "hills", "ridge"):
            geom = model.geom("reference_city_" + material)
            self.assertEqual(int(geom.contype[0]) | int(geom.conaffinity[0]), 0)
            self.assertEqual(int(geom.bodyid[0]), 0)
        self.check_galleries(model, data)
        bank = model.geom("park_banks").id

        def surface(x, y):
            distance = mujoco.mj_rayHfield(model, data, bank, np.array([x, y, 10.]), np.array([0., 0., -1.]))
            self.assertGreaterEqual(distance, 0)
            return 10 - distance

        for site in ("spawn_plaza", "spawn_attackers"):
            self.assertLess(surface(*model.site(site).pos[:2]), 0)
        trees = [model.geom(g) for g in range(model.ngeom) if model.geom(g).name.startswith("park_tree_")]
        self.assertGreater(len(trees), 0)
        for tree in trees:
            x, y, z = tree.pos
            self.assertAlmostEqual(z - 1.9, max(.012, surface(x, y)), delta=.002)
        mujoco.mj_step(model, data, 500)
        self.assertFalse(data.warning.number.any())
        self.assertAlmostEqual(data.body("probe").xpos[2], peak + .1, delta=.04)
        pair = {bank, model.geom("probe_ball").id}
        self.assertTrue(any(set(contact.geom) == pair for contact in data.contact))
        return rows

    def test_published_and_generated_park(self):
        published = self.check_park(MJCF / "scenes/siege_of_santa_clara.xml")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "generated.xml"
            subprocess.run([sys.executable, str(MJCF / "generate_santa_clara.py"), "--out", str(path)],
                           check=True, stdout=subprocess.DEVNULL)
            np.testing.assert_array_equal(published, self.check_park(path))
