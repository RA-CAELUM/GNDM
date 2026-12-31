"""Keep the signed walking loops clear at G1 scale when map geometry changes."""
from math import ceil
import unittest

import mujoco as mj
import numpy as np

from sim.mjcf.ringfront.model import OUT


class RingfrontTest(unittest.TestCase):
    def test_walking_loops(self):
        paths = sorted(OUT.glob("*.xml"))
        self.assertEqual({path.stem for path in paths}, {
            "reedwater", "kiln_quay", "meridian_wash", "hoarfrost",
            "vesper_lens", "umber_vault", "autumn_engineering", "covenant_gallery",
            "halyard_deck",
        })
        for path in paths:
            with self.subTest(map=path.stem):
                self.check_loop(path)

    def test_autumn_passages_are_enclosed_on_route(self):
        model = mj.MjModel.from_xml_path(str(OUT / "autumn_engineering.xml"))
        data = mj.MjData(model)
        mj.mj_forward(model, data)
        route = data.site_xpos[:, :2]
        mask = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
        for start, end, side in [
            ((-9.35, 5.75), (-9.35, -4.75), (1., 0., 0.)),
            ((-1., -13.2), (8.3, -13.2), (0., 1., 0.)),
        ]:
            leg = np.all(np.isclose(route, start), axis=1)
            np.testing.assert_allclose(np.roll(route, -1, axis=0)[leg], [end])
            # Sample the enclosed straight run between its open corner junctions.
            for t in (.2, .5, .8):
                xy = (1-t)*np.asarray(start) + t*np.asarray(end)
                eye = np.array([*xy, 1.4])
                for direction in (np.asarray(side), -np.asarray(side)):
                    wall = mj.mj_ray(model, data, eye, direction, mask, True, -1,
                                     np.empty(1, dtype=np.int32))
                    self.assertGreater(wall, .70)
                    self.assertLess(wall, 1.20)
                lid = mj.mj_ray(model, data, eye, np.array([0., 0., 1.]), mask, True, -1,
                                np.empty(1, dtype=np.int32))
                self.assertGreater(eye[2] + lid, 2.05)
                self.assertLess(eye[2] + lid, 2.9)

    def check_loop(self, path):
        spec = mj.MjSpec.from_file(str(path))
        probe = spec.worldbody.add_body(name="clearance_probe", mocap=True)
        probe.add_geom(name="envelope", type=mj.mjtGeom.mjGEOM_CYLINDER,
                       size=[.64, 1.025, 0])
        model = spec.compile()
        data = mj.MjData(model)
        mj.mj_forward(model, data)
        envelope = model.geom("envelope").id
        floor = model.geom("floor").id
        self.assertEqual(model.geom_type[floor], mj.mjtGeom.mjGEOM_PLANE)
        np.testing.assert_allclose(data.geom_xpos[floor], [0, 0, 0])
        np.testing.assert_allclose(data.geom_xmat[floor].reshape(3,3)[:,2], [0, 0, 1])
        self.assertGreater(model.geom_contype[floor], 0)
        np.testing.assert_allclose(data.site("spawn").xpos, [0, 0, 0])
        self.assertGreater(model.nsite, 2)
        points = [data.site("spawn").xpos.copy()]
        points.extend(data.site(f"waypoint_{i:02}").xpos.copy() for i in range(1, model.nsite))
        np.testing.assert_allclose(np.asarray(points)[:, 2], 0)

        solid = np.flatnonzero((model.geom_contype != 0) | (model.geom_conaffinity != 0))
        obstacles = solid[(solid != envelope) & (solid != floor)]
        # The cylinder has flat caps. At 10 cm intervals, >5 cm separation also
        # clears every position between consecutive samples on a straight leg.
        for i, (a,b) in enumerate(zip(points, points[1:]+points[:1])):
            count = ceil(np.linalg.norm(b-a)/.1)
            for t in np.linspace(0, 1, count+1):
                pos = a+(b-a)*t
                data.mocap_pos[0] = pos + [0, 0, 1.025]
                mj.mj_kinematics(model, data)
                xy_dist = np.linalg.norm(data.geom_xpos[obstacles,:2]-pos[:2], axis=1)
                nearby = obstacles[xy_dist < model.geom_rbound[obstacles] + .7]
                for geom in nearby:
                    gap = mj.mj_geomDistance(model, data, envelope, geom, .1, None)
                    self.assertGreater(gap, .05, f"leg {i}, xy={pos[:2]}, geom={geom}")


if __name__ == "__main__":
    unittest.main()
