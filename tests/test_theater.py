"""Procedural theater: map size follows the order of battle, bases hold every spawn on flat ground, the road
network connects bases and settlements, and the generated MJCF compiles with the ground where the layout says."""
from pathlib import Path
import sys
import tempfile
import unittest

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sim/mjcf"))
import generate_theater as gt  # noqa: E402


def _inside(p, rect, margin=0.0):
    x0, y0, x1, y1 = rect
    return x0 + margin <= p[0] <= x1 - margin and y0 + margin <= p[1] <= y1 - margin


class SizingTest(unittest.TestCase):
    def area(self, *forces):
        c = gt.TheaterConfig.for_forces(*forces)
        return c.size[0] * c.size[1]

    def test_size_grows_with_each_force(self):
        base = self.area(128, 8, 6)
        self.assertGreater(self.area(256, 8, 6), base)
        self.assertGreater(self.area(128, 16, 6), base)
        self.assertGreater(self.area(128, 8, 60), base)
        self.assertLess(self.area(16, 0, 2), base)

    def test_drones_get_their_own_sky(self):
        for uav in (6, 40, 100):
            self.assertGreaterEqual(self.area(32, 2, uav), 0.12e6 * 2 * uav * 0.999)

    def test_company_map_is_kilometres(self):
        c = gt.TheaterConfig.for_forces(128, 8, 6)
        self.assertTrue(1800 <= c.size[0] <= 3000 and 1400 <= c.size[1] <= 2500, c.size)
        self.assertGreaterEqual(c.villages, 5)


class LayoutTest(unittest.TestCase):
    FORCES = (128, 8, 6)

    @classmethod
    def setUpClass(cls):
        cls.cfg = gt.TheaterConfig.for_forces(*cls.FORCES, seed=3)
        cls.lay = gt.generate_layout(cls.cfg)

    def test_every_spawn_inside_its_base_on_flat_ground(self):
        inf, mbt, uav = self.FORCES
        for f in self.lay.fobs:
            self.assertEqual((len(f["spawns_infantry"]), len(f["spawns_mbt"]), len(f["drone_pads"])), (inf, mbt, uav))
            pts = [p[:2] for k in ("spawns_infantry", "spawns_mbt", "drone_pads") for p in f[k]]
            for p in pts:
                self.assertTrue(_inside(p, f["rect"], margin=4.0), (f["id"], p))
            h = self.lay.h(np.array([p[0] for p in pts]), np.array([p[1] for p in pts]))
            self.assertLess(np.max(np.abs(h - f["z"])), 0.3, f["id"])
            # no two spawns share a spot (infantry 3 m grid, tank slots 12 m, pads 10 m)
            P = np.array(pts)
            d = np.linalg.norm(P[:, None] - P[None], axis=2) + np.eye(len(P)) * 1e9
            self.assertGreater(d.min(), 2.5)

    def test_bases_face_each_other(self):
        blue, red = sorted(self.lay.fobs, key=lambda f: f["gate"][0])
        self.assertGreater(red["gate"][0] - blue["gate"][0], 0.6 * self.cfg.size[0])
        self.assertGreater(blue["facing"][0], 0)
        self.assertLess(red["facing"][0], 0)

    def test_roads_connect_bases_and_settlements(self):
        ids = [f["id"] for f in self.lay.fobs] + [s["id"] for s in self.lay.settlements]
        self.assertGreaterEqual(len(self.lay.settlements), 3)
        parent = {i: i for i in ids}

        def find(i):
            while parent[i] != i:
                i = parent[i]
            return i
        for r in self.lay.roads:
            parent[find(r["a"])] = find(r["b"])
        self.assertEqual(len({find(i) for i in ids}), 1)

    def test_grids_mark_bases_passable(self):
        g = gt.tactical_grids(self.lay)
        for f in self.lay.fobs:
            for p in f["spawns_infantry"][::16]:
                j, i = ((np.array(p[:2]) - g["origin"]) / g["cell"]).astype(int)
                self.assertTrue(g["infantry_ok"][i, j], p)

    def test_small_maps_still_get_settlements(self):
        for seed in range(4):
            lay = gt.generate_layout(gt.TheaterConfig.for_forces(16, 0, 2, seed=seed))
            self.assertGreaterEqual(len(lay.settlements), 2, seed)


class MjcfTest(unittest.TestCase):
    def test_skirmish_map_compiles_and_ground_matches(self):
        cfg = gt.TheaterConfig.for_forces(16, 0, 2, seed=1)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "theater.xml"
            lay = gt.generate(cfg, out)
            m = mujoco.MjModel.from_xml_path(str(out))
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        hit = np.zeros(1, np.int32)
        for f in lay.fobs:
            for p in f["spawns_infantry"][::5]:
                dist = mujoco.mj_ray(m, d, np.array([p[0], p[1], f["z"] + 50.0]), np.array([0, 0, -1.0]),
                                     None, 1, -1, hit)
                self.assertGreater(dist, 0)
                self.assertAlmostEqual(f["z"] + 50.0 - dist, f["z"], delta=0.3)


if __name__ == "__main__":
    unittest.main()
