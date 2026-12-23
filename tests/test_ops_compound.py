"""Ops Compound: geometry the robots and drones depend on, the semantic map, and X2 flight with no applied forces."""
from collections import deque
from pathlib import Path
import json
import subprocess
import sys
import tempfile
import unittest

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SCENE = ROOT / "sim/mjcf/scenes/ops_compound.xml"
SEM = ROOT / "sim/mjcf/data/ops_compound_semantic.json"

RISER, TREAD, N_FLIGHT = 0.15, 0.30, 10


class OpsCompoundTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = mujoco.MjModel.from_xml_path(str(SCENE))
        cls.d = mujoco.MjData(cls.m)
        mujoco.mj_forward(cls.m, cls.d)
        cls.sem = json.loads(SEM.read_text())
        cls.hit = np.zeros(1, np.int32)

    def ray(self, p, direction):
        """Distance to the first geom along the ray, or inf when it hits nothing."""
        dist = mujoco.mj_ray(self.m, self.d, np.asarray(p, float), np.asarray(direction, float), None, 1, -1, self.hit)
        return np.inf if dist < 0 else dist

    def test_regenerates_identically(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "ops_compound.xml"
            subprocess.run([sys.executable, str(ROOT / "sim/mjcf/generate_ops_compound.py"), "--out", str(out)],
                           check=True, capture_output=True)
            self.assertEqual(out.read_text(), SCENE.read_text())
            self.assertEqual(json.loads((Path(tmp) / "ops_compound_semantic.json").read_text()), self.sem)

    def test_stairs_match_training_geometry_and_keep_headroom(self):
        """Every flight A: 10 risers of 0.15 m on 0.30 m treads, then the landing; >= 2.5 m clear above each tread."""
        n = 0
        for b in self.sem["buildings"]:
            for f in (b.get("stairwell") or {}).get("flights", []):
                x0, y, z0 = f["entry"][0] + 0.5, f["entry"][1], f["entry"][2]
                for k in range(N_FLIGHT):
                    x = x0 + (k + 0.5) * TREAD
                    top = z0 + 2.4 - self.ray((x, y, z0 + 2.4), (0, 0, -1))
                    self.assertAlmostEqual(top - z0, (k + 1) * RISER, delta=0.01, msg=f"{b['id']} {f} tread {k}")
                    clear = self.ray((x, y, top + 0.05), (0, 0, 1)) + 0.05
                    self.assertGreaterEqual(clear, 2.5, f"{b['id']} floor {f['from_floor']} tread {k}")
                    n += 1
        self.assertEqual(n, N_FLIGHT * 11)   # A 2 + B 3 + T 4 + D 2 storeys

    def test_roof_penthouse_closes_the_shaft(self):
        for b in self.sem["buildings"]:
            if not b.get("stairwell"):
                continue
            x0, y0, x1, y1 = b["stairwell"]["footprint"]
            dist = self.ray(((x0 + x1) / 2, (y0 + y1) / 2, b["roof_z"] + 10), (0, 0, -1))
            self.assertGreater(b["roof_z"] + 10 - dist, b["roof_z"] + 2.0, f"{b['id']}: the stairwell is open to the sky")
            self.assertTrue(any(dr["id"] == f"{b['id']}_roof_door" for dr in b["doors"]))

    def test_doors_and_pads(self):
        names = {self.m.body(i).name for i in range(self.m.nbody)} | {self.m.geom(i).name for i in range(self.m.ngeom)}
        for b in self.sem["buildings"]:
            for dr in b["doors"]:
                if dr["kind"] in ("hinged", "kick"):
                    self.assertTrue(any(n.startswith(dr["id"]) for n in names), dr["id"])
        self.assertEqual(len(self.sem["pads"]), 7)
        for p in self.sem["pads"]:
            mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, p["id"]) >= 0 or self.fail(p["id"])
            x, y, z = p["pos"]
            surface = z + 5 - self.ray((x, y, z + 5), (0, 0, -1))
            self.assertAlmostEqual(surface, z, delta=0.25, msg=p["id"])
            self.assertGreater(self.ray((x, y, surface + 0.1), (0, 0, 1)), 20.0, f"{p['id']} has no open sky")

    def test_graph_reaches_every_objective(self):
        g = self.sem["graph"]
        adj = {n["id"]: set() for n in g["nodes"]}
        for e in g["edges"]:
            adj[e["a"]].add(e["b"]); adj[e["b"]].add(e["a"])
        seen, q = {"west_approach"}, deque(["west_approach"])
        while q:
            for nb in adj[q.popleft()] - seen:
                seen.add(nb); q.append(nb)
        for o in self.sem["objectives"]:
            self.assertIn(o["node"], seen, o["id"])
        self.assertEqual(seen, set(adj), "unreachable nodes")

    def test_x2_hover_and_isr_denial(self):
        from sim.drones import QuadController, add_quadrotor, gimbal_pose
        from sim.isr import DetectionModel, Target
        spec = mujoco.MjSpec.from_file(str(SCENE))
        add_quadrotor(spec, "uav1", pos=(-54.0, -9.0, 0.15))
        m = spec.compile(); d = mujoco.MjData(m)
        c = QuadController(m, "uav1")
        c.goto((-54.0, -9.0, 10.0), yaw=0.0)
        for _ in range(int(8.0 / m.opt.timestep)):
            c.step(d); mujoco.mj_step(m, d)
        p, _, v, _ = c.state(d)
        self.assertLess(np.linalg.norm(p - [-54.0, -9.0, 10.0]), 0.2)
        self.assertLess(np.linalg.norm(v), 0.1)
        self.assertEqual(np.abs(d.xfrc_applied).max(), 0.0)
        self.assertEqual(np.abs(d.qfrc_applied).max(), 0.0)
        # from 40 m above the gap between the underpass and the tower: an open-ground target is seen, the underpass not
        sensor = DetectionModel(m, "uav1/cam_down", "uav1/x2", max_range=80.0, p_miss=0.0,
                                denied_zones=self.sem["denied_zones"])
        sensor.pose_fn = lambda dd: (np.array([34.0, -2.0, 40.0]), np.eye(3))   # nadir view
        targets = [Target("open", "red", pos=np.array([34.0, 0.0, 0.9])),
                   Target("underpass", "red", pos=np.array([34.0, -10.0, 0.9]))]
        seen = {r.target for r in sensor.sense(d, targets, 0.0)}
        self.assertEqual(seen, {"open"})
        self.assertIsNotNone(gimbal_pose(m, d, "uav1"))


if __name__ == "__main__":
    unittest.main()
