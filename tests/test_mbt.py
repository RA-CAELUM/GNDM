"""Unmanned MBT: rides at its design height on the torsion bars, drives on its tracks, aims, no applied forces."""
from pathlib import Path
import math
import sys
import unittest

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class MBTTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from sim.mbt import GROUND_Z, MBTController, add_mbt
        spec = mujoco.MjSpec.from_file(str(ROOT / "sim/mjcf/scenes/ops_compound.xml"))
        add_mbt(spec, "mbt1", pos=(-64.0, 1.5, 0.0))
        cls.m = spec.compile(); cls.d = mujoco.MjData(cls.m)
        cls.tank = MBTController(cls.m, "mbt1"); cls.ground_z = GROUND_Z

    def run_for(self, seconds):
        for _ in range(int(seconds / self.m.opt.timestep)):
            self.tank.step(self.d); mujoco.mj_step(self.m, self.d)

    def test_settle_drive_aim(self):
        m, d, tank = self.m, self.d, self.tank
        self.run_for(2.0)
        p, _ = tank.pose(d)
        self.assertAlmostEqual(p[2], self.ground_z, delta=0.05)                       # ride height
        susp = np.array([tank.sensors(d)[f"susp_{s}{i}"][0] for s in "lr" for i in range(6)])
        self.assertLess(np.abs(susp).max(), 0.08)                                      # arms near nominal
        self.assertTrue(np.all(np.abs(susp) < 0.3))                                    # inside their travel
        x0 = p[0]
        tank.drive(4.0, 0.0); tank.aim_at(np.array([0.0, 30.0, 3.0])); tank.aim_pod(np.array([-40.0, 1.5, 25.0]))
        self.run_for(8.0)
        p, R = tank.pose(d)
        self.assertGreater(p[0] - x0, 20.0)                                            # it went somewhere
        shoes = [i for i in range(m.nbody) if m.body(i).name.startswith("mbt1/shoe_l")]
        rel = np.array([R.T @ (d.xpos[i] - p) for i in shoes])
        self.assertLess(np.abs(rel[:, 1] - 1.49).max(), 0.05)                         # track still on the wheels
        self.assertGreater((rel[:, 2] < -0.3).sum(), 25)                               # a full bottom run on the ground
        sen = tank.sensors(d)
        self.assertGreater(sen["enc_pod_pitch"][0], math.radians(30))                 # pod elevated at the target
        self.assertEqual(np.abs(d.xfrc_applied).max(), 0.0)
        self.assertEqual(np.abs(d.qfrc_applied).max(), 0.0)
        self.assertEqual(sen["lidar"].shape, (3, 60))


if __name__ == "__main__":
    unittest.main()
