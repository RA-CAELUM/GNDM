"""LiDAR ground map: walls are not ground, opened doors are forgotten, low obstacles stay."""
import unittest

import mujoco
import numpy as np

from sim.sensors.lidar_3d import Lidar3DSensor

XML = """<mujoco><worldbody>
 <geom name="floor" type="plane" size="10 10 .1"/>
 <body name="pelvis" pos="0 0 .74"><body name="torso_link" pos="0 0 .04">
   <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/></body></body>
 <body name="door" mocap="true" pos="0.6 0 1"><geom type="box" size=".03 1 1"/></body>
 <body name="hurdle" mocap="true" pos="-0.5 0 .15"><geom type="box" size=".1 1 .15"/></body>
</worldbody></mujoco>"""


class LidarWallTest(unittest.TestCase):
    def setUp(self):
        self.m = mujoco.MjModel.from_xml_string(XML)
        self.d = mujoco.MjData(self.m)
        mujoco.mj_forward(self.m, self.d)
        self.lidar = Lidar3DSensor(self.m)

    def _heights(self, n=12):
        for _ in range(n):
            self.lidar.scan(self.d)
        s, v = self.lidar.sample_isaaclab_height_scan(self.d, height_offset=0.0, height_clip=5.0, use_pelvis_frame=True)
        return (0.74 - s).reshape(11, 17), v.reshape(11, 17)

    def test_wall_rejected_hurdle_kept(self):
        z, v = self._heights()
        self.assertGreater(z[:, 13:15][v[:, 13:15]].max(), 0.5)  # raw map: the door reads as ground
        self.lidar.clear_map()
        self.lidar.reject_walls = True
        z, v = self._heights()
        self.assertLess(z[:, 9:][v[:, 9:]].max(), 0.05)
        self.assertAlmostEqual(float(np.median(z[:, 3][v[:, 3]])), 0.30, delta=0.05)

    def test_opened_door_is_forgotten(self):
        self.lidar.reject_walls = True
        self._heights()
        tagged = len(self.lidar._wall_top)
        self.assertGreater(tagged, 5)
        self.d.mocap_pos[0] = (50, 0, 1)
        mujoco.mj_forward(self.m, self.d)
        z, v = self._heights(30)  # 1 s at 30 Hz
        # a corner cell that beams only graze may keep its tag (tagged cells are ignored, never reported as ground)
        self.assertLessEqual(len(self.lidar._wall_top), 0.25 * tagged)
        self.assertLess(z[:, 9:][v[:, 9:]].max(), 0.05)


if __name__ == "__main__":
    unittest.main()
