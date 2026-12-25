"""Terrain scan source: `lidar` must never read the simulator's ray-cast ground truth."""
from types import SimpleNamespace
import unittest

import numpy as np

from policies.stair_policy_router import StairPolicyRouter


class _FakeLidar:
    def __init__(self, scan, valid):
        self.scan, self.valid = scan, valid

    def sample_isaaclab_height_scan(self, _d, **_kw):
        return self.scan.copy(), self.valid.copy()


def _router(scan, valid, *, slung=False):
    r = StairPolicyRouter.__new__(StairPolicyRouter)
    gx, gy = np.meshgrid(np.arange(17) * 0.1 - 0.8, np.arange(11) * 0.1 - 0.5, indexing="xy")
    xy = np.stack([gx.reshape(-1), gy.reshape(-1)], axis=-1)
    r._scan_cell_dist = ((xy[:, None] - xy[None]) ** 2).sum(-1)
    r._lidar_sensor = _FakeLidar(scan, valid)
    r._offhand = None
    r.rifle_slung = slung
    r.athletic_policy = object()
    r.router_cfg = {}
    r.scan_wall_cap_m = None
    r.height_scan_offset, r.height_scan_clip, r.height_scan_frame = 0.0, 5.0, "pelvis"
    r.height_scan_min_dist = r.height_scan_max_dist = None
    r._hurdle_mode_rem, r.hurdle_policy = 0.0, None
    r.height_scan_source = "lidar_rgbd_fused"
    r.terrain_perception = "lidar"
    r._scan_ticks = r._scan_blind_ticks = 0
    r._scan_coverage_sum = 0.0

    def _forbidden(*_a, **_k):
        raise AssertionError("mj_ray ground truth used in lidar mode")

    r._compute_raycast_height_scan = _forbidden
    return r


class TerrainPerceptionTest(unittest.TestCase):
    def test_no_ground_truth_and_nearest_fill(self):
        scan = np.linspace(0.6, 0.9, 187, dtype=np.float32)
        valid = np.ones(187, dtype=bool)
        valid[0] = False  # corner cell: nearest seen cells are 1 (same row) and 17 (next row)
        for slung in (False, True):
            out = _router(scan, valid, slung=slung)._get_height_scan(SimpleNamespace())
            np.testing.assert_allclose(out[1:], scan[1:])
            self.assertTrue(np.isclose(out[0], scan[1]) or np.isclose(out[0], scan[17]))

    def test_blind_uses_nominal_floor(self):
        r = _router(np.zeros(187, dtype=np.float32), np.zeros(187, dtype=bool))
        np.testing.assert_allclose(r._get_height_scan(SimpleNamespace()), 0.74, atol=1e-6)
        self.assertEqual(r.perception_summary()["blind_ticks"], 1)

    def test_missing_sensor_fails_loudly(self):
        r = _router(np.zeros(187, dtype=np.float32), np.ones(187, dtype=bool))
        r._lidar_sensor = None
        with self.assertRaises(RuntimeError):
            r._get_height_scan(SimpleNamespace())


if __name__ == "__main__":
    unittest.main()
