import unittest

import numpy as np

from sim.unified_wbc.clip_transition import blend_reference


class TestClipTransition(unittest.TestCase):
    def test_live_edges_and_peak(self):
        live = np.zeros(38)
        clip = np.full((60, 38), 0.2)
        for i in (0, 59):
            np.testing.assert_allclose(blend_reference(live, live, clip, i), live)
        np.testing.assert_allclose(blend_reference(live, live, clip, 30), 0.05)
        np.testing.assert_allclose(clip, 0.2)

    def test_cancel_and_return(self):
        live = np.zeros(38)
        previous = np.linspace(-1, 1, 38)
        for _ in range(20):
            command = blend_reference(live, previous)
            self.assertLessEqual(np.max(abs(command - previous)), np.deg2rad(4) + 1e-9)
            previous = command
        np.testing.assert_allclose(previous, live)

    def test_invalid_inputs(self):
        live = np.zeros(38)
        for clip in (np.zeros((60, 14)), np.full((60, 38), np.nan)):
            with self.assertRaises(ValueError):
                blend_reference(live, live, clip, 30)
        with self.assertRaises(ValueError):
            blend_reference(live, live, np.zeros((60, 38)), -1)
