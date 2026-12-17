"""Commander <-> soldier contract (policies/soldier_interface.py) against a recording fake router."""

import unittest

import numpy as np

from policies.soldier_interface import INTERFACE_VERSION, SoldierCommand, SoldierInterface


class _FakeRouter:
    def __init__(self):
        self.rifle_slung = False
        self.calls = []
        self.is_getup_mode = False
        self.is_kick_mode = False
        self._stance_height_target = 0.74

    def set_rifle_slung(self, slung, manual=True):
        self.calls.append(("sling", slung))
        self.rifle_slung = slung
        return True

    def set_kick_target(self, target_w, floor_z=None):
        self.calls.append(("kick", tuple(np.round(target_w, 3))))

    def set_palm_push_crate(self, body_id):
        self.calls.append(("palm", body_id))

    def update_perception(self, terrain_label, height_scan, **kw):
        self.calls.append(("perc", terrain_label, kw))

    def trigger_recoil_kick(self):
        self.calls.append(("fire",))


class SoldierInterfaceTest(unittest.TestCase):
    def test_version_is_semver_like(self):
        self.assertRegex(INTERFACE_VERSION, r"^\d+\.\d+$")

    def test_apply_clips_and_forwards(self):
        r = _FakeRouter()
        SoldierInterface(r, 1).apply(SoldierCommand(move_x=2.0, move_y=-3.0, turn=0.5, stance_height=1.5, fire=True))
        perc = [c for c in r.calls if c[0] == "perc"][0][2]
        self.assertEqual(perc["move_x"], 1.0)
        self.assertEqual(perc["move_y"], -1.0)
        self.assertEqual(perc["turn"], 0.5)
        self.assertAlmostEqual(perc["stance_height"], 0.78)
        self.assertIn(("fire",), r.calls)

    def test_sling_and_skills(self):
        r = _FakeRouter()
        si = SoldierInterface(r, 1)
        si.apply(SoldierCommand(sling_rifle=True, kick_target_w=(1.0, 2.0, 0.3), fire=True))
        self.assertIn(("sling", True), r.calls)
        self.assertIn(("kick", (1.0, 2.0, 0.3)), r.calls)
        self.assertNotIn(("fire",), r.calls)  # no firing with the rifle slung
        r.calls.clear()
        si.apply(SoldierCommand(sling_rifle=True))
        self.assertNotIn(("sling", True), r.calls)  # already slung: no repeated mode switch


if __name__ == "__main__":
    unittest.main()
