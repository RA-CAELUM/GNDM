"""AMASS-G1 npz -> LAFAN1-G1 CSV conversion: column layout, joint reordering and quaternion order (no network)."""
import importlib.util
import io
import os
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location(
    "fetch_amass_g1", os.path.join(ROOT, "training", "scripts", "mocap", "fetch_amass_g1.py"))
fa = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fa)


def _npz(dof_names, q, pos, rot_wxyz) -> bytes:
    buf = io.BytesIO()
    np.savez(buf, fps=np.array([30.0], dtype=np.float32), dof_names=np.array(dof_names),
             dof_positions=q.astype(np.float32), body_positions=pos.astype(np.float32),
             body_rotations=rot_wxyz.astype(np.float32))
    return buf.getvalue()


class TestAmassConvert(unittest.TestCase):
    def test_layout_reorder_and_quat(self):
        T = 5
        names = list(reversed(fa.CSV_JOINTS))                      # source order differs from CSV order
        q = np.tile(np.arange(29, dtype=np.float64), (T, 1))        # value = index in the SOURCE order
        pos = np.zeros((T, 2, 3)); pos[:, 0] = [1.0, 2.0, 0.78]
        rot = np.zeros((T, 2, 4)); rot[:, 0] = [0.9, 0.1, 0.2, 0.3]  # w x y z
        out, info = fa.convert(_npz(names, q, pos, rot))
        self.assertEqual(out.shape, (T, 36))
        np.testing.assert_allclose(out[0, :3], [1.0, 2.0, 0.78], atol=1e-6)
        np.testing.assert_allclose(out[0, 3:7], [0.1, 0.2, 0.3, 0.9], atol=1e-6)   # x y z w
        for k, j in enumerate(fa.CSV_JOINTS):
            self.assertAlmostEqual(out[0, 7 + k], names.index(j), places=5)
        self.assertEqual(info["frames"], T)
        self.assertEqual(info["fps"], 30.0)

    def test_upright_fraction(self):
        T = 4
        rot = np.zeros((T, 1, 4)); rot[:, 0] = [1.0, 0.0, 0.0, 0.0]               # identity: upright
        out, info = fa.convert(_npz(list(fa.CSV_JOINTS), np.zeros((T, 29)), np.zeros((T, 1, 3)), rot))
        self.assertEqual(info["upright_frac"], 1.0)
        rot[:, 0] = [0.0, 1.0, 0.0, 0.0]                                            # 180 deg about x: upside down
        out, info = fa.convert(_npz(list(fa.CSV_JOINTS), np.zeros((T, 29)), np.zeros((T, 1, 3)), rot))
        self.assertEqual(info["upright_frac"], 0.0)

    def test_categories_first_match_and_cap(self):
        files = [f"g1/KIT/{i}/walk_{i}_jpos.npz" for i in range(5)] + ["g1/CMU/1/kick_walk_jpos.npz"]
        caps = {c: 2 for c in fa.CATEGORIES}
        picks = fa.categorize(files, caps)
        self.assertEqual(picks["kick"], ["g1/CMU/1/kick_walk_jpos.npz"])           # kick wins over walk
        self.assertEqual(len(picks["walk"]), 2)


if __name__ == "__main__":
    unittest.main()
