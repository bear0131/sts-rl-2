import json
import unittest
import tempfile
from pathlib import Path

import numpy as np
import weight_path as wp
from record_path import fixed_indices


class PathChecks(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folders = [Path(tmp.name) / n for n in ["a", "b"]]
        for n, folder in enumerate(self.folders):
            folder.mkdir()
            layout = {"blocks.0.a": [[2], 2], "pred91_head.weight": [[1], 1]}
            (folder / "layout.json").write_text(json.dumps(layout))
            np.savez(folder / "geometry.npz", names=list(layout))
            for i in [0, 2, 3, 4]:
                p = np.zeros(3)
                p[n] = i
                np.savez(folder / f"r{i+10}.npz", raw=p, r=i+10)
                if i:
                    step = 2 if i == 2 else 1
                    np.savez(folder / f"e{i+10}.npz", r=i+10, previous=i+10-step,
                             start2=[i*i, 0], step2=[step*step, 0], step_dot=[1., 0.])

    def test_pca(self):
        r = wp.common_pca(self.folders, 10)
        self.assertEqual(r["rounds"], [10, 12, 13, 14])
        xy = np.array(r["xy"])
        np.testing.assert_allclose(xy[:, 0], 0, atol=1e-10)
        np.testing.assert_allclose(np.linalg.norm(xy, axis=-1), r["norm"], atol=1e-8)
        self.assertAlmostEqual(float(xy[0,-1] @ xy[1,-1]), 0)
        self.assertAlmostEqual(sum(r["explained"]), 1.)

    def test_no_gap_as_step(self):
        rows = wp.exact_rows(self.folders[0], 10)
        self.assertIsNone(rows[0]["step"])
        self.assertIsNone(rows[1]["cosine"])
        self.assertAlmostEqual(rows[2]["cosine"], 1.)
        s = wp.matched_summary(self.folders, 10, "blocks")
        self.assertEqual(s["arms"][0]["count"], 2)
        self.assertEqual(s["arms"][0]["cos_n"], 1)
        self.assertAlmostEqual(s["arms"][1]["mean_step"], 1.)

    def test_origin_and_sampling(self):
        a = fixed_indices("test", 150000)
        np.testing.assert_array_equal(a, fixed_indices("test", 150000))
        self.assertEqual(len(set(a)), 1500)
        self.assertTrue((wp.weights({"v": [[2, 50], 1]}, "all") == 10).all())
        np.savez(self.folders[0]/"r10.npz", raw=[0, 5, 0], r=10)
        with self.assertRaisesRegex(ValueError, "Starting models differ"):
            wp.common_pca(self.folders, 10)
        np.savez(self.folders[0]/"r10.npz", raw=[0, 0, 0], r=10)
        with self.assertRaisesRegex(ValueError, "No changes"):
            wp.common_pca(self.folders, 10, "prediction")

    def test_motion_parts(self):
        rows = wp.exact_rows(self.folders[0], 10)
        parts = wp.motion_parts(rows, 10, 12, 14)
        self.assertEqual((parts["rounds"], parts["chord_rounds"]), (2, 2))
        self.assertEqual(parts["net_over_path"], 1)
        self.assertEqual(parts["twice_sum_pair_dots"], 10)
        self.assertEqual(parts["closer_rounds"], 0)
        with self.assertRaises(ValueError):
            wp.motion_parts(rows[::2], 10, 12, 14)

    def test_turns_can_cancel_without_retreat(self):
        # First move (2, 0), then (-1, 2), then (0, -2).
        rows = [dict(r=1, previous=0, norm=2, step=2),
                dict(r=2, previous=1, norm=np.sqrt(5.), step=np.sqrt(5.)),
                dict(r=3, previous=2, norm=1, step=2)]
        partial = wp.motion_parts(rows, 0, 1, 2)
        self.assertEqual(partial["closer_rounds"], 0)
        self.assertEqual(partial["inward_rounds"], 1)
        self.assertAlmostEqual(partial["twice_sum_pair_dots"], -4)
        end = wp.motion_parts(rows, 0, 1, 3)
        self.assertEqual(end["closer_rounds"], 1)
        self.assertAlmostEqual(end["twice_sum_pair_dots"], -12)
        rows[2]["step"] = 10
        with self.assertRaisesRegex(ValueError, "Inconsistent"):
            wp.motion_parts(rows, 0, 1, 3)


if __name__ == "__main__":
    unittest.main()
