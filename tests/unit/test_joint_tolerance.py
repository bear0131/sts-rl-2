"""Check the two error bounds against hand-counted, masked integer outcomes."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "research/joint_prediction"))
try:
    from paired_accuracy import count_games, summarize
finally:
    sys.path.pop(0)


class ToleranceTests(unittest.TestCase):
    def setUp(self):
        names = ["p_block", "p_dex", "p_frail", "sum_enemy_hp", *[f"e{i}_hp" for i in range(5)]]
        cur = np.zeros((8, len(names)))
        cur[:, [3, 5]] = 200
        nxt = cur.copy()
        nxt[:7, 3] = 196
        mask = np.ones_like(nxt, dtype=bool)
        mask[6, 3] = False
        pred = nxt.copy()
        pred[:, 3] += [0., -1., 1., 1.25, -1.49, 1.5, 0., -1.]
        self.args = (cur, nxt, mask, np.arange(8), 8, names, nxt, pred)

    def stats(self, **kwargs):
        return summarize(count_games(*self.args, **kwargs), draws=100)

    def test_rounded_and_raw(self):
        exact = self.stats()
        rounded = self.stats(tolerance=1)
        raw = self.stats(tolerance=1, raw_error=True)
        key = "changed/single_ge200"
        self.assertEqual(exact[key]["n"], 6)
        self.assertEqual(exact[key]["b"], 1/6)
        self.assertEqual(rounded[key]["b"], 5/6)
        self.assertEqual(rounded[key]["broken"], 1)
        self.assertEqual(raw[key]["b"], 3/6)
        self.assertEqual(raw[key]["broken"], 3)
        self.assertEqual(raw["all/sum_enemy_hp"]["b"], 4/7)
        self.assertEqual(raw["unchanged/single_ge200"]["b"], 1.)
        self.assertEqual(rounded["all/single_ge200"]["n"], 7)
        self.assertEqual(rounded["all/enemy_slots"]["n"], 40)
        self.assertEqual(rounded["all/single"], rounded["all/single_ge200"])
        self.assertEqual(rounded[key]["mae_b"], raw[key]["mae_b"])
        self.assertEqual(rounded[key]["bias_b"], exact[key]["bias_b"])

    def test_invalid_bound(self):
        for k in [-1, float("inf"), float("nan")]:
            with self.assertRaisesRegex(ValueError, "Tolerance"):
                self.stats(tolerance=k)


if __name__ == "__main__":
    unittest.main()
