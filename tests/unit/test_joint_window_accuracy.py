"""Hand-computed paired changes over unequal game sizes, duplicate arms and missing cells."""
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "research/joint_prediction"))
try:
    from window_accuracy import contrast
finally:
    sys.path.pop(0)


def segment(offset):
    return dict(rounds=[10*offset, 10*offset+10], model="raw", precision="fp32",
                panels=[dict(first_seed=200, games=2, panel_sha="d"*64)],
                model_sha=[str(offset)*64, str(offset+1)*64],
                ex={"changed": [[[4, 0, 1], [1, 1, 1]], [[4, 1, 3], [1, 1, 0]]][offset]},
                cf={"changed": [[[1, 0, 1], [1, 0, 0]], [[1, 1, 0], [1, 0, 1]]][offset]})


class WindowAccuracyTests(unittest.TestCase):
    def setUp(self):
        self.a = segment(0)
        self.b = segment(1)

    def test_micro_weights_and_paired_games(self):
        r = contrast(self.a, self.b)
        self.assertEqual(r["rounds"], [0, 10, 20])
        ex = r["metrics"]["ex"]["changed"]
        self.assertEqual(ex["early_pp"], 20)
        self.assertEqual(ex["late_pp"], 20)
        self.assertEqual(ex["extra_pp"], 0)
        self.assertEqual(ex["extra_ci95_pp"], [-100, 25])
        combined = r["metrics"]["combined"]["changed"]
        self.assertEqual(combined["hits"], [1, 3, 3, 4])
        self.assertAlmostEqual(combined["extra_pp"], -100/7)
        # Game one has net -1/5, game two 0/2. Their two arms stay together.
        self.assertEqual(combined["extra_ci95_pp"], [-20, 0])
        self.assertEqual(r, json.loads(json.dumps(contrast(self.a, self.b), allow_nan=False)))

    def test_sparse_field_has_no_invented_interval(self):
        for segment_data in (self.a, self.b):
            segment_data["cf"]["rare"] = [[0, 0, 0], [0, 0, 0]]
            segment_data["ex"]["rare"] = [[1, 0, 0], [0, 0, 0]]
        r = contrast(self.a, self.b)["metrics"]
        self.assertNotIn("extra_pp", r["cf"]["rare"])
        self.assertNotIn("extra_ci95_pp", r["combined"]["rare"])

    def test_anchor_drift_requires_explicit_opt_in_and_does_not_cancel(self):
        self.b["ex"]["changed"][0][1] += 1
        self.b["cf"]["changed"][0][1] -= 1
        with self.assertRaisesRegex(ValueError, "Anchor"):
            contrast(self.a, self.b)
        r = contrast(self.a, self.b, allow_anchor_drift=True)["metrics"]
        self.assertEqual(r["ex"]["changed"]["late_pp"], 0)
        self.assertEqual(r["combined"]["changed"]["anchor_game_l1"], 2)

    def test_reject_mismatched_metadata_or_counts(self):
        fields = [("rounds", [10, 30]), ("rounds", [11, 21]), ("precision", "bf16"),
                  ("model", "ema"), ("model_sha", ["a"*64, "b"*64]),
                  ("panels", [dict(first_seed=201, games=2, panel_sha="d"*64)]),
                  ("panels", [dict(first_seed=200, games=2, panel_sha="c"*64)]),
                  ("ex", {"other": [[4, 1, 3], [1, 1, 0]]})]
        fields += [("ex", {"changed": rows}) for rows in (
            [[3, 1, 3], [1, 1, 0]], [[4, 1, 5], [1, 1, 0]], [[4, 1, 3]],
            [[4, 1, -1], [1, 1, 0]], [[4, 1, 0.5], [1, 1, 0]])]
        for name, value in fields:
            with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                contrast(self.a, {**self.b, name: value}, allow_anchor_drift=True)

    def test_reject_reusing_games_for_both_windows_in_duplicate_panels(self):
        for segment_data in (self.a, self.b):
            d = segment_data["panels"][0]
            segment_data["panels"] = [dict(d, games=1), dict(d, games=1, panel_sha="f"*64)]
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            contrast(self.a, self.b)
