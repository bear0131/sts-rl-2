"""Check time-block and game bootstrap units for the two joint outcomes."""
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "research/joint_prediction"))
try:
    from macro_contrast import compare, online, panel
    from macro_window import MacroWindow
finally:
    sys.path.pop(0)

from test_joint_macro_window import ledger


def scores(index):
    return dict(rounds=[11040, 11760 if index == 1 else 12000],
                model="raw", precision="fp32", model_sha=["a"*64, str(index)*64],
                panels=[dict(first_seed=32, games=2, panel_sha="d"*64)],
                ex=dict(changed=[[10, 0, 2*index], [0, 0, 0]], rare=[[1, 0, 0], [0, 0, 0]]),
                cf=dict(changed=[[1, 0, int(index == 2)], [2, 1, int(index == 3)]],
                        rare=[[0, 0, 0], [0, 0, 0]]))


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.window = MacroWindow(11760, 2705326080, 188160, 2)
        self.a = [ledger(i, 16) for i in range(1, 241)]
        self.b = [ledger(i, 8) for i in range(1, 241)]
        self.fork, self.left, self.right = map(scores, (1, 2, 3))

    def test_skip_only_the_planned_prefix(self):
        for i, item in enumerate(self.b):
            item.update(ep_hw=0 if i < 16 else 2)
        out = compare(self.window, self.a, self.b, self.fork, self.left, self.right)
        r = out["online"]
        self.assertEqual(r["after_16"]["ci95_pp"], [50, 50])
        self.assertEqual(r["after_16"]["a"]["games"], 448)
        self.assertEqual(r["all_rounds"]["b"]["games"], 480)
        self.assertTrue(out["primary_thresholds_passed"])
        self.assertEqual(json.loads(json.dumps(out, allow_nan=False)), out)

    def test_equal_play_does_not_pass(self):
        self.assertFalse(compare(self.window, self.a, self.b, self.fork, self.left,
                                 self.right)["primary_thresholds_passed"])

    def test_counts_are_paired_and_keep_micro_weights(self):
        total = panel(self.window, self.fork, self.left, self.right)["metrics"]["combined"]
        c = total["changed"]
        self.assertEqual(c["hits"], [2, 5, 7])
        self.assertEqual(c["n"], 13)
        self.assertAlmostEqual(c["delta_pp"], 200/13)
        self.assertEqual(c["ci95_pp"], [100/11, 50])
        self.assertNotIn("ci95_pp", total["rare"])

    def test_invalid_comparison(self):
        for variant in [dict(self.right, model="ema"), self.left, dict(self.right, rounds=[1, 12000])]:
            with self.assertRaises(ValueError):
                panel(self.window, self.fork, self.left, variant)
        self.right["ex"]["changed"][0][1] = 1
        with self.assertRaises(ValueError):
            panel(self.window, self.fork, self.left, self.right)
        with self.assertRaises(ValueError):
            online(self.window, self.a[1:], self.b)

    def test_online_weights_by_games(self):
        self.a[16].update(ep_n=13, ep_hw=7)
        self.b[16].update(ep_n=5, ep_hw=4)
        r = online(self.window, self.a, self.b)["after_16"]
        self.assertAlmostEqual(r["delta_pp"], 100*(227/451-230/459))
