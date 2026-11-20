import gzip
import hashlib
import json
from pathlib import Path
import unittest

import numpy as np

from tools.paired_exit_returns import matched_streams


class PairedExitReturns(unittest.TestCase):
    def test_matched_policy_and_search_streams_are_independent_between_pairs(self):
        first = matched_streams(17, 0, 2)
        second = matched_streams(17, 1, 2)
        for name in ("upper", "search"):
            left, right, other_left, other_right = getattr(first, name)
            draws = left.integers(0, 2**32, size=12)
            np.testing.assert_array_equal(draws, right.integers(0, 2**32, size=12))
            other = other_left.integers(0, 2**32, size=12)
            np.testing.assert_array_equal(other, other_right.integers(0, 2**32, size=12))
            self.assertFalse(np.array_equal(draws, other))
            self.assertFalse(np.array_equal(draws, getattr(second, name)[0].integers(0, 2**32, size=12)))

    def test_each_estimate_uses_its_own_reachable_exit_and_matched_future_returns(self):
        root = Path(__file__).resolve().parents[1] / "worklog"
        report = json.loads((root / "counterfactual-exits-520-20261121.json").read_bytes())
        confirmation = report["confirmation"]
        self.assertNotEqual(report["sampling"]["policy_seed"], confirmation["sampling"]["policy_seed"])
        sample_count = 0
        for panel in (report, confirmation):
            self.check_panel(root, panel)
            sample_count += panel["natural_continuations"]
        self.assertEqual(sample_count, report["all_natural_continuations"])
        self.assertEqual(report["optimizer_updates"], 0)

    def check_panel(self, root, panel):
        data = (root / panel["replay_input"]["name"]).read_bytes()
        self.assertEqual(hashlib.sha256(data).hexdigest(), panel["replay_input"]["sha256"])
        cases = json.loads(gzip.decompress(data))
        blocks = panel["sampling"]["blocks"]
        for measured, case in zip(panel["roots"], cases, strict=True):
            self.assertEqual(measured["seed"], case["seed"])
            branches = measured["branches"]
            self.assertEqual([b["first_action"] for b in branches],
                             [case["factual"][0][0], case["alternative_action"]])
            self.assertEqual([b["hp"] for b in branches], [case["factual_hp"], case["alternative_hp"]])
            self.assertNotEqual(branches[0]["first_action"], branches[1]["first_action"])
            pairs = measured["pairs"]
            expected = {(b, i) for b in blocks for i in range(case["replicates_per_rank"])}
            self.assertEqual({(p[0], p[1]) for p in pairs}, expected)
            self.assertEqual(len(pairs), len(expected))
            values = np.asarray([b["anchor"] for b in branches])
            prefix = np.asarray([b["prefix_reward"] for b in branches])
            targets = np.asarray([[p[2], p[3]] for p in pairs])
            bias = values - targets.mean(axis=0)
            np.testing.assert_allclose([b["bias"] for b in branches], bias, atol=1e-12)
            delta = measured["alternative_minus_factual"]
            self.assertAlmostEqual(delta["predicted_root_return"], np.diff(values + prefix)[0])
            self.assertAlmostEqual(delta["observed_root_return"], np.diff(targets + prefix).mean())
            self.assertAlmostEqual(delta["contrast_error"], bias[1] - bias[0])
            self.assertEqual(delta["win"]["before_wins"], sum(p[4] for p in pairs))
            self.assertEqual(delta["win"]["after_wins"], sum(p[5] for p in pairs))
        self.assertEqual(sum(len(r["pairs"]) * 2 for r in panel["roots"]), panel["natural_continuations"])
