import copy
import unittest

from tools.compare_frozen_values import join_scores, paired_tail_substitution, summarize


class CriticComparison(unittest.TestCase):
    def test_tail_substitution_preserves_the_observed_prefix_and_upper_prediction(self):
        def row(seed, kind, step, realized, prediction):
            return dict(seed=seed, kind=kind, step=step, target=realized, predictions={"A": prediction})
        records = [row(1, "upper", 3, .25, .875), row(1, "combat", 8, 0., .5),
                   row(2, "upper", 2, 1.25, .875), row(2, "combat", 10, 1., .5),
                   row(3, "combat", 2, 0., 0.)]
        result = paired_tail_substitution(records, "A", "combat", 2)
        self.assertEqual(result["games"], 2)
        self.assertEqual(result["example"]["observed_prefix"], .25)
        self.assertEqual(result["example"]["substituted_target"], .75)
        self.assertEqual(result["mean_absolute_label_change"], .5)
        self.assertEqual(result["tail_bias"], 0.)
        self.assertEqual(result["upper_vs_truncated_mse"], .125**2)
        self.assertEqual(result["upper_vs_terminal_mse"], (.625**2 + .375**2) / 2)
        self.assertIsNone(result["estimated_and_full_label_correlation"])
        with self.assertRaisesRegex(ValueError, "must follow"):
            paired_tail_substitution([records[0], dict(records[1], step=1)], "A", "combat")

    def test_estimates_use_identical_game_returns_and_legal_distributions(self):
        block = dict(format="sts2.frozen-trajectory-values/1", donor="A", critic="A", selection_seed=10,
                     observations=[dict(kind="upper", step=5, seed=i, digest=str(i), legal=[1, 7],
                                        target=float(i), prediction=float(i), probabilities=[0.7, 0.3])
                                   for i in (0, 1)])
        other = copy.deepcopy(block)
        other["critic"] = "B"
        for row in other["observations"]:
            row.update(prediction=0.5, probabilities=[0.4, 0.6])
        panel = {"a": [block], "b": [other]}
        digests = {"a": "A", "b": "B"}
        rows = join_scores(panel, "A", digests)
        summary = summarize(rows, "b", "a", draws=100)["upper"]
        self.assertEqual(summary["games"], 2)
        self.assertEqual(summary["values"]["a"]["explained_variance"], 1)
        self.assertEqual(summary["values"]["b"]["explained_variance"], 0)
        self.assertEqual(summary["values"]["a"]["calibration_slope"], 1)
        self.assertIsNone(summary["values"]["b"]["return_correlation"])
        self.assertEqual(summary["candidate_minus_reference_squared_error"]["estimate"], 0.25)
        self.assertAlmostEqual(summary["action_total_variation"]["estimate"], 0.3)
        self.assertEqual(summary["same_most_probable_action"]["estimate"], 0)
        other["observations"][0]["target"] = 2.
        with self.assertRaisesRegex(ValueError, "different held-out state"):
            join_scores(panel, "A", digests)
        other["observations"].pop(0)
        with self.assertRaisesRegex(ValueError, "same games"):
            join_scores(panel, "A", digests)
