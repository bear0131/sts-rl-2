import importlib.util
import unittest


class TrainingSampleValidation(unittest.TestCase):
    def test_paired_intervals_keep_environments_and_use_sample_counts(self):
        from tools.summarize_layer_attribution import holdout_metrics

        reports = []
        for n in (1, 4):
            rows = {}
            for label, difference in [("before", 0), ("1.0", 0), ("0.5", -1), ("2.0", 1)]:
                rows[label] = {"value": {"2": [n, (2 + difference)*n], "5": [2*n, (5 + difference)*2*n]}}
            reports.append(dict(holdout_slots=[2, 5], validation=rows))
        result = holdout_metrics(reports, draws=100)["value"]
        self.assertEqual(result["rows"], 15)
        self.assertEqual(result["1.0"], 4.)
        self.assertAlmostEqual(result["change_vs_equal"]["2.0"]["change"], 1.)
        for v in result["change_vs_equal"]["2.0"]["paired_95pct"]:
            self.assertAlmostEqual(v, 1.)
        reports[0]["validation"]["2.0"]["value"]["2"][0] += 1
        with self.assertRaisesRegex(ValueError, "samples differ"):
            holdout_metrics(reports, draws=100)


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch")
class LayerAttribution(unittest.TestCase):
    def test_whole_slots_preserve_native_batch_boundaries(self):
        from tools.ppo_layer_attribution import holdout_size

        for envs, steps, batch, expected in [(256, 768, 8192, 32), (256, 768, 4096, 32), (48, 128, 1024, 8)]:
            self.assertEqual(holdout_size(envs, steps, batch), expected)
            self.assertEqual((envs - expected) * steps % batch, 0)

    def test_phase_uses_both_combat_exit_flags(self):
        import torch
        from tools.ppo_layer_attribution import phase_ids

        phase = torch.tensor([[1], [3], [3], [3]])
        anchor = torch.tensor([[0, 0], [0, 0], [1, 0], [0, 1]])
        self.assertEqual(phase_ids(phase, anchor, 3).tolist(), [0, 1, 2, 2])

    def test_ratio_changes_relative_gradient_weights_with_constant_total_row_mass(self):
        from tools.ppo_layer_attribution import weights_for_ratio

        counts = {"combat": 60, "upper": 30, "anchor": 10}
        for ratio in (.5, 1., 2.):
            weights = weights_for_ratio(counts, ratio)
            self.assertAlmostEqual(sum(counts[k] * v for k, v in weights.items()), 100)
            self.assertEqual(weights["anchor"], 1.)
            self.assertAlmostEqual(weights["upper"] / weights["combat"], ratio)

    def test_additive_and_interacting_adam_movements_exclude_the_zero_gradient_baseline(self):
        from tools.ppo_layer_attribution import shapley_projection

        # Old Adam momentum contributes 3. Upper and combat interact by another 6.
        values = {m: 3 + (2 if m & 1 else 0) - (1 if m & 2 else 0) +
                  (4 if m & 4 else 0) + (6 if m & 3 == 3 else 0) for m in range(8)}
        shares = shapley_projection(values)
        for k, expected in {"upper": 5, "combat": 2, "anchor": 4}.items():
            self.assertAlmostEqual(shares[k], expected)
        self.assertAlmostEqual(sum(shares.values()) + values[0], values[7])
