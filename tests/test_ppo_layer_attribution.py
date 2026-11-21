import importlib.util
import unittest


class TrainingSampleValidation(unittest.TestCase):
    def test_action_and_environment_coverage_use_different_denominators_and_reproduce_loss(self):
        from tools.paired_training_effects import action_groups, environment_groups, summary

        metric = "combat_value_mse"
        report = dict(validation={
            "1.0": {metric: {"0": [10, 10.], "1": [2, 20.]}},
            "0.5": {metric: {"0": [10, 12.], "1": [2, 13.]}}},
            paired_rows_half_vs_equal={metric: {"0": [10, 2, 4, 2, 4, 4., 6.], "1": [2, 1, 0, 1, 0, 7., 0.]}})
        actions = summary(action_groups([report], metric), 80)
        envs = summary(environment_groups([report], metric), 80)
        self.assertEqual((actions["better"], actions["count"], actions["tied"]), (3, 12, 5))
        self.assertEqual((envs["better"], envs["count"]), (1, 2))
        self.assertAlmostEqual(actions["mean_improvement"], 5/12)
        report["paired_rows_half_vs_equal"][metric]["1"][5] += 1
        with self.assertRaisesRegex(ValueError, "reconstruct"):
            action_groups([report], metric)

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
        for report in reports:
            report["intermediate_validation"] = {"3": {
                stage: {"value": {k: [n, total + n * (stage == "0.5")] for k, (n, total) in values["value"].items()}}
                for stage, values in report["validation"].items() if stage != "before"}}
        mid = holdout_metrics(reports, draws=100, step=3)["value"]
        self.assertEqual(mid["before"], result["before"])
        self.assertAlmostEqual(mid["change_vs_equal"]["0.5"]["change"], 0.)
        self.assertAlmostEqual(result["change_vs_equal"]["0.5"]["change"], -1.)
        reports[0]["validation"]["2.0"]["value"]["2"][0] += 1
        with self.assertRaisesRegex(ValueError, "samples differ"):
            holdout_metrics(reports, draws=100)

    def test_fitted_samples_and_holdout_can_move_in_opposite_directions(self):
        from tools.paired_training_effects import fitted_and_heldout

        def sample(slot, after):
            return {stage: {"combat_teacher_loss": {str(slot): [2, x]}}
                    for stage, x in (("before", 3.), ("1.0", after), ("0.5", (3.+after)/2))}

        report = dict(fitted_slots=[1], holdout_slots=[3], fitted_sample=sample(1, 2.), validation=sample(3, 4.))
        result = fitted_and_heldout([report])
        self.assertEqual(result["fitted"]["combat_teacher_loss"]["change_vs_before"]["1.0"]["paired_95pct"], [-.5, -.5])
        self.assertEqual(result["heldout"]["combat_teacher_loss"]["change_vs_before"]["1.0"]["change"], .5)
        report["holdout_slots"] = [1]
        with self.assertRaisesRegex(ValueError, "overlap"):
            fitted_and_heldout([report])

    def test_displacement_weighted_projection_and_unweighted_step_frequency(self):
        from tools.summarize_layer_attribution import full_step_statistics

        def step(i, length, upper, combat):
            grad = dict(upper={"all": .5}, combat={"all": .5}, anchor={"all": 0.})
            return dict(step=i, gradient_squared_norm=dict(**grad, joint={"all": 1.}),
                        gradient_dot={"upper/combat": {"all": 0.}}, gradient_dot_joint=grad,
                        adam_projection={"all": dict(l2=length, upper=upper, combat=combat,
                                                     anchor=0., history=1.-upper-combat)})
        report = full_step_statistics([step(1, 1., .4, .1), step(2, 2., .0, .1)])
        self.assertEqual(report["upper_greater_than_combat_steps"], 1)
        self.assertEqual(report["history_majority_steps"], 1)
        self.assertAlmostEqual(report["adam_projection"]["upper"], .08)


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch")
class LayerAttribution(unittest.TestCase):
    def test_value_change_separates_correcting_old_residuals_from_prediction_movement(self):
        import numpy as np
        from tools.paired_training_effects import value_decomposition
        from tools.ppo_layer_attribution import ROLES, ValueChange

        probe = ValueChange()
        ids, kinds = np.arange(6), np.tile(np.arange(3), 2)
        old = np.array([.5, .6, .2, .4, .6, .8])
        target = np.array([.8, .4, .3, .2, .5, .7])
        validation = {}
        for stage, shift in (("before", 0.), (1., -.2), (.5, .8)):
            current = old+shift*(target-old)
            probe.observe(stage, ids, kinds, current, target)
            validation[str(stage)] = {role+"_value_mse": {"0": [2, np.square((current-target)[kinds == i]).sum()]}
                                      for i, role in enumerate(ROLES)}
        stats = value_decomposition([dict(validation=validation, value_decomposition=probe.result())])
        self.assertLess(stats["1.0"]["combat"]["twice_residual_alignment"], 0)
        self.assertGreater(stats["1.0"]["combat"]["mse_change"], 0)
        self.assertLess(stats["0.5"]["combat"]["mse_change"], 0)

    def test_search_kl_decomposes_into_policy_drift_and_alignment_with_target(self):
        import numpy as np
        import torch
        from tools.ppo_layer_attribution import CombatTeacherChange

        reader = CombatTeacherChange(2, 4)
        ids = np.array([1, 5])
        legal = torch.tensor([[True, True, False], [False, True, True]])
        old = torch.tensor([[0., 0., 5.], [2., -1., 1.]])
        target = (old + torch.tensor([[.4, -.2, 0.], [0., .5, -.3]])).masked_fill(~legal, -torch.inf).log_softmax(-1)
        for stage, logits in (("before", old), (1., old+.5*legal.float()),
                              (.5, old+torch.tensor([[.2, -.1, 0.], [0., .25, -.15]]))):
            logp = logits.masked_fill(~legal, -torch.inf).log_softmax(-1)
            losses = (logp.exp()*(logp.masked_fill(~legal, 0)-target.masked_fill(~legal, 0))).sum(-1)
            reader.observe(stage, ids, logits, target, legal, losses)
        for n, drift, gain, delta in reader.result()["0.5"].values():
            self.assertEqual(n, 1)
            self.assertGreater(gain, drift)
            self.assertAlmostEqual(drift-gain, delta, places=6)

    def test_half_weight_alignment_subtracts_common_optimizer_history(self):
        from contextlib import contextmanager
        from types import SimpleNamespace
        from unittest.mock import patch
        import torch
        from tools import ppo_layer_attribution as probe

        model = SimpleNamespace(policy=torch.nn.Linear(2, 1, bias=False))
        gradients = {"upper": torch.tensor([-1., 1.]), "combat": torch.tensor([1., 0.]), "anchor": torch.zeros(2)}
        @contextmanager
        def updates(*_):
            yield lambda gradient: torch.tensor([12., -9.]) - gradient
        with patch.object(probe, "shadow_displacements", updates):
            out = probe.measure_half_alignment(model, gradients, sum(gradients.values()), dict(upper=10, combat=10))
        self.assertAlmostEqual(out["equal"]["all"]["cosine_increment_to_combat_adam"], 0.)
        self.assertAlmostEqual(out["half"]["all"]["cosine_increment_to_negative_combat_gradient"], 2**-.5, places=5)

    def test_net_displacement_uses_all_parameters_from_the_same_start(self):
        from tempfile import TemporaryFile
        import torch
        from tools.ppo_layer_attribution import PairedDisplacements

        model = torch.nn.Linear(2, 1, bias=False)
        with torch.no_grad(), TemporaryFile() as start, TemporaryFile() as equal:
            model.weight.zero_()
            reader = PairedDisplacements(model, start, equal)
            model.weight.copy_(torch.tensor([[1., 0.]]))
            reader.record(model, 1.)
            model.weight.copy_(torch.tensor([[0., 2.]]))
            result = reader.record(model, .5)["all"]
        self.assertEqual(result["half_over_equal"], 2.)
        self.assertEqual(result["cosine"], 0.)

    def test_row_counts_keep_ties_and_differ_from_the_size_of_the_mean_gain(self):
        import numpy as np
        from tools.ppo_layer_attribution import PairedRowEffects

        pairs = PairedRowEffects(6, 3)
        ids = np.array([0, 2, 3, 5])
        base = np.array([1., 2., 10., 1.])
        after = np.array([1., 2.1, 3., 1. + 1e-7])
        pairs.observe(1., "combat_value_mse", ids, base)
        pairs.observe(.5, "combat_value_mse", ids[[2, 0]], after[[2, 0]])
        pairs.observe(.5, "combat_value_mse", ids[[1, 3]], after[[1, 3]])
        result = pairs.result()["combat_value_mse"]
        self.assertEqual(result["0"][:5], [2, 0, 1, 0, 1])
        self.assertEqual(result["1"][:5], [2, 1, 1, 1, 0])
        self.assertEqual(result["1"][5], 7.)
        pairs.observe(1., "upper_policy_gain", ids, base)
        pairs.observe(.5, "upper_policy_gain", ids, after)
        self.assertEqual(pairs.result()["upper_policy_gain"]["0"][:5], [2, 1, 0, 1, 0])

    def test_dense_measurement_visits_each_step_and_holds_out_at_full_updates(self):
        from tools.ppo_layer_attribution import measurement_steps

        self.assertEqual(measurement_steps(21, False), ({0, 7, 14, 20}, set()))
        self.assertEqual(measurement_steps(42, True), (set(range(42)), {14, 28}))
        self.assertEqual(measurement_steps(1, True), ({0}, set()))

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
