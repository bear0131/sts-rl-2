from types import SimpleNamespace
import json
from pathlib import Path
import unittest

import numpy as np
import torch

from tools.measure_upper_directions import group_for, partition_games
from tools.compare_rng_forks import native_group
from tools.scale_ppo_actor import scaled_forward
from tools.weight_directions import compare


class ActorCoefficient(unittest.TestCase):
    def test_balanced_folds_are_disjoint_and_independent_of_input_order(self):
        seeds = np.array([1, 101, 202, 303, 404, 505, 606, 707, 808, 909])
        original = partition_games(seeds, 0, None, False)
        np.testing.assert_array_equal(seeds[original["half_a"]], seeds[:6])
        np.testing.assert_array_equal(seeds[original["quarter_3"]], seeds[-2:])
        balanced = partition_games(seeds, 0, 3171, False)
        reversed_input = partition_games(seeds[::-1], 0, 3171, False)
        for key, ids in balanced.items():
            np.testing.assert_array_equal(seeds[ids], seeds[::-1][reversed_input[key]])
        self.assertEqual([len(balanced[k]) for k in ("half_a", "half_b")], [5, 5])
        np.testing.assert_array_equal(balanced["half_a"], balanced["same_data_repeat"])
        np.testing.assert_array_equal(np.sort(np.r_[balanced["half_a"], balanced["half_b"]]), np.arange(len(seeds)))
        for i, half in enumerate(("half_a", "half_b")):
            siblings = np.r_[balanced[f"quarter_{2*i}"], balanced[f"quarter_{2*i+1}"]]
            np.testing.assert_array_equal(np.sort(siblings), balanced[half])
        next_split = partition_games(seeds, 0, 3172, True)
        self.assertFalse(np.array_equal(balanced["half_a"], next_split["half_a"]))
        self.assertNotIn("quarter_0", next_split)

    def test_only_actor_gradient_is_scaled_and_raw_diagnostics_are_preserved(self):
        actor, critic, entropy, teacher = [torch.tensor(2., requires_grad=True) for _ in range(4)]
        components = SimpleNamespace(policy_loss=actor)
        def native():
            return components, actor + .5*critic + .016*entropy + teacher
        self.assertIs(scaled_forward(native, 1), native)
        got, loss = scaled_forward(native, .5)()
        self.assertIs(got, components)
        loss.backward()
        for value, expected in zip((actor, critic, entropy, teacher), (.5, .5, .016, 1.)):
            self.assertAlmostEqual(value.grad.item(), expected, places=6)
        with self.assertRaises(ValueError):
            scaled_forward(native, float("nan"))

    def test_first_native_update_reports_the_effective_objective_once(self):
        model = object()
        components = SimpleNamespace(policy_loss=torch.tensor(2.))
        def native(model):
            return components, torch.tensor(6.)
        for coefficient, expected in ((1., 6.), (.5, 5.)):
            seen = []
            forward = scaled_forward(native, coefficient, first_forward=lambda *args: seen.append(args))
            self.assertEqual(forward(model=model)[1].item(), expected)
            self.assertEqual(forward(model)[1].item(), expected)
            self.assertEqual(len(seen), 1)
            owner, raw, original, effective = seen[0]
            self.assertIs(owner, model)
            self.assertIs(raw, components)
            self.assertEqual((original.item(), effective.item()), (6., expected))

    def test_different_heads_can_disagree_when_the_total_dot_product_is_zero(self):
        a = {"overworld.fixed_head.weight": torch.zeros(1), "overworld.value_head.weight": torch.zeros(1)}
        b = {k: torch.ones(1) for k in a}
        c = {"overworld.fixed_head.weight": -torch.ones(1), "overworld.value_head.weight": torch.ones(1)}
        d = compare(a, b, a, c, group_for=group_for)
        self.assertEqual(d["all"]["cosine"], 0)
        self.assertEqual(d["upper_actor_head"]["cosine"], -1)
        self.assertEqual(d["upper_value_head"]["cosine"], 1)

    def test_recorded_forks_cover_disjoint_games_and_reproduce_the_same_update(self):
        log = Path(__file__).resolve().parents[1] / "worklog"
        probe = json.loads((log / "independent-upper-directions-20261121.json").read_bytes())
        a, b = (probe["samples"][key] for key in ("half_a", "half_b"))
        self.assertLess(a["last_seed"], b["first_seed"])
        self.assertEqual(a["games"]+b["games"], 978)
        same = probe["paired"]["half_a vs same_data_repeat"]
        for component in ("gradient", "adam_step"):
            self.assertAlmostEqual(same[component]["all"]["cosine"], 1.)
        scores = json.loads((log / "upper-policy-scale-20261121.json").read_bytes())
        for tag, groups in scores["additive_cosine_contributions"].items():
            self.assertAlmostEqual(sum(g["contribution"] for g in groups.values()),
                                   scores["adam_cosine"][tag]["all"]["cosine"])
        self.assertEqual(native_group("core.overworld.fixed_head.weight"), "upper_actor_head")
        self.assertEqual(native_group("core.combat.complete_head.weight"), "combat_actor_head")
        self.assertEqual(native_group("core.combat.value_head.0.weight"), "combat_value_head")
