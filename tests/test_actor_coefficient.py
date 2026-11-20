from types import SimpleNamespace
import json
from pathlib import Path
import unittest

import torch

from tools.measure_upper_directions import group_for
from tools.compare_rng_forks import native_group
from tools.scale_ppo_actor import scaled_forward
from tools.weight_directions import compare


class ActorCoefficient(unittest.TestCase):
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
