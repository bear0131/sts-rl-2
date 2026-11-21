import importlib.util
import unittest
from types import SimpleNamespace


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch")
class PrivateCombatTraining(unittest.TestCase):
    def test_frozen_tied_parameters_and_momentum_are_excluded_before_clipping(self):
        import torch
        from tools.train_private_combat import combat_optimizer_step, combat_parameters, fingerprints

        torch.manual_seed(4)
        core = torch.nn.Module()
        core.context = torch.nn.Linear(2, 2)
        core.combat = torch.nn.Linear(2, 2)
        core.anchor = torch.nn.Linear(2, 1)
        core.combat.weight = core.context.weight
        # These weights are registered under combat but consumed by the anchor.
        core.combat.summaries = torch.nn.Module()
        core.combat.summaries.relic_identity = torch.nn.Embedding(3, 2)
        core.combat.summaries.relic_counter = torch.nn.Embedding(3, 2)
        policy = torch.nn.Module()
        policy.core = core
        adam = torch.optim.Adam(policy.parameters(), lr=.01)
        for p in policy.parameters():
            p.grad = torch.ones_like(p)
        adam.step()
        private, frozen = combat_parameters(policy)
        self.assertEqual([id(p) for p in private], [id(core.combat.bias)])
        before = fingerprints(policy, private)
        states = {id(p): {k: t.clone() for k, t in adam.state[p].items()} for p in frozen}
        for p in frozen:
            p.grad = torch.full_like(p, 1e6)
        core.combat.bias.grad = torch.ones_like(core.combat.bias)

        def native(model):
            norm = torch.nn.utils.clip_grad_norm_(model.policy.parameters(), 1.)
            adam.step()
            return float(norm)

        self.assertAlmostEqual(combat_optimizer_step(SimpleNamespace(policy=policy), frozen, native), 2**.5, places=5)
        after = fingerprints(policy, private)
        self.assertEqual(before["frozen"], after["frozen"])
        self.assertNotEqual(before["combat"], after["combat"])
        for p in frozen:
            for k, tensor in adam.state[p].items():
                self.assertTrue(torch.equal(states[id(p)][k], tensor))
        with torch.no_grad():
            core.anchor.bias.add_(1.)
        self.assertNotEqual(after["frozen"], fingerprints(policy, private)["frozen"])

    def test_same_observations_check_upper_and_anchor_independently_of_combat_learning(self):
        from contextlib import nullcontext
        import sys
        from unittest.mock import patch
        import numpy as np
        import torch
        from tools.train_private_combat import probe_predictions

        core = torch.nn.Module()
        core._context_cache = "collection-cache"
        core._actor_context = "collection-context"
        core.combat_bias = 0.
        core.anchor_bias = 0.

        def forward(obs):
            phase = obs["phase"].flatten()
            anchor = obs["combat_exit_anchor"].flatten()
            movement = (phase == 1) * ~anchor * core.combat_bias
            return torch.stack((movement, -movement), dim=1), movement + anchor * core.anchor_bias

        core.eager_actor_critic = forward
        policy = torch.nn.Module()
        policy.core = core
        policy.set_training_mode = policy.train
        observations = dict(phase=torch.tensor([[0], [1], [1]]),
                            combat_exit_anchor=torch.tensor([[False], [False], [True]]),
                            _search_valid=torch.tensor([False, True, False]),
                            _search_target=torch.tensor([[.5, .5]]).log().repeat(3, 1))

        def get(indices):
            return SimpleNamespace(observations={key: v[indices] for key, v in observations.items()},
                                   action_masks=torch.ones(len(indices), 2, dtype=torch.bool),
                                   returns=torch.zeros(len(indices)))

        def kl(logits, target, legal, *, objective):
            logp = logits.masked_fill(~legal, -torch.inf).log_softmax(-1)
            return (logp.exp() * (logp-target)).sum(-1)

        model = SimpleNamespace(policy=policy, rollout_buffer=SimpleNamespace(_get_samples=get),
                                autocast_context=nullcontext, deck_search_config={"objective": "prior-advantage-kl-v1"})
        with patch.dict(sys.modules, {"rl.algorithms.search_auxiliary": SimpleNamespace(search_kl=kl)}):
            before = probe_predictions(model, np.arange(3), 1)
            core.combat_bias = 1.
            after = probe_predictions(model, np.arange(3), 1)
            self.assertEqual(before["counts"], dict(upper=1, anchor=1, combat=1, teacher=1))
            self.assertEqual(before["upper_fingerprint"], after["upper_fingerprint"])
            self.assertEqual(before["anchor_fingerprint"], after["anchor_fingerprint"])
            self.assertGreater(after["combat_search_kl_sum"], before["combat_search_kl_sum"])
            core.anchor_bias = .5
            self.assertNotEqual(after["anchor_fingerprint"], probe_predictions(model, np.arange(3), 1)["anchor_fingerprint"])
        self.assertTrue(policy.training)
        self.assertEqual((core._context_cache, core._actor_context), ("collection-cache", "collection-context"))
