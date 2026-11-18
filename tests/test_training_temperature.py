import unittest
from types import SimpleNamespace

import numpy as np
import torch

from sts2.decision.temperature import training_temperature, upper_policy_logits
from sts2.game.vocab import PHASE_VOCAB_INDEX
from sts2.learning.objective import loss, masked_categorical_statistics
from sts2.search.randoms import GameRandomStreams


class TrainingTemperature(unittest.TestCase):
    def test_rollout_records_the_probability_returned_by_the_actor(self):
        from sts2.learning.collect import collect

        obs = {"phase": np.array([PHASE_VOCAB_INDEX["map"]])}
        legal = np.array([True, False, True])
        game = SimpleNamespace(env=SimpleNamespace(action_space=SimpleNamespace(n=3), action_masks=lambda: legal),
                               step=lambda action: (obs, 0.0, False, False, {}))

        class Service:
            def begin_call(self, kind, payload):
                self.payload = payload
                return 1

            def take_reply(self, token):
                observations, masks, *values = self.payload
                t = values[0] if values else 1.0
                scaled = upper_policy_logits(torch.tensor([[1., 80., 2.]]), observations["phase"],
                                             torch.as_tensor(masks), t)
                policy = torch.distributions.Categorical(logits=scaled.masked_fill(~torch.as_tensor(masks), -1e8))
                return True, dict(probabilities=policy.probs.numpy(), logprobs=policy.logits.numpy(), values=[0.])

            def receive(self, timeout):
                return {}

        for t in (0.5, 1.0):
            service = Service()
            rollout, _ = collect(service, [game], [obs], [True], GameRandomStreams(3, 81, 1), 1,
                                 config={}, report=None, deadline=float("inf"), bootstrap=None, upper_temperature=t)
            self.assertEqual(len(service.payload), 2 if t == 1.0 else 3)
            expected = torch.tensor([1., -torch.inf, 2.]).div(t).log_softmax(0)
            self.assertAlmostEqual(rollout.logp[0,0], expected[rollout.actions[0,0]].item(), places=6)

    def test_resume_override_and_legacy_default(self):
        self.assertEqual(training_temperature({}, None), 1.0)
        model = {"training_upper_temperature": 0.5}
        self.assertEqual(training_temperature(model, None), 0.5)
        self.assertEqual(training_temperature(model, 1.0), 1.0)
        for invalid in (0, -1, float("nan"), float("inf")):
            with self.assertRaisesRegex(ValueError, "temperature"):
                training_temperature(model, invalid)

    def test_behavior_logp_entropy_and_ppo_gradient_match_the_masked_policy(self):
        phases = torch.tensor([PHASE_VOCAB_INDEX[k] for k in ("map", "combat_reward", "combat", "combat")])[:, None]
        logits = torch.tensor([[1., 80., 2.]] * 4, requires_grad=True)
        legal = torch.tensor([[True, False, True]] * 4)
        actions = torch.tensor([0, 2, 2, 0])
        self.assertIs(upper_policy_logits(logits, phases, legal, 1.0), logits)
        scaled = upper_policy_logits(logits, phases, legal, 0.5)
        torch.testing.assert_close(scaled[2:], logits[2:], atol=0, rtol=0)
        # This follows the search worker's two categorical normalizations.
        network = torch.distributions.Categorical(logits=scaled)
        behavior = torch.distributions.Categorical(logits=network.logits.masked_fill(~legal, -1e8))
        saved = behavior.log_prob(actions).detach()
        logp, entropy, _ = masked_categorical_statistics(scaled, actions, legal)
        torch.testing.assert_close((logp - saved).exp(), torch.ones(4))
        torch.testing.assert_close(entropy, behavior.entropy())
        expected = torch.distributions.Categorical(
            logits=(logits / torch.tensor([[0.5], [0.5], [1.], [1.]])).masked_fill(~legal, -1e8)
        )
        torch.testing.assert_close(behavior.probs, expected.probs)
        self.assertEqual(behavior.probs[:, 1].sum().item(), 0)

        class Core:
            def actor_critic(self, obs):
                return logits, torch.zeros(4)

        searched = torch.tensor([False, False, False, True])
        advantage = torch.tensor([0.3, -0.7, 0.9, 0.1])
        teacher = torch.zeros_like(logits)
        actual = loss(Core(), {"phase": phases}, legal, actions, saved, advantage, torch.zeros(4),
                      searched, teacher, upper_temperature=0.5, clip=0.2, value_coef=0,
                      entropy_coef=0.01, search_coef=1, teacher_scale=1)
        ratio = (expected.log_prob(actions) - saved).exp()
        reference = (-(advantage*ratio)[:3].sum() - 0.01*expected.entropy()[:3].sum()
                     + (expected.probs[3]*expected.logits[3]).sum()) / 4
        torch.testing.assert_close(actual, reference)
        torch.testing.assert_close(torch.autograd.grad(actual, logits)[0],
                                   torch.autograd.grad(reference, logits)[0])
