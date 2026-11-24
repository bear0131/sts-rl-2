from copy import deepcopy
import unittest

import numpy as np
import torch
from torch import nn

from tools.token_lr_step import adam_rewind, logit_shifts, remaining_returns, round_rewind, set_arm


class TokenLearningRateProbe(unittest.TestCase):
    def test_checkpoint_reconstruction_matches_a_real_split_adam_step(self):
        torch.manual_seed(7091)
        agent = nn.Module()
        agent.teacher = nn.ModuleDict({k: nn.Linear(3, 2) for k in ("layers", "value_head", "policy_head")})
        agent.student = nn.Linear(3, 2)
        adam = torch.optim.Adam(agent.parameters(), lr=1e-4, eps=5e-6)
        for _ in range(5):
            for p in agent.parameters():
                p.grad = torch.randn_like(p) * 1e-5
            adam.step()
        peer = deepcopy(agent)
        peer_adam = torch.optim.Adam(peer.parameters(), lr=1e-4, eps=5e-6)
        peer_adam.load_state_dict(deepcopy(adam.state_dict()))
        # Split after loading so the already accumulated first and second moments follow their parameters.
        value_parameters = list(peer.teacher["value_head"].parameters())
        other = [p for p in peer.parameters() if all(p is not v for v in value_parameters)]
        peer_adam.param_groups[0]["params"] = other
        peer_adam.add_param_group(dict(params=value_parameters, lr=5e-5))
        before = {k: p.detach().clone() for k, p in agent.teacher.named_parameters()}
        for p, q in zip(agent.parameters(), peer.parameters(), strict=True):
            p.grad = torch.randn_like(p) * 1e-5
            q.grad = p.grad.clone()
        adam.step()
        peer_adam.step()
        saved = adam.state_dict()
        rewind = adam_rewind(agent, saved, 6)
        after = {k: p.detach().clone() for k, p in agent.teacher.named_parameters()}
        set_arm(agent.teacher, after, rewind, {"value": 0.5})
        for (k, p), q in zip(agent.teacher.named_parameters(), peer.teacher.parameters(), strict=True):
            torch.testing.assert_close(p, q, atol=torch.finfo(p.dtype).eps, rtol=0)
            if not k.startswith("value_head."):
                self.assertTrue(torch.equal(p, after[k]))
        set_arm(agent.teacher, after, rewind, dict.fromkeys(("blocks", "policy", "value"), 0))
        for k, p in agent.teacher.named_parameters():
            torch.testing.assert_close(p, before[k], atol=torch.finfo(p.dtype).eps, rtol=0)
        changes = [torch.randn_like(p) for p in agent.parameters()]
        flat = nn.utils.parameters_to_vector(changes)
        rewind = round_rewind(agent, flat)
        for (name, _), delta in zip(agent.named_parameters(), changes, strict=True):
            if name.startswith("teacher."):
                self.assertTrue(torch.equal(rewind[name.removeprefix("teacher.")], -delta))
        with self.assertRaisesRegex(ValueError, "size"):
            round_rewind(agent, torch.cat((flat, torch.zeros(1))))
        with self.assertRaisesRegex(ValueError, "last step"):
            adam_rewind(agent, saved, 7)

    def test_only_the_same_natural_episode_supplies_a_remaining_reward(self):
        source = dict(games=[dict(base=dict(backend_seed=i)) for i in (51, 52, 53)], balances=[.2, .1, .3])
        terminal = dict(seed="51", terminated=True, truncated=False, floor=32, act=2)
        following = dict(games=[dict(last_completed_trajectory=t) for t in
                                (terminal, dict(terminal, seed="99"), dict(terminal, seed="53", truncated=True))],
                         recent_slots={0: (0, 32, .26, 2, 0)})
        values = remaining_returns(source, following)
        self.assertEqual(list(values), [0])
        self.assertAlmostEqual(values[0], .06)

    def test_common_logit_change_excludes_illegal_and_forced_choices(self):
        base = np.zeros((2, 3))
        scores = np.array([[2., 2., 99.], [4., 21., 37.]])
        legal = np.array([[True, True, False], [True, False, False]])
        p = np.array([[.75, .25, 0.], [1., 0., 0.]])
        result = logit_shifts(scores, base, p, legal)
        self.assertEqual(result, {"legal": [4., 0.], "policy": [4., 0.]})


if __name__ == "__main__":
    unittest.main()
