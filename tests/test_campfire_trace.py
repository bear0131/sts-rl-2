import unittest
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from sts2.learning.campfire_trace import REST, REST_SCREEN, SMITH
from sts2.learning.token_ppo import TokenConfig, update_tokens
from sts2.learning.upper_exploration import conditional_logp


class Teacher(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.matrix = torch.nn.Parameter(torch.tensor([[.3, -.5], [-.4, .8]]))
        self.bias = torch.nn.Parameter(torch.tensor([.2, -.6]))

    def forward(self, obs):
        x = obs["feature"] @ self.matrix + self.bias
        logits = x.new_full(obs["combat_legal"].shape, -torch.inf)
        logits[:, REST], logits[:, SMITH] = x.unbind(1)
        return logits, (x[:, :1] + x[:, 1:]) / 5


class CampfireTraceTest(unittest.TestCase):
    def test_trace_matches_independent_leave_one_out_update_with_optimizer_momentum(self):
        from sts2.learning.muon import Float32Muon
        agent = torch.nn.Module()
        agent.teacher = Teacher()
        agent.student = torch.nn.Linear(2, 1)
        agent.student.pool_piles = False
        adam = torch.optim.Adam([agent.teacher.bias, *agent.student.parameters()], lr=.04)
        muon = Float32Muon([agent.teacher.matrix], lr=.1, momentum=.95, weight_decay=0.,
                           nesterov=True, ns_steps=5, adjust_lr_fn="match_rms_adamw")
        for param in agent.parameters():
            param.grad = torch.full_like(param, .3)
        adam.step()
        muon.step()
        cfg = TokenConfig(slots=3, horizon=1, batch=3, microbatch=2, combat_return="dual-gae",
                          upper_smooth_hot=True, epochs=1, entropy=0., max_grad_norm=.04)
        legal = np.zeros((1, 3, SMITH + 1), bool)
        legal[..., [REST, SMITH]] = True
        obs = dict(feature=np.array([[[1., 2.], [0., -1.], [1., .3]]], np.float32),
                   combat_exit_anchor=np.zeros((1, 3, 2), bool), phase=np.full((1, 3, 1), REST_SCREEN),
                   run_hp=np.array([[[.5, .5, 1.], [.5, .5, 1.], [.3, .5, .6]]]),
                   combat_legal=legal, floor=np.zeros((1, 3, 1)))
        hot = np.array([[True, False, True]])
        actions = np.array([[SMITH, REST, SMITH]])
        with torch.no_grad():
            logits, _ = agent.teacher({k:torch.as_tensor(v[0]) for k,v in obs.items()})
            behavior = conditional_logp(logits, torch.tensor(hot[0])).numpy()[None]
        buf = SimpleNamespace(obs=obs, upper_hot=hot, actions=actions, behavior=behavior,
                              logp=np.take_along_axis(behavior, actions[:,:,None], axis=2)[:,:,0],
                              values=np.array([[-.2, -.2, .9]], np.float32), returns=np.array([[.8, .1, .4]], np.float32),
                              advantages=np.array([[1., .3, -.5]], np.float32))
        def run(traced, omit=False, first_advantage=1.):
            model, a, m = deepcopy((agent, adam, muon))
            report = {} if traced else None
            adv = np.array([0. if omit else first_advantage, .3, -.5], np.float32)
            with patch("sts2.learning.token_ppo.normalize_advantages", return_value=adv), patch(
                "sts2.learning.token_ppo.evaluate_screen",
                side_effect=lambda teacher,o,*args,**kwargs: (*teacher(o), None)
            ):
                update_tokens(model, a, buf, cfg, None, np.random.default_rng(572), muon=m, campfire_trace=report)
            return model, report
        actual, report = run(True)
        plain, _ = run(False)
        omitted, _ = run(False, True)
        for a, b in zip(actual.parameters(), plain.parameters(), strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        self.assertEqual((report["rows"], len(report["events"])), (2, 1))
        event, = report["events"]
        self.assertEqual((event["slot"], event["hot"], event["advantage"]), (0, True, 1.))
        step, = event["updates"]
        self.assertFalse(step["clipped"])
        self.assertAlmostEqual(step["cold_after"], step["control"], places=7)
        one = {k:torch.as_tensor(v[0,:1]) for k,v in obs.items()}
        expected = float(omitted.teacher(one)[0].detach().double().log_softmax(1)[0, SMITH])
        self.assertAlmostEqual(step["without_sample_policy"], expected, places=6)
        self.assertGreater(abs(step["cold_after"] - expected), 1e-5)
        # A positive action whose ratio already exceeds the PPO ceiling has zero actor gradient.
        buf.logp[0,0] -= .5
        _, clipped = run(True)
        item = clipped["events"][0]["updates"][0]
        self.assertTrue(item["clipped"])
        self.assertAlmostEqual(item["cold_after"], item["without_sample_policy"], places=7)
        # The same ratio still gives a corrective gradient to a negative-advantage action.
        _, negative = run(True, first_advantage=-1.)
        item = negative["events"][0]["updates"][0]
        self.assertFalse(item["clipped"])
        self.assertAlmostEqual(item["without_sample_policy"], expected, places=6)
