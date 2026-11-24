import copy
import unittest

import torch
from torch import nn

from sts2.learning.loss_gradients import LossGradients


class LossAttribution(unittest.TestCase):
    def test_microbatches_match_full_gradient_and_leave_real_adam_step_unchanged(self):
        torch.manual_seed(21)
        net = nn.Module()
        net.layers = nn.Linear(3, 4)
        net.policy_head = nn.Linear(4, 2)
        net.value_head = nn.Linear(4, 1)
        baseline = copy.deepcopy(net)
        x = torch.randn(8, 3)
        y = torch.linspace(-.2, .4, 8)

        def terms(model, part):
            h = model.layers(x[part]).tanh()
            logp = model.policy_head(h).log_softmax(-1)
            actor = -(logp[:, 1] * y[part]).sum() / len(x)
            value = .5 * (model.value_head(h).flatten() - y[part]).square().sum() / len(x)
            ent = (logp.exp() * logp).sum() / len(x)
            return actor, value, .016 * ent

        actor, value, _ = terms(baseline, slice(None))
        shared = list(baseline.layers.parameters())
        gp, gv = (torch.cat([g.flatten() for g in torch.autograd.grad(term, shared, retain_graph=True)])
                  for term in (actor, value))
        report = None
        for model in (net, baseline):
            optimizer = torch.optim.Adam(model.parameters(), lr=5e-5, eps=5e-6)
            audit = LossGradients(model) if model is net else None
            before = torch.cat([p.detach().flatten() for p in model.layers.parameters()])
            for part in (slice(4), slice(4, None)):
                a, v, ent = terms(model, part)
                if audit:
                    audit.accumulate(a, v)
                    audit.accumulate(torch.zeros(()), v * 0)
                (a + v + ent).backward()
            norm = nn.utils.clip_grad_norm_(model.parameters(), .01)
            optimizer.step()
            if audit:
                report = audit.after_adam(optimizer, None, min(1., .01 / (float(norm) + 1e-6)))
                after = torch.cat([p.detach().flatten() for p in model.layers.parameters()])
                self.assertAlmostEqual(report["layers"]["adam_step_l2"], float((after - before).norm()), places=7)
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(net.parameters(), baseline.parameters())))
        self.assertAlmostEqual(report["layers"]["policy_l2"], float(gp.norm()), places=7)
        self.assertAlmostEqual(report["layers"]["value_l2"], float(gv.norm()), places=7)
        self.assertAlmostEqual(report["layers"]["cosine"], float(nn.functional.cosine_similarity(gp, gv, dim=0)), places=6)
        self.assertEqual(report["value_head"]["policy_l2"], 0.)
        self.assertEqual(report["policy_head"]["value_l2"], 0.)
        self.assertAlmostEqual(report["value_head"]["value_step_projection"], 1., places=5)
