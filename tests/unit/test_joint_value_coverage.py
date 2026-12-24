"""Direct calls to forward_logits must be visible to the FP32 observer."""
from pathlib import Path
import sys
import unittest

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "research/joint_prediction"))
try:
    from fp32_guard import ModelCoverage
finally:
    sys.path.pop(0)


class MultiScaleFourierResProj(nn.Module):
    def __init__(self):
        super().__init__()
        for name in ("fc13", "fc2", "lin_path", "fourier_fc1", "fourier_fc2"):
            self.add_module(name, nn.Identity())


class DirectValue(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(3, 5)
        self.fc2 = nn.Linear(5, 2)

    def forward_logits(self, x):
        return self.fc2(torch.nn.functional.silu(self.fc1(x)))


def example():
    model = nn.Module()
    model.numerics = nn.ModuleList(MultiScaleFourierResProj() for _ in range(11))
    model.blocks = nn.ModuleList(nn.ModuleDict({k: nn.Identity() for k in ("qkv", "proj", "w13", "w2")})
                                 for _ in range(8))
    for name in ("pred91_head", "combat_prior_head", "upper_policy_head"):
        model.add_module(name, nn.Identity())
    model.value_head = DirectValue()
    return model


class ValueCoverage(unittest.TestCase):
    def test_value_logits(self):
        model = example()
        observed = ModelCoverage(model)
        xs = torch.ones(3, 3)
        with torch.no_grad():
            model.value_head.forward_logits(xs)
        model.value_head.forward_logits(xs).sum().backward()
        for layer in ("fc1", "fc2"):
            for phase in ("inference", "grad", "backward"):
                self.assertEqual(observed.counts[phase + "/value_head." + layer], 1)
        with self.assertRaisesRegex(RuntimeError, "value_head.fc1"):
            model.value_head.to(torch.bfloat16).forward_logits(xs.bfloat16())
