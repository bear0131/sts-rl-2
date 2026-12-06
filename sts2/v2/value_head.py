"""Unbiased FP32 scalar value head for TeacherV2, SearchNetV2, and WaveWMTHead."""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class ScalarValueHead(nn.Module):
    """Scalar value predictor computed strictly in FP32 for BF16 autocast stability.

    Uses unbiased squared-error loss `0.5 * (v - target)^2` so V(s) converges to
    the exact conditional expectation E[R | s] across both shaped early training
    and pure terminal Heart-win probability after intermediate reward annealing.
    """

    def __init__(self, d_in: int, d_hidden: int, init_value: float = 0.015):
        super().__init__()
        self.norm = nn.RMSNorm(d_in)
        self.fc1 = nn.Linear(d_in, d_hidden)
        self.fc2 = nn.Linear(d_hidden, 1)
        # Small non-zero weight init so critic gradients flow into the trunk from step 1.
        nn.init.normal_(self.fc2.weight, std=0.02)
        nn.init.constant_(self.fc2.bias, float(init_value))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            h = self.norm(x.float())
            h = F.silu(self.fc1(h))
            return self.fc2(h).squeeze(-1)

    def loss(self, v_pred: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=v_pred.device.type, enabled=False):
            diff = v_pred.float() - targets.float()
            return 0.5 * (diff * diff)
