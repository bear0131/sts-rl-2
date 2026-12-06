"""Non-negative FP32 scalar value head for TeacherV2, SearchNetV2, and WaveWMTHead."""

from __future__ import annotations

import math
import torch
from torch import nn
import torch.nn.functional as F


class ScalarValueHead(nn.Module):
    """Strictly non-negative FP32 scalar value predictor (softplus + scaled MSE).

    All Slay the Spire returns are strictly non-negative (R >= 0), both with
    early shaping and after annealing to pure terminal Heart-win probability.
    Enforcing V(s) = softplus(raw, beta=20) >= 0 guarantees that terminal deaths
    (R = 0) never yield positive TD error (0 - V(s) > 0), eliminating the
    End-Turn suicide attractor under lambda < 1 while remaining linear for V >= 0.2
    with zero upper saturation.
    """

    def __init__(
        self,
        d_in: int,
        d_hidden: int,
        init_value: float = 0.015,
        softplus_beta: float = 20.0,
    ):
        super().__init__()
        self.softplus_beta = float(softplus_beta)
        self.norm = nn.RMSNorm(d_in)
        self.fc1 = nn.Linear(d_in, d_hidden)
        self.fc2 = nn.Linear(d_hidden, 1)
        # Small non-zero weight init so critic gradients flow into the trunk from step 1.
        nn.init.normal_(self.fc2.weight, std=0.02)
        v0 = max(1e-4, float(init_value))
        bv = self.softplus_beta * v0
        inv_sp = (
            (bv + math.log(-math.expm1(-bv))) / self.softplus_beta
            if bv > 20.0
            else math.log(math.expm1(bv)) / self.softplus_beta
        )
        nn.init.constant_(self.fc2.bias, inv_sp)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            h = self.norm(x.float())
            h = F.silu(self.fc1(h))
            raw = self.fc2(h).squeeze(-1)
            return F.softplus(raw, beta=self.softplus_beta)

    def loss(
        self,
        v_pred: torch.Tensor,
        targets: torch.Tensor,
        scale: float = 1.0,
        ref_scale: float | None = None,
    ) -> torch.Tensor:
        """Unbiased MSE with optional gradient-scale invariance.

        When ``ref_scale`` is provided, returns ``0.5 * (v - y)^2 / (scale * ref_scale)``,
        whose gradient ``(v - y) / (scale * ref_scale)`` stays O(1 / ref_scale) regardless
        of return std ``scale`` across Acts 1-4 and intermediate reward annealing.
        """
        with torch.amp.autocast(device_type=v_pred.device.type, enabled=False):
            s = max(1e-4, float(scale))
            s_ref = s if ref_scale is None else max(1e-4, float(ref_scale))
            diff = v_pred.float() - targets.float()
            return (0.5 / (s * s_ref)) * (diff * diff)
