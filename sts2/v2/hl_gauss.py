"""HL-Gauss distributional value head (Farebrother et al., ICML 2024)."""

from __future__ import annotations

import math
import torch
from torch import nn
import torch.nn.functional as F


class HLGaussHead(nn.Module):
    """Categorical value distribution with Gaussian histogram smoothing.

    Always computes expectations, variances, and cross-entropy losses in FP32
    for numerical stability under BF16 autocast.
    """

    def __init__(
        self,
        d_in: int,
        d_hidden: int,
        n_bins: int = 64,
        v_min: float = -0.05,
        v_max: float = 2.05,
        sigma_ratio: float = 0.75,
    ):
        super().__init__()
        self.n_bins = int(n_bins)
        self.v_min = float(v_min)
        self.v_max = float(v_max)
        bin_width = (self.v_max - self.v_min) / self.n_bins
        self.sigma = float(sigma_ratio) * bin_width

        edges = torch.linspace(self.v_min, self.v_max, self.n_bins + 1, dtype=torch.float32)
        centers = 0.5 * (edges[:-1] + edges[1:])
        self.register_buffer("edges", edges, persistent=False)
        self.register_buffer("centers", centers, persistent=False)

        self.norm = nn.RMSNorm(d_in)
        self.fc1 = nn.Linear(d_in, d_hidden)
        self.fc2 = nn.Linear(d_hidden, self.n_bins)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            h = self.norm(x.float())
            h = F.silu(self.fc1(h))
            return self.fc2(h)

    def expectation_and_std(self, logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.amp.autocast(device_type=logits.device.type, enabled=False):
            probs = F.softmax(logits.float(), dim=-1)
            c = self.centers.to(device=logits.device, dtype=torch.float32)
            mean = (probs * c).sum(dim=-1)
            mean_sq = (probs * (c * c)).sum(dim=-1)
            std = (mean_sq - mean * mean).clamp_min(1e-8).sqrt()
            return mean, std

    def target_probs(self, targets: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=targets.device.type, enabled=False):
            y = targets.float().clamp(self.v_min, self.v_max).unsqueeze(-1)
            edges = self.edges.to(device=targets.device, dtype=torch.float32)
            inv_denom = 1.0 / (math.sqrt(2.0) * self.sigma)
            cdf = 0.5 * (1.0 + torch.erf((edges - y) * inv_denom))
            probs = (cdf[..., 1:] - cdf[..., :-1]).clamp_min(0.0)
            z = probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            return probs / z

    def loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=logits.device.type, enabled=False):
            p = self.target_probs(targets)
            log_q = F.log_softmax(logits.float(), dim=-1)
            return -(p * log_q).sum(dim=-1)

    def kl_to_teacher(self, student_logits: torch.Tensor, teacher_logits: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=student_logits.device.type, enabled=False):
            p = F.softmax(teacher_logits.detach().float(), dim=-1)
            log_p = F.log_softmax(teacher_logits.detach().float(), dim=-1)
            log_q = F.log_softmax(student_logits.float(), dim=-1)
            return (p * (log_p - log_q)).sum(dim=-1)
