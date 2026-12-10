"""HL-Gauss distributional value head (Farebrother et al., ICML 2024)."""

from __future__ import annotations

import math
import torch
from torch import nn
import torch.nn.functional as F


def _symlog(y: torch.Tensor, scale: float) -> torch.Tensor:
    if scale <= 0.0:
        return y
    return torch.sign(y) * torch.log1p(y.abs() / scale)


def _symexp(g: torch.Tensor, scale: float) -> torch.Tensor:
    if scale <= 0.0:
        return g
    return torch.sign(g) * scale * torch.expm1(g.abs())


class HLGaussHead(nn.Module):
    """Categorical value distribution with Gaussian histogram smoothing on a
    symlog-warped support (high resolution in Act 1 early returns, full coverage
    through Act 4 Heart wins, and seamless compatibility with intermediate reward
    annealing toward [0, 1] terminal Heart-win probability).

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
        symlog_scale: float = 0.20,
        init_value: float = 0.015,
    ):
        super().__init__()
        self.n_bins = int(n_bins)
        self.v_min = float(v_min)
        self.v_max = float(v_max)
        self.sigma_ratio = float(sigma_ratio)
        self.symlog_scale = float(symlog_scale)

        g_min = float(_symlog(torch.tensor(self.v_min, dtype=torch.float32), self.symlog_scale))
        g_max = float(_symlog(torch.tensor(self.v_max, dtype=torch.float32), self.symlog_scale))
        self.g_min = g_min
        self.g_max = g_max
        bin_width = (g_max - g_min) / self.n_bins
        self.sigma = float(sigma_ratio) * bin_width

        g_edges = torch.linspace(g_min, g_max, self.n_bins + 1, dtype=torch.float32)
        g_centers = 0.5 * (g_edges[:-1] + g_edges[1:])
        raw_centers = _symexp(g_centers, self.symlog_scale)
        self.register_buffer("g_edges", g_edges, persistent=False)
        self.register_buffer("centers", raw_centers, persistent=False)

        self.norm = nn.RMSNorm(d_in)
        self.fc1 = nn.Linear(d_in, d_hidden)
        self.fc2 = nn.Linear(d_hidden, self.n_bins)
        # Small non-zero weight init so critic gradients flow into the trunk from step 1.
        nn.init.normal_(self.fc2.weight, std=0.02)
        self.reset_prior_bias(init_value)

    def reset_prior_bias(self, init_value: float, uniform_tail: float = 1e-4) -> None:
        """Initialize output bias to a calibrated Gaussian prior around `init_value`.

        Uses a small total uniform tail (`1e-4`) without per-bin clamping so symlog supports
        with wide upper tails (e.g. `static_heart25` `128:-0.002:1.2:0.01:0.75`) decode near
        `init_value` instead of pulling initial E[V] up by an order of magnitude.
        """
        clamped = float(min(max(float(init_value), self.v_min), self.v_max))
        tail = float(uniform_tail)
        if not math.isfinite(tail) or not (0.0 < tail < 1.0):
            raise ValueError(f"uniform_tail must be in (0, 1), got {uniform_tail!r}")
        with torch.no_grad():
            p0 = self.target_probs(torch.tensor([clamped], dtype=torch.float32, device=self.fc2.bias.device))[0]
            init_p = (1.0 - tail) * p0 + tail / self.n_bins
            self.fc2.bias.copy_(init_p.log())

    @property
    def schema_id(self) -> str:
        return f"hl_gauss:{self.n_bins}:{self.v_min}:{self.v_max}:{self.symlog_scale}:{self.sigma_ratio}"

    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            h = self.norm(x.float())
            h = F.silu(self.fc1(h))
            return self.fc2(h)

    def expectation_std_and_probs(self, logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.amp.autocast(device_type=logits.device.type, enabled=False):
            probs = F.softmax(logits.float(), dim=-1)
            c = self.centers.to(device=logits.device, dtype=torch.float32)
            raw_mean = (probs * c).sum(dim=-1)
            mean_sq = (probs * (c * c)).sum(dim=-1)
            std = (mean_sq - raw_mean * raw_mean).clamp_min(1e-8).sqrt()
            # All STS returns are strictly non-negative; clamping decoded expectation to >= 0
            # prevents negative V(s) from turning zero-reward terminal death into positive advantage
            # while keeping the [-0.05, 2.05] cross-entropy support symmetric around 0.0.
            return raw_mean.clamp_min(0.0), std, probs

    def expectation_and_std(self, logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean, std, _ = self.expectation_std_and_probs(logits)
        return mean, std

    def target_probs(self, targets: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=targets.device.type, enabled=False):
            y = targets.float().clamp(self.v_min, self.v_max)
            g = _symlog(y, self.symlog_scale).clamp(self.g_min, self.g_max).unsqueeze(-1)
            edges = self.g_edges.to(device=targets.device, dtype=torch.float32)
            inv_denom = 1.0 / (math.sqrt(2.0) * self.sigma)
            cdf = 0.5 * (1.0 + torch.erf((edges - g) * inv_denom))
            probs = (cdf[..., 1:] - cdf[..., :-1]).clamp_min(0.0)
            z = probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            return probs / z

    def loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=logits.device.type, enabled=False):
            p = self.target_probs(targets)
            log_q = F.log_softmax(logits.float(), dim=-1)
            return -(p * log_q).sum(dim=-1)

    def loss_probs(self, logits: torch.Tensor, target_probs: torch.Tensor) -> torch.Tensor:
        """Cross-entropy loss against pre-computed distributional bin targets [..., n_bins]."""
        with torch.amp.autocast(device_type=logits.device.type, enabled=False):
            p = target_probs.float()
            log_q = F.log_softmax(logits.float(), dim=-1)
            return -(p * log_q).sum(dim=-1)

    def kl_to_teacher(self, student_logits: torch.Tensor, teacher_logits: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=student_logits.device.type, enabled=False):
            p = F.softmax(teacher_logits.detach().float(), dim=-1)
            log_p = F.log_softmax(teacher_logits.detach().float(), dim=-1)
            log_q = F.log_softmax(student_logits.float(), dim=-1)
            return (p * (log_p - log_q)).sum(dim=-1)
