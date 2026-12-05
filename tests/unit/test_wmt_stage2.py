"""Unit tests for Stage 2 unified TeacherV2 + Wave-WMT v2.4 trainer primitives."""

from __future__ import annotations

import math

import numpy as np
import torch

from sts2.v2.model import PrefixCache
from sts2.v2.wmt_stage2 import (
    PureFloat32Muon,
    TeacherPrefixBank,
    _bounded_is_ppo_loss,
    _universal_log_floor_loss,
    compute_whole_game_gae,
)


def test_pure_float32_muon_wide_tall_direction_and_momentum() -> None:
    for shape in ((64, 128), (128, 64)):
        torch.manual_seed(42)
        w = torch.nn.Parameter(torch.randn(*shape, dtype=torch.float32))
        w0 = w.detach().clone()
        opt = PureFloat32Muon([w], lr=1e-3, momentum=0.95, nesterov=True, weight_decay=1e-4, ns_steps=5)
        g1 = torch.randn_like(w)
        w.grad = g1.clone()
        opt.step()

        assert torch.isfinite(w).all()
        delta1 = w0 - w.detach()
        # Orthogonalized update must descend along g1
        assert float((delta1 * g1).sum().item()) > 0.0
        expected_scale = 1e-3 * 0.2 * math.sqrt(float(max(shape))) * math.sqrt(float(min(shape)))
        assert 0.5 * expected_scale < float(delta1.norm().item()) < 2.0 * expected_scale

        buf_after_1 = opt.state[w]["momentum_buffer"].clone()
        w1 = w.detach().clone()
        w.grad = torch.zeros_like(w)
        opt.step()
        # Momentum persists on step 2 even with zero new gradient
        delta2 = w1 - w.detach()
        assert float(delta2.norm().item()) > 0.5 * expected_scale
        assert float((opt.state[w]["momentum_buffer"] - 0.95 * buf_after_1).abs().max().item()) < 1e-6


def test_prefix_bank_gather_preserves_tokens_after_interior_padding() -> None:
    """Regression for Codex Critical #1: TeacherV2 prefix concatenates padded [deck | relic | map]."""
    bank = TeacherPrefixBank(num_envs=2, device=torch.device("cpu"))
    # Slot 0 has short deck (2 cards + 3 pad) followed by 2 valid map tokens at positions 5..6 (sum=4, true_len=7)
    # Slot 1 has full 7 valid tokens (sum=7, true_len=7)
    s_valid = torch.tensor(
        [
            [True, True, False, False, False, True, True],
            [True, True, True, True, True, True, True],
        ],
        dtype=torch.bool,
    )
    t_hidden = torch.arange(2 * 7 * 4, dtype=torch.float32).reshape(2, 7, 4)
    k0 = torch.randn(2, 2, 7, 2)
    v0 = torch.randn(2, 2, 7, 2)
    cache = PrefixCache(s_hidden=t_hidden, k_layers=[k0], v_layers=[v0], s_valid=s_valid)
    bank._ensure_capacity(7, cache)

    idx = torch.tensor([0, 1], dtype=torch.long)
    bank.t_hidden[idx, :7] = t_hidden
    bank.s_valid[idx, :7] = s_valid
    bank.t_kv[idx, :, :, :7] = torch.stack([k0, v0], dim=1)
    pos_idx = torch.arange(1, 8, dtype=torch.int32)
    bank.slot_s_len[:] = (s_valid.to(torch.int32) * pos_idx.unsqueeze(0)).amax(dim=1).numpy()

    # Gathering ONLY slot 0 must still keep length 7 (NOT 4!), preserving trailing valid map tokens
    gathered = bank.gather_teacher(np.array([0], dtype=np.int32))
    assert gathered.s_valid.shape == (1, 7)
    assert torch.equal(gathered.s_valid[0], s_valid[0])
    assert torch.equal(gathered.s_hidden[0], t_hidden[0])
    assert torch.equal(gathered.k_layers[0][0], k0[0])


def test_whole_game_gae_neutralizes_truncations_without_zero_death_target() -> None:
    # 3 steps, 2 envs:
    # Env 0: step 1 is a truncation (time limit) -> adv[1]=0, ret[1]=val[1], step 0 sees zero continuation across reset
    # Env 1: step 1 is a natural terminal -> adv[1]=rew[1]-val[1], ret[1]=rew[1]
    rew = np.array([[0.1, 0.1], [0.2, 0.2], [0.5, 0.5]], dtype=np.float32)
    val = np.array([[0.4, 0.4], [0.8, 0.8], [0.3, 0.3]], dtype=np.float32)
    v_next = np.array([0.6, 0.6], dtype=np.float32)
    term = np.array([[False, False], [False, True], [False, False]], dtype=bool)
    trunc = np.array([[False, False], [True, False], [False, False]], dtype=bool)

    g_real, adv = compute_whole_game_gae(rew, val, v_next, term, trunc, gae_lam=0.985)
    # Env 0 step 1 truncated: strictly neutral
    assert adv[1, 0] == 0.0
    assert abs(g_real[1, 0] - 0.8) < 1e-6
    # Env 0 step 0 bootstraps into val[1]=0.8 with zero post-truncation GAE bleed
    assert abs(adv[0, 0] - (0.1 + 0.8 - 0.4)) < 1e-6
    # Env 1 step 1 natural terminal: zero bootstrap
    assert abs(adv[1, 1] - (0.2 - 0.8)) < 1e-6
    assert abs(g_real[1, 1] - 0.2) < 1e-6


def test_universal_log_floor_loss_masks_single_legal_and_penalizes_collapsed_action() -> None:
    lmask = torch.tensor(
        [
            [True, False, False, False],
            [True, True, True, True],
            [True, True, True, True],
        ],
        dtype=torch.bool,
    )
    probs = torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.25, 0.25, 0.25, 0.25],
            [0.99997, 0.00001, 0.00001, 0.00001],
        ],
        dtype=torch.float32,
    )
    logp = torch.log(probs.clamp_min(1e-12))
    loss = _universal_log_floor_loss(logp, lmask, eps=0.02, weight=0.002)
    assert float(loss[0].item()) == 0.0
    assert float(loss[1].item()) == 0.0
    assert float(loss[2].item()) > 0.0


def test_bounded_is_ppo_caps_off_policy_negative_advantage() -> None:
    # Off-policy ratio = exp(log(0.5) - log(0.02)) = 25.0 with adv = -1.0 must be capped at is_ratio_cap=2.0
    new_lp = torch.tensor([math.log(0.5), math.log(0.5), math.log(0.1)], dtype=torch.float32)
    beh_lp = torch.tensor([math.log(0.02), math.log(0.5), math.log(0.8)], dtype=torch.float32)
    adv = torch.tensor([-1.0, 1.0, 1.0], dtype=torch.float32)
    loss, ratio = _bounded_is_ppo_loss(new_lp, beh_lp, adv, clip_eps=0.2, is_ratio_cap=2.0)
    assert abs(float(ratio[0].item()) - 25.0) < 1e-4
    # Capped loss = -min(2.0 * -1.0, 1.2 * -1.0) = +2.0 (NOT +25.0!)
    assert abs(float(loss[0].item()) - 2.0) < 1e-5
    # On-policy sample (ratio=1.0, adv=1.0) -> -1.0
    assert abs(float(loss[1].item()) - (-1.0)) < 1e-5
    # Under-weighted positive sample (ratio=0.125, adv=1.0) -> -0.125
    assert abs(float(loss[2].item()) - (-0.125)) < 1e-5
