"""Unit tests for sts2.v2.conseq_head (Experiment D2: DetachedConseqPredictor + ConseqActorCriticResidual)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from sts2.v2.conseq_head import (
    CONSEQ_SUMMARY_DIM,
    PUB_ENEMY_FLT_DIM,
    PUB_HAND_FLT_DIM,
    PUB_HP_CUR_DIM,
    PUB_PLAYER_FLT_DIM,
    PUB_RAW_DIM,
    ConseqActorCriticResidual,
    DetachedConseqPredictor,
    apply_conseq_residual_to_combat_out,
    extract_public_action_raw_features_torch,
)


class _DummyValueHead(nn.Module):
    def __init__(self, n_bins: int = 128):
        super().__init__()
        self.register_buffer("centers", torch.linspace(-0.2, 9.4, n_bins))

    def expectation_std_and_probs(self, logits: torch.Tensor):
        probs = F.softmax(logits.float(), dim=-1)
        mean = (probs * self.centers).sum(dim=-1)
        var = (probs * (self.centers - mean.unsqueeze(-1)) ** 2).sum(dim=-1)
        return mean, var.clamp_min(0.0).sqrt(), probs


class _DummyTeacher(nn.Module):
    def __init__(self, n_bins: int = 128):
        super().__init__()
        self.value_head = _DummyValueHead(n_bins)


def _make_synthetic_batch(B: int = 4, K: int = 6, H: int = 5, E: int = 3, D: int = 384, seed: int = 42):
    g = torch.Generator().manual_seed(seed)
    n_legal = torch.tensor([min(K, 4), min(K, 2), min(K, 5), min(K, 1)][:B], dtype=torch.int32)
    a_valid = torch.arange(K).unsqueeze(0) < n_legal.unsqueeze(-1)
    legal_verb = torch.zeros((B, K), dtype=torch.int8)
    legal_src = torch.full((B, K), -1, dtype=torch.int16)
    legal_tgt = torch.full((B, K), -1, dtype=torch.int8)
    for b in range(B):
        for k in range(int(n_legal[b])):
            v = k % 5  # 0=END_TURN, 1=PLAY_U, 2=PLAY_T, 3=POT_U, 4=POT_T
            legal_verb[b, k] = v
            if v in (1, 2):
                legal_src[b, k] = k % max(1, H)
            if v in (2, 4):
                legal_tgt[b, k] = k % max(1, E)

    obs_t = {
        "n_legal": n_legal,
        "legal_verb": legal_verb,
        "legal_src": legal_src,
        "legal_tgt": legal_tgt,
        "legal_act_flt": torch.randn((B, K, 6), generator=g),
        "hp_cur_flt": torch.rand((B, PUB_HP_CUR_DIM), generator=g),
        "player_flt": torch.randn((B, PUB_PLAYER_FLT_DIM), generator=g),
        "hand_flt": torch.randn((B, H, PUB_HAND_FLT_DIM), generator=g),
        "enemy_flt": torch.randn((B, E, PUB_ENEMY_FLT_DIM), generator=g),
        "n_enemies": torch.full((B,), E, dtype=torch.int32),
    }
    h_l4 = torch.randn((B, K, D), generator=g)
    h_l8 = torch.randn((B, K, D), generator=g)
    prior_logits = torch.randn((B, K), generator=g).masked_fill(~a_valid, -1e9)
    value_logits = torch.randn((B, 128), generator=g)
    teacher = _DummyTeacher(128)
    v_pred, v_std, v_probs = teacher.value_head.expectation_std_and_probs(value_logits)
    out = {
        "prior_logits": prior_logits.clone(),
        "value_logits": value_logits.clone(),
        "value": v_pred.clone(),
        "value_probs": v_probs.clone(),
        "value_std": v_std.clone(),
        "legal_mask": a_valid,
        "transition_hidden": h_l4,
        "action_hidden": h_l8,
    }
    return teacher, obs_t, out


def test_step0_bit_exact_identity_and_rng_preservation():
    torch.manual_seed(12345)
    rng_before = torch.get_rng_state()
    pred = DetachedConseqPredictor(d_model=64, hidden=64, depth=2)
    ac_res = ConseqActorCriticResidual(d_model=64, hidden=32, n_v_bins=128)
    rng_after = torch.get_rng_state()
    assert torch.equal(rng_before, rng_after), "Private init RNG must preserve global CPU RNG"

    teacher, obs_t, out = _make_synthetic_batch(D=64)
    orig_prior = out["prior_logits"].clone()
    orig_vlogits = out["value_logits"].clone()
    orig_val = out["value"].clone()
    orig_vprobs = out["value_probs"].clone()
    orig_vstd = out["value_std"].clone()

    info = apply_conseq_residual_to_combat_out(teacher, pred, ac_res, out, obs_t, use_bf16=False)
    assert torch.equal(out["prior_logits"], orig_prior)
    assert torch.equal(out["value_logits"], orig_vlogits)
    assert torch.equal(out["value"], orig_val)
    assert torch.equal(out["value_probs"], orig_vprobs)
    assert torch.equal(out["value_std"], orig_vstd)
    assert float(info["actor_delta_rms"]) == 0.0
    assert float(info["critic_delta_rms"]) == 0.0


def test_strict_gradient_isolation_both_directions():
    pred = DetachedConseqPredictor(d_model=64, hidden=64, depth=2)
    ac_res = ConseqActorCriticResidual(d_model=64, hidden=32, n_v_bins=128)
    teacher, obs_t, out = _make_synthetic_batch(D=64)

    # 1) Predictor compute_loss must send ZERO gradient into h_l4 and h_l8
    h4 = out["transition_hidden"].clone().requires_grad_(True)
    h8 = out["action_hidden"].clone().requires_grad_(True)
    pub_raw = extract_public_action_raw_features_torch(obs_t, a_valid=out["legal_mask"])
    B = h4.shape[0]
    targets = {
        "p_hp_delta": torch.tensor([-5, 0, -12, 2], dtype=torch.int16),
        "p_hp_valid": torch.tensor([True, True, True, False]),
        "p_blk_delta": torch.tensor([5, 0, 8, 0], dtype=torch.int16),
        "p_blk_next": torch.tensor([5, 0, 12, 0], dtype=torch.int16),
        "p_blk_valid": torch.tensor([True, True, True, False]),
        "t_hp_delta": torch.tensor([-6, 0, -18, 0], dtype=torch.int16),
        "t_hp_next": torch.tensor([10, 0, 0, 0], dtype=torch.int16),
        "t_blk_delta": torch.tensor([0, 0, -4, 0], dtype=torch.int16),
        "t_valid": torch.tensor([True, False, True, False]),
        "term_y": torch.tensor([0, 0, 1, 2], dtype=torch.int8),
        "term_valid": torch.tensor([True, True, True, True]),
    }
    loss_pred, parts = pred.compute_loss(h4[:, 0], h8[:, 0], pub_raw[:, 0], targets, use_bf16=False)
    loss_pred.backward()
    assert h4.grad is None, "DetachedConseqPredictor must never backprop into h_l4"
    assert h8.grad is None, "DetachedConseqPredictor must never backprop into h_l8"
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in pred.parameters())
    assert float(parts["total"]) > 0.0

    # 2) PPO loss through apply_conseq_residual_to_combat_out must send ZERO gradient into predictor
    #    while sending NON-ZERO gradient into ac_res output heads right at step 0
    pred.zero_grad(set_to_none=True)
    ac_res.zero_grad(set_to_none=True)
    out["transition_hidden"] = out["transition_hidden"].detach().requires_grad_(True)
    out["action_hidden"] = out["action_hidden"].detach().requires_grad_(True)
    apply_conseq_residual_to_combat_out(teacher, pred, ac_res, out, obs_t, use_bf16=False)
    ppo_like = (out["prior_logits"].masked_fill(~out["legal_mask"], 0.0) ** 2).sum() + (out["value_logits"] ** 2).sum()
    ppo_like.backward()

    for name, p in pred.named_parameters():
        assert p.grad is None, f"PPO loss leaked gradient into predictor.{name}"
    assert ac_res.a_out.weight.grad is not None and ac_res.a_out.weight.grad.abs().sum().item() > 0
    assert ac_res.a_s_skip.weight.grad is not None and ac_res.a_s_skip.weight.grad.abs().sum().item() > 0
    assert ac_res.c_out.weight.grad is not None and ac_res.c_out.weight.grad.abs().sum().item() > 0


def test_mask_summary_and_padding_and_verb_masking_invariance():
    pred1 = DetachedConseqPredictor(d_model=64, hidden=64, depth=2, init_seed=101)
    pred2 = DetachedConseqPredictor(d_model=64, hidden=64, depth=2, init_seed=202)
    ac_res = ConseqActorCriticResidual(d_model=64, hidden=32, n_v_bins=128)
    with torch.no_grad():
        ac_res.a_out.weight.fill_(0.05)
        ac_res.a_s_skip.weight.fill_(0.05)
        ac_res.c_out.weight.fill_(0.02)

    teacher, obs_t, out = _make_synthetic_batch(D=64)
    a_valid = out["legal_mask"]
    pub_raw = extract_public_action_raw_features_torch(obs_t, a_valid=a_valid)
    assert pub_raw.shape[-1] == PUB_RAW_DIM

    # Non-targeted actions (verb != 2) must have exact 0 in summary channels 9..20; invalid slots exact 0 everywhere
    s1 = pred1.summarize_detached(out["transition_hidden"], out["action_hidden"], pub_raw, obs_t["legal_verb"], a_valid, use_bf16=False)
    s2 = pred2.summarize_detached(out["transition_hidden"], out["action_hidden"], pub_raw, obs_t["legal_verb"], a_valid, use_bf16=False)
    assert s1.shape[-1] == CONSEQ_SUMMARY_DIM
    non_tgt = a_valid & (obs_t["legal_verb"] != 2)
    assert torch.all(s1[non_tgt][:, 9:21] == 0.0)
    assert torch.all(s1[~a_valid] == 0.0)
    assert not torch.allclose(s1[a_valid], s2[a_valid])

    # With mask_summary=True, predictor choice must have ZERO effect on actor_delta and critic_delta
    ad1, cd1 = ac_res(out["action_hidden"], s1, a_valid, mask_summary=True)
    ad2, cd2 = ac_res(out["action_hidden"], s2, a_valid, mask_summary=True)
    assert torch.equal(ad1, ad2)
    assert torch.equal(cd1, cd2)
    assert torch.all(ad1[~a_valid] == 0.0)

    # With mask_summary=False, predictor choice MUST change actor_delta and critic_delta
    ad_on1, cd_on1 = ac_res(out["action_hidden"], s1, a_valid, mask_summary=False)
    ad_on2, cd_on2 = ac_res(out["action_hidden"], s2, a_valid, mask_summary=False)
    assert not torch.allclose(ad_on1, ad_on2)
    assert not torch.allclose(cd_on1, cd_on2)

    # Perturbing padded (~a_valid) action hidden / summary slots must NOT affect valid outputs or critic pooling
    h8_pert = out["action_hidden"].clone()
    s1_pert = s1.clone()
    h8_pert[~a_valid] = 999.0
    s1_pert[~a_valid] = -999.0
    ad_p, cd_p = ac_res(h8_pert, s1_pert, a_valid, mask_summary=False)
    assert torch.allclose(ad_on1, ad_p, atol=1e-6)
    assert torch.allclose(cd_on1, cd_p, atol=1e-6)


def test_edge_cases_zero_legal_and_empty_k_no_nans():
    pred = DetachedConseqPredictor(d_model=64, hidden=64, depth=2)
    ac_res = ConseqActorCriticResidual(d_model=64, hidden=32, n_v_bins=128)
    with torch.no_grad():
        ac_res.a_out.weight.fill_(0.05)
        ac_res.c_out.weight.fill_(0.02)

    # Row with n_legal == 0 inside non-empty K
    teacher, obs_t, out = _make_synthetic_batch(B=2, K=4, H=0, E=0, D=64)
    obs_t["n_legal"][1] = 0
    out["legal_mask"][1, :] = False
    out["action_hidden"] = out["action_hidden"].requires_grad_(True)
    apply_conseq_residual_to_combat_out(teacher, pred, ac_res, out, obs_t, use_bf16=False)
    loss = out["prior_logits"].masked_fill(~out["legal_mask"], 0.0).sum() + out["value_logits"].sum()
    loss.backward()
    assert torch.isfinite(out["value_logits"]).all()
    assert torch.isfinite(out["action_hidden"].grad).all()

    # K == 0 batch
    teacher0, obs0, out0 = _make_synthetic_batch(B=2, K=0, H=2, E=2, D=64)
    apply_conseq_residual_to_combat_out(teacher0, pred, ac_res, out0, obs0, use_bf16=False)
    assert out0["prior_logits"].shape == (2, 0)
    assert torch.isfinite(out0["value_logits"]).all()
