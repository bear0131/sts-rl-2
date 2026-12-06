"""Unit tests for Stage 2 unified TeacherV2 + Wave-WMT v2.4 trainer primitives."""

from __future__ import annotations

import math

import numpy as np
import torch

import sts_v2_native as C
from sts2.v2.config import ModelConfig
from sts2.v2.model import PrefixCache, TeacherV2
from sts2.v2.wmt import WMTConfig
from sts2.v2.wmt_stage1 import WaveWMTController
from sts2.v2.wmt_stage2 import (
    PureFloat32Muon,
    TeacherPrefixBank,
    _bounded_is_ppo_loss,
    _chunk_combat_indices,
    _build_room_grouped_splits,
    _flatten_obs_dicts,
    _gather_flat_obs_np,
    _universal_log_floor_loss,
    build_stage2_optimizers,
    compute_dual_clock_gae,
    compute_whole_game_gae,
    scheduled_stage2_lr_scale,
)


def test_combat_microbatch_caps_workspace_without_losing_macro_batch_rows() -> None:
    rows = list(range(2501))
    refs = [0] * len(rows)
    for global_micro, extra_cap, length, expected in [
        (1280, None, 64, 1280), (1280, 512, 64, 512),
        (1280, 900, 140, 640), (384, 512, 140, 384),
    ]:
        chunks = _chunk_combat_indices(rows, refs, [length], global_micro, extra_cap)
        assert max(map(len, chunks)) == expected
        assert [r for chunk in chunks for r in chunk] == rows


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


def test_build_stage2_optimizers_exact_no_decay_and_betas() -> None:
    mcfg = ModelConfig(
        d_model=64, n_layers=2, n_heads=4, ffn_dim=128,
        player_flt_dim=int(C.PLAYER_FLT_DIM), select_task_vocab=int(C.SELECT_TASK_VOCAB),
    )
    wcfg = WMTConfig(d_model=32, n_layers=1, n_heads=4, ffn_dim=64, d_node_in=64, d_act_in=64, max_nodes=8)
    teacher = TeacherV2(mcfg)
    ctrl = WaveWMTController(wcfg)
    opt_adam, opt_muon, _ = build_stage2_optimizers(
        teacher, ctrl, lr_teacher=2.5e-4, muon_lr=1e-3, weight_decay=1e-4, muon_weight_decay=0.0, use_muon=True,
    )
    assert opt_muon is not None
    assert opt_adam.defaults["betas"] == (0.9, 0.95)
    assert opt_muon.defaults["weight_decay"] == 0.0

    decay_ids = {id(p) for p in opt_adam.param_groups[0]["params"]}
    no_decay_ids = {id(p) for p in opt_adam.param_groups[1]["params"]}
    muon_ids = {id(p) for p in opt_muon.param_groups[0]["params"]}

    assert id(teacher.value_token) in no_decay_ids
    assert id(teacher.card_emb.weight) in no_decay_ids
    assert id(teacher.final_norm.weight) in no_decay_ids
    # Regression: SplitTokenProj.emb_proj.weight MUST receive weight decay (not substring-excluded by "emb"!)
    assert id(teacher.deck_proj.emb_proj.weight) in decay_ids
    assert id(teacher.deck_proj.flt_proj.weight) in decay_ids
    assert id(teacher.blocks[0].qkv.weight) in muon_ids


def test_dual_clock_gae_propagates_across_combats_and_neutralizes_truncations() -> None:
    # Env 0: Upper(K>=2) -> Combat -> Combat -> Exit(rew=0.5) -> Upper(K==1, trivial) -> Upper(K>=2, term, rew=1.0)
    # Env 1: Upper(K>=2) -> Combat(trunc) -> Upper(K>=2)
    phases = np.array(
        [
            [C.PHASE_UPPER, C.PHASE_UPPER],
            [C.PHASE_COMBAT, C.PHASE_COMBAT],
            [C.PHASE_COMBAT, C.PHASE_UPPER],
            [C.PHASE_EXIT_ANCHOR, C.PHASE_UPPER],
            [C.PHASE_UPPER, C.PHASE_UPPER],
            [C.PHASE_UPPER, C.PHASE_UPPER],
        ],
        dtype=np.int8,
    )
    upper_multi = np.array(
        [
            [True, True],
            [False, False],
            [False, True],
            [False, True],
            [False, True],  # trivial K==1 upper click on env 0
            [True, True],
        ],
        dtype=bool,
    )
    rew = np.array(
        [
            [0.0, 0.0],
            [0.0, 0.0],
            [0.0, 0.0],
            [0.5, 0.0],
            [0.0, 0.0],
            [1.0, 0.0],
        ],
        dtype=np.float32,
    )
    val = np.full((6, 2), 0.2, dtype=np.float32)
    v_next = np.array([0.0, 0.4], dtype=np.float32)
    term = np.zeros((6, 2), dtype=bool)
    term[5, 0] = True
    trunc = np.zeros((6, 2), dtype=bool)
    trunc[1, 1] = True

    targets, adv = compute_dual_clock_gae(
        phases, rew, val, v_next, term, trunc,
        combat_lambda=0.95, outer_lambda=0.95, outer_value_lambda=1.0,
        upper_multi_buf=upper_multi, skip_trivial_upper_lambda=True,
    )
    # Env 0: with outer_value_lambda=1.0, t=0 upper target MUST receive full 0.5 + 1.0 = 1.5 with ZERO combat decay!
    assert abs(float(targets[0, 0]) - 1.5) < 1e-5
    # Exit anchor always has adv == 0.0
    assert float(adv[3, 0]) == 0.0
    # Combat step t=2 cuts at upper t=4 (val=0.2) across transparent exit (rew=0.5) -> target = 0.5 + 0.2 = 0.7
    assert abs(float(targets[2, 0]) - 0.7) < 1e-5
    # Env 1: truncated combat t=1 is strictly neutral and blocks post-truncation bleed to t=0
    assert float(adv[1, 1]) == 0.0
    assert abs(float(targets[1, 1]) - 0.2) < 1e-5
    assert abs(float(targets[0, 1]) - 0.2) < 1e-5


def test_scheduled_stage2_lr_scale_warmup_and_cosine() -> None:
    assert abs(scheduled_stage2_lr_scale(1, warmup_rounds=4, decay_rounds=100, min_lr_ratio=0.15) - 0.25) < 1e-6
    assert abs(scheduled_stage2_lr_scale(4, warmup_rounds=4, decay_rounds=100, min_lr_ratio=0.15) - 1.0) < 1e-6
    assert abs(scheduled_stage2_lr_scale(54, warmup_rounds=4, decay_rounds=100, min_lr_ratio=0.15) - 0.575) < 1e-6
    assert abs(scheduled_stage2_lr_scale(104, warmup_rounds=4, decay_rounds=100, min_lr_ratio=0.15) - 0.15) < 1e-6
    assert abs(scheduled_stage2_lr_scale(200, warmup_rounds=4, decay_rounds=100, min_lr_ratio=0.15) - 0.15) < 1e-6


def test_flatten_gather_and_room_grouped_splits() -> None:
    d0 = {"n_hand": np.array([2, 1], dtype=np.int32), "hand_id": np.array([[10, 11, 0], [20, 0, 0]], dtype=np.int32)}
    d1 = {"n_hand": np.array([3], dtype=np.int32), "hand_id": np.array([[30, 31, 32, 0, 0]], dtype=np.int32)}
    flat = _flatten_obs_dicts([d0, d1])
    assert flat["hand_id"].shape == (3, 5)
    # Gathering only row 1 (n_hand=1) must trim dim-1 to width 1 while preserving exact id 20
    sub = _gather_flat_obs_np(flat, np.array([1], dtype=np.intp))
    assert sub["hand_id"].shape == (1, 1)
    assert int(sub["hand_id"][0, 0]) == 20

    # Room-grouped splits cover every row exactly once and keep each prefix_ref intact in one group
    c_prefs = [0, 0, 0, 1, 1, 2, 2, 2, 2, 3]
    e_prefs = [0, 2, 3]
    splits = _build_room_grouped_splits(upper_n=6, combat_pref_arr=c_prefs, exit_pref_arr=e_prefs, n_groups=3, rng=np.random.default_rng(7))
    seen_u = sorted(i for u, _, _ in splits for i in u)
    seen_c = sorted(i for _, c, _ in splits for i in c)
    seen_e = sorted(i for _, _, e in splits for i in e)
    assert seen_u == list(range(6))
    assert seen_c == list(range(len(c_prefs)))
    assert seen_e == list(range(len(e_prefs)))
    for pref in range(4):
        groups_with_pref = [g for g, (_, c, e) in enumerate(splits) if any(c_prefs[i] == pref for i in c) or any(e_prefs[i] == pref for i in e)]
        assert len(groups_with_pref) == 1


def test_truncation_and_single_legal_excluded_from_adv_normalization() -> None:
    """Regression for Codex P1 #2: truncated / K==1 rows must not shift mean/std or receive non-zero adv."""
    from sts2.v2.wmt_stage2 import _global_mean_std

    raw_adv = np.array([2.0, 4.0, 0.0, 100.0], dtype=np.float32)  # idx 2=trunc, idx 3=K==1
    n_legal = np.array([3, 4, 3, 1], dtype=np.int32)
    trunc = np.array([False, False, True, False], dtype=bool)
    pg_valid = (n_legal >= 2) & (~trunc)

    mean, std = _global_mean_std(raw_adv[pg_valid], torch.device("cpu"), world_size=1)
    normed = np.where(pg_valid, (raw_adv - mean) / std, 0.0)
    assert abs(mean - 3.0) < 1e-5
    assert abs(std - 1.0) < 1e-4
    assert normed[2] == 0.0  # truncated row stays exact 0.0
    assert normed[3] == 0.0  # K==1 row stays exact 0.0
    assert abs(normed[0] - (-1.0)) < 1e-4
    assert abs(normed[1] - 1.0) < 1e-4


def test_scalar_value_head_unbiased_mse_and_gradients() -> None:
    from sts2.v2.value_head import ScalarValueHead

    head = ScalarValueHead(d_in=16, d_hidden=32, init_value=0.015)
    # Zero input must match init_value closely and extreme inputs must stay strictly non-negative (>= 0)
    v0 = head(torch.zeros(2, 16))
    assert abs(float(v0[0].item()) - 0.015) < 1e-3
    with torch.no_grad():
        head_neg = ScalarValueHead(d_in=16, d_hidden=32, init_value=0.015)
        head_neg.fc2.bias.fill_(-10.0)
        assert float(head_neg(torch.randn(8, 16)).min().item()) >= 0.0

    x = torch.randn(12, 16, requires_grad=True)
    v = head(x)
    assert v.shape == (12,)
    assert v.dtype == torch.float32
    assert float(v.min().item()) >= 0.0

    targets = torch.linspace(0.0, 1.5, 12)
    loss = head.loss(v, targets)
    assert loss.shape == (12,)
    assert torch.allclose(loss, 0.5 * (v - targets) ** 2, atol=1e-6)
    loss_scaled = head.loss(v, targets, scale=0.05)
    assert torch.allclose(loss_scaled, 0.5 * ((v - targets) / 0.05) ** 2, atol=1e-4)
    # Gradient-scale invariance with ref_scale: scaling (v, targets, scale) by 10x preserves dL/dv identically!
    v_a = torch.tensor([0.04, 0.08, 0.12], requires_grad=True)
    y_a = torch.tensor([0.00, 0.05, 0.15])
    head.loss(v_a, y_a, scale=0.05, ref_scale=0.05).sum().backward()
    v_b = (v_a.detach() * 10.0).requires_grad_(True)
    y_b = y_a * 10.0
    head.loss(v_b, y_b, scale=0.50, ref_scale=0.05).sum().backward()
    assert torch.allclose(v_a.grad, v_b.grad, atol=1e-5)
    loss_scaled.mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_intermediate_reward_annealer_gating_monotonicity_and_persistence() -> None:
    from sts2.v2.wmt_stage2 import IntermediateRewardAnnealer

    ann = IntermediateRewardAnnealer(hw_start=0.05, hw_full=0.25, min_scale=0.0, max_drop=0.05, ema_alpha=0.5)
    assert ann.scale == 1.0
    # Below 5% Heart Win rate -> stays at 1.0
    assert ann.update(0.02) == 1.0
    assert ann.update(0.04) == 1.0
    # Jumps to 15% (ema=0.5*0.15 + 0.5*0.03 = 0.09 -> target = 1 - 0.04/0.20 = 0.80, bounded by max_drop=0.05 -> 0.95)
    s1 = ann.update(0.15)
    assert abs(s1 - 0.95) < 1e-6
    # Another high eval pushes scale down by at most max_drop=0.05
    s2 = ann.update(0.25)
    assert abs(s2 - 0.90) < 1e-6
    # Noisy low eval MUST NOT increase scale back up (monotonic non-increasing)
    s3 = ann.update(0.0)
    assert s3 <= s2 and s3 >= 0.0

    # Round-trip checkpoint persistence + reject silently raising saved scale via higher min_scale
    state = ann.state_dict()
    assert state["min_scale"] == 0.0
    ann2 = IntermediateRewardAnnealer(hw_start=0.05, hw_full=0.25, min_scale=0.0, max_drop=0.05, ema_alpha=0.5)
    ann2.load_state_dict(state)
    assert abs(ann2.scale - ann.scale) < 1e-9
    assert ann2.hw_ema == ann.hw_ema
    ann_bad = IntermediateRewardAnnealer(hw_start=0.05, hw_full=0.25, min_scale=0.95, max_drop=0.05, ema_alpha=0.5)
    try:
        ann_bad.load_state_dict(state)
        raise AssertionError("Expected ValueError when saved scale < min_scale")
    except ValueError as exc:
        assert "Cannot resume annealer" in str(exc)

    # Continued >=25% Heart Wins smoothly anneal all intermediate shaping rewards to 0.0 while keeping heart_bonus=1.0
    for _ in range(30):
        ann2.update(0.30)
    assert abs(ann2.scale - 0.0) < 1e-9
    rc = ann2.build_reward_config()
    assert rc.floor_reward == 0.0
    assert rc.act1_bonus == 0.0
    assert rc.act2_bonus == 0.0
    assert rc.act3_bonus == 0.0
    assert rc.key_bonus == 0.0
    assert abs(rc.heart_bonus - 1.0) < 1e-6
    assert rc.enable_act4 is True
    assert rc.force_last_chance_keys is True


def test_stage2_env_set_reward_config_and_legal_act_flt_flatten() -> None:
    rc_init = C.RewardConfig()
    env = C.VecStsEnv(2, 20, 4242, 2, rc_init, "ironclad")
    rc_pure = C.RewardConfig()
    rc_pure.floor_reward = 0.0
    rc_pure.act1_bonus = 0.0
    rc_pure.act2_bonus = 0.0
    rc_pure.act3_bonus = 0.0
    rc_pure.key_bonus = 0.0
    rc_pure.heart_bonus = 1.0
    env.set_reward_config(rc_pure)
    got = env.reward_config
    assert got.floor_reward == 0.0
    assert got.act1_bonus == 0.0
    assert abs(got.heart_bonus - 1.0) < 1e-6

    # Verify _flatten_obs_dicts & _gather_flat_obs_np trim legal_act_flt cleanly by n_legal
    d0 = {
        "n_legal": np.array([2, 1], dtype=np.int32),
        "legal_act_flt": np.ones((2, 3, C.COMBAT_ACT_FLT_DIM), dtype=np.float32),
    }
    d1 = {
        "n_legal": np.array([4], dtype=np.int32),
        "legal_act_flt": np.full((1, 5, C.COMBAT_ACT_FLT_DIM), 2.0, dtype=np.float32),
    }
    flat = _flatten_obs_dicts([d0, d1])
    assert flat["legal_act_flt"].shape == (3, 5, C.COMBAT_ACT_FLT_DIM)
    sub = _gather_flat_obs_np(flat, np.array([1], dtype=np.intp))
    assert sub["legal_act_flt"].shape == (1, 1, C.COMBAT_ACT_FLT_DIM)
    assert np.allclose(sub["legal_act_flt"], 1.0)

    # Verify adaptive 4-tier combat microbatch bucketing (1280 -> 768 -> 640 -> 512 for s_len > 155)
    from sts2.v2.wmt_stage2 import _chunk_combat_indices

    short_chunks = _chunk_combat_indices(list(range(2000)), [0] * 2000, [80], mb_size=1280, combat_micro_batch=None)
    assert [len(c) for c in short_chunks] == [1280, 720]
    long_chunks = _chunk_combat_indices(list(range(1200)), [0] * 1200, [170], mb_size=1280, combat_micro_batch=None)
    assert [len(c) for c in long_chunks] == [512, 512, 176]
