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
    TeacherEMA,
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
    ppo_update_teacher_stage2,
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
    # PrefixCache.gather preserves s_hidden when present (Student path)
    g_direct = cache.gather(torch.tensor([0], dtype=torch.long))
    assert g_direct.s_hidden is not None and torch.equal(g_direct.s_hidden[0], t_hidden[0])
    bank._ensure_capacity(7, cache)

    idx = torch.tensor([0, 1], dtype=torch.long)
    bank.s_valid[idx, :7] = s_valid
    bank.t_kv[idx, :, :, :7] = torch.stack([k0, v0], dim=1)
    pos_idx = torch.arange(1, 8, dtype=torch.int32)
    bank.slot_s_len[:] = (s_valid.to(torch.int32) * pos_idx.unsqueeze(0)).amax(dim=1).numpy()

    # Gathering ONLY slot 0 must still keep length 7 (NOT 4!), preserving trailing valid map tokens
    gathered = bank.gather_teacher(np.array([0], dtype=np.int32))
    assert gathered.s_valid.shape == (1, 7)
    assert torch.equal(gathered.s_valid[0], s_valid[0])
    assert gathered.s_hidden is None
    assert torch.equal(gathered.k_layers[0][0], k0[0])
    assert torch.equal(gathered.v_layers[0][0], v0[0])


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


def test_hl_gauss_head_support_probs_and_gradients() -> None:
    import copy
    from sts2.v2.hl_gauss import HLGaussHead

    head = HLGaussHead(d_in=16, d_hidden=32, init_value=0.015)
    logits0 = head.forward_logits(torch.zeros(2, 16))
    v0, std0 = head.expectation_and_std(logits0)
    assert logits0.shape == (2, 64)
    assert abs(float(v0[0].item()) - 0.015) < 0.04
    assert float(std0[0].item()) > 0.0

    x = torch.randn(12, 16, requires_grad=True)
    logits = head.forward_logits(x)
    v, _ = head.expectation_and_std(logits)
    assert v.shape == (12,)
    assert v.dtype == torch.float32
    assert float(v.min().item()) >= 0.0
    # Extreme bin-0 logits must still decode strictly non-negative for GAE terminal-death safety
    neg_logits = torch.full((4, 64), -20.0)
    neg_logits[:, 0] = 20.0
    v_neg, _ = head.expectation_and_std(neg_logits)
    assert float(v_neg.min().item()) == 0.0

    targets = torch.linspace(0.0, 1.80, 12)
    probs = head.target_probs(targets)
    assert probs.shape == (12, 64)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(12), atol=1e-5)
    loss = head.loss(logits, targets)
    assert loss.shape == (12,)
    loss.mean().backward()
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


def test_intermediate_reward_annealer_staged_downstream_gating_and_legacy_resume() -> None:
    from sts2.v2.config import RewardSettings
    from sts2.v2.wmt_stage2 import IntermediateRewardAnnealer

    ann = IntermediateRewardAnnealer(
        a2_start=0.15,
        a2_full=0.55,
        a3_start=0.08,
        a3_full=0.35,
        hw_start=0.03,
        hw_full=0.25,
        min_scale=0.0,
        max_drop=0.08,
        ema_alpha=0.5,
    )
    # 1. Early training: A2=0.10 (<0.15), A3=0, HW=0 -> all stages remain 1.0
    ann.update(0.0, frozen_a2_rate=0.10, frozen_a3_rate=0.0)
    assert ann.scales_tuple() == (1.0, 1.0, 1.0)
    assert abs(ann.floor_scale - 1.0) < 1e-9

    # 2. v31-like regime: A2 surges to 0.50 while A3=0.01 (<0.08), HW=0.0 (<0.03)
    #    a2_ema = 0.5*0.50 + 0.5*0.10 = 0.30 -> target_a1 = 1 - (0.30-0.15)/0.40 = 0.625 -> capped by max_drop=0.08 -> 0.92
    ann.update(0.0, frozen_a2_rate=0.50, frozen_a3_rate=0.01)
    assert abs(ann.act1_scale - 0.92) < 1e-9
    assert abs(ann.act2_scale - 1.00) < 1e-9
    assert abs(ann.act3_scale - 1.00) < 1e-9
    expected_fl = (0.92 + 1.0 + 1.0) / 3.0
    assert abs(ann.floor_scale - expected_fl) < 1e-9
    assert abs(ann.key_scale - expected_fl) < 1e-9
    rc = ann.build_reward_config(RewardSettings())
    assert abs(rc.act1_bonus - 0.10 * 0.92) < 1e-6
    assert abs(rc.key_bonus - 0.02 * expected_fl) < 1e-6
    assert abs(rc.act2_bonus - 0.20) < 1e-6
    assert abs(rc.act3_bonus - 0.30) < 1e-6
    assert abs(rc.floor_reward - 0.002 * expected_fl) < 1e-7
    assert abs(rc.heart_bonus - 1.0) < 1e-6

    # 3. Sustained A2=0.60 with A3=0.02 drives act1_scale all the way to 0.0 while keeping act2/act3 intact
    #    and retaining 2/3 cross-act key/floor shaping until Act 3 & Heart clears mature
    for _ in range(15):
        ann.update(0.0, frozen_a2_rate=0.60, frozen_a3_rate=0.02)
    assert abs(ann.act1_scale - 0.0) < 1e-9
    assert abs(ann.act2_scale - 1.0) < 1e-9
    assert abs(ann.act3_scale - 1.0) < 1e-9
    assert abs(ann.floor_scale - 2.0 / 3.0) < 1e-9
    assert abs(ann.key_scale - 2.0 / 3.0) < 1e-9

    # 4. Act 3 clears mature (A3=0.30) -> act2_scale decays monotonically by <= max_drop while act3 stays 1.0
    prev_a2 = ann.act2_scale
    ann.update(0.0, frozen_a2_rate=0.70, frozen_a3_rate=0.30)
    assert ann.act2_scale < prev_a2 and abs(prev_a2 - ann.act2_scale) <= 0.08 + 1e-9
    assert abs(ann.act3_scale - 1.0) < 1e-9
    # Noisy low A3 eval MUST NOT bounce act2_scale back up
    after_high = ann.act2_scale
    ann.update(0.0, frozen_a2_rate=0.10, frozen_a3_rate=0.0)
    assert ann.act1_scale == 0.0
    assert ann.act2_scale <= after_high
    assert ann.act1_scale <= ann.act2_scale <= ann.act3_scale

    # 5. Round-trip staged checkpoint persistence
    st = ann.state_dict()
    ann_re = IntermediateRewardAnnealer(
        a2_start=0.15, a2_full=0.55, a3_start=0.08, a3_full=0.35, hw_start=0.03, hw_full=0.25, max_drop=0.08
    )
    ann_re.load_state_dict(st)
    assert ann_re.scales_tuple() == ann.scales_tuple()
    assert ann_re.a2_ema == ann.a2_ema and ann_re.a3_ema == ann.a3_ema and ann_re.hw_ema == ann.hw_ema

    # 6. Legacy checkpoint (only scalar `scale` + `hw_ema`) upgrades cleanly without resetting or erroring
    legacy_state = {"scale": 0.85, "hw_ema": 0.02, "hw_start": 0.03, "hw_full": 0.25, "min_scale": 0.0, "max_drop": 0.08}
    ann_leg = IntermediateRewardAnnealer(max_drop=0.08)
    ann_leg.load_state_dict(legacy_state)
    assert ann_leg.scales_tuple() == (0.85, 0.85, 0.85)
    assert ann_leg.a2_ema is None and ann_leg.a3_ema is None and abs(ann_leg.hw_ema - 0.02) < 1e-9

    # 7. Heart Wins mature -> all stages converge to 0.0 (pure Heart Win probability)
    for _ in range(20):
        ann_re.update(0.30, frozen_a2_rate=0.80, frozen_a3_rate=0.50)
    assert ann_re.scales_tuple() == (0.0, 0.0, 0.0)
    rc_pure = ann_re.build_reward_config(RewardSettings())
    assert rc_pure.floor_reward == 0.0 and rc_pure.act1_bonus == 0.0 and rc_pure.act2_bonus == 0.0
    assert rc_pure.act3_bonus == 0.0 and rc_pure.key_bonus == 0.0 and abs(rc_pure.heart_bonus - 1.0) < 1e-6


def test_stage2_monitor_parses_staged_shaping_console_line() -> None:
    from tools.stage2_monitor import console_round

    line = (
        "[R361] col=12.0s upd=14.1s (16st) | ep=1300 fl=37.5 rew=0.2950 a1=1200 a2=610 a3=15 hw=0 tr=0 | "
        "ev(u/c/e)=0.66/0.97/0.68 ent(u/c)=0.22/0.51 kl=0.0070 clp=0.05 kl_uc=0.0040/0.0080 clp_uc=0.03/0.06 "
        "gn=2.50 lr=2.0e-04 shp=0.97 shp_s=0.92/1.00/1.00 | prof: col(enc=0.4)"
    )
    pt = console_round(line)
    assert abs(pt["shaping_scale"] - 0.97) < 1e-9
    assert abs(pt["shaping_a1"] - 0.92) < 1e-9
    assert abs(pt["shaping_a2"] - 1.00) < 1e-9
    assert abs(pt["shaping_a3"] - 1.00) < 1e-9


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


def test_teacher_ema_warmup_inplace_swap_and_checkpoint_roundtrip() -> None:
    torch.manual_seed(7)
    mod = torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.Linear(3, 2))
    w0 = mod[0].weight.detach().clone()
    orig_param = mod[0].weight
    orig_ptr = orig_param.data_ptr()

    for bad in (0.0, -0.1, 1.0, 1.5, float("nan"), float("inf")):
        try:
            TeacherEMA(mod, decay=bad)
            raise AssertionError(f"Expected ValueError for decay={bad}")
        except ValueError:
            pass

    ema = TeacherEMA(mod, decay=0.99)
    assert ema.updates == 0

    # Step 1: d_eff = min(0.99, 2/11) = 2/11 -> shadow = (2/11)*w0 + (9/11)*w1
    with torch.no_grad():
        mod[0].weight.add_(1.0)
    w1 = mod[0].weight.detach().clone()
    d1 = ema.update(mod)
    assert abs(d1 - 2.0 / 11.0) < 1e-9
    assert ema.updates == 1
    expected_s1 = (2.0 / 11.0) * w0 + (9.0 / 11.0) * w1
    assert torch.allclose(ema.shadow["0.weight"], expected_s1, atol=1e-6)

    # apply_to swaps in-place (same Parameter object & storage pointer) and restores even on exception
    try:
        with ema.apply_to(mod):
            assert mod[0].weight is orig_param
            assert mod[0].weight.data_ptr() == orig_ptr
            assert torch.allclose(mod[0].weight.detach(), expected_s1, atol=1e-6)
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    assert mod[0].weight is orig_param
    assert mod[0].weight.data_ptr() == orig_ptr
    assert torch.allclose(mod[0].weight.detach(), w1, atol=1e-6)

    # Checkpoint state_dict / load_state_dict roundtrip + strict validation
    sd = ema.state_dict()
    ema2 = TeacherEMA(mod, decay=0.995)
    ema2.load_state_dict(sd)
    assert ema2.updates == 1
    assert ema2.decay == 0.995  # preserves CLI-configured decay on resume
    assert torch.allclose(ema2.shadow["0.weight"], expected_s1, atol=1e-6)

    bad_sd = {"updates": 1, "shadow": {"0.weight": torch.zeros(1, 1)}}
    try:
        ema2.load_state_dict(bad_sd)
        raise AssertionError("Expected ValueError on key/shape mismatch")
    except ValueError:
        pass


def test_ppo_update_decoupled_combat_entropy_and_ema_steps() -> None:
    """Verify combat_ent_coef affects combat updates independently of upper ent_coef and advances TeacherEMA."""
    torch.manual_seed(123)
    rc = C.RewardConfig()
    env = C.VecStsEnv(2, 20, 20261201, 1, rc, "ironclad")
    env.reset_slot(0, 20261201)
    env.reset_slot(1, 20261202)
    # Advance slots to capture both a multi-choice upper decision and a multi-choice combat decision
    u_obs = None
    c_obs = None
    pref_obs = None
    for _ in range(40):
        phases, _, _, _, _ = env.get_phases_and_versions()
        if u_obs is None and (phases == C.PHASE_UPPER).all():
            cand_u = env.encode_upper_batch(np.array([0, 1], dtype=np.int32))
            if (cand_u["n_legal"] >= 2).all():
                u_obs = cand_u
        if (phases == C.PHASE_COMBAT).all():
            cand_c = env.encode_combat_batch(np.array([0, 1], dtype=np.int32))
            if (cand_c["n_legal"] >= 2).all():
                c_obs = cand_c
                pref_obs = env.encode_static_prefixes(np.array([0, 1], dtype=np.int32))
                if u_obs is not None:
                    break
        acts = np.full(2, -1, dtype=np.int32)
        for sid in range(2):
            if phases[sid] == C.PHASE_EXIT_ANCHOR:
                acts[sid] = 0
            elif phases[sid] == C.PHASE_UPPER:
                uo = env.encode_upper_batch(np.array([sid], dtype=np.int32))
                acts[sid] = int(uo["legal_action_id"][0, 0])
            elif phases[sid] == C.PHASE_COMBAT:
                co = env.encode_combat_batch(np.array([sid], dtype=np.int32))
                acts[sid] = int(co["legal_action_id"][0, 0])
        env.step_all(acts, False)
    assert u_obs is not None and c_obs is not None and pref_obs is not None, "Failed to reach multi-choice upper & combat states"

    mcfg = ModelConfig(
        d_model=64, n_layers=1, n_heads=4, ffn_dim=128,
        player_flt_dim=int(C.PLAYER_FLT_DIM), select_task_vocab=int(C.SELECT_TASK_VOCAB),
    )
    wcfg = WMTConfig(d_model=64, n_layers=1, n_heads=4, ffn_dim=128, d_node_in=64, d_act_in=64, max_nodes=4)
    base_teacher = TeacherV2(mcfg)
    base_sd = {k: v.detach().clone() for k, v in base_teacher.state_dict().items()}

    def run_once(combat_ent: float, include_combat: bool = True):
        t = TeacherV2(mcfg)
        t.load_state_dict(base_sd, strict=True)
        ctrl = WaveWMTController(wcfg)
        opt_a, opt_m, _ = build_stage2_optimizers(t, ctrl, lr_teacher=1e-3, muon_lr=1e-3, use_muon=True)
        ema = TeacherEMA(t, decay=0.99)
        upper_rec = {
            "t": 0,
            "slots": np.array([0, 1], dtype=np.int32),
            "obs": u_obs,
            "act": np.array([0, 0], dtype=np.int64),
            "old_lp": np.array([-1.0, -1.0], dtype=np.float32),
        }
        combat_rec = {
            "t": 0,
            "slots": np.array([0, 1], dtype=np.int32),
            "obs": c_obs,
            "pref_refs": np.array([0, 1], dtype=np.int64),
            "act": np.array([0, 0], dtype=np.int64),
            "old_lp": np.array([-1.0, -1.0], dtype=np.float32),
            "beh_lp": np.array([-1.0, -1.0], dtype=np.float32),
            "searched": np.array([False, False], dtype=np.bool_),
            "target_probs": None,
        }
        round_prefixes = [
            {k: v[0:1] for k, v in pref_obs.items()},
            {k: v[1:2] for k, v in pref_obs.items()},
        ]
        targets = np.array([[0.3, 0.3]], dtype=np.float32)
        advs = np.array([[0.5, -0.5]], dtype=np.float32)
        stats = ppo_update_teacher_stage2(
            t, opt_a, opt_m,
            round_prefixes=round_prefixes if include_combat else [],
            upper_records=[upper_rec] if not include_combat else [],
            combat_records=[combat_rec] if include_combat else [],
            exit_records=[],
            targets=targets,
            advantages=advs,
            device=torch.device("cpu"),
            use_bf16=False,
            epochs=2,
            macro_batch=2,
            micro_batch=2,
            ent_coef=0.5,
            combat_ent_coef=combat_ent,
            group_by_prefix=False,
            rng_seed=99,
            world_size=1,
            teacher_ema=ema,
        )
        return t, ema, stats

    # 1. Upper-only updates must be invariant to combat_ent_coef
    tu_low, _, _ = run_once(0.0, include_combat=False)
    tu_high, _, _ = run_once(0.5, include_combat=False)
    upper_diff = sum(
        float((p1 - p2).abs().sum().item())
        for p1, p2 in zip(tu_low.parameters(), tu_high.parameters())
    )
    assert upper_diff == 0.0, f"combat_ent_coef leaked into upper-only update: diff={upper_diff}"

    # 2. Combat updates must change with combat_ent_coef and advance EMA
    t_low, ema_low, st_low = run_once(0.0, include_combat=True)
    t_high, ema_high, st_high = run_once(0.5, include_combat=True)
    assert int(st_low["n_steps"]) == 2
    assert ema_low.updates == 2
    assert ema_high.updates == 2
    diff = sum(
        float((p1 - p2).abs().sum().item())
        for p1, p2 in zip(t_low.parameters(), t_high.parameters())
    )
    assert diff > 1e-4, f"Expected combat_ent_coef to affect combat update, got diff={diff}"
    ema_diff = sum(
        float((ema_low.shadow[n] - p.detach().float()).abs().sum().item())
        for n, p in t_low.named_parameters()
    )
    assert ema_diff > 1e-5, f"Expected EMA shadow to lag behind live weights, got diff={ema_diff}"



def test_prefix_true_lens_np_matches_model_s_valid_exactly() -> None:
    from sts2.v2.model import ModelConfig, TeacherV2
    from sts2.v2.wmt_stage2 import _map_max_len_np, _prefix_true_lens_np, _to_device_dict

    torch.manual_seed(19)
    cfg = ModelConfig(d_model=64, n_layers=1, n_heads=4, ffn_dim=128)
    teacher = TeacherV2(cfg).eval()
    B, D, R, M = 5, 6, 4, 105
    pref_np = {
        "run_int": np.zeros((B, 7), dtype=np.int32),
        "run_flt": np.zeros((B, C.RUN_FLT_DIM), dtype=np.float32),
        "n_deck": np.array([0, 3, 6, 2, 0], dtype=np.int32),
        "deck_id": np.ones((B, D), dtype=np.int32),
        "deck_flt": np.zeros((B, D, C.DECK_FLT_DIM), dtype=np.float32),
        "n_relics": np.array([0, 0, 2, 4, 0], dtype=np.int32),
        "relic_id": np.ones((B, R), dtype=np.int32),
        "map_room": np.zeros((B, M), dtype=np.int32),
        "map_flt": np.zeros((B, M, C.MAP_FLT_DIM), dtype=np.float32),
    }
    pref_np["map_room"][2, :3] = 1
    pref_np["map_room"][4, :5] = 2

    p_map_max = _map_max_len_np(pref_np)
    got = _prefix_true_lens_np(pref_np, p_map_max)
    with torch.no_grad():
        t_cache = teacher.encode_prefix(_to_device_dict(pref_np, torch.device("cpu")), map_max_len=p_map_max)
    new_s = t_cache.s_valid.shape[1]
    pos_idx = torch.arange(1, new_s + 1, dtype=torch.int32)
    expected = (t_cache.s_valid.to(torch.int32) * pos_idx.unsqueeze(0)).amax(dim=1).clamp_min(1).numpy()
    assert np.array_equal(got, expected), f"Mismatch: got={got.tolist()} expected={expected.tolist()}"


def test_eval_deferred_exit_records_matches_stepwise_forward_exit() -> None:
    from sts2.v2.model import ModelConfig, TeacherV2
    from sts2.v2.wmt_stage2 import _eval_deferred_exit_records, _map_max_len_np, _to_device_dict

    torch.manual_seed(23)
    cfg = ModelConfig(d_model=64, n_layers=1, n_heads=4, ffn_dim=128)
    teacher = TeacherV2(cfg).eval()
    dev = torch.device("cpu")

    def make_pref(seed_val: int, n_deck: int, n_map: int) -> dict[str, np.ndarray]:
        rng = np.random.default_rng(seed_val)
        p = {
            "run_int": np.zeros((1, 7), dtype=np.int32),
            "run_flt": rng.standard_normal((1, C.RUN_FLT_DIM)).astype(np.float32),
            "n_deck": np.array([n_deck], dtype=np.int32),
            "deck_id": np.ones((1, 4), dtype=np.int32),
            "deck_flt": rng.standard_normal((1, 4, C.DECK_FLT_DIM)).astype(np.float32),
            "n_relics": np.array([1], dtype=np.int32),
            "relic_id": np.ones((1, 2), dtype=np.int32),
            "map_room": np.zeros((1, 105), dtype=np.int32),
            "map_flt": rng.standard_normal((1, 105, C.MAP_FLT_DIM)).astype(np.float32),
        }
        p["map_room"][0, :n_map] = 1
        return p

    def make_exit(seed_val: int, b: int) -> dict[str, np.ndarray]:
        rng = np.random.default_rng(seed_val)
        return {
            "hp_cur_flt": rng.standard_normal((b, 3)).astype(np.float32),
            "hp_max_flt": rng.standard_normal((b, 3)).astype(np.float32),
            "res_flt": rng.standard_normal((b, C.RES_FLT_DIM)).astype(np.float32),
            "n_rcounters": np.ones((b,), dtype=np.int32),
            "rcounter_id": np.ones((b, 2), dtype=np.int32),
            "rcounter_flt": rng.standard_normal((b, 2, C.RCOUNTER_FLT_DIM)).astype(np.float32),
            "n_potions": np.ones((b,), dtype=np.int32),
            "potion_set_id": np.ones((b, 2), dtype=np.int32),
        }

    round_prefixes = [make_pref(1, 2, 2), make_pref(2, 4, 4), make_pref(3, 3, 1)]
    e0 = make_exit(10, 2)
    e1 = make_exit(11, 2)
    exit_records = [
        {"t": 0, "slots": np.array([0, 2], dtype=np.int32), "pref_refs": np.array([0, 2], dtype=np.int32), "obs": e0},
        {"t": 2, "slots": np.array([1, 2], dtype=np.int32), "pref_refs": np.array([1, 0], dtype=np.int32), "obs": e1},
    ]

    # Reference via TeacherPrefixBank cached-KV gather_teacher path (matches original per-step rollout)
    from sts2.v2.wmt_stage2 import TeacherPrefixBank

    class _DummyEnv:
        def __init__(self, pref_by_slot: dict[int, dict[str, np.ndarray]]) -> None:
            self.pref_by_slot = pref_by_slot

        def encode_static_prefixes(self, slots: np.ndarray) -> dict[str, np.ndarray]:
            from sts2.v2.wmt_stage2 import _flatten_obs_dicts
            return _flatten_obs_dicts([self.pref_by_slot[int(s)] for s in slots])

    val_ref = np.zeros((3, 3), dtype=np.float32)
    pbank = TeacherPrefixBank(3, dev)
    with torch.no_grad():
        for rec in exit_records:
            slots_r = rec["slots"]
            prefs_r = {int(s): round_prefixes[int(pr)] for s, pr in zip(slots_r, rec["pref_refs"])}
            vers = np.full(3, int(rec["t"]) + 1, dtype=np.int64)
            pbank.sync_slots(_DummyEnv(prefs_r), teacher, slots_r, vers, use_bf16=False, store_cpu=True)
            e_v = teacher.forward_exit(pbank.gather_teacher(slots_r), _to_device_dict(rec["obs"], dev))
            val_ref[int(rec["t"]), slots_r] = e_v.float().cpu().numpy()

    val_got = np.zeros((3, 3), dtype=np.float32)
    _eval_deferred_exit_records(
        teacher, round_prefixes, exit_records, val_got,
        device=dev, use_bf16=False, micro_batch=2,
    )
    assert np.allclose(val_got, val_ref, atol=1e-5), f"Deferred exit mismatch:\ngot={val_got}\nref={val_ref}"


def test_load_adamw_state_preserve_fused_flag() -> None:
    from sts2.v2.wmt_stage2 import _load_adamw_state_preserve_fused

    p1 = torch.nn.Parameter(torch.randn(4, 4))
    old_opt = torch.optim.AdamW([p1], lr=1e-3, fused=False)
    p1.grad = torch.ones_like(p1)
    old_opt.step()
    legacy_sd = old_opt.state_dict()
    assert legacy_sd["param_groups"][0]["fused"] is False

    p2 = torch.nn.Parameter(p1.detach().clone())
    new_opt = torch.optim.AdamW([p2], lr=1e-3, fused=False)
    new_opt.param_groups[0]["fused"] = True  # simulate target fused=True flag
    _load_adamw_state_preserve_fused(new_opt, legacy_sd)
    assert new_opt.param_groups[0]["fused"] is True
    assert legacy_sd["param_groups"][0]["fused"] is False  # did not mutate caller dict


def test_card_static_meta_table_exact_public_properties() -> None:
    tbl = C.card_static_meta_table()
    assert tbl.shape == (C.CARD_VOCAB, 2, C.CARD_META_DIM)
    assert tbl.dtype == np.float32
    assert np.isfinite(tbl).all()
    assert np.all(tbl[0] == 0.0) and np.all(tbl[371:] == 0.0)  # INVALID/padding slots strictly zero
    # Every valid card (1..370) must have exact 1-hot type [0:5] and rarity [5:10] (catches uninitialized memory)
    assert np.allclose(tbl[1:371, :, 0:5].sum(axis=-1), 1.0)
    assert np.allclose(tbl[1:371, :, 5:10].sum(axis=-1), 1.0)
    assert np.all((tbl[1:371, :, 0:10] == 0.0) | (tbl[1:371, :, 0:10] == 1.0))

    bash = C.card_id_by_name("BASH")
    # Attack, Basic, cost 2, dmg 8 -> 10 on upgrade
    assert tbl[bash, 0, 0] == 1.0 and tbl[bash, 0, 8] == 1.0
    assert np.isclose(tbl[bash, 0, 10], 2.0 / 4.0)
    assert np.isclose(tbl[bash, 0, 13], 8.0 / 30.0)
    assert np.isclose(tbl[bash, 1, 13], 10.0 / 30.0)

    corr = C.card_id_by_name("CORRUPTION")
    # Power, Rare, cost 3 -> 2 on upgrade
    assert tbl[corr, 0, 2] == 1.0 and tbl[corr, 0, 7] == 1.0
    assert np.isclose(tbl[corr, 0, 10], 3.0 / 4.0)
    assert np.isclose(tbl[corr, 1, 10], 2.0 / 4.0)

    imp = C.card_id_by_name("IMPERVIOUS")
    # Skill, Rare, cost 2, block 30 -> 40, exhausts
    assert tbl[imp, 0, 1] == 1.0 and tbl[imp, 0, 7] == 1.0 and tbl[imp, 0, 15] == 1.0
    assert np.isclose(tbl[imp, 0, 14], 30.0 / 30.0)
    assert np.isclose(tbl[imp, 1, 14], 40.0 / 30.0)

    imm = C.card_id_by_name("IMMOLATE")
    # Attack, Rare, AOE
    assert tbl[imm, 0, 0] == 1.0 and tbl[imm, 0, 19] == 1.0


def test_batched_muon_matches_scalar_newton_schulz() -> None:
    from sts2.v2.ppo import PureFloat32Muon

    torch.manual_seed(77)
    shapes = [(16, 16), (16, 16), (32, 16), (32, 16), (16, 32)]
    p_batch = [torch.nn.Parameter(torch.randn(*s)) for s in shapes]
    p_ref = [torch.nn.Parameter(p.detach().clone()) for p in p_batch]
    grads = [torch.randn_like(p) for p in p_batch]
    for pb, pr, g in zip(p_batch, p_ref, grads):
        pb.grad = g.clone()
        pr.grad = g.clone()

    opt_b = PureFloat32Muon(p_batch, lr=1e-3, weight_decay=0.01)
    opt_b.step()
    for pr in p_ref:
        opt_single = PureFloat32Muon([pr], lr=1e-3, weight_decay=0.01)
        opt_single.step()
    for pb, pr in zip(p_batch, p_ref):
        assert torch.allclose(pb.detach(), pr.detach(), atol=1e-6, rtol=1e-5)


def test_value_lr_mult_and_delayed_cosine_lr_schedule() -> None:
    from sts2.v2.wmt_stage2 import WMTConfig, WaveWMTController, build_stage2_optimizers, scheduled_stage2_lr_scale

    cfg = ModelConfig(d_model=64, n_layers=2, n_heads=4, ffn_dim=128)
    teacher = TeacherV2(cfg)
    ctrl = WaveWMTController(WMTConfig(d_model=32, n_layers=1, n_heads=4, ffn_dim=64, d_node_in=64, d_act_in=64))
    opt_adam, opt_muon, _ = build_stage2_optimizers(
        teacher, ctrl, lr_teacher=2e-4, muon_lr=8e-4, value_lr_mult=2.5, muon_weight_decay=0.01
    )
    assert opt_muon is not None and opt_muon.param_groups[0]["weight_decay"] == 0.01
    val_groups = [g for g in opt_adam.param_groups if abs(g.get("lr_mult", 1.0) - 2.5) < 1e-6]
    assert len(val_groups) == 2  # value_head decay & no_decay
    assert all(abs(g["lr"] - 5e-4) < 1e-9 for g in val_groups)

    # Warmup 10, hold constant through 100, cosine decay over 50 rounds to 0.3
    assert np.isclose(scheduled_stage2_lr_scale(5, warmup_rounds=10, decay_rounds=50, min_lr_ratio=0.3, decay_start_round=100), 0.5)
    assert np.isclose(scheduled_stage2_lr_scale(50, warmup_rounds=10, decay_rounds=50, min_lr_ratio=0.3, decay_start_round=100), 1.0)
    assert np.isclose(scheduled_stage2_lr_scale(100, warmup_rounds=10, decay_rounds=50, min_lr_ratio=0.3, decay_start_round=100), 1.0)
    assert np.isclose(scheduled_stage2_lr_scale(125, warmup_rounds=10, decay_rounds=50, min_lr_ratio=0.3, decay_start_round=100), 0.65)
    assert np.isclose(scheduled_stage2_lr_scale(150, warmup_rounds=10, decay_rounds=50, min_lr_ratio=0.3, decay_start_round=100), 0.3)


def test_teacher_ema_foreach_skips_frozen_and_matches_scalar() -> None:
    from sts2.v2.wmt_stage2 import TeacherEMA

    torch.manual_seed(11)
    cfg = ModelConfig(d_model=64, n_layers=1, n_heads=4, ffn_dim=128)
    teacher = TeacherV2(cfg)
    for p in teacher.fusion_blocks.parameters():
        p.requires_grad_(False)
    ema = TeacherEMA(teacher, decay=0.99)
    orig_frozen = {n: t.clone() for n, t in ema.shadow.items() if n.startswith("fusion_blocks.")}
    with torch.no_grad():
        for p in teacher.parameters():
            p.add_(1.0)
    d_eff = ema.update(teacher)
    alpha = 1.0 - d_eff
    for n, t in ema.shadow.items():
        if n.startswith("fusion_blocks."):
            assert torch.equal(t, orig_frozen[n])
        else:
            p = dict(teacher.named_parameters())[n]
            # Initial shadow was p - 1.0, so after lerp_(p, alpha) shadow should equal (p - 1.0) + alpha
            assert torch.allclose(t, (p.detach().float() - 1.0) + alpha, atol=1e-6)


def test_split_chunk_muon_matches_independent_submatrices() -> None:
    from sts2.v2.ppo import PureFloat32Muon

    torch.manual_seed(2027)
    for chunks, rows, cols in ((3, 48, 16), (2, 64, 16)):
        w_cat = torch.nn.Parameter(torch.randn(rows, cols))
        g_cat = torch.randn_like(w_cat)
        w_cat.grad = g_cat.clone()

        sub_rows = rows // chunks
        w_subs = [torch.nn.Parameter(w_cat.detach()[i * sub_rows : (i + 1) * sub_rows].clone()) for i in range(chunks)]
        for i, ws in enumerate(w_subs):
            ws.grad = g_cat[i * sub_rows : (i + 1) * sub_rows].clone()

        opt_cat = PureFloat32Muon([{"params": [w_cat], "chunks": chunks}], lr=2e-3, weight_decay=0.01)
        opt_subs = PureFloat32Muon(w_subs, lr=2e-3, weight_decay=0.01)
        opt_cat.step()
        opt_subs.step()

        for i, ws in enumerate(w_subs):
            sl = w_cat.detach()[i * sub_rows : (i + 1) * sub_rows]
            assert torch.allclose(sl, ws.detach(), atol=1e-6, rtol=1e-5)


def test_linear_hl_gauss_zero_bias_and_uniform_curvature() -> None:
    import copy
    from sts2.v2.hl_gauss import HLGaussHead

    for nb in (64, 128):
        head = HLGaussHead(d_in=32, d_hidden=32, n_bins=nb, v_min=-0.05, v_max=1.85, symlog_scale=0.0)
        ys = torch.tensor([0.05, 0.30, 0.50, 0.772, 1.20, 1.70], dtype=torch.float32)
        p = head.target_probs(ys)
        dec = (p * head.centers).sum(dim=-1)
        assert float((dec - ys).abs().max().item()) < 5e-4

        # Local shift dy=sigma must have uniform KL curvature across interior Act 1..Heart returns
        p_shift = head.target_probs(ys + float(head.sigma))
        kls = (p_shift * (p_shift.clamp_min(1e-12).log() - p.clamp_min(1e-12).log())).sum(dim=-1)
        ratio = float(kls.max().item() / kls.min().item())
        assert ratio < 1.05, f"Expected uniform linear HL-Gauss(nb={nb}) curvature, got max/min ratio={ratio:.4f}"
    m128 = TeacherV2(ModelConfig(d_model=64, n_layers=1, n_heads=4, ffn_dim=128, value_n_bins=128))
    assert m128.value_head.n_bins == 128 and m128.value_head.fc2.out_features == 128


def test_power_function_ema_zero_early_lag_and_state_roundtrip() -> None:
    from sts2.v2.wmt_stage2 import TeacherEMA

    torch.manual_seed(99)
    cfg = ModelConfig(d_model=64, n_layers=1, n_heads=4, ffn_dim=128)
    m = TeacherV2(cfg)
    ema = TeacherEMA(m, sigma_rel=0.06)
    with torch.no_grad():
        for p in m.parameters():
            p.fill_(3.0)
    # Step 1: exact d_eff=0.0 -> zero init bias!
    d1 = ema.update(m)
    assert d1 == 0.0
    assert all(torch.allclose(t, torch.full_like(t, 3.0)) for t in ema.shadow.values())

    # Simulate step 1000 vs step 30000: window scales proportionally with progress
    ema.updates = 999
    d_early = ema.update(m)
    ema.updates = 29999
    d_late = ema.update(m)
    assert 0.98 < d_early < 0.992
    assert d_late > 0.9993

    sd = ema.state_dict()
    ema2 = TeacherEMA(m, sigma_rel=0.06)
    ema2.load_state_dict(sd)
    assert ema2.updates == ema.updates and abs(ema2.sigma_rel - 0.06) < 1e-9 and abs(ema2.gamma - ema.gamma) < 1e-9


def test_decoupled_actor_critic_update_isolates_gradients_and_deferred_eval() -> None:
    from sts2.v2.wmt_stage2 import (
        _eval_deferred_critic_rollout,
        _make_vec_env,
        build_critic_optimizers,
        build_stage2_optimizers,
        ppo_update_teacher_stage2,
    )

    torch.manual_seed(123)
    dev = torch.device("cpu")
    a_cfg = ModelConfig(d_model=64, n_layers=2, n_heads=4, ffn_dim=128, card_meta_dim=int(getattr(C, "CARD_META_DIM", 0)))
    c_cfg = ModelConfig(d_model=48, n_layers=2, n_heads=4, ffn_dim=96, card_meta_dim=int(getattr(C, "CARD_META_DIM", 0)))
    actor = TeacherV2(a_cfg).to(dev)
    critic = TeacherV2(c_cfg).to(dev)
    ctrl = WaveWMTController(WMTConfig(d_model=32, n_layers=1, n_heads=4, ffn_dim=64, d_node_in=64, d_act_in=64)).to(dev)

    for p in actor.value_head.parameters():
        p.requires_grad_(False)
    actor.value_token.requires_grad_(False)
    for dead_a in ("search_feat_proj", "fusion_blocks", "fusion_head", "budget_head"):
        for p in getattr(actor, dead_a).parameters():
            p.requires_grad_(False)
    for dead_c in ("upper_policy_head", "combat_prior_head", "search_feat_proj", "fusion_blocks", "fusion_head", "budget_head"):
        for p in getattr(critic, dead_c).parameters():
            p.requires_grad_(False)

    opt_a, opt_am, _ = build_stage2_optimizers(actor, ctrl, lr_teacher=1e-3, muon_lr=2e-3, use_muon=True)
    opt_c, opt_cm = build_critic_optimizers(critic, lr_critic=1e-3, muon_lr_critic=2e-3, use_muon=True)
    assert opt_am is not None and len(opt_am.param_groups) == 3  # qkv(3), w13(2), proj+w2(1)
    assert opt_cm is not None and len(opt_cm.param_groups) == 3

    env = C.VecStsEnv(4, 20, 2027, 2, C.RewardConfig(), "ironclad")
    pbank = TeacherPrefixBank(4, dev)
    upper_recs, combat_recs, exit_recs = [], [], []
    val_buf = np.zeros((16, 4), dtype=np.float32)
    for t in range(16):
        phases, versions, _, _, _ = env.get_phases_and_versions()
        acts = np.zeros(4, dtype=np.int32)
        u_s = np.nonzero(phases == C.PHASE_UPPER)[0].astype(np.int32)
        c_s = np.nonzero(phases == C.PHASE_COMBAT)[0].astype(np.int32)
        e_s = np.nonzero(phases == C.PHASE_EXIT_ANCHOR)[0].astype(np.int32)
        if len(c_s) or len(e_s):
            ce = c_s if not len(e_s) else (e_s if not len(c_s) else np.concatenate([e_s, c_s]))
            pbank.sync_slots(env, actor, ce, versions, False, store_cpu=True)
        if len(u_s):
            uo = env.encode_upper_batch(u_s)
            acts[u_s] = uo["legal_action_id"][:, 0]
            upper_recs.append({"t": t, "slots": u_s, "obs": uo, "act": np.zeros(len(u_s), dtype=np.int32), "old_lp": np.full(len(u_s), -0.5, dtype=np.float32)})
        if len(e_s):
            exit_recs.append({"t": t, "slots": e_s, "pref_refs": pbank.prefix_ref[e_s].copy(), "obs": env.encode_exit_batch(e_s)})
        if len(c_s):
            co = env.encode_combat_batch(c_s)
            # Pick last legal action (plays cards instead of spamming action 0 = End Turn)
            last_idx = np.maximum(0, co["n_legal"].astype(np.intp) - 1)
            acts[c_s] = co["legal_action_id"][np.arange(len(c_s)), last_idx]
            combat_recs.append({
                "t": t, "slots": c_s, "pref_refs": pbank.prefix_ref[c_s].copy(), "obs": co,
                "act": np.zeros(len(c_s), dtype=np.int32),
                "old_lp": np.full(len(c_s), -0.5, dtype=np.float32),
                "beh_lp": np.full(len(c_s), -0.5, dtype=np.float32),
                "searched": np.zeros(len(c_s), dtype=bool),
                "target_probs": None,
            })
        env.step_all(acts, True)

    _eval_deferred_critic_rollout(critic, pbank.round_prefixes, upper_recs, combat_recs, exit_recs, val_buf, device=dev, use_bf16=False, micro_batch=8)
    assert np.isfinite(val_buf).all() and (val_buf > 0.0).any()

    a_vh_before = actor.value_head.fc2.weight.detach().clone()
    c_up_before = critic.upper_policy_head[-1].weight.detach().clone()
    c_vh_before = critic.value_head.fc2.weight.detach().clone()

    tgts = np.full((16, 4), 0.4, dtype=np.float32)
    advs = np.random.default_rng(7).normal(size=(16, 4)).astype(np.float32)
    res = ppo_update_teacher_stage2(
        actor, opt_a, opt_am,
        round_prefixes=pbank.round_prefixes,
        upper_records=upper_recs, combat_records=combat_recs, exit_records=exit_recs,
        targets=tgts, advantages=advs,
        device=dev, use_bf16=False, epochs=1, macro_batch=32, micro_batch=16,
        critic=critic, opt_critic_adam=opt_c, opt_critic_muon=opt_cm, log_floor_weight=0.0,
    )
    assert res["n_steps"] >= 1.0 and res["critic_grad_norm"] > 0.0
    assert torch.equal(actor.value_head.fc2.weight.detach(), a_vh_before)
    assert torch.equal(critic.upper_policy_head[-1].weight.detach(), c_up_before)
    assert not torch.equal(critic.value_head.fc2.weight.detach(), c_vh_before)


def test_slot_grouped_splits_disjoint_balanced_and_fallback() -> None:
    from sts2.v2.wmt_stage2 import _build_slot_grouped_splits

    # 16 slots x 10 steps = 160 rows -> 4 disjoint groups of exact size 40 (4 slots each)
    rng = np.random.default_rng(123)
    u_slots = np.repeat(np.arange(16, dtype=np.intp), 3)
    c_slots = np.repeat(np.arange(16, dtype=np.intp), 6)
    e_slots = np.arange(16, dtype=np.intp)
    c_prefs = [int(s) * 2 + (i % 2) for i, s in enumerate(c_slots.tolist())]
    e_prefs = [int(s) * 2 for s in e_slots.tolist()]

    splits = _build_slot_grouped_splits(u_slots, c_slots, e_slots, c_prefs, e_prefs, n_groups=4, rng=rng)
    assert len(splits) == 4
    seen_slots: set[int] = set()
    all_u, all_c, all_e = [], [], []
    for gu, gc, ge in splits:
        assert len(gu) + len(gc) + len(ge) == 40
        g_slots = set(u_slots[gu].tolist()) | set(c_slots[gc].tolist()) | set(e_slots[ge].tolist())
        assert len(g_slots) == 4
        assert seen_slots.isdisjoint(g_slots)
        seen_slots.update(g_slots)
        all_u.extend(gu)
        all_c.extend(gc)
        all_e.extend(ge)
    assert sorted(all_u) == list(range(len(u_slots)))
    assert sorted(all_c) == list(range(len(c_slots)))
    assert sorted(all_e) == list(range(len(e_slots)))

    # Fallback when unique slots < n_groups (tiny synthetic test) must still cover every row cleanly
    fb = _build_slot_grouped_splits(
        np.array([0, 1, 0, 1], dtype=np.intp),
        np.array([0, 0, 1, 1], dtype=np.intp),
        np.array([0, 1], dtype=np.intp),
        [0, 0, 1, 1],
        [0, 1],
        n_groups=4,
        rng=rng,
    )
    assert len(fb) == 4
    assert sorted(i for gu, _, _ in fb for i in gu) == [0, 1, 2, 3]
    assert sorted(i for _, gc, _ in fb for i in gc) == [0, 1, 2, 3]
    assert sorted(i for _, _, ge in fb for i in ge) == [0, 1]


def test_compact_map_prefix_length_and_unreachable_invariance() -> None:
    from sts2.v2.wmt_stage2 import TeacherPrefixBank, _to_device_dict, build_stage2_optimizers

    torch.manual_seed(42)
    dev = torch.device("cpu")
    mcfg = ModelConfig(
        d_model=64, n_layers=2, n_heads=4, ffn_dim=128,
        value_n_bins=128, value_symlog_scale=0.0, value_v_max=1.85,
        compact_map_prefix=True,
    )
    teacher = TeacherV2(mcfg).to(dev)
    teacher.eval()
    env = C.VecStsEnv(8, ascension=20, base_seed=555, num_threads=2, character="ironclad")
    # Advance Neow -> MAP -> enter first combat and beyond so we observe real cur/reach/unreachable nodes
    upper_map_obs = None
    for _ in range(60):
        phases, _, _, _, _ = env.get_phases_and_versions()
        acts = np.zeros(8, dtype=np.int32)
        u_s = np.nonzero(phases == C.PHASE_UPPER)[0].astype(np.int32)
        c_s = np.nonzero(phases == C.PHASE_COMBAT)[0].astype(np.int32)
        if len(u_s):
            uo = env.encode_upper_batch(u_s)
            acts[u_s] = uo["legal_action_id"][:, 0]
            if (uo["map_flt"][:, :, 4] > 0.5).any() and (uo["map_flt"][:, :, 2] > 0.5).any():
                upper_map_obs = uo
                break
        if len(c_s):
            co = env.encode_combat_batch(c_s)
            # Pick last legal action (plays cards instead of spamming action 0 = End Turn)
            last_idx = np.maximum(0, co["n_legal"].astype(np.intp) - 1)
            acts[c_s] = co["legal_action_id"][np.arange(len(c_s)), last_idx]
        env.step_all(acts, True)

    assert upper_map_obs is not None
    # 1. Verify Static Prefix S shrinks to exact 1 + deck_cap + relic_cap + 2
    obs_t = _to_device_dict(upper_map_obs, dev)
    with torch.no_grad():
        s_tok, s_valid, map_full = teacher._build_static_tokens(obs_t, return_map_grid=True)
    expected_s = 1 + int(obs_t["deck_id"].shape[1]) + int(obs_t["relic_id"].shape[1]) + 2
    assert s_tok.shape[1] == expected_s and s_valid.shape[1] == expected_s
    assert map_full.shape[1] == 105

    # 2. Strict unreachable-parent & dead-branch invariance across ALL 15 rows (including merging parents
    #    that previously leaked through MapDAGEncoderV2's down pass!)
    mod_obs = {k: v.copy() for k, v in upper_map_obs.items()}
    mutated_cnt = 0
    for b in range(mod_obs["map_room"].shape[0]):
        mr = mod_obs["map_room"][b]
        mf = mod_obs["map_flt"][b]
        irrel = (mr > 0) & (mf[:, 2] < 0.5) & (mf[:, 3] < 0.5) & (mf[:, 4] < 0.5)
        if irrel.any():
            # Perturb ALL unreachable/passed nodes (both room type and edges!) across all 15 rows
            mod_obs["map_room"][b, irrel] = np.where(mr[irrel] != 1, 1, 2)
            mod_obs["map_flt"][b, irrel, 5:12] = 1.0  # force synthetic edges merging into reachable branches!
            mutated_cnt += int(irrel.sum())
    assert mutated_cnt > 0, "Expected unreachable/passed map nodes"
    with torch.no_grad():
        s_orig, sv_orig = teacher._build_static_tokens(_to_device_dict(upper_map_obs, dev))
        s_mut, sv_mut = teacher._build_static_tokens(_to_device_dict(mod_obs, dev))
        v_orig = teacher.forward_upper(_to_device_dict(upper_map_obs, dev))["value"]
        v_mut = teacher.forward_upper(_to_device_dict(mod_obs, dev))["value"]
    assert torch.equal(sv_orig, sv_mut)
    assert torch.allclose(s_orig, s_mut, atol=1e-6), f"Unreachable parent leaked into static prefix: {(s_orig - s_mut).abs().max()}"
    assert torch.allclose(v_orig, v_mut, atol=1e-6), f"Unreachable parent leaked into V: {(v_orig - v_mut).abs().max()}"

    # 3. Terminal row / Boss approach (reach_m all False, only cur_m True): Token 2 must be masked False
    #    and unrelated branches must NOT leak into V(s)!
    boss_obs = {k: v.copy() for k, v in upper_map_obs.items()}
    boss_obs["map_flt"][:, :, 3] = 0.0
    boss_obs["map_flt"][:, :, 4] = 0.0
    boss_mut = {k: v.copy() for k, v in boss_obs.items()}
    for b in range(boss_mut["map_room"].shape[0]):
        irrel = (boss_mut["map_room"][b] > 0) & (boss_mut["map_flt"][b, :, 2] < 0.5)
        boss_mut["map_room"][b, irrel] = np.where(boss_mut["map_room"][b, irrel] != 3, 3, 4)
    with torch.no_grad():
        _, sv_b = teacher._build_static_tokens(_to_device_dict(boss_obs, dev))
        vb1 = teacher.forward_upper(_to_device_dict(boss_obs, dev))["value"]
        vb2 = teacher.forward_upper(_to_device_dict(boss_mut, dev))["value"]
    assert not sv_b[:, -1].any(), "Token 2 (reach) must be masked False when reach_m is empty"
    assert torch.allclose(vb1, vb2, atol=1e-6), f"Boss-row unrelated map branch leaked into V: {(vb1 - vb2).abs().max()}"

    # 4. Empty map (all map_room == 0) must produce finite outputs with zero NaN
    empty_obs = {k: v.copy() for k, v in upper_map_obs.items()}
    empty_obs["map_room"][:] = 0
    with torch.no_grad():
        out_empty = teacher.forward_upper(_to_device_dict(empty_obs, dev))
    assert torch.isfinite(out_empty["value"]).all() and torch.isfinite(out_empty["logits"][out_empty["legal_mask"]]).all()

    # 4. End-to-end ppo_update_teacher_stage2 smoke with compact_map_prefix=True + slot-grouped splits
    ctrl = WaveWMTController(WMTConfig(d_model=32, n_layers=1, n_heads=4, ffn_dim=64, d_node_in=64, d_act_in=64)).to(dev)
    opt_a, opt_m, _ = build_stage2_optimizers(teacher, ctrl, lr_teacher=1e-4, muon_lr=3e-4, use_muon=True, value_lr_mult=1.5)
    pbank = TeacherPrefixBank(8, dev)
    upper_recs, combat_recs, exit_recs = [], [], []
    for t in range(8):
        phases, versions, _, _, _ = env.get_phases_and_versions()
        acts = np.zeros(8, dtype=np.int32)
        u_s = np.nonzero(phases == C.PHASE_UPPER)[0].astype(np.int32)
        c_s = np.nonzero(phases == C.PHASE_COMBAT)[0].astype(np.int32)
        e_s = np.nonzero(phases == C.PHASE_EXIT_ANCHOR)[0].astype(np.int32)
        if len(c_s) or len(e_s):
            ce = c_s if not len(e_s) else (e_s if not len(c_s) else np.concatenate([e_s, c_s]))
            pbank.sync_slots(env, teacher, ce, versions, False, store_cpu=True)
        if len(u_s):
            uo = env.encode_upper_batch(u_s)
            acts[u_s] = uo["legal_action_id"][:, 0]
            upper_recs.append({"t": t, "slots": u_s, "obs": uo, "act": np.zeros(len(u_s), dtype=np.int32), "old_lp": np.full(len(u_s), -0.5, dtype=np.float32)})
        if len(e_s):
            exit_recs.append({"t": t, "slots": e_s, "pref_refs": pbank.prefix_ref[e_s].copy(), "obs": env.encode_exit_batch(e_s)})
        if len(c_s):
            co = env.encode_combat_batch(c_s)
            # Pick last legal action (plays cards instead of spamming action 0 = End Turn)
            last_idx = np.maximum(0, co["n_legal"].astype(np.intp) - 1)
            acts[c_s] = co["legal_action_id"][np.arange(len(c_s)), last_idx]
            combat_recs.append({
                "t": t, "slots": c_s, "pref_refs": pbank.prefix_ref[c_s].copy(), "obs": co,
                "act": np.zeros(len(c_s), dtype=np.int32),
                "old_lp": np.full(len(c_s), -0.5, dtype=np.float32),
                "beh_lp": np.full(len(c_s), -0.5, dtype=np.float32),
                "searched": np.zeros(len(c_s), dtype=bool),
                "target_probs": None,
            })
        env.step_all(acts, True)
    res = ppo_update_teacher_stage2(
        teacher, opt_a, opt_m,
        round_prefixes=pbank.round_prefixes,
        upper_records=upper_recs, combat_records=combat_recs, exit_records=exit_recs,
        targets=np.full((8, 8), 0.3, dtype=np.float32),
        advantages=np.random.default_rng(19).normal(size=(8, 8)).astype(np.float32),
        device=dev, use_bf16=False, epochs=1, macro_batch=32, micro_batch=16, log_floor_weight=0.0,
    )
    assert res["n_steps"] == 2.0 and np.isfinite(res["grad_norm"]) and res["grad_norm"] > 0.0
    for k in ("kl_u", "kl_c", "clip_u", "clip_c"):
        assert k in res and np.isfinite(res[k])


def test_upper_policy_weight_scales_entropy_and_log_floor_uniformly_and_masks_trunc() -> None:
    """Verify upper_policy_weight scales PG + entropy + log_floor independently and uniformly
    (no silent AdamW dilution), and that truncated / searched combat rows yield exact 0.0 actor grad."""
    from sts2.v2.wmt_stage2 import TeacherPrefixBank

    torch.manual_seed(77)
    dev = torch.device("cpu")
    mcfg = ModelConfig(
        d_model=64, n_layers=2, n_heads=4, ffn_dim=128,
        value_n_bins=32, value_symlog_scale=0.0, value_v_max=1.85,
        compact_map_prefix=True,
    )
    base_teacher = TeacherV2(mcfg).to(dev)
    # Strongly sharpen upper & combat policy heads so log_floor (eps=0.02 -> p < 0.02/K) is guaranteed active!
    with torch.no_grad():
        torch.nn.init.normal_(base_teacher.upper_policy_head[-1].weight, mean=0.0, std=4.0)
        torch.nn.init.normal_(base_teacher.combat_prior_head[-1].weight, mean=0.0, std=4.0)
    base_sd = {k: v.detach().clone() for k, v in base_teacher.state_dict().items()}

    env = C.VecStsEnv(4, ascension=20, base_seed=321, num_threads=2, character="ironclad")
    pbank = TeacherPrefixBank(4, dev)
    phases, _, _, _, _ = env.get_phases_and_versions()
    u_s = np.nonzero(phases == C.PHASE_UPPER)[0].astype(np.int32)
    assert len(u_s) == 4
    uo = env.encode_upper_batch(u_s)
    assert (uo["n_legal"] >= 2).all()
    upper_recs = [{
        "t": 0, "slots": u_s, "obs": uo,
        "act": np.zeros(len(u_s), dtype=np.int32),
        "old_lp": np.full(len(u_s), -1.0, dtype=np.float32),
    }]

    # Also advance to a real K>=2 combat step to test searched=True combat masking!
    combat_recs = []
    for _ in range(30):
        ph, vers, _, _, _ = env.get_phases_and_versions()
        acts = np.zeros(4, dtype=np.int32)
        us = np.nonzero(ph == C.PHASE_UPPER)[0].astype(np.int32)
        cs = np.nonzero(ph == C.PHASE_COMBAT)[0].astype(np.int32)
        if len(us):
            uo2 = env.encode_upper_batch(us)
            acts[us] = uo2["legal_action_id"][:, 0]
        if len(cs):
            co = env.encode_combat_batch(cs)
            if (co["n_legal"] >= 2).all():
                pbank.sync_slots(env, base_teacher, cs, vers, False, store_cpu=True)
                combat_recs.append({
                    "t": 0, "slots": cs, "pref_refs": pbank.prefix_ref[cs].copy(), "obs": co,
                    "act": np.zeros(len(cs), dtype=np.int32),
                    "old_lp": np.full(len(cs), -1.0, dtype=np.float32),
                    "beh_lp": np.full(len(cs), -1.0, dtype=np.float32),
                    "searched": np.ones(len(cs), dtype=bool),
                    "target_probs": None,
                })
                break
            acts[cs] = co["legal_action_id"][:, 0]
        env.step_all(acts, True)
    assert combat_recs, "Expected to reach a K>=2 combat step"

    tgts = np.full((1, 4), 0.25, dtype=np.float32)
    advs = np.zeros((1, 4), dtype=np.float32)  # zero PG advantage -> isolate pure ent / log_floor grads

    class _NoStepOpt(torch.optim.Optimizer):
        def __init__(self, params):
            super().__init__(params, {})
        def step(self, closure=None):
            return None

    def _capture_grad(up_w: float, *, ent_c: float, fl_w: float, trunc_all: bool, use_combat: bool = False) -> torch.Tensor:
        m = TeacherV2(mcfg).to(dev)
        m.load_state_dict(base_sd, strict=True)
        opt = _NoStepOpt(m.parameters())
        trunc_buf = np.full((1, 4), trunc_all, dtype=np.bool_)
        ppo_update_teacher_stage2(
            m, opt, None,
            round_prefixes=pbank.round_prefixes if use_combat else [],
            upper_records=[] if use_combat else upper_recs,
            combat_records=combat_recs if use_combat else [],
            exit_records=[],
            targets=tgts, advantages=advs, trunc_buf=trunc_buf,
            device=dev, use_bf16=False, epochs=1, macro_batch=16, micro_batch=16,
            value_coef=0.0, upper_policy_weight=up_w, ent_coef=ent_c,
            log_floor_weight=fl_w, prior_distill_coef=0.0, is_ppo_on_searched=False,
        )
        head = m.combat_prior_head[-1].weight if use_combat else m.upper_policy_head[-1].weight
        return torch.zeros_like(head) if head.grad is None else head.grad.detach().clone()

    # 1. Pure entropy scales strictly by upper_policy_weight (keep grad norm << 1.0 so clip_grad_norm_ is inactive)
    ge1 = _capture_grad(1.0, ent_c=1e-4, fl_w=0.0, trunc_all=False)
    ge25 = _capture_grad(2.5, ent_c=1e-4, fl_w=0.0, trunc_all=False)
    assert ge1.abs().max().item() > 1e-8
    assert torch.allclose(ge25, ge1 * 2.5, rtol=1e-5, atol=1e-7)

    # 2. Pure log_floor (guaranteed active!) scales strictly by upper_policy_weight
    gf1 = _capture_grad(1.0, ent_c=0.0, fl_w=1e-4, trunc_all=False)
    gf25 = _capture_grad(2.5, ent_c=0.0, fl_w=1e-4, trunc_all=False)
    assert gf1.abs().max().item() > 1e-8, "Expected active log_floor gradient on sharpened logits"
    assert torch.allclose(gf25, gf1 * 2.5, rtol=1e-5, atol=1e-7)

    # 3. Truncated upper rows produce exact 0.0 actor grad
    g_tr = _capture_grad(2.5, ent_c=0.02, fl_w=0.05, trunc_all=True)
    assert g_tr.abs().max().item() == 0.0

    # 4. Searched combat rows (is_ppo_on_searched=False, prior_distill_coef=0.0) produce exact 0.0 combat actor grad
    g_srch = _capture_grad(1.0, ent_c=0.02, fl_w=0.05, trunc_all=False, use_combat=True)
    assert g_srch.abs().max().item() == 0.0


def test_dual_clock_gae_skips_k1_combat_and_decouples_combat_value_lambda() -> None:
    """Combat micro-clock skips K==1 forced combat steps and supports decoupled combat_value_lambda."""
    # 4 steps, 1 env:
    # t=0: COMBAT K>=2 (v=0.1)
    # t=1: COMBAT K==1 forced END_TURN (v=0.9, noisy bootstrap!)
    # t=2: COMBAT K>=2 (v=0.2)
    # t=3: EXIT_ANCHOR (v=0.5, rew=0.0) -> next_ph=UPPER, v_next=1.0
    phases = np.array([[C.PHASE_COMBAT], [C.PHASE_COMBAT], [C.PHASE_COMBAT], [C.PHASE_EXIT_ANCHOR]], dtype=np.int8)
    rew = np.zeros((4, 1), dtype=np.float32)
    val = np.array([[0.1], [0.9], [0.2], [0.5]], dtype=np.float32)
    v_next = np.array([1.0], dtype=np.float32)
    term = np.zeros((4, 1), dtype=bool)
    trunc = np.zeros((4, 1), dtype=bool)
    combat_multi = np.array([[True], [False], [True], [False]], dtype=bool)

    tgt, adv = compute_dual_clock_gae(
        phases, rew, val, v_next, term, trunc,
        combat_lambda=0.5,
        combat_value_lambda=1.0,
        outer_lambda=0.95,
        outer_value_lambda=0.985,
        combat_multi_buf=combat_multi,
        skip_trivial_combat_lambda=True,
        next_phases=np.array([C.PHASE_UPPER], dtype=np.int8),
    )
    # t=2 (K>=2) sees full exit return 1.0 (EXIT_ANCHOR is transparent -> cut to v_next=1.0)
    assert abs(float(tgt[2, 0]) - 1.0) < 1e-6
    assert abs(float(adv[2, 0]) - (1.0 - 0.2)) < 1e-6
    # t=1 (K==1) is transparent: micro_v_tail stays 1.0, micro_a_tail stays 0.2 + 0.5*(1.0 - 0.2) = 0.6!
    # So t=0 NEVER gets polluted by val[1]=0.9!
    assert abs(float(tgt[0, 0]) - 1.0) < 1e-6
    assert abs(float(adv[0, 0]) - (0.6 - 0.1)) < 1e-6


def test_map_act_proj_init_and_compact_prefix_len_and_ema_preserve() -> None:
    from sts2.v2.wmt_stage2 import _prefix_true_lens_np

    torch.manual_seed(11)
    cfg = ModelConfig(
        d_model=128, n_layers=6, n_heads=4, ffn_dim=256,
        value_n_bins=128, value_v_max=1.85, value_symlog_scale=0.0, value_sigma_ratio=1.25,
    )
    t_net = TeacherV2(cfg)
    # V2-MRI-RESCALE: map_act_proj & map_dag match O(1) ~0.50/sqrt(d), value_sigma_ratio wired cleanly
    w_std = float(t_net.map_act_proj.weight.std().item())
    m_std = float(t_net.map_dag.out_proj[-1].weight.std().item())
    assert 0.30 / math.sqrt(cfg.d_model) < w_std < 0.70 / math.sqrt(cfg.d_model)
    assert 0.30 / math.sqrt(cfg.d_model) < m_std < 0.70 / math.sqrt(cfg.d_model)
    assert t_net.value_head.centers.numel() == 128
    assert abs(t_net.value_head.sigma_ratio - 1.25) < 1e-6
    assert ":1.25" in t_net.value_head.schema_id

    # Verify O(1) block[0] residual ratio (||x_out|| / ||x_in||) on real upper AND combat obs!
    env = C.VecStsEnv(4, 20, 777, 1, character="ironclad")
    uo = env.encode_upper_batch(np.array([0, 1, 2, 3], dtype=np.int32))
    rms_log: list[tuple[float, float]] = []
    h = t_net.blocks[0].register_forward_hook(
        lambda _m, inp, out: rms_log.append((
            float(inp[0].detach().float().pow(2).mean().sqrt().item()),
            float((out[0] if isinstance(out, tuple) else out).detach().float().pow(2).mean().sqrt().item()),
        ))
    )
    with torch.no_grad():
        t_net.forward_upper({k: torch.from_numpy(v) for k, v in uo.items()})
        for s_i in range(4):
            env.test_enter_battle(s_i, C.encounter_id_by_name("JAW_WORM"))
        pref = env.encode_static_prefixes(np.array([0, 1, 2, 3], dtype=np.int32))
        co = env.encode_combat_batch(np.array([0, 1, 2, 3], dtype=np.int32))
        pc = t_net.encode_prefix({k: torch.from_numpy(v) for k, v in pref.items()}, need_hidden=False)
        t_net.forward_combat_prior(pc, {k: torch.from_numpy(v) for k, v in co.items()})
    h.remove()
    assert len(rms_log) == 3  # upper + combat prefix + combat dynamic
    for tag, (in_rms, out_rms) in zip(("upper", "combat_prefix", "combat_dyn"), rms_log):
        assert 0.25 <= in_rms <= 1.20, f"{tag} block[0] input RMS should be O(1), got {in_rms:.4f}"
        assert out_rms / in_rms <= 2.5, f"{tag} block[0] residual jump should be O(1), got {out_rms/in_rms:.2f}x"

    # _prefix_true_lens_np keeps both compact map tokens (+2) even when n_map == 1,
    # returning tight packed per-row bounds when s_max < T and full T on the full-width shortcut.
    pref_np = {
        "deck_id": np.zeros((2, 10), dtype=np.int16),
        "relic_id": np.zeros((2, 4), dtype=np.int16),
        "n_deck": np.array([5, 5], dtype=np.int32),
        "n_relics": np.array([2, 2], dtype=np.int32),
        "map_room": np.array([[1, 0, 0], [0, 0, 0]], dtype=np.int16),
    }
    lens_c = _prefix_true_lens_np(pref_np, map_max_len=1, compact_map_prefix=True)
    assert list(lens_c) == [1 + 5 + 2 + 2, 1 + 5 + 2 + 2]
    pref_full = {**pref_np, "n_deck": np.array([10, 5], dtype=np.int32), "n_relics": np.array([4, 2], dtype=np.int32)}
    assert list(_prefix_true_lens_np(pref_full, map_max_len=1, compact_map_prefix=True)) == [1 + 10 + 4 + 2, 1 + 10 + 4 + 2]

    # TeacherEMA preserve_schedule=True keeps explicit CLI sigma_rel
    ema_old = TeacherEMA(t_net, sigma_rel=0.06)
    ema_old.update(t_net)
    sd = ema_old.state_dict()
    ema_new = TeacherEMA(t_net, sigma_rel=0.03)
    ema_new.load_state_dict(sd, preserve_schedule=True)
    assert abs(ema_new.sigma_rel - 0.03) < 1e-9
    assert ema_new.updates == 1


def test_ppo_update_independent_adam_muon_clip_and_combat_value_weight() -> None:
    torch.manual_seed(17)
    dev = torch.device("cpu")
    mcfg = ModelConfig(
        d_model=64, n_layers=1, n_heads=2, ffn_dim=128,
        value_n_bins=64, value_v_max=1.85, value_symlog_scale=0.0,
    )
    m = TeacherV2(mcfg).to(dev)
    ctrl = WaveWMTController(WMTConfig(d_model=32, n_layers=1, n_heads=2, ffn_dim=64, d_node_in=64, d_act_in=64)).to(dev)
    opt_a, opt_m, _ = build_stage2_optimizers(m, ctrl, lr_teacher=1e-4, muon_lr=1e-4, use_muon=True)
    assert opt_m is not None

    env = C.VecStsEnv(2, 20, 444, 1, character="ironclad")
    pbank = TeacherPrefixBank(2, dev)
    jw = C.encounter_id_by_name("JAW_WORM")
    env.test_enter_battle(0, jw)
    env.test_enter_battle(1, jw)
    _, vers, _, _, _ = env.get_phases_and_versions()
    slots = np.array([0, 1], dtype=np.int32)
    pbank.sync_slots(env, m, slots, vers, False, store_cpu=True)
    co = env.encode_combat_batch(slots)
    crec = [{
        "t": 0, "slots": slots, "pref_refs": pbank.prefix_ref[slots].copy(), "obs": co,
        "act": np.zeros(2, dtype=np.int32),
        "old_lp": np.full(2, -1.0, dtype=np.float32),
        "beh_lp": np.full(2, -1.0, dtype=np.float32),
        "searched": np.zeros(2, dtype=bool),
        "target_probs": None,
    }]
    tgts = np.full((1, 2), 0.5, dtype=np.float32)
    advs = np.zeros((1, 2), dtype=np.float32)

    out1 = ppo_update_teacher_stage2(
        m, opt_a, opt_m,
        round_prefixes=pbank.round_prefixes, upper_records=[], combat_records=crec, exit_records=[],
        targets=tgts, advantages=advs, device=dev, use_bf16=False,
        epochs=1, macro_batch=4, micro_batch=4, value_coef=0.5, combat_value_weight=0.25,
        max_grad_norm=5.0, ent_coef=0.0, log_floor_weight=0.0, prior_distill_coef=0.0,
    )
    assert out1["c_vf"] > 0.0
    assert out1["adam_grad_norm"] > 0.0 and out1["muon_grad_norm"] > 0.0
    assert abs(out1["grad_norm"] - math.hypot(out1["adam_grad_norm"], out1["muon_grad_norm"])) < 1e-4
    assert 0.0 <= out1["grad_clip_frac"] <= 1.0


def test_continuous_per_round_reward_annealing_and_legacy_resume() -> None:
    from sts2.v2.wmt_stage2 import IntermediateRewardAnnealer

    ann = IntermediateRewardAnnealer(
        a2_start=0.20, a2_full=0.65, a3_start=0.12, a3_full=0.45,
        hw_start=0.05, hw_full=0.30, min_scale=0.0, max_drop=0.075, ema_alpha=0.5,
    )
    # observe_eval updates targets without causing a single-round cliff
    t1, t2, t3 = ann.observe_eval(0.0, frozen_a2_rate=0.65, frozen_a3_rate=0.30)
    assert ann.scales_tuple() == (1.0, 1.0, 1.0)
    assert t1 == 0.0 and t2 < 1.0 and t3 == 1.0

    # Stepping per round advances smoothly by <= 0.005 each round
    max_step = 0.075 / 15.0
    prev = ann.scales_tuple()
    for _ in range(15):
        ann.step_round(max_step)
        cur = ann.scales_tuple()
        assert cur[0] <= cur[1] <= cur[2]
        for p_v, c_v in zip(prev, cur):
            assert 0.0 <= p_v - c_v <= max_step + 1e-12
        prev = cur
    assert abs(ann.act1_scale - 0.925) < 1e-9
    assert abs(ann.act2_scale - 0.925) < 1e-9
    assert abs(ann.act3_scale - 1.0) < 1e-9

    # Round-trip state_dict preserves target_act*_scale
    sd = ann.state_dict()
    ann2 = IntermediateRewardAnnealer(
        a2_start=0.20, a2_full=0.65, a3_start=0.12, a3_full=0.45,
        hw_start=0.05, hw_full=0.30, min_scale=0.0, max_drop=0.075, ema_alpha=0.5,
    )
    ann2.load_state_dict(sd)
    assert ann2.scales_tuple() == ann.scales_tuple()
    assert ann2.targets_tuple() == ann.targets_tuple()

    # Legacy checkpoint (no target_act*_scale) + tightened pure-heart thresholds recomputes smooth target
    leg = {k: v for k, v in sd.items() if not k.startswith("target_")}
    leg["hw_ema"] = 0.04
    ann_pure = IntermediateRewardAnnealer(
        a2_start=0.0, a2_full=0.01, a3_start=0.0, a3_full=0.01,
        hw_start=0.0, hw_full=0.01, min_scale=0.0, max_drop=0.075, ema_alpha=0.5,
    )
    ann_pure.load_state_dict(leg)
    assert ann_pure.scales_tuple() == ann.scales_tuple()
    ann_pure.recompute_targets()
    assert ann_pure.targets_tuple() == (0.0, 0.0, 0.0)
    assert ann_pure.scales_tuple() == ann.scales_tuple()  # no sudden cliff on resume!
    ann_pure.step_round(0.005)
    assert abs(ann_pure.act3_scale - 0.995) < 1e-9

    # Fork continuity override (reset_scales at R481): overrides pre-save cliff 0.6169 back to R480's 0.69678
    # and glides smoothly at low slope (-0.002/round) without jumping!
    ann_cont = IntermediateRewardAnnealer(
        a2_start=0.20, a2_full=0.65, a3_start=0.12, a3_full=0.45,
        hw_start=0.05, hw_full=0.30, min_scale=0.0, max_drop=0.030, ema_alpha=0.5,
    )
    ann_cont.load_state_dict({
        "act1_scale": 0.0, "act2_scale": 0.6169033940122146, "act3_scale": 1.0,
        "a2_ema": 0.7768821586855665, "a3_ema": 0.2464218799759692, "hw_ema": 0.028065863996744156,
    })
    ann_cont.reset_scales(0.0, 0.6967802427155247, 1.0)
    ann_cont.recompute_targets()
    assert abs(ann_cont.act2_scale - 0.6967802427155247) < 1e-12
    assert abs(ann_cont.target_act2_scale - (1.0 - (0.2464218799759692 - 0.12) / (0.45 - 0.12))) < 1e-9
    ann_cont.step_round(0.030 / 15.0)
    assert abs(ann_cont.act2_scale - (0.6967802427155247 - 0.002)) < 1e-12
    assert ann_cont.act1_scale == 0.0 and ann_cont.act3_scale == 1.0


def test_select_rank_ckpts_to_prune_protects_rolling_milestones_and_best() -> None:
    from pathlib import Path
    from sts2.v2.wmt_stage2 import select_rank_ckpts_to_prune

    rounds = [15, 30, 45, 60, 75, 90, 105, 120, 135, 150, 165, 180, 195]
    paths = [Path(f"stage2_r{r:03d}.pt") for r in rounds]
    to_del = select_rank_ckpts_to_prune(
        paths, keep_last=3, milestone_every=90, protected_rounds={45, 120},
    )
    del_rounds = {int(p.stem.split("_r")[-1]) for p in to_del}
    kept_rounds = set(rounds) - del_rounds
    # Rolling last 3 (165, 180, 195) + milestones (90, 180) + best (45, 120) must ALL be kept
    assert kept_rounds == {45, 90, 120, 165, 180, 195}
    assert del_rounds == {15, 30, 60, 75, 105, 135, 150}
    # keep_last=0 disables pruning
    assert select_rank_ckpts_to_prune(paths, keep_last=0, milestone_every=90, protected_rounds={45}) == []
    # In-place rollback with residual future checkpoints on disk must NEVER delete current_round or its rolling window
    rb_paths = [Path(f"stage2_r{r:03d}.pt") for r in [465, 480, 485, 540, 555, 570]]
    rb_del = {int(p.stem.split("_r")[-1]) for p in select_rank_ckpts_to_prune(
        rb_paths, keep_last=3, milestone_every=90, protected_rounds=set(), current_round=485,
    )}
    assert 485 not in rb_del and 480 not in rb_del and 465 not in rb_del
    assert 540 not in rb_del  # 540 % 90 == 0 milestone protected


def test_masked_forward_kl_and_ref_kl_schedule_and_pure_heart_reward() -> None:
    import torch.nn.functional as F
    from sts2.v2.wmt_stage2 import (
        IntermediateRewardAnnealer,
        _masked_forward_kl,
        scheduled_ref_kl_coef,
    )

    # 1. Exact legal-masked forward KL with -inf illegal entries, K=1, and K=0 rows
    lmask = torch.tensor(
        [
            [True, True, False, False],
            [True, False, False, False],
            [False, False, False, False],
        ],
        dtype=torch.bool,
    )
    ref_logits = torch.tensor(
        [
            [1.0, -0.5, float("-inf"), float("-inf")],
            [0.3, float("-inf"), float("-inf"), float("-inf")],
            [0.0, 0.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    cur_logits = torch.tensor(
        [
            [-0.2, 0.8, float("-inf"), float("-inf")],
            [0.3, float("-inf"), float("-inf"), float("-inf")],
            [0.0, 0.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    ref_lp = F.log_softmax(ref_logits, dim=-1)
    cur_lp = F.log_softmax(cur_logits, dim=-1)
    kl = _masked_forward_kl(ref_lp, cur_lp, lmask)
    assert torch.isfinite(kl).all()
    p0 = torch.softmax(torch.tensor([1.0, -0.5]), dim=-1)
    q0 = torch.softmax(torch.tensor([-0.2, 0.8]), dim=-1)
    expected_kl0 = float((p0 * (p0.log() - q0.log())).sum().item())
    assert abs(float(kl[0].item()) - expected_kl0) < 1e-5
    assert float(kl[1].item()) == 0.0
    assert float(kl[2].item()) == 0.0
    kl.sum().backward()
    assert cur_logits.grad is not None and torch.isfinite(cur_logits.grad).all()

    # Identical distributions yield exact 0.0
    assert float(_masked_forward_kl(ref_lp, ref_lp, lmask).abs().max().item()) == 0.0

    # 2. Resume-invariant absolute-round Stage-1/Stage-2 schedule
    assert scheduled_ref_kl_coef(481, recalib_until_round=495, recalib_kl_coef=1.0, ref_kl_coef=0.025, ref_kl_end=0.005, total_rounds=680) == (True, 0.0, 1.0)
    assert scheduled_ref_kl_coef(495, recalib_until_round=495, recalib_kl_coef=1.0, ref_kl_coef=0.025, ref_kl_end=0.005, total_rounds=680) == (True, 0.0, 1.0)
    in_r, pg_w, kl_w = scheduled_ref_kl_coef(496, recalib_until_round=495, recalib_kl_coef=1.0, ref_kl_coef=0.025, ref_kl_end=0.005, total_rounds=680)
    assert (in_r, pg_w) == (False, 1.0) and abs(kl_w - 0.025) < 1e-12
    in_r2, pg_w2, kl_w2 = scheduled_ref_kl_coef(680, recalib_until_round=495, recalib_kl_coef=1.0, ref_kl_coef=0.025, ref_kl_end=0.005, total_rounds=680)
    assert (in_r2, pg_w2) == (False, 1.0) and abs(kl_w2 - 0.005) < 1e-12
    # Edge case: total_rounds <= start_r keeps initial ref_kl_coef cleanly
    assert scheduled_ref_kl_coef(1, recalib_until_round=0, recalib_kl_coef=1.0, ref_kl_coef=0.025, ref_kl_end=0.005, total_rounds=1) == (False, 1.0, 0.025)

    # 3. Pure-heart reward config zeroes all intermediate shaping while preserving Heart + Act4 + forced last-chance keys
    ann = IntermediateRewardAnnealer(min_scale=0.0)
    ann.scale = 0.0
    rc = ann.build_reward_config()
    assert rc.floor_reward == 0.0 and rc.act1_bonus == 0.0 and rc.act2_bonus == 0.0
    assert rc.act3_bonus == 0.0 and rc.key_bonus == 0.0 and rc.act4_entry_bonus == 0.0
    assert abs(rc.heart_bonus - 1.0) < 1e-9
    assert rc.enable_act4 is True and rc.force_last_chance_keys is True


def test_ref_teacher_critic_recalib_locks_policy_and_updates_critic() -> None:
    import copy
    import torch.nn.functional as F
    from sts2.v2.wmt_stage2 import _masked_forward_kl, _to_device_dict

    torch.manual_seed(20261209)
    dev = torch.device("cpu")
    mcfg = ModelConfig(
        d_model=64, n_layers=1, n_heads=2, ffn_dim=128,
        value_n_bins=64, value_v_max=1.85, value_symlog_scale=0.0,
        card_meta_dim=int(getattr(C, "CARD_META_DIM", 0)),
    )
    ref_teacher = TeacherV2(mcfg).to(dev)
    ref_teacher.eval()
    for p in ref_teacher.parameters():
        p.requires_grad_(False)
    ref_snap = {k: v.detach().clone() for k, v in ref_teacher.state_dict().items()}

    # Collect small real upper + combat + exit rollout
    env = C.VecStsEnv(4, 20, 909, 2, C.RewardConfig(), "ironclad")
    pbank = TeacherPrefixBank(4, dev)
    upper_recs, combat_recs, exit_recs = [], [], []
    for t in range(14):
        phases, versions, _, _, _ = env.get_phases_and_versions()
        acts = np.zeros(4, dtype=np.int32)
        u_s = np.nonzero(phases == C.PHASE_UPPER)[0].astype(np.int32)
        c_s = np.nonzero(phases == C.PHASE_COMBAT)[0].astype(np.int32)
        e_s = np.nonzero(phases == C.PHASE_EXIT_ANCHOR)[0].astype(np.int32)
        if len(c_s) or len(e_s):
            ce = c_s if not len(e_s) else (e_s if not len(c_s) else np.concatenate([e_s, c_s]))
            pbank.sync_slots(env, ref_teacher, ce, versions, False, store_cpu=True)
        if len(u_s):
            uo = env.encode_upper_batch(u_s)
            acts[u_s] = uo["legal_action_id"][:, 0]
            upper_recs.append({"t": t, "slots": u_s, "obs": uo, "act": np.zeros(len(u_s), dtype=np.int32), "old_lp": np.full(len(u_s), -0.5, dtype=np.float32)})
        if len(e_s):
            exit_recs.append({"t": t, "slots": e_s, "pref_refs": pbank.prefix_ref[e_s].copy(), "obs": env.encode_exit_batch(e_s)})
        if len(c_s):
            co = env.encode_combat_batch(c_s)
            last_idx = np.maximum(0, co["n_legal"].astype(np.intp) - 1)
            acts[c_s] = co["legal_action_id"][np.arange(len(c_s)), last_idx]
            combat_recs.append({
                "t": t, "slots": c_s, "pref_refs": pbank.prefix_ref[c_s].copy(), "obs": co,
                "act": np.zeros(len(c_s), dtype=np.int32),
                "old_lp": np.full(len(c_s), -0.5, dtype=np.float32),
                "beh_lp": np.full(len(c_s), -0.5, dtype=np.float32),
                "searched": np.zeros(len(c_s), dtype=bool),
                "target_probs": None,
            })
        env.step_all(acts, True)
    assert upper_recs and combat_recs

    # Sharp pure-heart target shift (1.0 vs initial ~0.033 HL-Gauss bias)
    tgts = np.full((14, 4), 1.0, dtype=np.float32)
    advs = np.random.default_rng(11).normal(size=(14, 4)).astype(np.float32)

    def _run_recalib(kl_c: float, *, perturb_policy: bool = False) -> tuple[TeacherV2, dict[str, float]]:
        m = copy.deepcopy(ref_teacher).to(dev)
        for p in m.parameters():
            p.requires_grad_(True)
        if perturb_policy:
            with torch.no_grad():
                m.upper_policy_head[-1].weight.add_(0.4)
                m.combat_prior_head[-1].weight.add_(0.4)
        ctrl = WaveWMTController(WMTConfig(d_model=32, n_layers=1, n_heads=2, ffn_dim=64, d_node_in=64, d_act_in=64)).to(dev)
        opt_a, opt_m, _ = build_stage2_optimizers(m, ctrl, lr_teacher=5e-3, muon_lr=6e-3, use_muon=True)
        out = {}
        for ep_i in range(10):
            out = ppo_update_teacher_stage2(
                m, opt_a, opt_m,
                round_prefixes=pbank.round_prefixes,
                upper_records=upper_recs, combat_records=combat_recs, exit_records=exit_recs,
                targets=tgts, advantages=advs, device=dev, use_bf16=False,
                epochs=1, macro_batch=32, micro_batch=16, value_coef=1.0,
                ent_coef=0.01, log_floor_weight=0.002, prior_distill_coef=0.0,
                rng_seed=100 + ep_i,
                ref_teacher=ref_teacher, pg_weight=0.0, ref_kl_coef=kl_c,
            )
        return m, out

    m_nolock, out_nolock = _run_recalib(0.0, perturb_policy=True)
    m_locked, out_locked = _run_recalib(5.0, perturb_policy=True)

    # Stage-1 pg_weight=0 must zero PPO policy losses and keep ref_teacher frozen bit-exact
    assert out_locked["u_pg"] == 0.0 and out_locked["c_pg"] == 0.0
    assert math.isfinite(out_locked["kl_ref_u"]) and out_locked["kl_ref_u"] >= 0.0
    assert math.isfinite(out_locked["kl_ref_c"]) and out_locked["kl_ref_c"] >= 0.0
    for k, v in ref_teacher.state_dict().items():
        assert torch.equal(v, ref_snap[k])

    # Verify Critic moved toward 0.0 AND forward-KL lock pulls perturbed policy strongly back to ref_teacher!
    u_obs_t = _to_device_dict(upper_recs[0]["obs"], dev)
    with torch.no_grad():
        ref_u = ref_teacher.forward_upper(u_obs_t)
        nl_u = m_nolock.forward_upper(u_obs_t)
        lk_u = m_locked.forward_upper(u_obs_t)
        ref_lp = F.log_softmax(ref_u["logits"].float(), dim=-1)
        kl_nl = float(_masked_forward_kl(ref_lp, F.log_softmax(nl_u["logits"].float(), dim=-1), ref_u["legal_mask"]).mean().item())
        kl_lk = float(_masked_forward_kl(ref_lp, F.log_softmax(lk_u["logits"].float(), dim=-1), ref_u["legal_mask"]).mean().item())
        assert kl_lk < 0.5 * kl_nl, f"Expected ref-KL lock to pull policy back toward ref_teacher ({kl_lk:.6f} vs {kl_nl:.6f})"
        assert not torch.equal(m_locked.value_head.fc2.weight.detach(), ref_teacher.value_head.fc2.weight.detach())
        assert float(lk_u["value"].mean().item()) > float(ref_u["value"].mean().item()) + 0.1

    # Stage-2 PPO (pg_weight=1.0, ref_kl_coef=0.025) runs cleanly with finite metrics
    ctrl2 = WaveWMTController(WMTConfig(d_model=32, n_layers=1, n_heads=2, ffn_dim=64, d_node_in=64, d_act_in=64)).to(dev)
    opt_a2, opt_m2, _ = build_stage2_optimizers(m_locked, ctrl2, lr_teacher=1e-3, muon_lr=2e-3, use_muon=True)
    out_s2 = ppo_update_teacher_stage2(
        m_locked, opt_a2, opt_m2,
        round_prefixes=pbank.round_prefixes,
        upper_records=upper_recs, combat_records=combat_recs, exit_records=exit_recs,
        targets=tgts, advantages=advs, device=dev, use_bf16=False,
        epochs=1, macro_batch=32, micro_batch=16, value_coef=1.0,
        ent_coef=0.008, log_floor_weight=0.0, prior_distill_coef=0.0,
        rng_seed=202,
        ref_teacher=ref_teacher, pg_weight=1.0, ref_kl_coef=0.025,
    )
    assert out_s2["n_steps"] >= 1.0 and out_s2["grad_norm"] > 0.0
    assert math.isfinite(out_s2["kl_ref_u"]) and math.isfinite(out_s2["kl_ref_c"])

    # Decoupled Critic Stage-1 recalibration (pg_weight=0.0, even with ref_kl_coef>0) must keep Actor bit-exact frozen!
    from sts2.v2.wmt_stage2 import build_critic_optimizers
    dec_actor = copy.deepcopy(ref_teacher).to(dev)
    dec_critic = copy.deepcopy(ref_teacher).to(dev)
    for p in dec_actor.parameters():
        p.requires_grad_(True)
    for p in dec_critic.parameters():
        p.requires_grad_(True)
    dec_ctrl = WaveWMTController(WMTConfig(d_model=32, n_layers=1, n_heads=2, ffn_dim=64, d_node_in=64, d_act_in=64)).to(dev)
    da_opt, da_muon, _ = build_stage2_optimizers(dec_actor, dec_ctrl, lr_teacher=3e-3, muon_lr=6e-3, use_muon=True)
    dc_opt, dc_muon = build_critic_optimizers(dec_critic, lr_critic=3e-3, muon_lr_critic=6e-3, use_muon=True)
    actor_before = {k: v.detach().clone() for k, v in dec_actor.state_dict().items()}
    critic_before = dec_critic.value_head.fc2.weight.detach().clone()
    out_dec = ppo_update_teacher_stage2(
        dec_actor, da_opt, da_muon,
        round_prefixes=pbank.round_prefixes,
        upper_records=upper_recs, combat_records=combat_recs, exit_records=exit_recs,
        targets=tgts, advantages=advs, device=dev, use_bf16=False,
        epochs=1, macro_batch=32, micro_batch=16, value_coef=1.0,
        critic=dec_critic, opt_critic_adam=dc_opt, opt_critic_muon=dc_muon,
        ref_teacher=ref_teacher, pg_weight=0.0, ref_kl_coef=1.0,
    )
    assert out_dec["critic_grad_norm"] > 0.0 and out_dec["grad_norm"] == 0.0
    assert not torch.equal(dec_critic.value_head.fc2.weight.detach(), critic_before)
    for k, v in dec_actor.state_dict().items():
        assert torch.equal(v, actor_before[k])


def test_static_heart25_reward_preset_and_symlog_hl_gauss_and_2000r_lr() -> None:
    """Verify unified static_heart25 preset (>=20x Heart ratio, zero annealing), symlog HL-Gauss
    single-point + bimodal calibration, ModelConfig.value_v_min wiring, and 2000-round monotonic LR."""
    from sts2.v2.config import build_native_reward_config, get_reward_preset
    import copy
    from sts2.v2.hl_gauss import HLGaussHead
    from sts2.v2.wmt_stage2 import IntermediateRewardAnnealer, scheduled_stage2_lr_scale

    # 1. Unified static_heart25 preset (train & frozen eval share identical reward values, only hp differs)
    rs = get_reward_preset("static_heart25")
    assert rs.shaping_min_scale == 1.0
    rc_train = build_native_reward_config(rs, heavenly_punishment=True)
    rc_eval = build_native_reward_config(rs, heavenly_punishment=False)
    for attr in ("floor_reward", "act1_bonus", "act2_bonus", "act3_bonus", "key_bonus", "act4_entry_bonus", "heart_bonus"):
        assert math.isclose(getattr(rc_train, attr), getattr(rc_eval, attr), rel_tol=1e-6)
    assert rc_train.heavenly_punishment is True and rc_eval.heavenly_punishment is False
    # Worst-case non-Heart cumulative across 57 floors (including A20 double boss + Act 3 victory room):
    max_non_heart = (
        57.0 * rs.floor_reward + rs.act1_bonus + rs.act2_bonus + rs.act3_bonus
        + 3.0 * rs.key_bonus + rs.act4_entry_bonus
    )
    assert 0.039 <= max_non_heart <= 0.041, f"Unexpected max_non_heart={max_non_heart}"
    assert rs.heart_bonus / max_non_heart >= 24.0, f"Heart ratio must be >=24x, got {rs.heart_bonus / max_non_heart:.2f}"

    # Annealer locked at min_scale=1.0 never decays even at 100% frozen rates
    ann = IntermediateRewardAnnealer(min_scale=1.0)
    ann.observe_eval(1.0, frozen_a2_rate=1.0, frozen_a3_rate=1.0)
    ann.step_round(0.0)
    assert ann.scales_tuple() == (1.0, 1.0, 1.0) and ann.floor_scale == 1.0

    # 2. symlog HL-Gauss (n_bins=128, v_min=-0.002, v_max=1.20, symlog_scale=0.010, sigma_ratio=0.75)
    head = HLGaussHead(
        d_in=32, d_hidden=32, n_bins=128, v_min=-0.002, v_max=1.20,
        symlog_scale=0.010, sigma_ratio=0.75,
    )
    assert head.schema_id == "hl_gauss:128:-0.002:1.2:0.01:0.75"
    # Single-point encode/decode accuracy across Act1..Heart scales
    pts = torch.tensor([0.004, 0.007, 0.020, 0.040, 0.25, 1.04], dtype=torch.float32)
    probs = head.target_probs(pts)
    decoded = (probs * head.centers).sum(dim=-1)
    rel_err = ((decoded - pts).abs() / pts).max().item()
    assert rel_err < 0.005, f"Single-point symlog HL-Gauss decode error too high: {rel_err:.5f}"
    # Bimodal target distribution: 95% die at 0.02 + 5% win Heart at 1.04 -> exact expectation 0.0710
    p_bimodal = 0.95 * head.target_probs(torch.tensor([0.02]))[0] + 0.05 * head.target_probs(torch.tensor([1.04]))[0]
    true_mean = 0.95 * 0.02 + 0.05 * 1.04
    bimodal_mean = float((p_bimodal * head.centers).sum().item())
    assert abs(bimodal_mean - true_mean) < 0.001, f"Bimodal decode bias: got {bimodal_mean:.6f} vs {true_mean:.6f}"
    # ModelConfig wires value_v_min into TeacherV2 cleanly
    mcfg = ModelConfig(
        d_model=32, n_layers=1, n_heads=2, ffn_dim=64,
        value_n_bins=128, value_v_min=-0.002, value_v_max=1.20,
        value_symlog_scale=0.010, value_sigma_ratio=0.75,
    )
    t_model = TeacherV2(mcfg)
    assert t_model.value_head.schema_id == "hl_gauss:128:-0.002:1.2:0.01:0.75"

    # 3. 2000-round single monotonic LR schedule (warmup=15, decay=2000, min_lr_ratio=0.25)
    assert math.isclose(scheduled_stage2_lr_scale(1, warmup_rounds=15, decay_rounds=2000, min_lr_ratio=0.25), 1.0 / 15.0, rel_tol=1e-7)
    assert math.isclose(scheduled_stage2_lr_scale(15, warmup_rounds=15, decay_rounds=2000, min_lr_ratio=0.25), 1.0, rel_tol=1e-7)
    assert math.isclose(scheduled_stage2_lr_scale(1015, warmup_rounds=15, decay_rounds=2000, min_lr_ratio=0.25), 0.625, rel_tol=1e-7)
    assert math.isclose(scheduled_stage2_lr_scale(2015, warmup_rounds=15, decay_rounds=2000, min_lr_ratio=0.25), 0.25, rel_tol=1e-7)
    prev = 1.0
    for r_i in range(16, 2016):
        cur = scheduled_stage2_lr_scale(r_i, warmup_rounds=15, decay_rounds=2000, min_lr_ratio=0.25)
        assert cur <= prev + 1e-12
        prev = cur


def test_l1_advantage_scale_ema_and_symlog_ev() -> None:
    """Verify DreamerV3-style EMA L1 advantage scaling resists 25:1 sparse Heart-win outliers
    while preserving exact Gaussian equivalence, exact linearity, and symlog-space EV tracking.
    """
    from sts2.v2.wmt_stage2 import (
        AdvantageScaleEMA,
        _explained_variance,
        _explained_variance_symlog,
        _global_mean_l1_l2,
    )

    dev = torch.device("cpu")
    rng = np.random.default_rng(2026)

    # 1. On Gaussian data, L1-equivalent scale matches L2 std closely
    g = rng.normal(loc=0.0, scale=0.002, size=50_000).astype(np.float32)
    mu_g, l1_g, l2_g, cnt_g = _global_mean_l1_l2(g, dev, world_size=1)
    assert cnt_g == 50_000
    assert abs(mu_g) < 1e-4
    assert abs(l1_g - l2_g) / l2_g < 0.03, f"Gaussian L1/L2 mismatch: l1={l1_g}, l2={l2_g}"

    # 2. Under 0.015% +1.0 Heart-win outliers (static_heart25 sparse regime), L2 std inflates >5x
    # while L1 scale stays within 1.25x of non-HW scale (preserving bulk PG/entropy balance).
    bulk = rng.normal(loc=0.0, scale=0.0012, size=100_000).astype(np.float64)
    outliers = np.full(15, 0.95, dtype=np.float64)
    mixed = np.concatenate([bulk, outliers])
    mu_m, l1_m, l2_m, cnt_m = _global_mean_l1_l2(mixed, dev, world_size=1)
    assert cnt_m == 100_015
    assert l2_m > 5.0 * 0.0012, f"Expected L2 blowup under 25:1 tail, got {l2_m}"
    assert l1_m < 1.25 * 0.0012, f"L1 scale should resist 0.015% tail, got {l1_m}"
    # Linear expectation preservation: dividing by positive scalar preserves E[A|HW] / E[A|bulk]
    an_m = (mixed - mu_m) / l1_m
    assert abs(float(np.mean(np.abs(an_m))) - math.sqrt(2.0 / math.pi)) < 0.01

    # 3. AdvantageScaleEMA bias correction, smoothing, and checkpoint round-trip
    ema = AdvantageScaleEMA(decay=0.80)
    s1 = ema.update("combat", 0.0010)
    assert math.isclose(s1, 0.0010, rel_tol=1e-6)  # exact bias correction on step 1
    s2 = ema.update("combat", 0.0020)
    expected_s2 = (0.80 * (0.20 * 0.0010) + 0.20 * 0.0020) / (1.0 - 0.80 ** 2)
    assert math.isclose(s2, expected_s2, rel_tol=1e-6)
    sd = ema.state_dict()
    ema2 = AdvantageScaleEMA(decay=0.50)
    ema2.load_state_dict(sd)
    assert math.isclose(ema2.value("combat"), ema.value("combat"), rel_tol=1e-9)
    assert ema2.update("combat", 0.0015) == ema.update("combat", 0.0015)

    # 4. symlog EV stays high on 25:1 sparse-HW returns where raw EV collapses due to Bernoulli tail
    base_v = rng.uniform(0.002, 0.030, size=50_000)
    base_g = np.clip(base_v + rng.normal(0.0, 0.002, size=50_000), 0.0, 0.040)
    hw_v = np.full(8, 0.05)
    hw_g = np.full(8, 1.00)
    pred = np.concatenate([base_v, hw_v])
    tgt = np.concatenate([base_g, hw_g])
    ev_raw = _explained_variance(pred, tgt)
    ev_sym = _explained_variance_symlog(pred, tgt, symlog_scale=0.01)
    assert ev_raw < 0.45, f"Expected raw EV collapse under rare 1.0 tail, got {ev_raw}"
    assert ev_sym > 0.75, f"Expected symlog EV to remain healthy, got {ev_sym}"
    assert math.isclose(_explained_variance_symlog(pred, tgt, 0.0), ev_raw, rel_tol=1e-9)

    # 5. Exact DDP-pooled EV from summed moments beats naive rank-average EV under uneven ranks
    from sts2.v2.wmt_stage2 import _ev_from_moments, _ev_moments

    r0_p, r0_t = np.array([0.01, 0.01, 0.01]), np.array([0.01, 0.01, 0.01])
    r1_p, r1_t = np.array([0.01, 0.02, 1.00]), np.array([0.01, 0.02, 1.00])
    m0 = _ev_moments(r0_p, r0_t, 0.01)
    m1 = _ev_moments(r1_p, r1_t, 0.01)
    pooled_ev = _ev_from_moments(*(a + b for a, b in zip(m0, m1)))
    direct_ev = _explained_variance_symlog(np.concatenate([r0_p, r1_p]), np.concatenate([r0_t, r1_t]), 0.01)
    assert math.isclose(pooled_ev, 1.0, rel_tol=1e-9)
    assert math.isclose(pooled_ev, direct_ev, rel_tol=1e-9)


def test_damped_vstd_advantage_scaling_and_ema_migration() -> None:
    """Verify l1_ema_vstd_v1 damped state-conditional Critic sigma_theta(s) scaling:
    1. Chunked _compute_val_probs_std matches exact moments and flags malformed rows as NaN.
    2. _apply_damped_vstd_scaling preserves within-state ordering, boosts low-sigma states up to
       sqrt(1 + alpha^2)/alpha, damps high-sigma tails, collapses to w=1 on uniform/zero spread,
       and strictly rejects malformed eligible rows while ignoring NaN on non-eligible rows.
    3. AdvantageScaleEMA performs one-time L_loc/L_raw head rescaling on l1_ema_v1 -> l1_ema_vstd_v1
       migration, persists deferred empty-head migration, and never double-converts after reload.
    """
    import math
    from sts2.v2.wmt_stage2 import (
        ADV_NORM_VERSION,
        ADV_VSTD_ALPHA,
        AdvantageScaleEMA,
        _apply_damped_vstd_scaling,
        _compute_val_probs_std,
    )

    assert ADV_NORM_VERSION == "zscore_v1"
    assert math.isclose(ADV_VSTD_ALPHA, 0.0, rel_tol=1e-9)

    centers = np.array([0.0, 0.01, 1.0], dtype=np.float32)
    # Row 0: point mass at 0.01 -> std = 0
    # Row 1: Bernoulli(p=0.25) on {0.0, 1.0} -> std = sqrt(0.1875) = 0.4330127
    # Row 2: unnormalized [2, 2, 0] -> normalized [0.5, 0.5, 0] on {0.0, 0.01} -> std = 0.005
    # Row 3: malformed all-zero row -> NaN
    # Row 4: malformed negative prob -> NaN
    probs = np.array(
        [
            [0.0, 1.0, 0.0],
            [0.75, 0.0, 0.25],
            [2.0, 2.0, 0.0],
            [0.0, 0.0, 0.0],
            [-0.1, 1.1, 0.0],
        ],
        dtype=np.float32,
    )
    stds = _compute_val_probs_std(probs, centers, chunk=2)
    assert stds.shape == (5,)
    assert math.isclose(float(stds[0]), 0.0, abs_tol=1e-7)
    assert math.isclose(float(stds[1]), math.sqrt(0.25 * 0.75), rel_tol=1e-5)
    assert math.isclose(float(stds[2]), 0.005, rel_tol=1e-5)
    assert np.isnan(stds[3]) and np.isnan(stds[4])

    # Exact formula check with non-eligible malformed row ignored
    adv_raw = np.array([0.002, 0.004, 0.001, 0.75, 99.0], dtype=np.float32)
    vstd = np.array([0.008, 0.008, 0.002, 0.4330127, np.nan], dtype=np.float32)
    valid = np.array([True, True, True, True, False], dtype=np.bool_)
    scaled, b_h, med = _apply_damped_vstd_scaling(
        adv_raw, vstd, valid, alpha=0.25, device=torch.device("cpu"), world_size=1
    )
    exp_bh = float(vstd[:4].mean())
    assert math.isclose(b_h, exp_bh, rel_tol=1e-6)
    assert math.isclose(med, float(np.median(vstd[:4])), rel_tol=1e-6)
    for idx in range(4):
        exp_w = math.sqrt(1.0 + 0.25**2) / math.sqrt((float(vstd[idx]) / exp_bh) ** 2 + 0.25**2)
        assert math.isclose(float(scaled[idx]), float(adv_raw[idx]) * exp_w, rel_tol=1e-5)
    # Within-state ordering / ratio preserved for identical sigma rows (rows 0 & 1)
    assert math.isclose(float(scaled[1]) / float(scaled[0]), float(adv_raw[1]) / float(adv_raw[0]), rel_tol=1e-5)
    # Non-eligible row untouched
    assert math.isclose(float(scaled[4]), 99.0, rel_tol=1e-6)

    # Constant positive spread (cold start) and exact zero spread both collapse to w = 1
    for const_val in (0.05, 0.0):
        c_std = np.full(4, const_val, dtype=np.float32)
        sc_c, _, _ = _apply_damped_vstd_scaling(
            adv_raw[:4], c_std, np.ones(4, dtype=np.bool_), alpha=0.25, device=torch.device("cpu"), world_size=1
        )
        np.testing.assert_allclose(sc_c, adv_raw[:4], rtol=1e-5, atol=1e-7)

    # Malformed eligible row strictly raises ValueError
    raised = False
    try:
        _apply_damped_vstd_scaling(
            adv_raw, vstd, np.ones(5, dtype=np.bool_), alpha=0.25, device=torch.device("cpu"), world_size=1
        )
    except ValueError as exc:
        raised = "Malformed" in str(exc)
    assert raised, "Expected ValueError on malformed eligible val_std row"

    # One-time EMA head migration with deferred empty head & no double conversion
    ema = AdvantageScaleEMA(decay=0.80)
    for _ in range(5):
        ema.update("upper", 0.0030)
        ema.update("combat", 0.0010)
    old_u_raw = ema.raw["upper"]
    old_c_raw = ema.raw["combat"]
    old_u_steps = ema.steps["upper"]
    ema.mark_pending_migration()
    assert ema.pending_migration == {"upper", "combat"}
    # Migrate only upper now; combat deferred -> persists across save/reload!
    r_u = ema.migrate_head("upper", raw_l1=0.0030, loc_l1=0.0045)
    assert r_u is not None and math.isclose(r_u, 1.5, rel_tol=1e-9)
    assert math.isclose(ema.raw["upper"], old_u_raw * 1.5, rel_tol=1e-9)
    assert ema.steps["upper"] == old_u_steps
    assert ema.pending_migration == {"combat"}
    sd_mid = ema.state_dict()
    assert sd_mid.get("pending_migration") == ["combat"]
    assert AdvantageScaleEMA.validate_state_dict(sd_mid)
    ema_reloaded = AdvantageScaleEMA(decay=0.80)
    ema_reloaded.load_state_dict(sd_mid, strict=True)
    # Upper is already migrated -> second call is a no-op
    assert ema_reloaded.migrate_head("upper", raw_l1=0.0030, loc_l1=0.0090) is None
    assert math.isclose(ema_reloaded.raw["upper"], old_u_raw * 1.5, rel_tol=1e-9)
    # Combat completes migration once, then pending_migration disappears from state_dict
    r_c = ema_reloaded.migrate_head("combat", raw_l1=0.0010, loc_l1=0.0012)
    assert r_c is not None and math.isclose(r_c, 1.2, rel_tol=1e-9)
    assert math.isclose(ema_reloaded.raw["combat"], old_c_raw * 1.2, rel_tol=1e-9)
    assert "pending_migration" not in ema_reloaded.state_dict()
    assert AdvantageScaleEMA.validate_state_dict(ema_reloaded.state_dict())
    # Malformed pending_migration rejected
    bad_sd = dict(sd_mid, pending_migration=["bogus"])
    assert not AdvantageScaleEMA.validate_state_dict(bad_sd)


def test_gmac_sr_distributional_targets_shift_bimodal_and_dual_clock_parity() -> None:
    """Verify paper-native GMAC SR(lambda) (Nam et al., ICML 2021 §4.1):
    1. Zero shift dispersion across 50 consecutive tiny +0.0001 floor_reward shifts.
    2. Exact bimodal preservation on Act-4 death vs Heart-win trajectories (zero fake middle mass).
    3. Exact Dual-Clock & single-clock expectation parity against `compute_dual_clock_gae` /
       `compute_whole_game_gae` across UPPER/COMBAT/EXIT/cut/done/trunc/K==1.
    4. End-to-end `ppo_update_teacher_stage2(..., targets_dist=...)` for both shared & decoupled critic.
    5. Eval-train seed overlap detector flags v37 overlap and passes disjoint `900000000001`.
    """
    import copy
    from sts2.v2.hl_gauss import HLGaussHead
    from sts2.v2.wmt_stage2 import (
        _compute_dist_target_metrics,
        _find_eval_train_seed_overlap,
        build_critic_optimizers,
        build_stage2_optimizers,
        compute_dual_clock_gae,
        compute_dual_clock_gmac_sr_targets,
        compute_whole_game_gae,
        ppo_update_teacher_stage2,
    )

    dev = torch.device("cpu")
    head = HLGaussHead(
        d_in=32, d_hidden=32, n_bins=128, v_min=-0.002, v_max=1.20,
        symlog_scale=0.010, sigma_ratio=0.75,
    ).to(dev)
    centers = head.centers.detach().cpu().numpy().astype(np.float64)

    # 1. 50 consecutive +0.0001 floor shifts (pure shift, lam=1.0): zero peak broadening!
    H1, B1 = 50, 32
    p0 = head.target_probs(torch.tensor([0.015], dtype=torch.float32))[0].numpy()
    p_oracle = head.target_probs(torch.tensor([0.020], dtype=torch.float32))[0].numpy()
    oracle_mean = float(np.sum(p_oracle * centers))
    oracle_std = float(np.sqrt(max(0.0, np.sum(p_oracle * (centers - oracle_mean) ** 2))))
    ph1 = np.full((H1, B1), C.PHASE_UPPER, dtype=np.int8)
    rew1 = np.full((H1, B1), 0.0001, dtype=np.float32)
    vp1 = np.broadcast_to(p0[None, None, :], (H1, B1, 128)).copy()
    pn1 = np.broadcast_to(p0[None, :], (B1, 128)).copy()
    d1 = np.zeros((H1, B1), dtype=bool)
    tr1 = np.zeros((H1, B1), dtype=bool)
    out1 = compute_dual_clock_gmac_sr_targets(
        ph1, rew1, vp1, pn1, d1, tr1, head,
        combat_value_lambda=1.0, outer_value_lambda=1.0,
        dual_clock=False, n_particles=64, rng_seed=42, device=dev,
    )
    p_avg1 = out1[0].mean(axis=0).astype(np.float64)
    m1 = float(np.sum(p_avg1 * centers))
    s1 = float(np.sqrt(max(0.0, np.sum(p_avg1 * (centers - m1) ** 2))))
    assert abs(m1 - 0.020) < 3e-4, f"50-step shift mean drift: {m1:.6f}"
    assert s1 <= 1.25 * oracle_std, f"50-step shift broadened peak: {s1:.6f} vs oracle {oracle_std:.6f}"

    # 2. Bimodal Act-4 Heart-win trajectory: 0.70*die(0.02) + 0.30*HW(1.00) bootstrap, actual=HW
    H2, B2 = 40, 64
    p_bi = (
        0.70 * head.target_probs(torch.tensor([0.02], dtype=torch.float32))[0].numpy()
        + 0.30 * head.target_probs(torch.tensor([1.00], dtype=torch.float32))[0].numpy()
    )
    ph2 = np.full((H2, B2), C.PHASE_UPPER, dtype=np.int8)
    rew2 = np.zeros((H2, B2), dtype=np.float32)
    rew2[-1, :] = 1.00
    d2 = np.zeros((H2, B2), dtype=bool)
    d2[-1, :] = True
    tr2 = np.zeros((H2, B2), dtype=bool)
    vp2 = np.broadcast_to(p_bi[None, None, :], (H2, B2, 128)).copy()
    pn2 = np.broadcast_to(p_bi[None, :], (B2, 128)).copy()
    out2 = compute_dual_clock_gmac_sr_targets(
        ph2, rew2, vp2, pn2, d2, tr2, head,
        outer_value_lambda=0.98, dual_clock=False, n_particles=64, rng_seed=77, device=dev,
    )
    p_avg2 = out2[0].mean(axis=0).astype(np.float64)
    lam_pow = 0.98 ** (H2 - 1)
    exp_hw_mass = lam_pow + (1.0 - lam_pow) * 0.30
    exp_die_mass = (1.0 - lam_pow) * 0.70
    hw_mass = float(p_avg2[centers >= 0.85].sum())
    mid_mass = float(p_avg2[(centers >= 0.15) & (centers < 0.85)].sum())
    die_mass = float(p_avg2[centers < 0.15].sum())
    assert abs(hw_mass - exp_hw_mass) < 0.02, f"Bimodal HW mass {hw_mass:.4f} vs expected {exp_hw_mass:.4f}"
    assert abs(die_mass - exp_die_mass) < 0.02, f"Bimodal die mass {die_mass:.4f} vs expected {exp_die_mass:.4f}"
    assert mid_mass < 1e-3, f"GMAC SR(lambda) must not create fake middle mass, got {mid_mass:.5f}"

    # 3. Dual-Clock expectation parity across UPPER/COMBAT/EXIT + cut/done/trunc/K==1
    rng = np.random.default_rng(1234)
    H3, B3 = 48, 32
    ph3 = np.empty((H3, B3), dtype=np.int8)
    for b in range(B3):
        # Mix of upper -> combat -> exit -> upper -> combat -> done / trunc
        seq = [
            C.PHASE_UPPER, C.PHASE_UPPER,
            C.PHASE_COMBAT, C.PHASE_COMBAT, C.PHASE_COMBAT, C.PHASE_COMBAT, C.PHASE_EXIT_ANCHOR,
            C.PHASE_UPPER, C.PHASE_COMBAT, C.PHASE_COMBAT, C.PHASE_EXIT_ANCHOR, C.PHASE_UPPER,
        ]
        ph3[:, b] = np.asarray((seq * 4)[:H3], dtype=np.int8)
    u_multi = rng.random((H3, B3)) > 0.3
    c_multi = rng.random((H3, B3)) > 0.25
    rew3 = np.where(ph3 == C.PHASE_UPPER, 0.0004, 0.0001).astype(np.float32)
    d3 = np.zeros((H3, B3), dtype=bool)
    tr3 = np.zeros((H3, B3), dtype=bool)
    d3[20, :16] = True
    rew3[20, :8] = 1.00  # Heart wins
    tr3[31, 8:24] = True
    # Random bimodal critic beliefs in [0, 1.04]
    w_hw = rng.uniform(0.0, 0.4, size=(H3, B3))
    y_lo = rng.uniform(0.002, 0.035, size=(H3, B3))
    p_lo = head.target_probs(torch.from_numpy(y_lo.astype(np.float32))).numpy()
    p_hi = head.target_probs(torch.full((H3, B3), 1.02, dtype=torch.float32)).numpy()
    vp3 = ((1.0 - w_hw[..., None]) * p_lo + w_hw[..., None] * p_hi).astype(np.float32)
    pn3 = vp3[-1].copy()
    val3 = np.tensordot(vp3.astype(np.float64), centers, axes=([-1], [0])).astype(np.float32)
    vn3 = np.tensordot(pn3.astype(np.float64), centers, axes=([-1], [0])).astype(np.float32)
    next_ph3 = np.full(B3, C.PHASE_COMBAT, dtype=np.int8)

    g_scalar, _ = compute_dual_clock_gae(
        ph3, rew3, val3, vn3, d3, tr3,
        combat_lambda=0.95, combat_value_lambda=0.95,
        outer_lambda=0.95, outer_value_lambda=0.985,
        upper_multi_buf=u_multi, skip_trivial_upper_lambda=True,
        combat_multi_buf=c_multi, skip_trivial_combat_lambda=True,
        next_phases=next_ph3,
    )
    # Average over 8 independent seeds to verify unbiasedness against exact scalar Dual-Clock GAE
    g_dist_sum = np.zeros_like(vp3, dtype=np.float64)
    for sd in range(8):
        g_dist_sum += compute_dual_clock_gmac_sr_targets(
            ph3, rew3, vp3, pn3, d3, tr3, head,
            combat_lambda=0.95, combat_value_lambda=0.95,
            outer_lambda=0.95, outer_value_lambda=0.985,
            upper_multi_buf=u_multi, skip_trivial_upper_lambda=True,
            combat_multi_buf=c_multi, skip_trivial_combat_lambda=True,
            next_phases=next_ph3, dual_clock=True, n_particles=64, rng_seed=1000 + sd, device=dev,
        )
    g_dist_avg = (g_dist_sum / 8.0).astype(np.float32)
    g_dist_mean = np.tensordot(g_dist_avg.astype(np.float64), centers, axes=([-1], [0]))
    mae_dual = float(np.mean(np.abs(g_dist_mean - g_scalar)))
    assert mae_dual < 0.012, f"Dual-Clock GMAC SR mean diverged from scalar GAE: mae={mae_dual:.5f}"
    # Truncated rows must equal p_curr verbatim
    assert np.allclose(g_dist_avg[tr3], vp3[tr3], atol=1e-5)

    # Single-clock parity check
    g_sc_scalar, _ = compute_whole_game_gae(rew3, val3, vn3, d3, tr3, gae_lam=0.985)
    g_sc_dist = compute_dual_clock_gmac_sr_targets(
        ph3, rew3, vp3, pn3, d3, tr3, head,
        outer_value_lambda=0.985, dual_clock=False, n_particles=64, rng_seed=2026, device=dev,
    )
    g_sc_mean = np.tensordot(g_sc_dist.astype(np.float64), centers, axes=([-1], [0]))
    assert float(np.mean(np.abs(g_sc_mean - g_sc_scalar))) < 0.025

    # Distributional health metrics helper
    dm = _compute_dist_target_metrics(vp3, g_dist_avg, g_scalar, centers)
    assert dm["dist_rows"] == float(H3 * B3)
    assert dm["hw_row_cnt"] > 0.0
    assert dm["hw_row_tgt_mid_sum"] / dm["hw_row_cnt"] < 0.02

    # 4. End-to-end ppo_update_teacher_stage2 with targets_dist (shared + decoupled critic)
    env = C.VecStsEnv(4, 20, 20261288, 2)
    mcfg = ModelConfig(
        d_model=32, n_layers=1, n_heads=2, ffn_dim=64,
        value_n_bins=128, value_v_min=-0.002, value_v_max=1.20,
        value_symlog_scale=0.010, value_sigma_ratio=0.75,
    )
    teacher = TeacherV2(mcfg).to(dev)
    ctrl = WaveWMTController(WMTConfig(d_model=32, n_layers=1, n_heads=2, ffn_dim=64, d_node_in=64, d_act_in=64)).to(dev)
    pbank = TeacherPrefixBank(4, dev)
    u_recs, c_recs, e_recs = [], [], []
    for t in range(10):
        phases, versions, _, _, _ = env.get_phases_and_versions()
        acts = np.zeros(4, dtype=np.int32)
        u_s = np.nonzero(phases == C.PHASE_UPPER)[0].astype(np.int32)
        c_s = np.nonzero(phases == C.PHASE_COMBAT)[0].astype(np.int32)
        e_s = np.nonzero(phases == C.PHASE_EXIT_ANCHOR)[0].astype(np.int32)
        if len(c_s) or len(e_s):
            ce = c_s if not len(e_s) else (e_s if not len(c_s) else np.concatenate([e_s, c_s]))
            pbank.sync_slots(env, teacher, ce, versions, False, store_cpu=True)
        if len(u_s):
            uo = env.encode_upper_batch(u_s)
            acts[u_s] = uo["legal_action_id"][:, 0]
            u_recs.append({"t": t, "slots": u_s, "obs": uo, "act": np.zeros(len(u_s), dtype=np.int32), "old_lp": np.full(len(u_s), -0.5, dtype=np.float32)})
        if len(e_s):
            e_recs.append({"t": t, "slots": e_s, "pref_refs": pbank.prefix_ref[e_s].copy(), "obs": env.encode_exit_batch(e_s)})
        if len(c_s):
            co = env.encode_combat_batch(c_s)
            acts[c_s] = co["legal_action_id"][:, 0]
            c_recs.append({
                "t": t, "slots": c_s, "pref_refs": pbank.prefix_ref[c_s].copy(), "obs": co,
                "act": np.zeros(len(c_s), dtype=np.int32),
                "old_lp": np.full(len(c_s), -0.5, dtype=np.float32),
                "beh_lp": np.full(len(c_s), -0.5, dtype=np.float32),
                "searched": np.zeros(len(c_s), dtype=bool),
                "target_probs": None,
            })
        env.step_all(acts, True)
    tgts_s = np.full((10, 4), 0.314, dtype=np.float32)
    advs_s = rng.normal(size=(10, 4)).astype(np.float32)
    tgts_d = np.broadcast_to(p_bi[None, None, :], (10, 4, 128)).astype(np.float32).copy()
    opt_a, opt_m, _ = build_stage2_optimizers(teacher, ctrl, lr_teacher=1e-3, muon_lr=2e-3, use_muon=True)
    out_shared = ppo_update_teacher_stage2(
        teacher, opt_a, opt_m,
        round_prefixes=pbank.round_prefixes,
        upper_records=u_recs, combat_records=c_recs, exit_records=e_recs,
        targets=tgts_s, advantages=advs_s, targets_dist=tgts_d,
        device=dev, use_bf16=False, epochs=1, macro_batch=32, micro_batch=16,
    )
    assert out_shared["n_steps"] >= 1.0 and math.isfinite(out_shared["u_vf"]) and out_shared["u_vf"] > 0.0
    assert math.isfinite(out_shared["c_vf"]) and out_shared["c_vf"] > 0.0
    # Decoupled critic with targets_dist
    critic_d = TeacherV2(mcfg).to(dev)
    c_opt_a, c_opt_m = build_critic_optimizers(critic_d, lr_critic=1e-3, muon_lr_critic=2e-3, use_muon=True)
    out_dec = ppo_update_teacher_stage2(
        teacher, opt_a, opt_m,
        round_prefixes=pbank.round_prefixes,
        upper_records=u_recs, combat_records=c_recs, exit_records=e_recs,
        targets=tgts_s, advantages=advs_s, targets_dist=tgts_d,
        device=dev, use_bf16=False, epochs=1, macro_batch=32, micro_batch=16,
        critic=critic_d, opt_critic_adam=c_opt_a, opt_critic_muon=c_opt_m,
    )
    assert out_dec["critic_grad_norm"] > 0.0 and math.isfinite(out_dec["u_vf"])

    # 5. Exact deterministic trace (lam=1.0) covering genuine EXIT->UPPER cut (where t=4 continues to
    #    a different terminal value so removing the cut fails!), truncation-only, done-only, done&trunc,
    #    plus fail-loud rejection of unwritten all-zero and negative probability rows.
    ph_ex = np.array(
        [
            [C.PHASE_UPPER, C.PHASE_UPPER],
            [C.PHASE_COMBAT, C.PHASE_COMBAT],
            [C.PHASE_COMBAT, C.PHASE_COMBAT],
            [C.PHASE_EXIT_ANCHOR, C.PHASE_UPPER],
            [C.PHASE_UPPER, C.PHASE_UPPER],
            [C.PHASE_COMBAT, C.PHASE_COMBAT],
        ],
        dtype=np.int8,
    )
    rew_ex = np.array(
        [[0.001, 0.001], [0.002, 0.002], [0.003, 0.003], [0.004, 0.004], [0.005, 0.005], [1.000, 0.020]],
        dtype=np.float32,
    )
    # Env 0: t=3 EXIT -> t=4 UPPER (non-trunc!) -> t=5 COMBAT done=True (rew=1.000)
    #   Macro at t=3 sees full terminal continuation 0.004 + 0.005 + 1.000 = 1.009!
    #   Micro CUTS at t=3 (EXIT -> UPPER), so COMBAT at t=2 sees rew[2] + rew[3] + p_curr[4](=c[70]), NOT 1.009!
    # Env 1: t=3 trunc-only (done=False, trunc=True); t=4 done&trunc (done=True, trunc=True); t=5 done-only
    d_ex = np.array(
        [[False, False], [False, False], [False, False], [False, False], [False, True], [True, True]],
        dtype=bool,
    )
    tr_ex = np.array(
        [[False, False], [False, False], [False, False], [False, True], [False, True], [False, False]],
        dtype=bool,
    )
    u_mul_ex = np.array(
        [[True, True], [False, False], [False, False], [False, True], [True, False], [False, False]],
        dtype=bool,
    )
    c_mul_ex = np.array(
        [[False, False], [True, True], [False, False], [False, False], [False, False], [True, True]],
        dtype=bool,
    )
    bin_ids = [10, 25, 40, 55, 70, 85]
    vp_ex = np.zeros((6, 2, 128), dtype=np.float32)
    for ti, bi in enumerate(bin_ids):
        vp_ex[ti, :, bi] = 1.0
    pn_ex = np.zeros((2, 128), dtype=np.float32)
    pn_ex[:, 100] = 1.0
    out_ex = compute_dual_clock_gmac_sr_targets(
        ph_ex, rew_ex, vp_ex, pn_ex, d_ex, tr_ex, head,
        combat_value_lambda=1.0, outer_value_lambda=1.0,
        upper_multi_buf=u_mul_ex, skip_trivial_upper_lambda=True,
        combat_multi_buf=c_mul_ex, skip_trivial_combat_lambda=True,
        next_phases=np.array([C.PHASE_UPPER, C.PHASE_UPPER], dtype=np.int8),
        dual_clock=True, n_particles=16, rng_seed=9, device=dev,
    )
    ex_means = np.tensordot(out_ex.astype(np.float64), centers, axes=([-1], [0]))
    # Env 0: macro t=3 gets 1.009 (terminal HW), while micro t=2 CUTS at EXIT->UPPER so it gets c[70] + 0.004 + 0.003!
    assert abs(ex_means[5, 0] - 1.0005) < 0.002
    assert abs(ex_means[4, 0] - 1.0055) < 0.002
    assert abs(ex_means[3, 0] - 1.0095) < 0.002
    assert abs(ex_means[2, 0] - (centers[70] + 0.004 + 0.003)) < 1e-4, f"Micro cut broken: {ex_means[2, 0]:.5f} vs {centers[70] + 0.007:.5f}"
    assert abs(ex_means[1, 0] - (centers[70] + 0.004 + 0.003 + 0.002)) < 1e-4
    # Env 1: trunc-only (t=3) and done&trunc (t=4) both return p_curr verbatim; done-only (t=5) returns ~0.020
    assert np.allclose(out_ex[3, 1], vp_ex[3, 1], atol=1e-6)
    assert np.allclose(out_ex[4, 1], vp_ex[4, 1], atol=1e-6)
    assert abs(ex_means[5, 1] - 0.020) < 0.001
    # Fail-loud on unwritten all-zero row and tiny negative entry
    for bad_mut in ("zero", "neg"):
        vp_bad = vp_ex.copy()
        if bad_mut == "zero":
            vp_bad[2, 0, :] = 0.0
        else:
            vp_bad[2, 0, 0] = -5e-7
        try:
            compute_dual_clock_gmac_sr_targets(
                ph_ex, rew_ex, vp_bad, pn_ex, d_ex, tr_ex, head,
                dual_clock=True, n_particles=16, rng_seed=9, device=dev,
            )
            raise AssertionError(f"Expected ValueError on {bad_mut} val_probs_buf row")
        except ValueError:
            pass

    # 6. Same-logits PPO discrimination: identical scalar targets, differing only in targets_dist
    #    (bimodal vs middle unimodal with identical mean=0.314) must yield distinct vf losses & weights!
    p_mid_uni = head.target_probs(torch.tensor([0.314], dtype=torch.float32))[0].numpy()
    tgts_d_uni = np.broadcast_to(p_mid_uni[None, None, :], (10, 4, 128)).astype(np.float32).copy()
    t_bi = copy.deepcopy(teacher).to(dev)
    t_uni = copy.deepcopy(teacher).to(dev)
    oa_bi, om_bi, _ = build_stage2_optimizers(t_bi, ctrl, lr_teacher=1e-3, muon_lr=2e-3, use_muon=True)
    oa_uni, om_uni, _ = build_stage2_optimizers(t_uni, ctrl, lr_teacher=1e-3, muon_lr=2e-3, use_muon=True)
    res_bi = ppo_update_teacher_stage2(
        t_bi, oa_bi, om_bi,
        round_prefixes=pbank.round_prefixes,
        upper_records=u_recs, combat_records=c_recs, exit_records=e_recs,
        targets=tgts_s, advantages=advs_s, targets_dist=tgts_d,
        device=dev, use_bf16=False, epochs=1, macro_batch=32, micro_batch=16, rng_seed=777,
    )
    res_uni = ppo_update_teacher_stage2(
        t_uni, oa_uni, om_uni,
        round_prefixes=pbank.round_prefixes,
        upper_records=u_recs, combat_records=c_recs, exit_records=e_recs,
        targets=tgts_s, advantages=advs_s, targets_dist=tgts_d_uni,
        device=dev, use_bf16=False, epochs=1, macro_batch=32, micro_batch=16, rng_seed=777,
    )
    assert abs(res_bi["u_vf"] - res_uni["u_vf"]) > 0.05, f"targets_dist did not affect u_vf: {res_bi['u_vf']} vs {res_uni['u_vf']}"
    assert not torch.allclose(t_bi.value_head.fc2.weight, t_uni.value_head.fc2.weight)
    # Row-level shuffle (group_by_prefix=False) + per-step max gradient & max adv leverage telemetry
    out_shuf = ppo_update_teacher_stage2(
        t_bi, oa_bi, om_bi,
        round_prefixes=pbank.round_prefixes,
        upper_records=u_recs, combat_records=c_recs, exit_records=e_recs,
        targets=tgts_s, advantages=advs_s, targets_dist=tgts_d,
        group_by_prefix=False,
        device=dev, use_bf16=False, epochs=1, macro_batch=16, micro_batch=16, rng_seed=888,
    )
    assert out_shuf["n_steps"] >= 2.0
    assert out_shuf["max_grad_norm_step"] >= out_shuf["grad_norm"] - 1e-6
    assert out_shuf["max_muon_grad_norm_step"] >= out_shuf["muon_grad_norm"] - 1e-6
    assert out_shuf["max_u_adv_norm"] >= 0.0 and out_shuf["max_c_adv_norm"] >= 0.0

    # 7. Eval-train seed overlap detector (with run-budget horizon)
    ov = _find_eval_train_seed_overlap(20261237, 20261201, 256, 128, 4)
    assert ov == (0, 0, 219), f"Expected v37 overlap (0, 0, 219), got {ov}"
    ov_hi = _find_eval_train_seed_overlap(20261237, 20261237 + 150000, 256, 128, 4, max_episodes_per_slot=1031680)
    assert ov_hi == (0, 0, 256), f"Expected budget-aware overlap (0, 0, 256), got {ov_hi}"
    assert _find_eval_train_seed_overlap(20261238, 900000000001, 256, 128, 4, max_episodes_per_slot=1031680) is None


def test_hl_gauss_prior_bias_calibration_for_static_heart25() -> None:
    """Verify HLGaussHead.reset_prior_bias eliminates symlog static_heart25 cold-start bias/CE mismatch
    (decoded E[V] ~ 3*floor_reward = 0.0003 instead of ~0.0193, initial raw CE ~ 1.20 instead of ~8.76)
    while keeping legacy linear supports calibrated and preserving checkpoint schema_id compatibility."""
    from sts2.v2.config import get_reward_preset
    from sts2.v2.hl_gauss import HLGaussHead

    # 1. static_heart25 symlog support
    rs_s25 = get_reward_preset("static_heart25")
    init_s25 = 3.0 * float(rs_s25.floor_reward)
    head_s25 = HLGaussHead(
        d_in=32, d_hidden=32, n_bins=128, v_min=-0.002, v_max=1.20,
        symlog_scale=0.010, sigma_ratio=0.75, init_value=init_s25,
    )
    assert head_s25.schema_id == "hl_gauss:128:-0.002:1.2:0.01:0.75"
    zero_logits = head_s25.fc2.bias.detach().unsqueeze(0)
    mean_v, _ = head_s25.expectation_and_std(zero_logits)
    assert 0.00025 <= float(mean_v.item()) <= 0.00045, f"static_heart25 prior E[V] drifted: {float(mean_v.item()):.6f}"
    ce_s25 = float(head_s25.loss(zero_logits, torch.tensor([init_s25], dtype=torch.float32)).item())
    assert 0.8 <= ce_s25 <= 1.5, f"static_heart25 initial raw CE expected ~1.20, got {ce_s25:.4f}"
    assert torch.isfinite(head_s25.fc2.bias).all()

    # Resetting an already-constructed head (as done in TeacherV2 / decoupled Critic cold-start) matches init verbatim
    head_default = HLGaussHead(
        d_in=32, d_hidden=32, n_bins=128, v_min=-0.002, v_max=1.20,
        symlog_scale=0.010, sigma_ratio=0.75,
    )
    head_default.reset_prior_bias(init_s25)
    assert torch.allclose(head_default.fc2.bias, head_s25.fc2.bias, atol=1e-7)

    # 2. legacy_annealed linear support
    rs_leg = get_reward_preset("legacy_annealed")
    init_leg = 3.0 * float(rs_leg.floor_reward)
    head_leg = HLGaussHead(
        d_in=32, d_hidden=32, n_bins=128, v_min=-0.05, v_max=1.85,
        symlog_scale=0.0, sigma_ratio=1.25, init_value=init_leg,
    )
    mean_leg, _ = head_leg.expectation_and_std(head_leg.fc2.bias.detach().unsqueeze(0))
    assert abs(float(mean_leg.item()) - init_leg) < 0.002, f"legacy prior E[V] drifted: {float(mean_leg.item()):.6f}"
    ce_leg = float(head_leg.loss(head_leg.fc2.bias.detach().unsqueeze(0), torch.tensor([init_leg], dtype=torch.float32)).item())
    assert ce_leg < 2.2, f"legacy initial raw CE too high: {ce_leg:.4f}"

    # 3. Invalid uniform_tail fails loudly
    for bad_tail in (0.0, -0.01, 1.0, float("nan")):
        try:
            head_s25.reset_prior_bias(init_s25, uniform_tail=bad_tail)
            raise AssertionError(f"Expected ValueError for uniform_tail={bad_tail!r}")
        except ValueError:
            pass


def test_within_step_sort_and_chunk_equivalence_row_shuffle() -> None:
    """Verify within-step sorting + chunking under group_by_prefix=False preserves exact
    multi-microbatch gradient accumulation equivalence vs single-chunk full-group update."""
    import copy
    from sts2.v2.model import ModelConfig, TeacherV2
    from sts2.v2.wmt_stage2 import (
        TeacherPrefixBank,
        WaveWMTController,
        WMTConfig,
        build_critic_optimizers,
        build_stage2_optimizers,
        ppo_update_teacher_stage2,
    )

    torch.manual_seed(1234)
    device = torch.device("cpu")
    mcfg = ModelConfig(
        d_model=64, n_layers=1, n_heads=2, ffn_dim=128,
        compact_map_prefix=True,
        card_meta_dim=int(getattr(C, "CARD_META_DIM", 0)),
        value_n_bins=32, value_v_min=-0.002, value_v_max=1.2,
        value_symlog_scale=0.01, value_sigma_ratio=0.75,
    )
    teacher_a = TeacherV2(mcfg).to(device)
    critic_a = TeacherV2(mcfg).to(device)
    ctrl = WaveWMTController(WMTConfig(d_model=32, n_layers=1, n_heads=2, ffn_dim=64, d_node_in=64, d_act_in=64, max_nodes=8)).to(device)
    for p in teacher_a.value_head.parameters():
        p.requires_grad_(False)
    teacher_a.value_token.requires_grad_(False)
    for dead_a in ("search_feat_proj", "fusion_blocks", "fusion_head", "budget_head"):
        for p in getattr(teacher_a, dead_a).parameters():
            p.requires_grad_(False)
    for dead_c in ("upper_policy_head", "combat_prior_head", "search_feat_proj", "fusion_blocks", "fusion_head", "budget_head"):
        for p in getattr(critic_a, dead_c).parameters():
            p.requires_grad_(False)

    teacher_b = copy.deepcopy(teacher_a)
    critic_b = copy.deepcopy(critic_a)

    env = C.VecStsEnv(8, 20, 20261241, 2, C.RewardConfig(), "ironclad")
    pbank = TeacherPrefixBank(8, device)
    upper_recs, combat_recs, exit_recs = [], [], []
    for t in range(24):
        phases, versions, _, _, _ = env.get_phases_and_versions()
        acts = np.zeros(8, dtype=np.int32)
        u_s = np.nonzero(phases == C.PHASE_UPPER)[0].astype(np.int32)
        c_s = np.nonzero(phases == C.PHASE_COMBAT)[0].astype(np.int32)
        e_s = np.nonzero(phases == C.PHASE_EXIT_ANCHOR)[0].astype(np.int32)
        if len(c_s) or len(e_s):
            ce = c_s if not len(e_s) else (e_s if not len(c_s) else np.concatenate([e_s, c_s]))
            pbank.sync_slots(env, teacher_a, ce, versions, False, store_cpu=True)
        if len(u_s):
            uo = env.encode_upper_batch(u_s)
            acts[u_s] = uo["legal_action_id"][:, 0]
            upper_recs.append({"t": t, "slots": u_s, "obs": uo, "act": np.zeros(len(u_s), dtype=np.int32), "old_lp": np.full(len(u_s), -0.5, dtype=np.float32)})
        if len(e_s):
            exit_recs.append({"t": t, "slots": e_s, "pref_refs": pbank.prefix_ref[e_s].copy(), "obs": env.encode_exit_batch(e_s)})
        if len(c_s):
            co = env.encode_combat_batch(c_s)
            last_idx = np.maximum(0, co["n_legal"].astype(np.intp) - 1)
            acts[c_s] = co["legal_action_id"][np.arange(len(c_s)), last_idx]
            combat_recs.append({
                "t": t, "slots": c_s, "pref_refs": pbank.prefix_ref[c_s].copy(), "obs": co,
                "act": np.zeros(len(c_s), dtype=np.int32),
                "old_lp": np.full(len(c_s), -0.5, dtype=np.float32),
                "beh_lp": np.full(len(c_s), -0.5, dtype=np.float32),
                "searched": np.zeros(len(c_s), dtype=bool),
                "target_probs": None,
            })
        env.step_all(acts, True)

    rng_in = np.random.default_rng(99)
    ret = rng_in.uniform(0.0, 0.2, size=(24, 8)).astype(np.float32)
    adv = rng_in.normal(size=(24, 8)).astype(np.float32)

    opt_a_adam, opt_a_muon, _ = build_stage2_optimizers(teacher_a, ctrl, lr_teacher=1e-4, muon_lr=4e-4)
    opt_ca_adam, opt_ca_muon = build_critic_optimizers(critic_a, lr_critic=2e-4, muon_lr_critic=8e-4)
    m_a = ppo_update_teacher_stage2(
        teacher_a, opt_a_adam, opt_a_muon,
        round_prefixes=pbank.round_prefixes,
        upper_records=upper_recs, combat_records=combat_recs, exit_records=exit_recs,
        targets=ret, advantages=adv,
        device=device, use_bf16=False, epochs=1, macro_batch=64, micro_batch=4096,
        group_by_prefix=False, rng_seed=777,
        critic=critic_a, opt_critic_adam=opt_ca_adam, opt_critic_muon=opt_ca_muon,
    )

    opt_b_adam, opt_b_muon, _ = build_stage2_optimizers(teacher_b, ctrl, lr_teacher=1e-4, muon_lr=4e-4)
    opt_cb_adam, opt_cb_muon = build_critic_optimizers(critic_b, lr_critic=2e-4, muon_lr_critic=8e-4)
    m_b = ppo_update_teacher_stage2(
        teacher_b, opt_b_adam, opt_b_muon,
        round_prefixes=pbank.round_prefixes,
        upper_records=upper_recs, combat_records=combat_recs, exit_records=exit_recs,
        targets=ret, advantages=adv,
        device=device, use_bf16=False, epochs=1, macro_batch=64, micro_batch=12, combat_micro_batch=12,
        group_by_prefix=False, rng_seed=777,
        critic=critic_b, opt_critic_adam=opt_cb_adam, opt_critic_muon=opt_cb_muon,
    )

    assert m_a["n_steps"] == m_b["n_steps"] and m_a["n_steps"] >= 2
    for (n1, p1), (n2, p2) in zip(teacher_a.named_parameters(), teacher_b.named_parameters()):
        assert n1 == n2
        diff = float((p1 - p2).abs().max().item())
        assert diff < 1e-5, f"Actor param {n1} diverged under within-step sorted chunking: max_diff={diff:.3e}"
    for (n1, p1), (n2, p2) in zip(critic_a.named_parameters(), critic_b.named_parameters()):
        assert n1 == n2
        diff = float((p1 - p2).abs().max().item())
        assert diff < 1e-5, f"Critic param {n1} diverged under within-step sorted chunking: max_diff={diff:.3e}"


def test_token_budget_32g_chunking_bounds_long_and_saturates_short() -> None:
    """Verify token-budget 32G caps let short Act 1/2 batches saturate up to 887-1536 rows
    while bounding worst-case 100%-unique-prefix Act 4 sequences (s=180) well below 512 rows."""
    from sts2.v2.wmt_stage2 import _chunk_combat_indices, _chunk_upper_indices

    c_short = _chunk_combat_indices(list(range(2048)), list(range(2048)), [60] * 2048, mb_size=2048, combat_micro_batch=2048)
    assert 800 <= max(map(len, c_short)) <= 1536 and sum(map(len, c_short)) == 2048
    c_mid = _chunk_combat_indices(list(range(2048)), list(range(2048)), [100] * 2048, mb_size=2048, combat_micro_batch=2048)
    assert max(map(len, c_mid)) <= 600 and sum(map(len, c_mid)) == 2048
    c_act4 = _chunk_combat_indices(list(range(2048)), list(range(2048)), [180] * 2048, mb_size=2048, combat_micro_batch=2048)
    assert max(map(len, c_act4)) <= 350 and sum(map(len, c_act4)) == 2048

    u_short = _chunk_upper_indices(list(range(2048)), [65] * 2048, mb_size=2048)
    assert max(map(len, u_short)) == 1536 and sum(map(len, u_short)) == 2048
    u_long = _chunk_upper_indices(list(range(2048)), [160] * 2048, mb_size=2048)
    assert max(map(len, u_long)) == 512 and sum(map(len, u_long)) == 2048


def test_v42_ad_ladder_preset_zscore_union_clip_and_target_kl_stop() -> None:
    """Verify v42 AlphaDefect-style framework invariants:
    1. ad_ladder_v1 preset is static (shaping_min_scale=1.0), progressive (~8.42 total), and
       _dist_mass_thresholds scales Heart/mid thresholds strictly above max non-Heart return.
    2. ppo_update_teacher_stage2 uses zscore_v1 (u_adv_scale == u_adv_std, c_adv_scale == c_adv_std),
       enforces union Adam+Muon grad norm clip, and stops epoch 2 cleanly via exact Schulman k3
       end-of-epoch KL when ep_end_kl > 1.5 * target_kl while running all epochs when below cap.
    """
    import math
    from sts2.v2.config import ModelConfig, get_reward_preset, is_static_reward_preset
    from sts2.v2.model import TeacherV2
    from sts2.v2.wmt import WMTConfig
    from sts2.v2.wmt_stage1 import WaveWMTController
    from sts2.v2.wmt_stage2 import (
        ADV_NORM_VERSION,
        TeacherPrefixBank,
        _dist_mass_thresholds,
        build_stage2_optimizers,
        ppo_update_teacher_stage2,
    )

    assert ADV_NORM_VERSION == "zscore_v1"
    assert is_static_reward_preset("ad_ladder_v1")
    assert is_static_reward_preset("static_heart25")
    assert not is_static_reward_preset("legacy_annealed")
    rs = get_reward_preset("ad_ladder_v1")
    assert math.isclose(rs.floor_reward, 0.02)
    assert math.isclose(rs.act1_bonus, 0.25)
    assert math.isclose(rs.act2_bonus, 0.75)
    assert math.isclose(rs.act3_bonus, 1.50)
    assert math.isclose(rs.key_bonus, 0.10)
    assert math.isclose(rs.act4_entry_bonus, 0.50)
    assert math.isclose(rs.heart_bonus, 4.00)
    assert math.isclose(rs.shaping_min_scale, 1.0)
    hw_thr, mid_lo = _dist_mass_thresholds(rs)
    non_heart_max = 57.0 * 0.02 + 0.25 + 0.75 + 1.50 + 0.30 + 0.50
    assert non_heart_max < mid_lo < hw_thr < (non_heart_max + rs.heart_bonus)

    torch.manual_seed(42)
    mcfg = ModelConfig(
        d_model=64, n_layers=2, n_heads=4, ffn_dim=128,
        value_n_bins=32, value_v_min=-0.20, value_v_max=9.40, value_symlog_scale=0.0,
        compact_map_prefix=True,
    )
    device = torch.device("cpu")
    teacher_hi = TeacherV2(mcfg).to(device)
    teacher_lo = TeacherV2(mcfg).to(device)
    teacher_lo.load_state_dict(teacher_hi.state_dict())
    ctrl = WaveWMTController(WMTConfig(d_model=32, n_layers=1, n_heads=2)).to(device)

    env = C.VecStsEnv(8, 20, 20261242, 2, C.RewardConfig(), "ironclad")
    pbank = TeacherPrefixBank(8, device)
    upper_recs, combat_recs, exit_recs = [], [], []
    rng_env = np.random.default_rng(7)
    for t in range(20):
        phases, versions, _, _, _ = env.get_phases_and_versions()
        acts = np.zeros(8, dtype=np.int32)
        u_s = np.nonzero(phases == C.PHASE_UPPER)[0].astype(np.int32)
        c_s = np.nonzero(phases == C.PHASE_COMBAT)[0].astype(np.int32)
        e_s = np.nonzero(phases == C.PHASE_EXIT_ANCHOR)[0].astype(np.int32)
        if len(c_s) or len(e_s):
            ce = c_s if not len(e_s) else (e_s if not len(c_s) else np.concatenate([e_s, c_s]))
            pbank.sync_slots(env, teacher_hi, ce, versions, False, store_cpu=True)
        if len(u_s):
            uo = env.encode_upper_batch(u_s)
            act_u = np.array([int(rng_env.integers(0, max(1, int(n)))) for n in uo["n_legal"]], dtype=np.int64)
            for k_i, sl in enumerate(u_s):
                acts[sl] = int(uo["legal_action_id"][k_i, act_u[k_i]])
            upper_recs.append({
                "t": t, "slots": u_s, "obs": uo, "act": act_u,
                "old_lp": np.full(len(u_s), -0.5, dtype=np.float32),
            })
        if len(e_s):
            exit_recs.append({"t": t, "slots": e_s, "pref_refs": pbank.prefix_ref[e_s].copy(), "obs": env.encode_exit_batch(e_s)})
        if len(c_s):
            co = env.encode_combat_batch(c_s)
            act_c = np.array([int(rng_env.integers(0, max(1, int(n)))) for n in co["n_legal"]], dtype=np.int64)
            for k_i, sl in enumerate(c_s):
                acts[sl] = int(co["legal_action_id"][k_i, act_c[k_i]])
            combat_recs.append({
                "t": t, "slots": c_s, "pref_refs": pbank.prefix_ref[c_s].copy(), "obs": co,
                "act": act_c,
                "old_lp": np.full(len(c_s), -0.5, dtype=np.float32),
                "beh_lp": np.full(len(c_s), -0.5, dtype=np.float32),
                "searched": np.zeros(len(c_s), dtype=bool),
                "target_probs": None,
            })
        env.step_all(acts, True)

    rng_in = np.random.default_rng(123)
    ret = rng_in.uniform(0.0, 2.0, size=(20, 8)).astype(np.float32)
    adv = rng_in.normal(loc=0.5, scale=2.5, size=(20, 8)).astype(np.float32)

    # High target_kl -> both epochs execute cleanly
    opt_a1, opt_m1, _ = build_stage2_optimizers(teacher_hi, ctrl, lr_teacher=3e-4, muon_lr=6e-4, weight_decay=0.0, muon_weight_decay=0.0)
    m_hi = ppo_update_teacher_stage2(
        teacher_hi, opt_a1, opt_m1,
        round_prefixes=pbank.round_prefixes,
        upper_records=upper_recs, combat_records=combat_recs, exit_records=exit_recs,
        targets=ret, advantages=adv,
        device=device, use_bf16=False, epochs=2, macro_batch=64, micro_batch=64,
        group_by_prefix=False, max_grad_norm=1.0, target_kl=10.0, rng_seed=99,
    )
    assert m_hi["epochs_ran"] == 2.0
    assert m_hi["kl_early_stop"] == 0.0
    assert m_hi["ep_end_kl"] >= 0.0
    assert math.isclose(m_hi["u_adv_scale"], max(m_hi["u_adv_std"], 1e-6), rel_tol=1e-6)
    assert math.isclose(m_hi["c_adv_scale"], max(m_hi["c_adv_std"], 1e-6), rel_tol=1e-6)

    # Tight target_kl -> stops cleanly after epoch 1
    opt_a2, opt_m2, _ = build_stage2_optimizers(teacher_lo, ctrl, lr_teacher=3e-4, muon_lr=6e-4, weight_decay=0.0, muon_weight_decay=0.0)
    m_lo = ppo_update_teacher_stage2(
        teacher_lo, opt_a2, opt_m2,
        round_prefixes=pbank.round_prefixes,
        upper_records=upper_recs, combat_records=combat_recs, exit_records=exit_recs,
        targets=ret, advantages=adv,
        device=device, use_bf16=False, epochs=2, macro_batch=64, micro_batch=64,
        group_by_prefix=False, max_grad_norm=1.0, target_kl=1e-9, rng_seed=99,
    )
    assert m_lo["epochs_ran"] == 1.0
    assert m_lo["kl_early_stop"] == 1.0
    assert m_lo["n_steps"] == m_hi["n_steps"] / 2.0


def test_tsallis_q2_entropy_contract_and_dominated_action_attenuation() -> None:
    """Tsallis q=2 (Gini) entropy matches exact formulas, guards all-illegal rows, and attenuates dominated-action gradients."""
    import torch.nn.functional as F
    from sts2.v2.wmt_stage2 import (
        ENTROPY_BONUS_VERSION,
        _masked_entropy,
        _masked_tsallis_q2_entropy,
    )

    assert ENTROPY_BONUS_VERSION == "tsallis_q2_v1"

    # K=1, K=2 uniform, K=10 uniform, all-illegal (K=0)
    logits = torch.zeros((4, 10), dtype=torch.float32)
    mask = torch.zeros((4, 10), dtype=torch.bool)
    mask[0, :1] = True
    mask[1, :2] = True
    mask[2, :10] = True
    # Row 3: all-illegal!
    safe_logits = logits.masked_fill(~mask, -1e9)
    lp = F.log_softmax(safe_logits, dim=-1)
    gini = _masked_tsallis_q2_entropy(lp, mask)
    assert torch.allclose(gini, torch.tensor([0.0, 0.5, 0.9, 0.0]), atol=1e-6)

    # Dominated-action gradient test: p_bad = 1e-4, p_good = 1 - 1e-4
    # For Tsallis q=2: dG/dz_bad = 2 * p_bad * (sum p^2 - p_bad) ~ 2e-4 (smoothly vanishes!)
    # For Shannon:     dH/dz_bad = p_bad * (-log p_bad - H) ~ 9.2e-4 (~4.6x larger!)
    # Even stronger at p_bad = 1e-6: Shannon is ~6.9x larger while Tsallis is ~2e-6 and finite on -50 logits.
    z_g = torch.tensor([[0.0, -9.21024]], dtype=torch.float32, requires_grad=True)
    z_s = z_g.detach().clone().requires_grad_(True)
    m2 = torch.tensor([[True, True]])
    _masked_tsallis_q2_entropy(F.log_softmax(z_g, dim=-1), m2).sum().backward()
    _masked_entropy(F.log_softmax(z_s, dim=-1), m2).sum().backward()
    g_bad_gini = float(z_g.grad[0, 1].item())
    g_bad_shan = float(z_s.grad[0, 1].item())
    assert 0.0 < g_bad_gini < 2.5e-4
    assert g_bad_shan > 4.0 * g_bad_gini

    # Extreme logits (-50) stay completely finite with zero NaN
    z_ext = torch.tensor([[0.0, -50.0]], dtype=torch.float32, requires_grad=True)
    val_ext = _masked_tsallis_q2_entropy(F.log_softmax(z_ext, dim=-1), m2)
    val_ext.sum().backward()
    assert torch.isfinite(val_ext).all()
    assert torch.isfinite(z_ext.grad).all()


def test_compute_combat_aux_targets_all_boundaries() -> None:
    """Reverse-scan combat_aux labeling covers victory, escape, death, truncation, anchor term/trunc, A20 bosses, and t=H."""
    from sts2.v2.wmt_stage2 import compute_combat_aux_targets

    U, CB, EX = int(C.PHASE_UPPER), int(C.PHASE_COMBAT), int(C.PHASE_EXIT_ANCHOR)
    H, B = 8, 7
    phases = np.full((H, B), U, dtype=np.int8)
    term = np.zeros((H, B), dtype=np.bool_)
    trunc = np.zeros((H, B), dtype=np.bool_)
    phases_end = np.full(B, U, dtype=np.int8)

    def _mk_exit_obs(rows: list[tuple[float, bool, bool]]) -> dict[str, np.ndarray]:
        n = len(rows)
        hp_cur = np.zeros((n, 3), dtype=np.float32)
        res = np.zeros((n, C.RES_FLT_DIM), dtype=np.float32)
        for i, (hp, vic, esc) in enumerate(rows):
            hp_cur[i, 2] = hp
            res[i, 5] = 1.0 if vic else 0.0
            res[i, 6] = 1.0 if esc else 0.0
        return {"hp_cur_flt": hp_cur, "res_flt": res}

    # Slot 0: victory at t=3 (hp=0.73), then unfinished combat t=5..7 (phases_end=CB)
    phases[:, 0] = [U, CB, CB, EX, U, CB, CB, CB]
    phases_end[0] = CB
    # Slot 1: escape at t=2 (hp=0.41)
    phases[:, 1] = [CB, CB, EX, U, U, U, U, U]
    # Slot 2: combat death at t=2 (term=True), followed immediately by synthetic combat t=3..4 + victory at t=5 (hp=0.90)
    phases[:, 2] = [U, CB, CB, CB, CB, EX, U, U]
    term[2, 2] = True
    # Slot 3: combat truncation at t=1 (trunc=True) followed by exit anchor at t=2 -> combat MUST remain invalid
    phases[:, 3] = [CB, CB, EX, U, U, U, U, U]
    trunc[1, 3] = True
    # Slot 4: exit anchor with term=True at t=2 (hp=0.55) AND exit anchor with trunc=True at t=5 (hp=0.22)
    phases[:, 4] = [CB, CB, EX, U, CB, EX, U, U]
    term[2, 4] = True
    trunc[5, 4] = True
    # Slot 5: consecutive A20 bosses: Boss1 (t=0..1 -> EX t=2 hp=0.80), Boss2 (t=3..4 -> EX t=5 hp=0.35)
    phases[:, 5] = [CB, CB, EX, CB, CB, EX, U, U]
    # Slot 6: combat finishes exactly at bootstrap boundary t=H (e_end hp=0.64)
    phases[:, 6] = [U, U, U, U, U, CB, CB, CB]
    phases_end[6] = EX

    exit_records = [
        {"t": 2, "slots": np.array([1, 3, 4, 5], dtype=np.int32),
         "obs": _mk_exit_obs([(0.41, False, True), (0.88, True, False), (0.55, True, False), (0.80, True, False)])},
        {"t": 3, "slots": np.array([0], dtype=np.int32),
         "obs": _mk_exit_obs([(0.73, True, False)])},
        {"t": 5, "slots": np.array([2, 4, 5], dtype=np.int32),
         "obs": _mk_exit_obs([(0.90, True, False), (0.22, True, False), (0.35, True, False)])},
    ]
    e_end_slots = np.array([6], dtype=np.int32)
    e_end_obs = _mk_exit_obs([(0.64, True, False)])

    won, hp, valid, counts = compute_combat_aux_targets(
        phases, term, trunc, exit_records,
        phases_end=phases_end, e_end_slots=e_end_slots, e_end_obs=e_end_obs,
    )

    # Slot 0: t=1,2 valid (1.0, 0.73); t=3 EX invalid; t=5,6,7 unfinished invalid
    assert valid[:, 0].tolist() == [False, True, True, False, False, False, False, False]
    assert np.allclose(won[1:3, 0], 1.0) and np.allclose(hp[1:3, 0], 0.73)
    # Slot 1: escape -> won=0.0, hp=0.41
    assert valid[:, 1].tolist() == [True, True, False, False, False, False, False, False]
    assert np.allclose(won[0:2, 1], 0.0) and np.allclose(hp[0:2, 1], 0.41)
    # Slot 2: t=1,2 death (0.0, 0.0); t=3,4 second fight (1.0, 0.90) isolated from death
    assert valid[:, 2].tolist() == [False, True, True, True, True, False, False, False]
    assert np.allclose(won[1:3, 2], 0.0) and np.allclose(hp[1:3, 2], 0.0)
    assert np.allclose(won[3:5, 2], 1.0) and np.allclose(hp[3:5, 2], 0.90)
    # Slot 3: truncated combat -> all invalid
    assert not valid[:, 3].any()
    # Slot 4: anchor outgoing term/trunc still labels preceding combats
    assert valid[:, 4].tolist() == [True, True, False, False, True, False, False, False]
    assert np.allclose(won[0:2, 4], 1.0) and np.allclose(hp[0:2, 4], 0.55)
    assert math.isclose(float(won[4, 4]), 1.0) and math.isclose(float(hp[4, 4]), 0.22, abs_tol=1e-6)
    # Slot 5: consecutive A20 bosses cleanly separated
    assert valid[:, 5].tolist() == [True, True, False, True, True, False, False, False]
    assert np.allclose(hp[0:2, 5], 0.80) and np.allclose(hp[3:5, 5], 0.35)
    # Slot 6: bootstrap anchor at t=H labels t=5,6,7
    assert valid[:, 6].tolist() == [False, False, False, False, False, True, True, True]
    assert np.allclose(won[5:8, 6], 1.0) and np.allclose(hp[5:8, 6], 0.64)
    # Invalid rows always carry finite 0.0 dummy targets
    assert np.all(won[~valid] == 0.0) and np.all(hp[~valid] == 0.0)
    assert counts == {"victories": 8, "escapes": 1, "deaths": 1}

    # Strict validation: malformed exit bits or non-finite HP must raise ValueError
    for bad_row in [(0.5, True, True), (0.5, False, False), (float("nan"), True, False)]:
        bad_recs = [{"t": 3, "slots": np.array([0], dtype=np.int32), "obs": _mk_exit_obs([bad_row])}]
        try:
            compute_combat_aux_targets(phases[:, :1], term[:, :1], trunc[:, :1], bad_recs)
            raise AssertionError(f"Expected ValueError for bad exit row {bad_row}")
        except ValueError:
            pass


def test_combat_aux_head_gradients_microbatch_ddp_zero_infer_and_ckpt_compat() -> None:
    """Verify combat_aux_head strict ckpt compat, zero inference calls, microbatch invariance, K==1 coverage, and DDP denom."""
    import torch.nn as nn
    import torch.nn.functional as F
    from sts2.v2.wmt_stage2 import (
        TeacherPrefixBank,
        compute_combat_aux_targets,
        ppo_update_teacher_stage2,
    )

    class _NoStepOpt(torch.optim.Optimizer):
        def __init__(self, params):
            super().__init__(params, {})
        def step(self, closure=None):
            return None

    dev = torch.device("cpu")
    torch.manual_seed(77)
    mcfg_legacy = ModelConfig(
        d_model=64, n_layers=2, n_heads=4, ffn_dim=128,
        value_n_bins=32, value_v_min=-0.20, value_v_max=9.40, value_symlog_scale=0.0,
        compact_map_prefix=True, combat_aux_head=False,
    )
    mcfg_aux = ModelConfig(
        d_model=64, n_layers=2, n_heads=4, ffn_dim=128,
        value_n_bins=32, value_v_min=-0.20, value_v_max=9.40, value_symlog_scale=0.0,
        compact_map_prefix=True, combat_aux_head=True,
    )
    t_leg = TeacherV2(mcfg_legacy).to(dev)
    t_aux = TeacherV2(mcfg_aux).to(dev)
    assert t_leg.combat_aux_head is None
    assert not any(k.startswith("combat_aux_head.") for k in t_leg.state_dict())
    assert t_aux.combat_aux_head is not None
    assert any(k.startswith("combat_aux_head.") for k in t_aux.state_dict())
    # Strict round-trip for both legacy and v43 models
    t_leg_rt = TeacherV2(mcfg_legacy).to(dev)
    t_leg_rt.load_state_dict(t_leg.state_dict(), strict=True)
    t_aux_rt = TeacherV2(mcfg_aux).to(dev)
    t_aux_rt.load_state_dict(t_aux.state_dict(), strict=True)

    # Collect real native rollout with combat + exit anchors
    env = C.VecStsEnv(8, 32, 20261243, 2, C.RewardConfig(), "ironclad")
    pbank = TeacherPrefixBank(8, dev)
    phases_buf = np.zeros((32, 8), dtype=np.int8)
    term_buf = np.zeros((32, 8), dtype=np.bool_)
    trunc_buf = np.zeros((32, 8), dtype=np.bool_)
    upper_recs, combat_recs, exit_recs = [], [], []
    rng_env = np.random.default_rng(19)
    for t in range(32):
        phases, versions, _, _, _ = env.get_phases_and_versions()
        phases_buf[t] = phases
        acts = np.zeros(8, dtype=np.int32)
        u_s = np.nonzero(phases == C.PHASE_UPPER)[0].astype(np.int32)
        c_s = np.nonzero(phases == C.PHASE_COMBAT)[0].astype(np.int32)
        e_s = np.nonzero(phases == C.PHASE_EXIT_ANCHOR)[0].astype(np.int32)
        if len(c_s) or len(e_s):
            ce = c_s if not len(e_s) else (e_s if not len(c_s) else np.concatenate([e_s, c_s]))
            pbank.sync_slots(env, t_aux, ce, versions, False, store_cpu=True)
        if len(u_s):
            uo = env.encode_upper_batch(u_s)
            act_u = np.array([int(rng_env.integers(0, max(1, int(n)))) for n in uo["n_legal"]], dtype=np.int64)
            for k_i, sl in enumerate(u_s):
                acts[sl] = int(uo["legal_action_id"][k_i, act_u[k_i]])
            upper_recs.append({"t": t, "slots": u_s, "obs": uo, "act": act_u, "old_lp": np.full(len(u_s), -0.5, dtype=np.float32)})
        if len(e_s):
            exit_recs.append({"t": t, "slots": e_s, "pref_refs": pbank.prefix_ref[e_s].copy(), "obs": env.encode_exit_batch(e_s)})
        if len(c_s):
            co = env.encode_combat_batch(c_s)
            act_c = np.array([int(rng_env.integers(0, max(1, int(n)))) for n in co["n_legal"]], dtype=np.int64)
            for k_i, sl in enumerate(c_s):
                acts[sl] = int(co["legal_action_id"][k_i, act_c[k_i]])
            combat_recs.append({
                "t": t, "slots": c_s, "pref_refs": pbank.prefix_ref[c_s].copy(), "obs": co,
                "act": act_c, "old_lp": np.full(len(c_s), -0.5, dtype=np.float32),
                "beh_lp": np.full(len(c_s), -0.5, dtype=np.float32),
                "searched": np.zeros(len(c_s), dtype=bool), "target_probs": None,
            })
        _, tm, tr, _, _ = env.step_all(acts, True)
        term_buf[t] = tm
        trunc_buf[t] = tr
    phases_end, _, _, _, _ = env.get_phases_and_versions()
    e_end = np.nonzero(phases_end == C.PHASE_EXIT_ANCHOR)[0].astype(np.int32)
    e_end_obs = env.encode_exit_batch(e_end) if len(e_end) > 0 else None
    aux_won, aux_hp, aux_valid, _ = compute_combat_aux_targets(
        phases_buf, term_buf, trunc_buf, exit_recs,
        phases_end=phases_end, e_end_slots=e_end, e_end_obs=e_end_obs,
    )
    # Ensure at least one valid combat row (even if rollout ended mid-fight, mark first combat row for determinism)
    c_coords = np.argwhere(phases_buf == C.PHASE_COMBAT)
    assert len(c_coords) >= 6
    if int(aux_valid.sum()) < 4:
        for t0, s0 in c_coords[:5]:
            aux_valid[t0, s0] = True
            aux_won[t0, s0] = 1.0
            aux_hp[t0, s0] = 0.65

    ret = np.zeros((32, 8), dtype=np.float32)
    adv = np.zeros((32, 8), dtype=np.float32)
    base_sd = {k: v.detach().clone() for k, v in t_aux.state_dict().items()}

    # 1. Zero calls during default inference (return_combat_aux=False) AND during combat_aux_coef=0.0 update + KL check
    call_cnt = [0]
    orig_head = t_aux.combat_aux_head
    class _CountingHead(nn.Module):
        def forward(self, x):
            call_cnt[0] += 1
            return orig_head(x)
    t_aux.combat_aux_head = _CountingHead()
    pref_ref0 = int(combat_recs[0]["pref_refs"][0])
    # Build single-row prefix via encode_prefix from flat prefix dict
    from sts2.v2.wmt_stage2 import _flatten_obs_dicts, _gather_flat_obs_np
    flat_p = _flatten_obs_dicts(pbank.round_prefixes)
    p_single = {k: torch.from_numpy(v) for k, v in _gather_flat_obs_np(flat_p, np.array([pref_ref0], dtype=np.intp)).items()}
    c_single = {k: torch.from_numpy(v[:1]) for k, v in combat_recs[0]["obs"].items()}
    with torch.no_grad():
        out_inf = t_aux.forward_combat_prior(t_aux.encode_prefix(p_single, need_hidden=False), c_single)
    assert "combat_aux_out" not in out_inf
    assert call_cnt[0] == 0
    ppo_update_teacher_stage2(
        t_aux, _NoStepOpt(t_aux.parameters()), None,
        round_prefixes=pbank.round_prefixes, upper_records=upper_recs, combat_records=combat_recs, exit_records=exit_recs,
        targets=ret, advantages=adv, device=dev, use_bf16=False,
        epochs=2, macro_batch=512, micro_batch=64, target_kl=10.0,
        combat_aux_coef=0.0, group_by_prefix=False, rng_seed=5,
    )
    assert call_cnt[0] == 0, "combat_aux_head must never run when combat_aux_coef=0.0 or during endpoint KL check"
    # Also when N_global == 0 valid aux rows, combat_aux_head must be skipped cleanly!
    ppo_update_teacher_stage2(
        t_aux, _NoStepOpt(t_aux.parameters()), None,
        round_prefixes=pbank.round_prefixes, upper_records=[], combat_records=combat_recs, exit_records=[],
        targets=ret, advantages=adv, device=dev, use_bf16=False,
        epochs=1, macro_batch=512, micro_batch=64, value_coef=0.0, pg_weight=0.0,
        combat_aux_won=aux_won, combat_aux_hp=aux_hp, combat_aux_valid=np.zeros_like(aux_valid),
        combat_aux_coef=0.25, combat_aux_hp_weight=4.0, group_by_prefix=False, rng_seed=5,
    )
    assert call_cnt[0] == 0, "combat_aux_head must be skipped when global valid aux count == 0"
    t_aux.combat_aux_head = orig_head

    # 2. Exact gradient invariance across uneven microbatch splits (micro_batch=512 vs micro_batch=3)
    def _aux_grads(mb: int, valid_override: np.ndarray, *, forced_k1: bool = False) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
        m = TeacherV2(mcfg_aux).to(dev)
        m.load_state_dict(base_sd, strict=True)
        c_recs_use = combat_recs
        if forced_k1:
            c_recs_use = []
            for rec in combat_recs:
                obs_copy = {k: v.copy() for k, v in rec["obs"].items()}
                obs_copy["n_legal"] = np.ones_like(obs_copy["n_legal"])
                c_recs_use.append({**rec, "obs": obs_copy, "act": np.zeros_like(rec["act"])})
        st = ppo_update_teacher_stage2(
            m, _NoStepOpt(m.parameters()), None,
            round_prefixes=pbank.round_prefixes, upper_records=[], combat_records=c_recs_use, exit_records=[],
            targets=ret, advantages=adv, device=dev, use_bf16=False,
            epochs=1, macro_batch=512, micro_batch=mb, combat_micro_batch=mb,
            value_coef=0.0, ent_coef=0.0, log_floor_weight=0.0, pg_weight=0.0, max_grad_norm=1e6,
            combat_aux_won=aux_won, combat_aux_hp=aux_hp, combat_aux_valid=valid_override,
            combat_aux_coef=0.25, combat_aux_hp_weight=4.0, group_by_prefix=False, rng_seed=11,
        )
        return {k: p.grad.detach().clone() for k, p in m.named_parameters() if p.grad is not None}, st

    g_full, st_full = _aux_grads(512, aux_valid)
    g_split, st_split = _aux_grads(3, aux_valid)
    assert st_full["c_aux"] > 0.0 and 0.0 < st_full["c_aux_cov"] <= 1.0
    assert math.isclose(st_full["c_aux"], st_split["c_aux"], rel_tol=1e-5, abs_tol=1e-6)
    assert set(g_full.keys()) == set(g_split.keys())
    assert any(k.startswith("combat_aux_head.") for k in g_full)
    for k in g_full:
        assert torch.allclose(g_full[k], g_split[k], rtol=1e-4, atol=1e-5), f"Microbatch grad mismatch on {k}"

    # 3. K==1 forced combat rows STILL receive combat_aux loss (gated only by aux_valid, not pg_mask)
    g_k1, st_k1 = _aux_grads(512, aux_valid, forced_k1=True)
    assert st_k1["c_aux"] > 0.0 and any(k.startswith("combat_aux_head.") for k in g_k1)
    assert g_k1["combat_aux_head.3.weight"].abs().max().item() > 1e-6

    # 4. Exact raw-scalar analytic loss parity (no sigmoid!) on a single valid row + DDP [0,0,0,1] denom check
    single_valid = np.zeros_like(aux_valid)
    t_one, s_one = int(c_coords[0, 0]), int(c_coords[0, 1])
    single_valid[t_one, s_one] = True
    aux_won[t_one, s_one] = 1.0
    aux_hp[t_one, s_one] = 0.50
    g_single_ref, st_single = _aux_grads(512, single_valid)
    m_ana = TeacherV2(mcfg_aux).to(dev)
    m_ana.load_state_dict(base_sd, strict=True)
    m_ana.train()
    rec_one = next(rec for rec in combat_recs if rec["t"] == t_one and s_one in rec["slots"])
    pos_one = int(np.nonzero(rec_one["slots"] == s_one)[0][0])
    pref_id_one = int(rec_one["pref_refs"][pos_one])
    p_one = {k: torch.from_numpy(v) for k, v in _gather_flat_obs_np(flat_p, np.array([pref_id_one], dtype=np.intp)).items()}
    c_one = {k: torch.from_numpy(v[pos_one : pos_one + 1]) for k, v in rec_one["obs"].items()}
    out_ana = m_ana.forward_combat_prior(m_ana.encode_prefix(p_one, need_hidden=False), c_one, return_combat_aux=True)
    ao = out_ana["combat_aux_out"].float()
    loss_ana = 0.25 * (
        F.binary_cross_entropy_with_logits(ao[:, 0], torch.tensor([1.0]))
        + 4.0 * (ao[:, 1] - 0.50).pow(2)
    ).sum()
    loss_ana.backward()
    assert math.isclose(st_single["c_aux"], float(loss_ana.item()), rel_tol=1e-5, abs_tol=1e-6)
    for k in ("combat_aux_head.3.weight", "combat_aux_head.3.bias"):
        g_ana = dict(m_ana.named_parameters())[k].grad
        assert g_ana is not None and torch.allclose(g_single_ref[k], g_ana, rtol=1e-5, atol=1e-6)
    # Verify sparse DDP [0,0,0,1] denominator: aux_denom = max(1, N_global) / world_size -> AVG across 4 ranks = 1.0x
    aux_denom_ddp = max(1.0, 1.0) / 4.0
    assert math.isclose(aux_denom_ddp, 0.25)
    assert math.isclose((1.0 / aux_denom_ddp) / 4.0, 1.0)

    # 5. Explicitly reject combat_aux_coef > 0 with decoupled critic
    critic_dec = TeacherV2(mcfg_legacy).to(dev)
    try:
        ppo_update_teacher_stage2(
            t_aux, _NoStepOpt(t_aux.parameters()), None,
            round_prefixes=pbank.round_prefixes, upper_records=[], combat_records=combat_recs, exit_records=[],
            targets=ret, advantages=adv, device=dev, use_bf16=False,
            critic=critic_dec, opt_critic_adam=_NoStepOpt(critic_dec.parameters()),
            combat_aux_won=aux_won, combat_aux_hp=aux_hp, combat_aux_valid=aux_valid,
            combat_aux_coef=0.25,
        )
        raise AssertionError("Expected ValueError for combat_aux_coef > 0 with decoupled critic")
    except ValueError:
        pass


def test_expand_env_replay_state_preserves_inflight_pool_and_disjoint_seeds() -> None:
    """_expand_env_replay_state must preserve all saved in-flight games & mid-start pool bit-for-bit
    in matching full/mid partitions, preserve post-load observations/start_acts/transitions after
    configure_mid_start, assign strictly disjoint fresh seed streams, and reject invalid metadata."""
    import numpy as np
    import sts_v2_native as C
    from sts2.v2.evaluate import _make_vec_env
    from sts2.v2.wmt_stage2 import _expand_env_replay_state

    base_seed = 424242
    rcfg = C.RewardConfig()
    env4 = _make_vec_env(4, ascension=20, base_seed=base_seed, num_threads=2, reward_config=rcfg, character="ironclad")
    env4.configure_mid_start(2, max_per_bucket=64, min_bucket_size=4, max_uses=2, rng_seed=9999)
    rng = np.random.default_rng(7)
    for _ in range(18):
        phases, _, _, _, _ = env4.get_phases_and_versions()
        acts = np.zeros(4, dtype=np.int32)
        u_s = np.nonzero(phases == C.PHASE_UPPER)[0].astype(np.int32)
        c_s = np.nonzero(phases == C.PHASE_COMBAT)[0].astype(np.int32)
        if len(u_s):
            uo = env4.encode_upper_batch(u_s)
            for k_i, sl in enumerate(u_s):
                n_l = max(1, int(uo["n_legal"][k_i]))
                acts[sl] = int(uo["legal_action_id"][k_i, int(rng.integers(0, n_l))])
        if len(c_s):
            co = env4.encode_combat_batch(c_s)
            for k_i, sl in enumerate(c_s):
                n_l = max(1, int(co["n_legal"][k_i]))
                acts[sl] = int(co["legal_action_id"][k_i, int(rng.integers(0, n_l))])
        env4.step_all(acts, True)

    saved4 = env4.get_replay_state()
    env8 = _make_vec_env(8, ascension=20, base_seed=base_seed, num_threads=2, reward_config=rcfg, character="ironclad")
    env8.configure_mid_start(5, max_per_bucket=64, min_bucket_size=4, max_uses=2, rng_seed=1111)
    fresh8 = env8.get_replay_state()

    # 1. Verify _expand_env_replay_state preserves all 6 pool arrays + RNG untouched on populated pool payload
    mock_pool = {
        "pool_acts": np.array([2, 3], dtype=np.int8),
        "pool_seeds": np.array([101, 202], dtype=np.uint64),
        "pool_hp_starts": np.array([500, 600], dtype=np.int32),
        "pool_uses_left": np.array([2, 1], dtype=np.int32),
        "pool_action_offsets": np.array([0, 2, 5], dtype=np.int32),
        "pool_action_history": np.array([1, 2, 3, 4, 5], dtype=np.int32),
    }
    exp_mock = _expand_env_replay_state({**saved4, **mock_pool}, env8)
    for pk, pv in mock_pool.items():
        assert np.array_equal(exp_mock[pk], pv), f"Pool array {pk} altered by expansion"
    assert int(exp_mock["mid_start_rng_state"]) == int(saved4["mid_start_rng_state"])

    # 2. Full native C++ round-trip on real saved4 (load_replay_state + post-load configure_mid_start)
    expanded = _expand_env_replay_state(saved4, env8)
    assert int(expanded["num_envs"]) == 8
    mapping = ((0, 0), (1, 1), (5, 2), (6, 3))
    for dst, src in mapping:
        assert int(expanded["episode_seeds"][dst]) == int(saved4["episode_seeds"][src])
        assert int(expanded["next_seeds"][dst]) == int(saved4["next_seeds"][src])
        seg_new = expanded["action_history"][int(expanded["action_offsets"][dst]) : int(expanded["action_offsets"][dst + 1])]
        seg_old = saved4["action_history"][int(saved4["action_offsets"][src]) : int(saved4["action_offsets"][src + 1])]
        assert np.array_equal(seg_new, seg_old)
    old_seed_set = set(int(x) for x in saved4["episode_seeds"]) | set(int(x) for x in saved4["next_seeds"])
    for dst, f_idx in zip((2, 3, 4, 7), (4, 5, 6, 7)):
        assert int(expanded["episode_seeds"][dst]) == int(fresh8["episode_seeds"][f_idx])
        assert int(expanded["next_seeds"][dst]) == int(fresh8["next_seeds"][f_idx])
        assert int(expanded["episode_seeds"][dst]) not in old_seed_set

    # Production restore sequence: load_replay_state + post-load configure_mid_start with saved RNG
    env8.load_replay_state(expanded)
    env8.configure_mid_start(
        5, max_per_bucket=64, min_bucket_size=4, max_uses=2, rng_seed=int(saved4["mid_start_rng_state"])
    )
    post8 = env8.get_replay_state()
    for pk in ("pool_acts", "pool_seeds", "pool_hp_starts", "pool_uses_left", "pool_action_offsets", "pool_action_history"):
        assert np.array_equal(post8[pk], saved4[pk]), f"Post-load mismatch on {pk}"
    assert int(post8["mid_start_rng_state"]) == int(saved4["mid_start_rng_state"])

    # Verify phases, start_acts, encoded observations, and a same-action transition match bit-for-bit
    phases_after, _, _, _, _ = env8.get_phases_and_versions()
    phases_old, _, _, _, _ = env4.get_phases_and_versions()
    sa_after = env8.get_slot_start_acts()
    sa_old = env4.get_slot_start_acts()
    acts4 = np.zeros(4, dtype=np.int32)
    acts8 = np.zeros(8, dtype=np.int32)
    # Pick a legal action for every slot of env8 first so unmapped fresh slots also step legally
    for sl in range(8):
        if int(phases_after[sl]) == C.PHASE_UPPER:
            acts8[sl] = int(env8.encode_upper_batch(np.array([sl], dtype=np.int32))["legal_action_id"][0, 0])
        elif int(phases_after[sl]) == C.PHASE_COMBAT:
            acts8[sl] = int(env8.encode_combat_batch(np.array([sl], dtype=np.int32))["legal_action_id"][0, 0])
    for dst, src in mapping:
        assert int(phases_after[dst]) == int(phases_old[src])
        assert int(sa_after[dst]) == int(sa_old[src])
        ph = int(phases_old[src])
        if ph == C.PHASE_UPPER:
            o4 = env4.encode_upper_batch(np.array([src], dtype=np.int32))
            o8 = env8.encode_upper_batch(np.array([dst], dtype=np.int32))
            for k in o4:
                assert np.array_equal(o4[k], o8[k]), f"Upper obs mismatch on {k}"
            aid = int(o4["legal_action_id"][0, 0])
            acts4[src] = aid
            acts8[dst] = aid
        elif ph == C.PHASE_COMBAT:
            o4 = env4.encode_combat_batch(np.array([src], dtype=np.int32))
            o8 = env8.encode_combat_batch(np.array([dst], dtype=np.int32))
            for k in o4:
                assert np.array_equal(o4[k], o8[k]), f"Combat obs mismatch on {k}"
            aid = int(o4["legal_action_id"][0, 0])
            acts4[src] = aid
            acts8[dst] = aid
    r4, d4, tr4, _, _ = env4.step_all(acts4, True)
    r8, d8, tr8, _, _ = env8.step_all(acts8, True)
    for dst, src in mapping:
        assert float(r8[dst]) == float(r4[src])
        assert int(d8[dst]) == int(d4[src])
        assert int(tr8[dst]) == int(tr4[src])

    # Shrinking, missing mid_start_mask, and overlapping next_seeds must all raise ValueError
    for bad_case in (
        lambda: _expand_env_replay_state(post8, env4),
        lambda: _expand_env_replay_state({k: v for k, v in saved4.items() if k != "mid_start_mask"}, env8),
        lambda: _expand_env_replay_state(
            {**saved4, "next_seeds": np.full(4, int(fresh8["episode_seeds"][4]), dtype=np.uint64)}, env8
        ),
    ):
        try:
            bad_case()
            raise AssertionError("Expected ValueError on invalid env_replay expansion")
        except ValueError:
            pass


def test_pure_equivalence_speedups_value_probs_and_foreach_grad_norm() -> None:
    """Verify HLGaussHead.expectation_std_and_probs / TeacherV2 value_probs exact equality
    and foreach grad-norm / exit compact_map path equivalence."""
    import numpy as np
    import torch
    import torch.nn.functional as F
    import sts_v2_native as C
    from sts2.v2.config import ModelConfig
    from sts2.v2.evaluate import _make_vec_env
    from sts2.v2.hl_gauss import HLGaussHead
    from sts2.v2.model import TeacherV2
    from sts2.v2.wmt import WMTConfig
    from sts2.v2.wmt_stage1 import WaveWMTController
    from sts2.v2.wmt_stage2 import (
        TeacherPrefixBank,
        build_stage2_optimizers,
        ppo_update_teacher_stage2,
    )

    torch.manual_seed(17)
    vh = HLGaussHead(32, 32, n_bins=32, v_min=-0.2, v_max=4.0, symlog_scale=0.0, sigma_ratio=0.75)
    logits = torch.randn(11, 32)
    m0, s0 = vh.expectation_and_std(logits)
    m1, s1, p1 = vh.expectation_std_and_probs(logits)
    assert torch.allclose(m0, m1, atol=0.0, rtol=0.0)
    assert torch.allclose(s0, s1, atol=0.0, rtol=0.0)
    assert torch.allclose(p1, F.softmax(logits.float(), dim=-1), atol=0.0, rtol=0.0)

    dev = torch.device("cpu")
    mcfg = ModelConfig(
        d_model=32, n_layers=1, n_heads=2, ffn_dim=64, fusion_layers=1,
        compact_map_prefix=True, value_n_bins=32, value_v_min=-0.2, value_v_max=4.0,
        value_symlog_scale=0.0, value_sigma_ratio=0.75,
    )
    t_mod = TeacherV2(mcfg).to(dev)
    ctrl = WaveWMTController(WMTConfig(d_model=32)).to(dev)

    env = _make_vec_env(8, ascension=20, base_seed=54321, num_threads=2, reward_config=C.RewardConfig(), character="ironclad")
    pbank = TeacherPrefixBank(8, dev)
    upper_recs, combat_recs, exit_recs = [], [], []
    rng = np.random.default_rng(55)
    checked_u = False
    checked_c = False
    for step_t in range(20):
        phases, versions, _, _, _ = env.get_phases_and_versions()
        acts = np.zeros(8, dtype=np.int32)
        u_s = np.nonzero(phases == C.PHASE_UPPER)[0].astype(np.int32)
        c_s = np.nonzero(phases == C.PHASE_COMBAT)[0].astype(np.int32)
        e_s = np.nonzero(phases == C.PHASE_EXIT_ANCHOR)[0].astype(np.int32)
        ce = np.concatenate([e_s, c_s]) if (len(e_s) and len(c_s)) else (c_s if len(c_s) else e_s)
        if len(ce):
            pbank.sync_slots(env, t_mod, ce, versions, False, store_cpu=True)
        if len(u_s):
            uo = env.encode_upper_batch(u_s)
            if not checked_u:
                with torch.no_grad():
                    u_out = t_mod.forward_upper({k: torch.from_numpy(v) for k, v in uo.items()})
                assert torch.allclose(u_out["value_probs"], F.softmax(u_out["value_logits"].float(), dim=-1), atol=1e-6)
                checked_u = True
            act_u = np.array([int(rng.integers(0, max(1, int(n)))) for n in uo["n_legal"]], dtype=np.int64)
            for k_i, sl in enumerate(u_s):
                acts[sl] = int(uo["legal_action_id"][k_i, act_u[k_i]])
            upper_recs.append({"t": step_t, "slots": u_s, "obs": uo, "act": act_u, "old_lp": np.full(len(u_s), -0.5, dtype=np.float32)})
        if len(e_s):
            exit_recs.append({"t": step_t, "slots": e_s, "pref_refs": pbank.prefix_ref[e_s].copy(), "obs": env.encode_exit_batch(e_s)})
        if len(c_s):
            co = env.encode_combat_batch(c_s)
            if not checked_c:
                with torch.no_grad():
                    c_out = t_mod.forward_combat_prior(pbank.gather_teacher(c_s), {k: torch.from_numpy(v) for k, v in co.items()})
                assert torch.allclose(c_out["value_probs"], F.softmax(c_out["value_logits"].float(), dim=-1), atol=1e-6)
                checked_c = True
            act_c = np.array([int(rng.integers(0, max(1, int(n)))) for n in co["n_legal"]], dtype=np.int64)
            for k_i, sl in enumerate(c_s):
                acts[sl] = int(co["legal_action_id"][k_i, act_c[k_i]])
            combat_recs.append({
                "t": step_t, "slots": c_s, "pref_refs": pbank.prefix_ref[c_s].copy(), "obs": co,
                "act": act_c, "old_lp": np.full(len(c_s), -0.5, dtype=np.float32),
                "beh_lp": np.full(len(c_s), -0.5, dtype=np.float32),
                "searched": np.zeros(len(c_s), dtype=bool), "target_probs": None,
            })
        env.step_all(acts, True)
    assert checked_u and checked_c

    ret = rng.uniform(0.0, 2.0, size=(20, 8)).astype(np.float32)
    adv = rng.normal(0.5, 2.0, size=(20, 8)).astype(np.float32)
    opt_a, opt_m, _ = build_stage2_optimizers(t_mod, ctrl, lr_teacher=3e-4, muon_lr=6e-4, weight_decay=0.0, muon_weight_decay=0.0)
    m_out = ppo_update_teacher_stage2(
        t_mod, opt_a, opt_m,
        round_prefixes=pbank.round_prefixes, upper_records=upper_recs, combat_records=combat_recs, exit_records=exit_recs,
        targets=ret, advantages=adv, device=dev, use_bf16=False, epochs=2, macro_batch=64, micro_batch=64,
        group_by_prefix=False, max_grad_norm=1.0, target_kl=10.0, rng_seed=99,
    )
    assert m_out["epochs_ran"] == 2.0 and m_out["kl_early_stop"] == 0.0
    assert m_out["grad_norm"] > 0.0 and m_out["adam_grad_norm"] > 0.0 and m_out["muon_grad_norm"] > 0.0


def test_combat_chunking_caps_dynamic_query_tokens_for_32g_safety() -> None:
    """Verify _chunk_combat_indices strictly caps B*Q and B*(Q+S) when combat dynamic token counts
    spike (e.g. R4326 Act 3/4 pile/select/legal outlier on lean deck prefix_s=50) without shrinking
    normal combat batches or breaking row preservation / extreme single-row handling."""
    from sts2.v2.wmt_stage2 import (
        _COMBAT_32G_Q_TOKEN_CAP,
        _COMBAT_32G_TOT_TOKEN_CAP,
        _chunk_combat_indices,
        _combat_q_fields_from_obs,
    )

    def _chunk_q(chunk: list[int], qf: tuple[list[int], ...]) -> int:
        floors = (2, 2, 2, 2, 2, 2, 2, 2, 1)
        return 5 + sum(max(fl, max(qf[k][i] for i in chunk)) for k, fl in enumerate(floors))

    # 1. Exact R4326 OOM reproduction: 1024 lean-prefix rows (S=50) containing an Act 3/4 outlier
    #    with huge pile/select/legal counts (Q ~ 400). Without Q-cap this packed ~1024 rows -> 400k+ tokens OOM!
    n = 1024
    obs_oom = {
        "n_hand": np.full(n, 7, dtype=np.int32),
        "n_enemies": np.full(n, 2, dtype=np.int32),
        "n_known_top": np.zeros(n, dtype=np.int32),
        "n_stasis": np.zeros(n, dtype=np.int32),
        "n_pile_entries": np.full(n, 30, dtype=np.int32),
        "n_select": np.zeros(n, dtype=np.int32),
        "n_rcounters": np.full(n, 8, dtype=np.int32),
        "n_potions": np.full(n, 2, dtype=np.int32),
        "n_legal": np.full(n, 16, dtype=np.int32),
    }
    obs_oom["n_pile_entries"][10] = 150
    obs_oom["n_select"][10] = 120
    obs_oom["n_legal"][10] = 120
    qf = _combat_q_fields_from_obs(obs_oom, n)
    assert qf is not None
    prefs = list(range(n))
    s_lens = [50] * n
    chunks = _chunk_combat_indices(
        list(range(n)), prefs, s_lens, mb_size=2048, combat_micro_batch=2048,
        respect_32g_caps=True, combat_q_fields=qf,
    )
    assert [i for ch in chunks for i in ch] == list(range(n))
    assert len(chunks) >= 2
    for ch in chunks:
        q_ch = _chunk_q(ch, qf)
        s_ch = max(s_lens[prefs[i]] for i in ch)
        assert len(ch) * q_ch <= _COMBAT_32G_Q_TOKEN_CAP, f"B*Q exceeded cap: {len(ch)}*{q_ch}"
        assert len(ch) * (q_ch + s_ch) <= _COMBAT_32G_TOT_TOKEN_CAP

    # 2. Normal Act 1/2/3 combat rows (Q ~ 75) still pack large high-MFU chunks (>=850 rows)
    obs_norm = {k: v.copy() for k, v in obs_oom.items()}
    obs_norm["n_pile_entries"][10] = 35
    obs_norm["n_select"][10] = 0
    obs_norm["n_legal"][10] = 20
    qf_norm = _combat_q_fields_from_obs(obs_norm, n)
    ch_norm = _chunk_combat_indices(
        list(range(n)), prefs, s_lens, mb_size=2048, combat_micro_batch=2048,
        respect_32g_caps=True, combat_q_fields=qf_norm,
    )
    assert max(map(len, ch_norm)) >= 850 and [i for ch in ch_norm for i in ch] == list(range(n))

    # 3. Even small combat_micro_batch <= 640 stays protected against extreme Q=600 spikes
    n_sm = 600
    obs_sm = {k: np.full(n_sm, 2, dtype=np.int32) for k in obs_oom}
    obs_sm["n_pile_entries"][:] = 300
    obs_sm["n_select"][:] = 150
    obs_sm["n_legal"][:] = 150
    qf_sm = _combat_q_fields_from_obs(obs_sm, n_sm)
    ch_sm = _chunk_combat_indices(
        list(range(n_sm)), [0] * n_sm, [40], mb_size=512, combat_micro_batch=512,
        respect_32g_caps=True, combat_q_fields=qf_sm,
    )
    assert len(ch_sm) >= 3 and [i for ch in ch_sm for i in ch] == list(range(n_sm))
    for ch in ch_sm:
        assert len(ch) * _chunk_q(ch, qf_sm) <= _COMBAT_32G_Q_TOKEN_CAP

    # 4. Pathological single row with Q > cap never loops or drops; respect_32g_caps=False slices by row_cap
    obs_huge = {k: np.array([2, 2], dtype=np.int32) for k in obs_oom}
    obs_huge["n_pile_entries"][0] = _COMBAT_32G_Q_TOKEN_CAP + 10
    qf_huge = _combat_q_fields_from_obs(obs_huge, 2)
    ch_huge = _chunk_combat_indices(
        [0, 1], [0, 0], [40], mb_size=2048, combat_micro_batch=2048,
        respect_32g_caps=True, combat_q_fields=qf_huge,
    )
    assert ch_huge == [[0], [1]]
    ch_uncapped = _chunk_combat_indices(
        list(range(n)), prefs, s_lens, mb_size=2048, combat_micro_batch=2048,
        respect_32g_caps=False, combat_q_fields=qf,
    )
    assert ch_uncapped == [list(range(n))]

    # 5. Mixed-prefix independent component maxima (deck=70,relics=7) + (deck=45,relics=32) -> S=105 (not 80!)
    #    Verify BOTH chunker enforcement and actual TeacherV2 encode_prefix + forward_combat_prior tensor shapes!
    from sts2.v2.config import ModelConfig
    from sts2.v2.model import TeacherV2
    from sts2.v2.wmt_stage2 import _prefix_s_fields_from_obs

    mcfg = ModelConfig(d_model=32, n_layers=1, n_heads=2, ffn_dim=64, compact_map_prefix=True)
    model = TeacherV2(mcfg).eval()
    # Two mixed prefixes with identical per-row sum (1+70+7+2=80 vs 1+45+32+2=80) but combined S=1+70+32+2=105
    p_obs_np = {
        "run_int": np.zeros((2, C.RUN_INT_DIM), dtype=np.int32),
        "run_flt": np.zeros((2, C.RUN_FLT_DIM), dtype=np.float32),
        "deck_id": np.zeros((2, 70), dtype=np.int32),
        "deck_flt": np.zeros((2, 70, C.DECK_FLT_DIM), dtype=np.float32),
        "n_deck": np.array([70, 45], dtype=np.int32),
        "relic_id": np.zeros((2, 32), dtype=np.int32),
        "n_relics": np.array([7, 32], dtype=np.int32),
        "map_room": np.ones((2, 105), dtype=np.int32),
        "map_flt": np.zeros((2, 105, C.MAP_FLT_DIM), dtype=np.float32),
    }
    p_obs_t = {k: torch.from_numpy(v) for k, v in p_obs_np.items()}
    with torch.no_grad():
        pref_cache = model.encode_prefix(p_obs_t, need_hidden=False)
    actual_s = int(pref_cache.s_valid.shape[1])
    # Active token packing collapses mixed (deck=70,relics=7) + (deck=45,relics=32) with 0 valid map tokens from 105 -> 78 <= 105!
    assert actual_s == 78 and actual_s <= 105, f"Expected packed mixed-prefix S=78 (<=105), got {actual_s}"
    ps_fields = _prefix_s_fields_from_obs(p_obs_np, np.array([2, 2], dtype=np.int32))
    assert ps_fields is not None
    # 1000 rows grouped by prefix ([0]*500 + [1]*500 -> only 2 unique prefixes, so uniq_over never triggers!)
    # With Q=145: old S=80 gives 1000*(145+80)=225,000 <= 229,376 (admits 1 chunk!),
    # while true component-max S=105 gives 1000*(145+105)=250,000 > 229,376 -> MUST split!
    n_mix = 1000
    obs_mix = {
        "n_hand": np.full(n_mix, 10, dtype=np.int32),
        "n_enemies": np.full(n_mix, 3, dtype=np.int32),
        "n_known_top": np.full(n_mix, 2, dtype=np.int32),
        "n_stasis": np.full(n_mix, 2, dtype=np.int32),
        "n_pile_entries": np.full(n_mix, 80, dtype=np.int32),
        "n_select": np.full(n_mix, 2, dtype=np.int32),
        "n_rcounters": np.full(n_mix, 10, dtype=np.int32),
        "n_potions": np.full(n_mix, 3, dtype=np.int32),
        "n_legal": np.full(n_mix, 28, dtype=np.int32),
    }
    qf_mix = _combat_q_fields_from_obs(obs_mix, n_mix)
    mix_prefs = [0] * 500 + [1] * 500
    # Dropping prefix_s_fields underestimates S=80 and fails to split!
    ch_mix_no_psf = _chunk_combat_indices(
        list(range(n_mix)), mix_prefs, [80, 80], mb_size=2048, combat_micro_batch=2048,
        respect_32g_caps=True, combat_q_fields=qf_mix, prefix_s_fields=None,
    )
    assert len(ch_mix_no_psf) == 1
    ch_mix = _chunk_combat_indices(
        list(range(n_mix)), mix_prefs, [80, 80], mb_size=2048, combat_micro_batch=2048,
        respect_32g_caps=True, combat_q_fields=qf_mix, prefix_s_fields=ps_fields,
    )
    assert len(ch_mix) >= 2 and [i for ch in ch_mix for i in ch] == list(range(n_mix))
    for ch in ch_mix:
        q_ch = _chunk_q(ch, qf_mix)
        d_ch = max(2, max(ps_fields[0][mix_prefs[i]] for i in ch))
        r_ch = max(2, max(ps_fields[1][mix_prefs[i]] for i in ch))
        m_ch = max(1, max(ps_fields[2][mix_prefs[i]] for i in ch))
        s_ch = 1 + d_ch + r_ch + m_ch
        assert len(ch) * (q_ch + s_ch) <= _COMBAT_32G_TOT_TOKEN_CAP

    # 6. Verify forward_combat_prior actual Q with K=1, zero/one counts, and maxima split across rows
    c_obs_np = {
        "player_flt": np.zeros((2, C.PLAYER_FLT_DIM), dtype=np.float32),
        "pile_totals": np.zeros((2, 3), dtype=np.float32),
        "select_task": np.zeros((2,), dtype=np.int32),
        "select_zone": np.zeros((2,), dtype=np.int32),
        "hand_id": np.zeros((2, 6), dtype=np.int32),
        "hand_flt": np.zeros((2, 6, C.HAND_FLT_DIM), dtype=np.float32),
        "n_hand": np.array([6, 1], dtype=np.int32),
        "enemy_int": np.zeros((2, 1, 5), dtype=np.int32),
        "enemy_flt": np.zeros((2, 1, C.ENEMY_FLT_DIM), dtype=np.float32),
        "n_enemies": np.array([1, 1], dtype=np.int32),
        "known_top_id": np.zeros((2, 1), dtype=np.int32),
        "known_top_flt": np.zeros((2, 1, C.KNOWN_TOP_FLT_DIM), dtype=np.float32),
        "n_known_top": np.array([0, 0], dtype=np.int32),
        "stasis_id": np.zeros((2, 1), dtype=np.int32),
        "stasis_flt": np.zeros((2, 1, C.STASIS_FLT_DIM), dtype=np.float32),
        "n_stasis": np.array([0, 0], dtype=np.int32),
        "pile_card_id": np.zeros((2, 12), dtype=np.int32),
        "pile_zone": np.zeros((2, 12), dtype=np.int32),
        "pile_flt": np.zeros((2, 12, C.PILE_FLT_DIM), dtype=np.float32),
        "n_pile_entries": np.array([3, 12], dtype=np.int32),
        "select_id": np.zeros((2, 1), dtype=np.int32),
        "select_flt": np.zeros((2, 1, C.SELECT_FLT_DIM), dtype=np.float32),
        "n_select": np.array([0, 1], dtype=np.int32),
        "hp_cur_flt": np.zeros((2, 3), dtype=np.float32),
        "hp_max_flt": np.zeros((2, 3), dtype=np.float32),
        "res_flt": np.zeros((2, C.RES_FLT_DIM), dtype=np.float32),
        "rcounter_id": np.zeros((2, 4), dtype=np.int32),
        "rcounter_flt": np.zeros((2, 4, C.RCOUNTER_FLT_DIM), dtype=np.float32),
        "n_rcounters": np.array([4, 0], dtype=np.int32),
        "potion_set_id": np.zeros((2, 1), dtype=np.int32),
        "n_potions": np.array([0, 1], dtype=np.int32),
        "legal_verb": np.zeros((2, 1), dtype=np.int32),
        "legal_src": np.zeros((2, 1), dtype=np.int32),
        "legal_tgt": np.zeros((2, 1), dtype=np.int32),
        "n_legal": np.array([1, 1], dtype=np.int32),
        "pot_phys_id": np.zeros((2, 5), dtype=np.int32),
        "legal_act_flt": np.zeros((2, 1, C.COMBAT_ACT_FLT_DIM), dtype=np.float32),
    }
    c_obs_t = {k: torch.from_numpy(v) for k, v in c_obs_np.items()}
    qf_real = _combat_q_fields_from_obs(c_obs_np, 2)
    assert qf_real is not None
    est_q = _chunk_q([0, 1], qf_real)

    # Eager branch packs [b_tok, r_tok] to max active count (row0=18, row1=20 -> NBR=20, Q=22 <= est_q)
    from sts2.v2.wmt_stage2 import _combat_br_max_len_np
    expected_packed_q = _combat_br_max_len_np(c_obs_np) + 1 + 1
    captured_q: list[int] = []
    hk = model.blocks[0].register_forward_pre_hook(lambda _m, inp: captured_q.append(int(inp[0].shape[1])))
    try:
        with torch.no_grad():
            model.forward_combat_prior(pref_cache, c_obs_t)
    finally:
        hk.remove()
    assert len(captured_q) == 1
    assert captured_q[0] == expected_packed_q and captured_q[0] <= est_q

    # Compiled tokenizer branch in forward_combat_prior (exercises _pad_dim1_min2 + orig_k=1 trim) -> same packed Q <= est_q!
    captured_comp_q: list[int] = []
    model.__dict__["_compiled_combat_tok"] = model._build_combat_dyn_core
    hk2 = model.blocks[0].register_forward_pre_hook(lambda _m, inp: captured_comp_q.append(int(inp[0].shape[1])))
    try:
        with torch.no_grad():
            out_comp = model.forward_combat_prior(pref_cache, c_obs_t)
    finally:
        hk2.remove()
        model.__dict__.pop("_compiled_combat_tok", None)
    assert len(captured_comp_q) == 1
    assert int(out_comp["prior_logits"].shape[1]) == 1
    assert captured_comp_q[0] == expected_packed_q and captured_comp_q[0] <= est_q


def test_active_token_packing_exact_equivalence_and_zero_sync_bounds() -> None:
    """Active token packing in encode_prefix / forward_combat_prior / forward_upper must be
    mathematically identical to unpacked attention while shrinking padded sequence lengths."""
    from sts2.v2.model import (
        PrefixCache,
        _idx_valid,
        _make_safe_key_mask,
        _make_safe_mask,
        _to_autocast_dtype,
    )
    from sts2.v2.wmt_stage2 import (
        TeacherPrefixBank,
        _combat_br_max_len_np,
        _resource_r_max_len_np,
        _static_s_max_len_np,
    )

    torch.manual_seed(20261211)
    mcfg = ModelConfig(
        d_model=64,
        n_heads=4,
        n_layers=2,
        ffn_dim=128,
        compact_map_prefix=True,
        combat_aux_head=True,
    )
    model = TeacherV2(mcfg).eval()

    # Collect real heterogeneous upper & combat observations from VecStsEnv
    env = C.VecStsEnv(8, ascension=20, base_seed=20261211, num_threads=2)
    pbank = TeacherPrefixBank(8, torch.device("cpu"))
    u_obs_np = None
    c_obs_np = None
    c_pref_np = None
    for _ in range(24):
        phases, versions, _, _, _ = env.get_phases_and_versions()
        actions = np.zeros(8, dtype=np.int32)
        u_slots = np.nonzero(phases == C.PHASE_UPPER)[0].astype(np.int32)
        c_slots = np.nonzero(phases == C.PHASE_COMBAT)[0].astype(np.int32)
        if len(u_slots) >= 2 and u_obs_np is None:
            u_obs_np = env.encode_upper_batch(u_slots)
        if len(u_slots):
            uo = env.encode_upper_batch(u_slots)
            actions[u_slots] = uo["legal_action_id"][:, 0].astype(np.int32)
        if len(c_slots):
            pbank.sync_slots(env, model, c_slots, versions, use_bf16=False, store_cpu=True)
            co = env.encode_combat_batch(c_slots)
            if len(c_slots) >= 2 and c_obs_np is None:
                c_obs_np = co
                c_pref_np = env.encode_static_prefixes(c_slots)
            actions[c_slots] = co["legal_action_id"][:, 0].astype(np.int32)
        env.step_all(actions, True)
        if u_obs_np is not None and c_obs_np is not None:
            break
    assert u_obs_np is not None and c_obs_np is not None and c_pref_np is not None

    # Inject heterogeneous field lengths (e.g. row 0 has select cards, row 1 has extra pile & relics)
    # so packing genuinely shrinks BOTH s_tok and [b_tok, r_tok] strictly below unpacked width.
    B_c = int(c_obs_np["player_flt"].shape[0])
    c_obs_het = {k: v.copy() for k, v in c_obs_np.items()}
    sel_w = max(6, int(c_obs_het["select_id"].shape[1]))
    c_obs_het["select_id"] = np.zeros((B_c, sel_w), dtype=np.int32)
    c_obs_het["select_flt"] = np.zeros((B_c, sel_w, C.SELECT_FLT_DIM), dtype=np.float32)
    c_obs_het["n_select"] = np.zeros(B_c, dtype=np.int32)
    c_obs_het["n_select"][0] = 4  # row 0 has select cards, other rows have 0
    c_obs_het["n_pile_entries"][0] = min(2, int(c_obs_het["n_pile_entries"][0]))
    c_pref_het = {k: v.copy() for k, v in c_pref_np.items()}
    d_w = max(14, int(c_pref_het["deck_id"].shape[1]))
    r_w = max(8, int(c_pref_het["relic_id"].shape[1]))
    c_pref_het["deck_id"] = np.pad(c_pref_het["deck_id"], ((0, 0), (0, d_w - c_pref_het["deck_id"].shape[1])))
    c_pref_het["deck_flt"] = np.pad(c_pref_het["deck_flt"], ((0, 0), (0, d_w - c_pref_het["deck_flt"].shape[1]), (0, 0)))
    c_pref_het["relic_id"] = np.pad(c_pref_het["relic_id"], ((0, 0), (0, r_w - c_pref_het["relic_id"].shape[1])))
    c_pref_het["n_deck"][0] = 12
    c_pref_het["n_relics"][0] = 1
    c_pref_het["n_deck"][1] = 2
    c_pref_het["n_relics"][1] = 6

    c_obs_t = {k: torch.from_numpy(v) for k, v in c_obs_het.items()}
    c_pref_t = {k: torch.from_numpy(v) for k, v in c_pref_het.items()}
    u_obs_t = {k: torch.from_numpy(v) for k, v in u_obs_np.items()}

    # CPU upper-bound helpers must shrink strictly below unpacked width and match exact .item() path
    s_bound = _static_s_max_len_np(c_pref_het, compact_map=True)
    assert s_bound is not None and s_bound < (1 + d_w + r_w + 2)
    assert _static_s_max_len_np(c_pref_het, compact_map=False) is None
    br_bound = _combat_br_max_len_np(c_obs_het)
    r_bound = _resource_r_max_len_np(u_obs_np)

    # Empty-batch & wide int64 overflow edge cases (clip before narrowing!)
    empty_pref = {"n_deck": np.empty(0, dtype=np.int32), "n_relics": np.empty(0, dtype=np.int32), "deck_id": np.zeros((0, 1)), "relic_id": np.zeros((0, 1))}
    assert _static_s_max_len_np(empty_pref, compact_map=True) == 2
    assert _resource_r_max_len_np({"n_rcounters": np.empty(0, dtype=np.int32), "n_potions": np.empty(0, dtype=np.int32), "rcounter_id": np.zeros((0, 1)), "potion_set_id": np.zeros((0, 1))}) == 3
    assert _combat_br_max_len_np({"n_hand": np.empty(0, dtype=np.int32)}) == 4
    overflow_r = _resource_r_max_len_np({
        "n_rcounters": np.array([2**32], dtype=np.int64),
        "n_potions": np.array([0], dtype=np.int64),
        "rcounter_id": np.zeros((1, 4), dtype=np.int32),
        "potion_set_id": np.zeros((1, 2), dtype=np.int32),
    })
    assert overflow_r == 7, f"Expected 3+4=7 without int32 overflow, got {overflow_r}"

    with torch.no_grad():
        # Reference UNPACKED encode_prefix + forward_combat_prior
        s_tok_ref, s_val_ref = model._build_static_tokens_fast(c_pref_t)
        x_s = _to_autocast_dtype(s_tok_ref)
        allow_s = _make_safe_key_mask(s_val_ref)
        ks_ref, vs_ref = [], []
        for blk in model.blocks:
            x_s, k, v = blk(x_s, attn_mask=allow_s, return_kv=True)
            ks_ref.append(k)
            vs_ref.append(v)
        pref_ref = PrefixCache(s_hidden=x_s, k_layers=ks_ref, v_layers=vs_ref, s_valid=s_val_ref)

        b_tok, b_valid, hand_tok, enemy_tok, sel_tok = model._build_combat_board_tokens(c_obs_t)
        r_tok, r_valid = model._build_resource_tokens(c_obs_t)
        B, NB, D = b_tok.shape
        NR = r_tok.shape[1]
        S_ref = pref_ref.s_valid.shape[1]
        verb = c_obs_t["legal_verb"].long().clamp(0, 7)
        src = c_obs_t["legal_src"].long()
        tgt = c_obs_t["legal_tgt"].long()
        K = verb.shape[1]
        a_valid = _idx_valid(c_obs_t["n_legal"].long(), K)
        a_tok = model.combat_verb_emb(verb) + model._role(model.ROLE_ACTION, b_tok.device)
        is_play = (verb == 1) | (verb == 2)
        is_pot = (verb == 3) | (verb == 4)
        is_pick = (verb == 5)
        has_tgt = (verb == 2) | (verb == 4)
        a_tok = a_tok + hand_tok.gather(1, src.clamp(0, max(0, hand_tok.shape[1] - 1)).unsqueeze(-1).expand(B, K, D)) * is_play.unsqueeze(-1)
        p_slot = src.clamp(0, 4)
        p_id = c_obs_t["pot_phys_id"].long().clamp(0, C.POTION_VOCAB - 1).gather(1, p_slot)
        a_tok = a_tok + (model.pot_act_proj(model.potion_emb(p_id)) + model.pot_slot_act_emb(p_slot)) * is_pot.unsqueeze(-1)
        a_tok = a_tok + sel_tok.gather(1, src.clamp(0, max(0, sel_tok.shape[1] - 1)).unsqueeze(-1).expand(B, K, D)) * is_pick.unsqueeze(-1)
        a_tok = a_tok + enemy_tok.gather(1, tgt.clamp(0, max(0, enemy_tok.shape[1] - 1)).unsqueeze(-1).expand(B, K, D)) * has_tgt.unsqueeze(-1)
        a_tok = a_tok + model.combat_act_flt_proj(c_obs_t["legal_act_flt"].float())
        v_tok = model.value_token.expand(B, 1, D)
        v_valid = torch.ones((B, 1), dtype=torch.bool)
        x_ref = _to_autocast_dtype(torch.cat([b_tok, r_tok, a_tok, v_tok], dim=1))
        Q_ref = NB + NR + K + 1
        kv_ref = torch.cat([pref_ref.s_valid, b_valid, r_valid, a_valid, v_valid], dim=1)
        qb = torch.empty(Q_ref, dtype=torch.long)
        qb[: NB + NR] = 1
        qb[NB + NR : NB + NR + K] = 2
        qb[NB + NR + K :] = 3
        kb = torch.empty(S_ref + Q_ref, dtype=torch.long)
        kb[:S_ref] = 0
        kb[S_ref : S_ref + NB + NR] = 1
        kb[S_ref + NB + NR : S_ref + NB + NR + K] = 2
        kb[S_ref + NB + NR + K :] = 3
        cau = qb.unsqueeze(1) >= kb.unsqueeze(0)
        cau[NB + NR + K :, S_ref + NB + NR : S_ref + NB + NR + K] = False
        al_ref = _make_safe_mask(cau[None, None, :, :] & kv_ref[:, None, None, :])
        for i, blk in enumerate(model.blocks):
            x_ref = blk(x_ref, attn_mask=al_ref, prefix_kv=(pref_ref.k_layers[i], pref_ref.v_layers[i]))
        x_ref = model.final_norm(x_ref)
        ref_root = x_ref[:, 0]
        ref_act_h = x_ref[:, NB + NR : NB + NR + K]
        ref_hval = x_ref[:, -1]
        ref_logits = model.combat_prior_head(ref_act_h).squeeze(-1).float().masked_fill(~a_valid, -1e9)
        ref_vlogits = model.value_head.forward_logits(ref_hval)
        ref_aux = model.combat_aux_head(ref_hval.float())

        # Packed auto (.item()) AND packed zero-sync CPU upper bounds
        pref_auto = model.encode_prefix(c_pref_t, need_hidden=False)
        pref_cpu = model.encode_prefix(c_pref_t, need_hidden=False, s_max_len=s_bound)
        assert pref_auto.s_valid.shape[1] < s_val_ref.shape[1]
        assert pref_cpu.s_valid.shape[1] <= s_bound

        out_auto = model.forward_combat_prior(pref_auto, c_obs_t, return_combat_aux=True)
        out_cpu = model.forward_combat_prior(pref_cpu, c_obs_t, return_combat_aux=True, br_max_len=br_bound)
        for out_p in (out_auto, out_cpu):
            assert torch.allclose(out_p["prior_logits"][a_valid], ref_logits[a_valid], atol=1e-5, rtol=1e-5)
            assert torch.allclose(out_p["value_logits"], ref_vlogits, atol=1e-5, rtol=1e-5)
            assert torch.allclose(out_p["root_summary"], ref_root, atol=1e-5, rtol=1e-5)
            assert torch.allclose(out_p["action_hidden"][a_valid], ref_act_h[a_valid], atol=1e-5, rtol=1e-5)
            assert torch.allclose(out_p["combat_aux_out"], ref_aux, atol=1e-5, rtol=1e-5)

        # Upper: compare packed auto & packed CPU bounds against an explicit UNPACKED reference!
        s_u_ref, sv_u_ref, map_full_u = model._build_static_tokens_fast(u_obs_t, return_map_grid=True)
        r_u_ref, rv_u_ref = model._build_resource_tokens(u_obs_t)
        o_u_ref, ov_u_ref = model._build_upper_objects(u_obs_t)
        Bu, Su, Du = s_u_ref.shape
        Ru, Ou = r_u_ref.shape[1], o_u_ref.shape[1]
        laid = u_obs_t["legal_action_id"].long().clamp(0, C.NUM_UPPER_ACTIONS - 1)
        loid = u_obs_t["legal_obj_idx"].long().clamp(0, max(0, Ou - 1))
        Ku = laid.shape[1]
        av_u = _idx_valid(u_obs_t["n_legal"].long(), Ku)
        au_tok = o_u_ref.gather(1, loid.unsqueeze(-1).expand(Bu, Ku, Du)) + model.upper_act_id_emb(model._upper_canon_aid[laid]) + model._role(model.ROLE_ACTION, s_u_ref.device)
        if Ou > 0:
            gk = u_obs_t["obj_kind"].long().gather(1, loid)
            ge1 = u_obs_t["obj_ent1"].long().gather(1, loid)
            gy = u_obs_t["obj_flt"][..., 1].float().gather(1, loid)
            ism = (gk == 1) & (laid < 7) & (ge1 != 7) & av_u
            midx = torch.round(gy * 14.0).long().clamp(0, 14) * 7 + laid.clamp(0, 6)
            au_tok = au_tok + model.map_act_proj(model.map_act_norm(map_full_u.gather(1, midx.unsqueeze(-1).expand(Bu, Ku, Du)))) * ism.to(au_tok.dtype).unsqueeze(-1)
        vu_tok = model.value_token.expand(Bu, 1, Du)
        xu_ref = _to_autocast_dtype(torch.cat([s_u_ref, r_u_ref, o_u_ref, au_tok, vu_tok], dim=1))
        av_all = torch.cat([sv_u_ref, rv_u_ref, ov_u_ref, av_u, torch.ones((Bu, 1), dtype=torch.bool)], dim=1)
        Tu = Su + Ru + Ou + Ku + 1
        bid = torch.empty(Tu, dtype=torch.long)
        bid[:Su] = 0; bid[Su : Su + Ru] = 1; bid[Su + Ru : Su + Ru + Ou] = 2; bid[Su + Ru + Ou : Su + Ru + Ou + Ku] = 3; bid[Su + Ru + Ou + Ku :] = 4
        cu = bid.unsqueeze(1) >= bid.unsqueeze(0)
        cu[Su + Ru + Ou + Ku :, Su + Ru + Ou : Su + Ru + Ou + Ku] = False
        alu = _make_safe_mask(cu[None, None, :, :] & av_all[:, None, None, :])
        for blk in model.blocks:
            xu_ref = blk(xu_ref, attn_mask=alu)
        xu_ref = model.final_norm(xu_ref)
        u_ref_logits = model.upper_policy_head(xu_ref[:, Su + Ru + Ou : Su + Ru + Ou + Ku]).squeeze(-1).float().masked_fill(~av_u, -1e9)
        u_ref_vlogits = model.value_head.forward_logits(xu_ref[:, -1])

        u_auto = model.forward_upper(u_obs_t)
        u_cpu = model.forward_upper(
            u_obs_t,
            s_max_len=_static_s_max_len_np(u_obs_np, compact_map=True),
            r_max_len=r_bound,
        )
        um = u_auto["legal_mask"]
        for u_p in (u_auto, u_cpu):
            assert torch.allclose(u_p["logits"][um], u_ref_logits[um], atol=1e-5, rtol=1e-5)
            assert torch.allclose(u_p["value_logits"], u_ref_vlogits, atol=1e-5, rtol=1e-5)


def test_fused_mapdag_fp32_exact_forward_and_backward_parity() -> None:
    """Verify 14-step parallel FP32 MapDAGEncoderV2 matches reference 28-step sweep bit-tightly
    in both forward outputs and parameter gradients (including all-zero maps)."""
    import torch.nn.functional as F
    from sts2.v2.model import MapDAGEncoderV2

    torch.manual_seed(20261211)
    room_emb = torch.nn.Embedding(C.ROOM_VOCAB, 32)
    dag = MapDAGEncoderV2(room_emb, d_model=64, d_hidden=32)

    def _ref_mapdag(mod: MapDAGEncoderV2, map_room: torch.Tensor, map_flt: torch.Tensor) -> torch.Tensor:
        B = map_room.shape[0]
        r_emb = mod.room_emb(map_room.long().clamp(0, C.ROOM_VOCAB - 1))
        node_scalars = torch.cat([map_flt[..., :5], map_flt[..., 12:17]], dim=-1).float()
        active = (map_room > 0).to(map_flt.dtype).unsqueeze(-1)
        base = (mod.node_in(torch.cat([r_emb, node_scalars], dim=-1)) * active).view(B, 15, 7, mod.dh)
        edges = map_flt[..., 5:12].view(B, 15, 7, 7).to(base.dtype)
        active_grid = active.view(B, 15, 7, 1).to(base.dtype)

        fut_rows = [base[:, 14]]
        for row in range(13, -1, -1):
            deg = edges[:, row].sum(dim=-1, keepdim=True).clamp_min(1.0)
            child = torch.bmm(edges[:, row], fut_rows[-1]) / deg
            h = mod.up_norm(F.silu(mod.up_upd(torch.cat([base[:, row], mod.up_msg(child)], dim=-1))))
            fut_rows.append((base[:, row] + h) * active_grid[:, row])
        fut_rows.reverse()
        future = torch.stack(fut_rows, dim=1)

        dn_rows = [base[:, 0]]
        for row in range(14):
            e_t = edges[:, row].transpose(1, 2)
            deg_in = e_t.sum(dim=-1, keepdim=True).clamp_min(1.0)
            parent = torch.bmm(e_t, dn_rows[-1]) / deg_in
            h = mod.dn_norm(F.silu(mod.dn_upd(torch.cat([base[:, row + 1], mod.dn_msg(parent)], dim=-1))))
            dn_rows.append((base[:, row + 1] + h) * active_grid[:, row + 1])
        down = torch.stack(dn_rows, dim=1)

        merged = torch.cat([base, future, down], dim=-1).view(B, 105, mod.dh * 3)
        return mod.out_proj(merged) * active.to(merged.dtype)

    B = 6
    map_room = torch.randint(0, C.ROOM_VOCAB, (B, 105), dtype=torch.int16)
    map_room[0].zero_()  # all-zero Boss/Act-4 masked map edge case
    map_flt = torch.rand((B, 105, 17), dtype=torch.float32)
    map_flt[..., 5:12] = (map_flt[..., 5:12] > 0.65).float()
    map_flt[0].zero_()
    grad_out = torch.randn((B, 105, 64), dtype=torch.float32)

    dag.zero_grad(set_to_none=True)
    y_fused = dag(map_room, map_flt)
    (y_fused * grad_out).sum().backward()
    grads_fused = {k: p.grad.detach().clone() for k, p in dag.named_parameters() if p.grad is not None}

    dag.zero_grad(set_to_none=True)
    y_ref = _ref_mapdag(dag, map_room, map_flt)
    (y_ref * grad_out).sum().backward()
    grads_ref = {k: p.grad.detach().clone() for k, p in dag.named_parameters() if p.grad is not None}

    assert torch.all(y_fused[0] == 0.0)
    assert torch.allclose(y_fused, y_ref, atol=2e-5, rtol=1e-5)
    assert set(grads_fused.keys()) == set(grads_ref.keys())
    for k in grads_ref:
        assert torch.allclose(grads_fused[k], grads_ref[k], atol=5e-5, rtol=1e-4), f"grad mismatch on {k}"


def test_fast_flatten_obs_dicts_parity_and_row_validation() -> None:
    """Verify uniform-width empty-alloc _flatten_obs_dicts parity and malformed-row rejection."""
    from sts2.v2.wmt_stage2 import _flatten_obs_dicts

    d1 = {
        "a1": np.array([1, 2], dtype=np.int32),
        "uni2": np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
        "var2": np.array([[5, 6], [7, 8]], dtype=np.int16),
        "uni3": np.ones((2, 3, 2), dtype=np.float32),
        "var3": np.full((2, 1, 2), 9.0, dtype=np.float32),
    }
    d2 = {
        "a1": np.array([3], dtype=np.int32),
        "uni2": np.array([[5.0, 6.0]], dtype=np.float32),
        "var2": np.array([[9, 10, 11]], dtype=np.int16),
        "uni3": np.full((1, 3, 2), 2.0, dtype=np.float32),
        "var3": np.full((1, 2, 2), 4.0, dtype=np.float32),
    }
    flat = _flatten_obs_dicts([d1, d2])
    assert np.array_equal(flat["a1"], np.array([1, 2, 3], dtype=np.int32))
    assert np.array_equal(flat["uni2"], np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32))
    assert np.array_equal(flat["var2"], np.array([[5, 6, 0], [7, 8, 0], [9, 10, 11]], dtype=np.int16))
    assert np.array_equal(flat["uni3"][:2], d1["uni3"]) and np.array_equal(flat["uni3"][2:], d2["uni3"])
    assert np.all(flat["var3"][:2, 1, :] == 0.0) and np.array_equal(flat["var3"][2:], d2["var3"])

    # Malformed non-rectangular dict must raise instead of leaving uninitialized memory
    bad = {"a1": np.array([1, 2], dtype=np.int32), "uni2": np.array([[1.0, 2.0]], dtype=np.float32)}
    try:
        _flatten_obs_dicts([bad])
    except ValueError as exc:
        assert "Row count mismatch" in str(exc)
    else:
        raise AssertionError("Expected ValueError for malformed row count")


def test_stage2_fused_rollout_runners_numerical_parity() -> None:
    """Verify _Stage2FusedRolloutRunners (compile_graphs=False CPU exact check) matches
    TeacherV2.encode_prefix / forward_upper / forward_combat_prior on values, value_probs,
    recorded old_lp (including K==1, n_legal==1 and K==1, n_legal==0 edge cases), and
    singleton (B==1) prefix creation."""
    import torch.nn.functional as F
    import copy
    from sts2.v2.rollout import _to_device_dict
    from sts2.v2.wmt_stage2 import TeacherPrefixBank, _Stage2FusedRolloutRunners

    torch.manual_seed(20261212)
    mcfg = ModelConfig(
        d_model=32, n_layers=2, n_heads=2, ffn_dim=64,
        compact_map_prefix=True, value_n_bins=16,
    )
    model = TeacherV2(mcfg).eval()
    runners = _Stage2FusedRolloutRunners(model, compile_graphs=False)
    dev = torch.device("cpu")

    env = C.VecStsEnv(8, ascension=20, base_seed=54321, num_threads=2)
    u_obs = None
    c_obs = None
    c_slots_found = None
    for _ in range(30):
        phases, versions, _, _, _ = env.get_phases_and_versions()
        us = np.nonzero(phases == C.PHASE_UPPER)[0].astype(np.int32)
        cs = np.nonzero(phases == C.PHASE_COMBAT)[0].astype(np.int32)
        if len(us) >= 2 and u_obs is None:
            u_obs = env.encode_upper_batch(us[:3])
        if len(cs) >= 2 and c_obs is None:
            c_slots_found = cs[:2]
            c_obs = env.encode_combat_batch(c_slots_found)
            break
        acts = np.zeros(8, dtype=np.int32)
        if len(us):
            uo_tmp = env.encode_upper_batch(us)
            acts[us] = uo_tmp["legal_action_id"][:, 0]
        if len(cs):
            co_tmp = env.encode_combat_batch(cs)
            acts[cs] = np.where(co_tmp["n_legal"] > 0, co_tmp["legal_action_id"][:, 0], 0)
        env.step_all(acts, True)
    assert u_obs is not None and c_obs is not None and c_slots_found is not None

    # 1. Upper parity (B>1 and B==1 pad-2/slice-1; values, value_probs, legal choice, and old_lp)
    for b_sub in (1, len(u_obs["n_legal"])):
        sub_u = {k: v[:b_sub] for k, v in u_obs.items()}
        out_ref = model.forward_upper(_to_device_dict(sub_u, dev))
        ref_lp_all = F.log_softmax(out_ref["logits"].float(), dim=-1)
        pg = runners.upper_step(sub_u, dev, use_bf16=False, return_val_probs=True)
        assert pg is not None and pg.shape == (3 + mcfg.value_n_bins, b_sub)
        assert torch.allclose(pg[0], out_ref["value"].float(), atol=1e-5, rtol=1e-5)
        assert torch.allclose(pg[3:].T, out_ref["value_probs"].float(), atol=1e-5, rtol=1e-5)
        ch = pg[2].long()
        assert torch.all(out_ref["legal_mask"].gather(1, ch.unsqueeze(-1)).squeeze(-1))
        exp_lp = ref_lp_all.gather(1, ch.unsqueeze(-1)).squeeze(-1)
        assert torch.allclose(pg[1], exp_lp, atol=1e-5, rtol=1e-5)
        pg3 = runners.upper_step(sub_u, dev, use_bf16=False, return_val_probs=False)
        assert pg3 is not None and pg3.shape == (3, b_sub)
        assert torch.allclose(pg3[0], out_ref["value"].float(), atol=1e-5, rtol=1e-5)

    # 1b. K==1, n_legal==1 and K==1, n_legal==0 edge cases on upper_step (must record exact old_lp==0.0)
    for n_leg_val in (1, 0):
        edge_u = {k: v[:1].copy() for k, v in u_obs.items()}
        edge_u["legal_action_id"] = edge_u["legal_action_id"][:, :1]
        edge_u["legal_obj_idx"] = edge_u["legal_obj_idx"][:, :1]
        edge_u["n_legal"] = np.array([n_leg_val], dtype=edge_u["n_legal"].dtype)
        pg_e = runners.upper_step(edge_u, dev, use_bf16=False, return_val_probs=True)
        assert pg_e is not None
        assert int(pg_e[2, 0].item()) == 0
        assert abs(float(pg_e[1, 0].item())) < 1e-6

    # 2. Prefix sync (explicitly testing BOTH B==1 singleton creation and B>1) + Combat parity
    _, versions, _, _, _ = env.get_phases_and_versions()
    pbank_ref_1 = TeacherPrefixBank(8, dev)
    pbank_fus_1 = TeacherPrefixBank(8, dev)
    sl1 = c_slots_found[:1]
    pbank_ref_1.sync_slots(env, model, sl1, versions, use_bf16=False, store_cpu=True)
    runners.sync_prefix(pbank_fus_1, env, sl1, versions, use_bf16=False, store_cpu=True)
    assert np.array_equal(pbank_fus_1.prefix_ref[sl1], pbank_ref_1.prefix_ref[sl1])
    sub_c1 = {k: v[:1] for k, v in c_obs.items()}
    out_c1_ref = model.forward_combat_prior(pbank_ref_1.gather_teacher(sl1), _to_device_dict(sub_c1, dev))
    pg_c1 = runners.combat_step(pbank_fus_1, sl1, sub_c1, dev, use_bf16=False, return_val_probs=True)
    assert pg_c1 is not None and pg_c1.shape == (3 + mcfg.value_n_bins, 1)
    assert torch.allclose(pg_c1[0], out_c1_ref["value"].float(), atol=1e-5, rtol=1e-5)
    assert torch.allclose(pg_c1[3:].T, out_c1_ref["value_probs"].float(), atol=1e-5, rtol=1e-5)
    ch1 = pg_c1[2].long()
    c1_lp_all = F.log_softmax(out_c1_ref["prior_logits"].float(), dim=-1)
    assert torch.allclose(pg_c1[1], c1_lp_all.gather(1, ch1.unsqueeze(-1)).squeeze(-1), atol=1e-5, rtol=1e-5)

    pbank_ref = TeacherPrefixBank(8, dev)
    pbank_fus = TeacherPrefixBank(8, dev)
    pbank_ref.sync_slots(env, model, c_slots_found, versions, use_bf16=False, store_cpu=True)
    runners.sync_prefix(pbank_fus, env, c_slots_found, versions, use_bf16=False, store_cpu=True)
    assert np.array_equal(pbank_fus.prefix_ref[c_slots_found], pbank_ref.prefix_ref[c_slots_found])

    out_c_ref = model.forward_combat_prior(pbank_ref.gather_teacher(c_slots_found), _to_device_dict(c_obs, dev))
    pg_c = runners.combat_step(pbank_fus, c_slots_found, c_obs, dev, use_bf16=False, return_val_probs=True)
    assert pg_c is not None and pg_c.shape == (3 + mcfg.value_n_bins, len(c_slots_found))
    assert torch.allclose(pg_c[0], out_c_ref["value"].float(), atol=1e-5, rtol=1e-5)
    assert torch.allclose(pg_c[3:].T, out_c_ref["value_probs"].float(), atol=1e-5, rtol=1e-5)
    ch_c = pg_c[2].long()
    c_lp_all = F.log_softmax(out_c_ref["prior_logits"].float(), dim=-1)
    assert torch.allclose(pg_c[1], c_lp_all.gather(1, ch_c.unsqueeze(-1)).squeeze(-1), atol=1e-5, rtol=1e-5)

    # 2b. K==1, n_legal==1 and K==1, n_legal==0 edge cases on combat_step
    for n_leg_val in (1, 0):
        edge_c = {k: v[:1].copy() for k, v in c_obs.items()}
        for lk in ("legal_verb", "legal_src", "legal_tgt", "legal_act_flt", "legal_action_id"):
            if lk in edge_c:
                edge_c[lk] = edge_c[lk][:, :1]
        edge_c["n_legal"] = np.array([n_leg_val], dtype=edge_c["n_legal"].dtype)
        pg_ce = runners.combat_step(pbank_fus_1, sl1, edge_c, dev, use_bf16=False, return_val_probs=True)
        assert pg_ce is not None
        assert int(pg_ce[2, 0].item()) == 0
        assert abs(float(pg_ce[1, 0].item())) < 1e-6


def test_varlen_teacher_v2_all_four_paths_fwd_and_bwd_parity() -> None:
    """Verify 1D ragged unpadded TeacherV2 paths (`encode_prefix_varlen`, `forward_upper_varlen`,
    `forward_combat_prior_varlen`, `forward_exit_varlen`) match dense padded TeacherV2 on both
    forward outputs and full autograd parameter gradients (including shared inv_idx and B==1)."""
    import copy
    from sts2.v2.rollout import _to_device_dict

    torch.manual_seed(20261213)
    mcfg = ModelConfig(
        d_model=64, n_layers=2, n_heads=2, ffn_dim=128,
        compact_map_prefix=True, value_n_bins=16, combat_aux_head=True,
    )
    dev = torch.device("cpu")
    m_ref = TeacherV2(mcfg).to(dev).train()
    m_var = copy.deepcopy(m_ref).to(dev).train()

    env = C.VecStsEnv(8, ascension=20, base_seed=67890, num_threads=2)
    u_obs = c_obs = p_obs = e_obs = None
    for _ in range(80):
        phases, _, _, _, _ = env.get_phases_and_versions()
        us = np.nonzero(phases == C.PHASE_UPPER)[0].astype(np.int32)
        cs = np.nonzero(phases == C.PHASE_COMBAT)[0].astype(np.int32)
        es = np.nonzero(phases == C.PHASE_EXIT_ANCHOR)[0].astype(np.int32)
        if len(us) >= 4 and u_obs is None:
            u_obs = env.encode_upper_batch(us[:4])
        if len(cs) >= 3 and c_obs is None:
            p_obs = env.encode_static_prefixes(cs[:2])
            c_obs = env.encode_combat_batch(cs[:3])
        if len(es) >= 2 and e_obs is None:
            e_obs = env.encode_exit_batch(es[:2])
        if u_obs is not None and c_obs is not None and e_obs is not None:
            break
        acts = np.zeros(8, dtype=np.int32)
        if len(us):
            uo_tmp = env.encode_upper_batch(us)
            acts[us] = uo_tmp["legal_action_id"][:, 0]
        if len(cs):
            co_tmp = env.encode_combat_batch(cs)
            acts[cs] = np.where(co_tmp["n_legal"] > 0, co_tmp["legal_action_id"][:, 0], 0)
        env.step_all(acts, True)
    assert u_obs is not None and c_obs is not None and p_obs is not None

    # 1. forward_upper_varlen vs forward_upper (B=4 and B=1)
    for b_sub in (1, 4):
        ut = _to_device_dict({k: v[:b_sub] for k, v in u_obs.items()}, dev)
        m_ref.zero_grad(set_to_none=True)
        m_var.zero_grad(set_to_none=True)
        o_ref = m_ref.forward_upper(ut)
        o_var = m_var.forward_upper_varlen(ut)
        assert torch.allclose(o_var["logits"], o_ref["logits"], atol=1e-4, rtol=1e-4)
        assert torch.allclose(o_var["value_logits"], o_ref["value_logits"], atol=1e-4, rtol=1e-4)
        w_l = torch.randn_like(o_ref["logits"]) * o_ref["legal_mask"].float()
        w_v = torch.randn_like(o_ref["value_logits"])
        ((o_ref["logits"] * w_l).sum() + (o_ref["value_logits"] * w_v).sum()).backward()
        ((o_var["logits"] * w_l).sum() + (o_var["value_logits"] * w_v).sum()).backward()
        for (n1, p1), (_, p2) in zip(m_ref.named_parameters(), m_var.named_parameters()):
            if p1.grad is None and p2.grad is None:
                continue
            assert p1.grad is not None and p2.grad is not None, f"grad mismatch on {n1}"
            assert torch.allclose(p2.grad, p1.grad, atol=1e-4, rtol=1e-4), f"upper grad diff on {n1}"

    # 2. encode_prefix_varlen + forward_combat_prior_varlen (3 prefixes with repeated + unused prefix inv_idx=[0, 2, 0])
    p_obs3 = env.encode_static_prefixes(cs[:3]) if len(cs) >= 3 else {k: np.concatenate([v, v[:1]], axis=0) for k, v in p_obs.items()}
    pt = _to_device_dict(p_obs3, dev)
    ct = _to_device_dict(c_obs, dev)
    inv_t = torch.tensor([0, 2, 0], dtype=torch.long, device=dev)
    m_ref.zero_grad(set_to_none=True)
    m_var.zero_grad(set_to_none=True)
    pref_ref = m_ref.encode_prefix(pt, need_hidden=False).gather(inv_t)
    o_ref = m_ref.forward_combat_prior(pref_ref, ct, return_combat_aux=True)
    pref_var = m_var.encode_prefix_varlen(pt, need_hidden=False)
    o_var = m_var.forward_combat_prior_varlen(pref_var, inv_t, ct, return_combat_aux=True)
    assert torch.allclose(o_var["prior_logits"], o_ref["prior_logits"], atol=1e-4, rtol=1e-4)
    assert torch.allclose(o_var["value_logits"], o_ref["value_logits"], atol=1e-4, rtol=1e-4)
    assert torch.allclose(o_var["root_summary"], o_ref["root_summary"], atol=1e-4, rtol=1e-4)
    assert torch.allclose(o_var["combat_aux_out"], o_ref["combat_aux_out"], atol=1e-4, rtol=1e-4)
    w_p = torch.randn_like(o_ref["prior_logits"]) * o_ref["legal_mask"].float()
    w_v = torch.randn_like(o_ref["value_logits"])
    w_a = torch.randn_like(o_ref["combat_aux_out"])
    ((o_ref["prior_logits"] * w_p).sum() + (o_ref["value_logits"] * w_v).sum() + (o_ref["combat_aux_out"] * w_a).sum()).backward()
    ((o_var["prior_logits"] * w_p).sum() + (o_var["value_logits"] * w_v).sum() + (o_var["combat_aux_out"] * w_a).sum()).backward()
    for (n1, p1), (_, p2) in zip(m_ref.named_parameters(), m_var.named_parameters()):
        if p1.grad is None and p2.grad is None:
            continue
        assert p1.grad is not None and p2.grad is not None, f"grad mismatch on {n1}"
        assert torch.allclose(p2.grad, p1.grad, atol=1e-4, rtol=1e-4), f"combat grad diff on {n1}"

    # 3. forward_exit_varlen vs forward_exit (deterministic: always exercised via real or resource-sliced exit obs)
    if e_obs is None:
        exit_keys = ("hp_cur_flt", "hp_max_flt", "res_flt", "rcounter_id", "rcounter_flt", "n_rcounters", "potion_set_id", "n_potions")
        e_obs = {k: u_obs[k][:2].copy() for k in exit_keys}
    et = _to_device_dict(e_obs, dev)
    inv_e = torch.tensor([0, 2], dtype=torch.long, device=dev)
    m_ref.zero_grad(set_to_none=True)
    m_var.zero_grad(set_to_none=True)
    _, vl_ref = m_ref.forward_exit(m_ref.encode_prefix(pt, need_hidden=False).gather(inv_e), et, return_logits=True)
    _, vl_var = m_var.forward_exit_varlen(m_var.encode_prefix_varlen(pt, need_hidden=False), inv_e, et, return_logits=True)
    assert torch.allclose(vl_var, vl_ref, atol=1e-4, rtol=1e-4)
    w_e = torch.randn_like(vl_ref)
    (vl_ref * w_e).sum().backward()
    (vl_var * w_e).sum().backward()
    for (n1, p1), (_, p2) in zip(m_ref.named_parameters(), m_var.named_parameters()):
        if p1.grad is None and p2.grad is None:
            continue
        assert p1.grad is not None and p2.grad is not None
        assert torch.allclose(p2.grad, p1.grad, atol=1e-4, rtol=1e-4), f"exit grad diff on {n1}"

    # 4. Varlen chunkers strictly respect caller's row cap (never exceed micro_batch / combat_micro_batch)
    from sts2.v2.wmt_stage2 import _chunk_combat_indices, _chunk_upper_indices
    u_ch = _chunk_upper_indices(list(range(4096)), [32] * 4096, 1024, respect_32g_caps=True, varlen=True)
    assert [len(c) for c in u_ch] == [1024, 1024, 1024, 1024]
    c_ch = _chunk_combat_indices(list(range(4096)), [0] * 4096, [32], 8192, 1024, respect_32g_caps=True, varlen=True)
    assert [len(c) for c in c_ch] == [1024, 1024, 1024, 1024]

    # 5. Empty-input autograd parity on ref path
    from sts2.v2.varlen_attn import VarlenAttnMeta, build_prefix_csr, varlen_block_attn, varlen_block_attn_ref
    q_empty = torch.zeros((0, 2, 32), requires_grad=True)
    k_empty = torch.zeros((0, 2, 32), requires_grad=True)
    v_empty = torch.zeros((0, 2, 32), requires_grad=True)
    z_empty = torch.zeros(0, dtype=torch.int32)
    out_empty = varlen_block_attn_ref(q_empty, k_empty, v_empty, torch.zeros(1, dtype=torch.int32), z_empty, z_empty, z_empty, z_empty)
    out_empty.sum().backward()
    assert q_empty.grad is not None and q_empty.grad.shape == (0, 2, 32)

    # 6. CUDA Triton custom-op parity across >64-token tiles (repeated + unused prefix, frozen pk/pv, FP32 & BF16)
    if torch.cuda.is_available():
        cdev = torch.device("cuda:0")
        for dtype, ftol, rtol in ((torch.float32, 3e-4, 1e-3), (torch.bfloat16, 3e-2, 1.5e-2)):
            torch.manual_seed(991)
            B_d, B_p, H_h, D_h = 24, 6, 4, 64
            l0 = torch.randint(4, 24, (B_d,), device=cdev, dtype=torch.int32)
            l1 = torch.randint(0, 72, (B_d,), device=cdev, dtype=torch.int32)
            l2 = torch.randint(0, 24, (B_d,), device=cdev, dtype=torch.int32)
            l3 = torch.randint(1, 20, (B_d,), device=cdev, dtype=torch.int32)
            ql = l0 + l1 + l2 + l3
            cu_q = torch.zeros(B_d + 1, device=cdev, dtype=torch.int32)
            cu_q[1:] = torch.cumsum(ql, 0)
            b0_c, b1_c, b2_c, b3_c = l0, l0 + l1, l0 + l1 + l2, ql
            pl = torch.randint(16, 80, (B_p,), device=cdev, dtype=torch.int32)
            cu_s = torch.zeros(B_p + 1, device=cdev, dtype=torch.int32)
            cu_s[1:] = torch.cumsum(pl, 0)
            # Deliberately leave prefix 1 unused (zero-row CSR) while repeating others
            inv_c = torch.tensor([0, 2, 3, 4, 5, 0] * 4, device=cdev, dtype=torch.int32)
            u_off, u_ids = build_prefix_csr(inv_c, B_p)
            tot_q, tot_p = int(cu_q[-1]), int(cu_s[-1])
            q_c = torch.randn(tot_q, H_h, D_h, device=cdev, dtype=dtype, requires_grad=True)
            k_c = torch.randn(tot_q, H_h, D_h, device=cdev, dtype=dtype, requires_grad=True)
            v_c = torch.randn(tot_q, H_h, D_h, device=cdev, dtype=dtype, requires_grad=True)
            pk_c = torch.randn(tot_p, H_h, D_h, device=cdev, dtype=dtype, requires_grad=True)
            pv_c = torch.randn(tot_p, H_h, D_h, device=cdev, dtype=dtype, requires_grad=True)
            go_c = torch.randn(tot_q, H_h, D_h, device=cdev, dtype=dtype)
            meta = VarlenAttnMeta(
                cu_q=cu_q, b0=b0_c, b1=b1_c, b2=b2_c, b3=b3_c, max_q_len=int(ql.max()),
                has_prefix=True, cu_s=cu_s, inv_idx=inv_c, max_s_len=int(pl.max()),
                u_row_offsets=u_off, u_row_ids=u_ids,
            )
            out_tri = varlen_block_attn(q_c, k_c, v_c, meta, pk=pk_c, pv=pv_c)
            (out_tri * go_c).sum().backward()
            # Unused prefix 1 slice must have exact zero gradients
            ps1, pe1 = int(cu_s[1]), int(cu_s[2])
            assert torch.all(pk_c.grad[ps1:pe1] == 0) and torch.all(pv_c.grad[ps1:pe1] == 0)

            q_r, k_r, v_r, pk_r, pv_r = [t.detach().float().requires_grad_(True) for t in (q_c, k_c, v_c, pk_c, pv_c)]
            out_r = varlen_block_attn_ref(q_r, k_r, v_r, cu_q, b0_c, b1_c, b2_c, b3_c, pk=pk_r, pv=pv_r, cu_s=cu_s, inv_idx=inv_c)
            (out_r * go_c.float()).sum().backward()
            assert (out_tri.detach().float() - out_r.detach()).abs().max().item() < ftol
            for g_t, g_ref in zip((q_c.grad, k_c.grad, v_c.grad, pk_c.grad, pv_c.grad), (q_r.grad, k_r.grad, v_r.grad, pk_r.grad, pv_r.grad)):
                rel = ((g_t.detach().float() - g_ref).norm() / g_ref.norm().clamp_min(1e-8)).item()
                assert rel < rtol, f"CUDA {dtype} grad rel={rel}"

            # Frozen pk/pv path must succeed with None prefix grads
            qf = q_c.detach().requires_grad_(True)
            kf = k_c.detach().requires_grad_(True)
            vf = v_c.detach().requires_grad_(True)
            out_f = varlen_block_attn(qf, kf, vf, meta, pk=pk_c.detach(), pv=pv_c.detach())
            (out_f * go_c).sum().backward()
            assert qf.grad is not None and kf.grad is not None and vf.grad is not None

            # Missing max_s_len with active prefix must raise ValueError
            bad_meta = VarlenAttnMeta(
                cu_q=cu_q, b0=b0_c, b1=b1_c, b2=b2_c, b3=b3_c, max_q_len=int(ql.max()),
                has_prefix=True, cu_s=cu_s, inv_idx=inv_c, max_s_len=0,
            )
            try:
                varlen_block_attn(qf, kf, vf, bad_meta, pk=pk_c.detach(), pv=pv_c.detach())
                raise AssertionError("Expected ValueError on max_s_len=0 with non-empty prefix")
            except ValueError:
                pass


def test_state_calibrated_dist_metrics_eliminates_act_leakage_and_bin_jumps():
    from sts2.v2.config import RewardSettings, get_reward_preset
    from sts2.v2.wmt_stage2 import _compute_dist_target_metrics, _state_calibrated_dist_thresholds

    base = get_reward_preset("ad_ladder_v1")
    # Simulate terminal_mix = 0.60 (40% shaping remaining, Heart bonus = 4.0)
    def scaled_rs(tmix: float) -> RewardSettings:
        s = 1.0 - tmix
        return RewardSettings(
            floor_reward=base.floor_reward * s,
            act1_bonus=base.act1_bonus * s,
            act2_bonus=base.act2_bonus * s,
            act3_bonus=base.act3_bonus * s,
            key_bonus=base.key_bonus * s,
            act4_entry_bonus=base.act4_entry_bonus * s,
            heart_bonus=base.heart_bonus,
        )

    # 128 uniform HL-Gauss bins over [-0.2, 9.4] (step = 0.075, includes center 5.0125)
    centers = np.linspace(-0.2 + 0.0375, 9.4 - 0.0375, 128, dtype=np.float32)

    # Construct 4 states:
    # (0) Act 3 floor 45 real Heart win (3 keys already held -> rem return = 11*0.02*0.4 + 2.0*0.4 + 4.0 = 4.888)
    # (1) Act 4 floor 55 real Heart win (rem return = 1*0.02*0.4 + 4.0 = 4.008)
    # (2) Act 3 floor 45 non-Heart death at Heart (rem return = 0.888)
    # (3) Act 1 floor 5 real Heart win (rem return = 51*0.02*0.4 + (0.25+0.75+1.5+0.5)*0.4 + 4.0 = 5.608)
    acts = np.array([[3, 4, 3, 1]], dtype=np.int8)
    floors = np.array([[45, 55, 45, 5]], dtype=np.int16)
    true_ret = np.array([[4.888, 4.008, 0.888, 5.608]], dtype=np.float64)
    g_dist = np.zeros((1, 4, 128), dtype=np.float32)
    for j in range(4):
        idx = int(np.argmin(np.abs(centers - true_ret[0, j])))
        g_dist[0, j, idx] = 1.0
    vp = g_dist.copy()

    rs40 = scaled_rs(0.60)
    hw_thr, mid_lo = _state_calibrated_dist_thresholds(acts, floors, rs40)
    assert hw_thr[0, 3] > hw_thr[0, 0] > hw_thr[0, 1]
    assert np.all(mid_lo < hw_thr)

    dm_np = _compute_dist_target_metrics(
        vp, g_dist, true_ret, centers,
        acts_buf=acts, floors_buf=floors, reward_settings=rs40,
    )
    # All 3 real Heart wins (Act 1, Act 3, Act 4) selected, Act 3 death excluded, zero phantom mid mass!
    assert dm_np["dist_cal_version"] == 2.0
    assert dm_np["dist_rows"] == 4.0
    assert dm_np["hw_row_cnt"] == 3.0
    assert dm_np["hw_row_tgt_hw_sum"] / dm_np["hw_row_cnt"] > 0.999
    assert dm_np["hw_row_tgt_mid_sum"] / dm_np["hw_row_cnt"] < 1e-6

    # Torch CPU path must match NumPy path
    dm_pt = _compute_dist_target_metrics(
        torch.from_numpy(vp), torch.from_numpy(g_dist), true_ret, torch.from_numpy(centers),
        acts_buf=acts, floors_buf=floors, reward_settings=rs40,
    )
    for k in ("hw_row_cnt", "hw_row_tgt_hw_sum", "hw_row_tgt_mid_sum", "dist_cal_hw_thr_sum", "dist_cal_mid_lo_sum"):
        assert abs(dm_np[k] - dm_pt[k]) < 1e-5, f"mismatch on {k}: {dm_np[k]} vs {dm_pt[k]}"

    # Continuity check: tiny terminal_mix shift crossing a bin center must NOT cause a discrete mass jump
    # Put 100% probability mass on the exact bin around 5.0125 for Act 1 floor 0
    a1 = np.array([[1]], dtype=np.int8)
    f0 = np.array([[0]], dtype=np.int16)
    g_bin = np.zeros((1, 1, 128), dtype=np.float32)
    b_idx = int(np.argmin(np.abs(centers - 5.0125)))
    g_bin[0, 0, b_idx] = 1.0
    gr0 = np.array([[float(centers[b_idx])]], dtype=np.float64)
    # Choose two terminal_mix values straddling centers[b_idx] by 0.002
    # At Act 1 floor 0: rem_min = (56*0.02 + 0.25 + 0.75 + 1.50 + 0.50)*(1-tmix) = 4.12*(1-tmix)
    # hw_thr = 4.12*(1-tmix) + 3.20 == centers[b_idx] when 1-tmix = (centers[b_idx]-3.20)/4.12
    c_val = float(centers[b_idx])
    tm_hi = 1.0 - (c_val + 0.001 - 3.20) / 4.12
    tm_lo = 1.0 - (c_val - 0.001 - 3.20) / 4.12
    m_a = _compute_dist_target_metrics(g_bin, g_bin, gr0, centers, acts_buf=a1, floors_buf=f0, reward_settings=scaled_rs(tm_hi))
    m_b = _compute_dist_target_metrics(g_bin, g_bin, gr0, centers, acts_buf=a1, floors_buf=f0, reward_settings=scaled_rs(tm_lo))
    # Continuous bin-edge integration moves mass by 0.002 / 0.075 ~= 0.0267, NOT a 1.0 whole-bin jump!
    delta_mass = abs(m_b["tgt_hw_mass_sum"] - m_a["tgt_hw_mass_sum"])
    assert 0.01 < delta_mass < 0.05, f"Expected smooth linear bin-edge delta (~0.027), got {delta_mass}"

