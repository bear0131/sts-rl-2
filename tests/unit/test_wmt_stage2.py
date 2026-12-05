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
        clean_arch_init=True, upper_slot_invariant=True,
        bind_map_action_dag=True, bind_card_select_task=True, use_map_dag=True,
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


def test_hl_gauss_loss_from_probs_matches_scalar_loss():
    from sts2.v2.hl_gauss import HLGaussHead

    head = HLGaussHead(d_in=16, d_hidden=16, n_bins=64)
    logits = torch.randn(12, 64)
    targets = torch.linspace(-0.02, 1.4, 12)
    loss_scalar = head.loss(logits, targets)
    loss_probs = head.loss_from_probs(logits, head.target_probs(targets))
    assert torch.allclose(loss_scalar, loss_probs, atol=1e-6, rtol=1e-6)


def test_gmac_dist_targets_matches_forward_mixture_and_preserves_bimodality():
    """Verify compute_dual_clock_gmac_dist_targets matches forward-view mixture (GMAC / R450),
    conserves probability mass, matches scalar dual-clock GAE means, respects exit cut and
    truncations, and preserves near-win bimodal peaks unlike scalar HL-Gauss."""
    import sts_v2_native as C
    from sts2.v2.hl_gauss import HLGaussHead
    from sts2.v2.wmt_stage2 import compute_dual_clock_gae, compute_dual_clock_gmac_dist_targets

    head = HLGaussHead(d_in=16, d_hidden=16, n_bins=64)
    centers = head.centers.numpy().astype(np.float64)

    # Env 0: combat(t=0,1,2) -> terminal Heart win (r=1.0 at t=2), then new game upper(t=3)
    # Env 1: upper(t=0, r=0.002) -> combat(t=1, r=0) -> exit(t=2, r=0) -> upper(t=3, r=0.002)
    # Env 2: combat(t=0) -> truncated(t=1) -> combat(t=2) -> done(t=3, r=0.4)
    H, B, K = 4, 3, 64
    phases = np.array(
        [
            [C.PHASE_COMBAT, C.PHASE_UPPER, C.PHASE_COMBAT],
            [C.PHASE_COMBAT, C.PHASE_COMBAT, C.PHASE_COMBAT],
            [C.PHASE_COMBAT, C.PHASE_EXIT_ANCHOR, C.PHASE_COMBAT],
            [C.PHASE_UPPER, C.PHASE_UPPER, C.PHASE_COMBAT],
        ],
        dtype=np.int8,
    )
    rew = np.array(
        [
            [0.0, 0.002, 0.0],
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.002, 0.4],
        ],
        dtype=np.float32,
    )
    term = np.array(
        [
            [False, False, False],
            [False, False, False],
            [True, False, False],
            [False, False, True],
        ],
        dtype=bool,
    )
    trunc = np.array(
        [
            [False, False, False],
            [False, False, True],
            [False, False, False],
            [False, False, False],
        ],
        dtype=bool,
    )
    upper_multi = np.ones((H, B), dtype=bool)
    next_phases = np.array([C.PHASE_UPPER, C.PHASE_UPPER, C.PHASE_UPPER], dtype=np.int8)

    # Build realistic critic distributions: low peak ~0.55 on env 0 before Heart win
    init_vals = torch.tensor(
        [
            [0.55, 0.30, 0.45],
            [0.55, 0.35, 0.50],
            [0.55, 0.38, 0.42],
            [0.10, 0.40, 0.41],
        ],
        dtype=torch.float32,
    )
    probs_buf = head.target_probs(init_vals.reshape(-1)).reshape(H, B, K).numpy()
    probs_next = head.target_probs(torch.tensor([0.12, 0.45, 0.15], dtype=torch.float32)).numpy()
    val_buf = (probs_buf @ centers).astype(np.float32)
    v_next = (probs_next @ centers).astype(np.float32)

    scalar_tgt, _ = compute_dual_clock_gae(
        phases, rew, val_buf, v_next, term, trunc,
        combat_lambda=0.95, outer_lambda=0.95, outer_value_lambda=0.985,
        upper_multi_buf=upper_multi, skip_trivial_upper_lambda=True,
        next_phases=next_phases,
    )
    dist_tgt = compute_dual_clock_gmac_dist_targets(
        phases, rew, probs_buf, probs_next, term, trunc,
        value_head=head,
        combat_lambda=0.95, outer_lambda=0.95, outer_value_lambda=0.985,
        upper_multi_buf=upper_multi, skip_trivial_upper_lambda=True,
        next_phases=next_phases,
        device=torch.device("cpu"),
    )

    assert dist_tgt.shape == (H, B, K)
    assert float(dist_tgt.min()) >= -1e-7
    assert np.allclose(dist_tgt.sum(axis=-1), 1.0, atol=1e-5)

    # 1. Exact forward-view match on Env 0 combat trajectory (t=0 -> t=2 Heart win):
    #    w(t=1) = 0.05, w(t=2) = 0.95*0.05, w(term) = 0.95^2 = 0.9025
    term_hl = head.target_probs(torch.tensor([1.0], dtype=torch.float32))[0].numpy()
    expected_e0_t0 = 0.05 * probs_buf[1, 0] + (0.95 * 0.05) * probs_buf[2, 0] + (0.95 ** 2) * term_hl
    assert np.allclose(dist_tgt[0, 0], expected_e0_t0, atol=1e-6)

    # 2. Bimodal peak preservation: Env 0 t=0 has strong mass near 1.0 (Heart win) AND near 0.55
    near_win = np.abs(centers - 1.0) <= 0.1
    assert float(dist_tgt[0, 0, near_win].sum()) > 0.70

    # 3. Exit cut on Env 1 t=1 (combat -> exit -> upper): combat must cut cleanly at probs_buf[3, 1]
    assert np.allclose(dist_tgt[1, 1], probs_buf[3, 1], atol=1e-6)

    # 4. Truncation neutrality on Env 2 t=1
    assert np.allclose(dist_tgt[1, 2], probs_buf[1, 2], atol=1e-6)

    # 5. Mean preservation against scalar Dual-Clock GAE (small symlog HL-Gauss terminal bias <= 2e-2)
    dist_means = (dist_tgt @ centers).astype(np.float32)
    # Non-terminal cut/trunc rows are exact to float precision:
    assert abs(float(dist_means[1, 1]) - float(scalar_tgt[1, 1])) < 1e-5
    assert abs(float(dist_means[1, 2]) - float(scalar_tgt[1, 2])) < 1e-5
    assert float(np.max(np.abs(dist_means - scalar_tgt))) < 2e-2


def test_gmac_dist_targets_edge_cases():
    """Cover rollout-end exit cut, direct next-fight cut, simultaneous done+trunc,
    propagation to row before truncation, and multi-step nonzero reward mean preservation."""
    import sts_v2_native as C
    from sts2.v2.hl_gauss import HLGaussHead
    from sts2.v2.wmt_stage2 import compute_dual_clock_gae, compute_dual_clock_gmac_dist_targets

    head = HLGaussHead(d_in=16, d_hidden=16, n_bins=64)
    centers = head.centers.numpy().astype(np.float64)

    # Env 0: combat -> exit at rollout end (next_phase=UPPER -> rollout-end exit cut at probs_next)
    # Env 1: combat -> upper -> combat (direct next-fight cut at t=1->t=2, plus nonzero rewards at t=0,1)
    # Env 2: combat(t=0) -> simultaneous done & trunc(t=1) -> combat(t=2)
    H, B, K = 3, 3, 64
    phases = np.array(
        [
            [C.PHASE_COMBAT, C.PHASE_UPPER, C.PHASE_COMBAT],
            [C.PHASE_COMBAT, C.PHASE_UPPER, C.PHASE_COMBAT],
            [C.PHASE_EXIT_ANCHOR, C.PHASE_COMBAT, C.PHASE_COMBAT],
        ],
        dtype=np.int8,
    )
    rew = np.array(
        [
            [0.0, 0.05, 0.0],
            [0.0, 0.05, 0.8],
            [0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    term = np.array(
        [
            [False, False, False],
            [False, False, True],
            [False, False, False],
        ],
        dtype=bool,
    )
    trunc = np.array(
        [
            [False, False, False],
            [False, False, True],
            [False, False, False],
        ],
        dtype=bool,
    )
    upper_multi = np.ones((H, B), dtype=bool)
    next_phases = np.array([C.PHASE_UPPER, C.PHASE_COMBAT, C.PHASE_COMBAT], dtype=np.int8)

    init_vals = torch.tensor(
        [
            [0.25, 0.20, 0.30],
            [0.30, 0.25, 0.35],
            [0.40, 0.30, 0.45],
        ],
        dtype=torch.float32,
    )
    probs_buf = head.target_probs(init_vals.reshape(-1)).reshape(H, B, K).numpy()
    probs_next = head.target_probs(torch.tensor([0.65, 0.50, 0.55], dtype=torch.float32)).numpy()
    val_buf = (probs_buf @ centers).astype(np.float32)
    v_next = (probs_next @ centers).astype(np.float32)

    scalar_tgt, _ = compute_dual_clock_gae(
        phases, rew, val_buf, v_next, term, trunc,
        combat_lambda=0.95, outer_lambda=0.95, outer_value_lambda=0.985,
        upper_multi_buf=upper_multi, skip_trivial_upper_lambda=True,
        next_phases=next_phases,
    )
    dist_tgt = compute_dual_clock_gmac_dist_targets(
        phases, rew, probs_buf, probs_next, term, trunc,
        value_head=head,
        combat_lambda=0.95, outer_lambda=0.95, outer_value_lambda=0.985,
        upper_multi_buf=upper_multi, skip_trivial_upper_lambda=True,
        next_phases=next_phases,
        device=torch.device("cpu"),
    )

    assert np.allclose(dist_tgt.sum(axis=-1), 1.0, atol=1e-5)
    # 1. Rollout-end exit cut: Env 0 t=1 combat cuts via t=2 exit anchor to probs_next[0]
    assert np.allclose(dist_tgt[1, 0], probs_next[0], atol=1e-6)
    # 2. Simultaneous done & trunc on Env 2 t=1: trunc overrides done -> target == probs_buf[1, 2]
    assert np.allclose(dist_tgt[1, 2], probs_buf[1, 2], atol=1e-6)
    # 3. Propagation to row BEFORE truncation (Env 2 t=0): bootstraps from probs_buf[1, 2] (reset tail!)
    assert np.allclose(dist_tgt[0, 2], probs_buf[1, 2], atol=1e-6)
    # 4. Multi-step nonzero rewards (Env 1 t=0 crossing r=0.05 + r=0.05): mean matches scalar GAE tightly!
    dist_means = (dist_tgt @ centers).astype(np.float32)
    assert abs(float(dist_means[0, 1]) - float(scalar_tgt[0, 1])) < 1e-4
    assert abs(float(dist_means[1, 1]) - float(scalar_tgt[1, 1])) < 1e-4


def test_no_32g_microbatch_caps_unlocks_high_vram_chunks():
    from sts2.v2.wmt_stage2 import _chunk_combat_indices, _chunk_upper_indices

    n = 4096
    upper_lens = [130] * n
    g_upper = list(range(n))
    # Default 32GB caps clamp long upper sequences to 512
    assert [len(c) for c in _chunk_upper_indices(g_upper, upper_lens, 2048)] == [512] * 8
    # Unlocked mode uses full 2048 microbatch
    assert [len(c) for c in _chunk_upper_indices(g_upper, upper_lens, 2048, respect_32g_caps=False)] == [2048, 2048]

    combat_prefs = list(range(n))
    prefix_lens = [130] * n
    g_combat = list(range(n))
    # Default 32GB caps clamp long-prefix combat chunks to 640
    assert [len(c) for c in _chunk_combat_indices(g_combat, combat_prefs, prefix_lens, 3072)] == [640, 640, 640, 640, 640, 640, 256]
    # Unlocked mode uses full 3072 while still respecting explicit combat_micro_batch if given
    assert [len(c) for c in _chunk_combat_indices(g_combat, combat_prefs, prefix_lens, 3072, respect_32g_caps=False)] == [3072, 1024]
    assert [len(c) for c in _chunk_combat_indices(g_combat, combat_prefs, prefix_lens, 3072, 2048, respect_32g_caps=False)] == [2048, 2048]


def test_gmac_fine_grid_eliminates_repeated_small_reward_blur_64_and_128_bins():
    """Verify USER-c8a7d817: 30x(+0.002) matches 1x(+0.060) exactly on the 0.002-quantum fine grid,
    eliminating coarse repeated-projection blur on both 64-bin and 128-bin HL-Gauss heads."""
    import sts_v2_native as C
    from sts2.v2.hl_gauss import HLGaussHead
    from sts2.v2.wmt_stage2 import compute_dual_clock_gmac_dist_targets

    def run_chain(head: HLGaussHead, rewards_1d: list[float], start_bin: int, shift_quantum: float) -> np.ndarray:
        H = len(rewards_1d)
        B, K = 1, head.n_bins
        phases = np.full((H, B), C.PHASE_UPPER, dtype=np.int8)
        rew = np.array(rewards_1d, dtype=np.float32).reshape(H, B)
        term = np.zeros((H, B), dtype=bool)
        trunc = np.zeros((H, B), dtype=bool)
        upper_multi = np.zeros((H, B), dtype=bool)  # pure unmixed propagation (lambda_eff = 1.0)
        probs_buf = np.full((H, B, K), 1.0 / K, dtype=np.float32)
        probs_next = np.zeros((B, K), dtype=np.float32)
        probs_next[0, start_bin] = 1.0
        tgt = compute_dual_clock_gmac_dist_targets(
            phases, rew, probs_buf, probs_next, term, trunc,
            value_head=head,
            combat_lambda=1.0, outer_lambda=1.0, outer_value_lambda=1.0,
            upper_multi_buf=upper_multi, skip_trivial_upper_lambda=True,
            next_phases=np.array([C.PHASE_UPPER], dtype=np.int8),
            shift_quantum=shift_quantum,
            device=torch.device("cpu"),
        )
        return tgt[0, 0]

    # 64-bin head: exact Codex repro at 1-indexed 39th bin = index 38 (center 0.584786)
    head64 = HLGaussHead(d_in=16, d_hidden=16, n_bins=64)
    c64 = head64.centers.numpy().astype(np.float64)
    assert abs(float(c64[38]) - 0.584786) < 1e-5
    p64_coarse_30 = run_chain(head64, [0.002] * 30, start_bin=38, shift_quantum=0.0)
    p64_fine_30 = run_chain(head64, [0.002] * 30, start_bin=38, shift_quantum=0.002)
    p64_fine_1 = run_chain(head64, [0.060], start_bin=38, shift_quantum=0.002)

    # Fine-grid 30x(0.002) is identical to 1x(0.060) with zero repeated-projection blur!
    assert float(np.max(np.abs(p64_fine_30 - p64_fine_1))) < 1e-6
    mean64 = float(p64_fine_30 @ c64)
    std64_fine = float(np.sqrt(max(0.0, float(p64_fine_30 @ (c64 ** 2)) - mean64 ** 2)))
    std64_coarse = float(np.sqrt(max(0.0, float(p64_coarse_30 @ (c64 ** 2)) - float(p64_coarse_30 @ c64) ** 2)))
    assert abs(mean64 - (float(c64[38]) + 0.060)) < 1e-5
    assert float(p64_fine_30.max()) > 0.77 and float(p64_coarse_30.max()) < 0.35
    assert std64_fine < 0.015 and std64_coarse > 0.042

    # 128-bin head: exact 30x(0.002) == 1x(0.060) AND >5x sharper std than old 64-bin coarse
    head128 = HLGaussHead(d_in=16, d_hidden=16, n_bins=128)
    c128 = head128.centers.numpy().astype(np.float64)
    b128 = int(np.argmin(np.abs(c128 - c64[38])))
    p128_fine_30 = run_chain(head128, [0.002] * 30, start_bin=b128, shift_quantum=0.002)
    p128_fine_1 = run_chain(head128, [0.060], start_bin=b128, shift_quantum=0.002)
    assert float(np.max(np.abs(p128_fine_30 - p128_fine_1))) < 1e-6
    mean128 = float(p128_fine_30 @ c128)
    std128_fine = float(np.sqrt(max(0.0, float(p128_fine_30 @ (c128 ** 2)) - mean128 ** 2)))
    assert abs(mean128 - (float(c128[b128]) + 0.060)) < 1e-5
    assert std128_fine < 0.009


def test_gmac_fine_grid_non_quantum_rewards_and_128bin_dual_clock():
    """Verify non-quantum fractional fallback preserves mean and mass, and 128-bin dual-clock
    cut/truncation/mixed-reward targets match scalar GAE means tightly."""
    import sts_v2_native as C
    from sts2.v2.hl_gauss import HLGaussHead
    from sts2.v2.wmt_stage2 import compute_dual_clock_gae, compute_dual_clock_gmac_dist_targets

    head = HLGaussHead(d_in=16, d_hidden=16, n_bins=128)
    centers = head.centers.numpy().astype(np.float64)
    H, B, K = 5, 2, 128
    phases = np.array(
        [
            [C.PHASE_UPPER, C.PHASE_COMBAT],
            [C.PHASE_UPPER, C.PHASE_COMBAT],
            [C.PHASE_COMBAT, C.PHASE_EXIT_ANCHOR],
            [C.PHASE_EXIT_ANCHOR, C.PHASE_UPPER],
            [C.PHASE_UPPER, C.PHASE_UPPER],
        ],
        dtype=np.int8,
    )
    # Mix exact quantum (0.002, 0.02, 0.10) AND non-quantum (0.0013, 0.0037) rewards
    rew = np.array(
        [
            [0.0013, 0.0],
            [0.0037, 0.0],
            [0.0, 0.02],
            [0.10, 0.002],
            [0.002, 0.002],
        ],
        dtype=np.float32,
    )
    term = np.zeros((H, B), dtype=bool)
    trunc = np.zeros((H, B), dtype=bool)
    trunc[1, 1] = True  # truncation inside combat on env 1
    upper_multi = np.ones((H, B), dtype=bool)
    next_phases = np.array([C.PHASE_UPPER, C.PHASE_UPPER], dtype=np.int8)

    init_vals = torch.tensor(
        [
            [0.25, 0.40],
            [0.28, 0.42],
            [0.31, 0.45],
            [0.35, 0.48],
            [0.42, 0.50],
        ],
        dtype=torch.float32,
    )
    probs_buf = head.target_probs(init_vals.reshape(-1)).reshape(H, B, K).numpy()
    probs_next = head.target_probs(torch.tensor([0.55, 0.60], dtype=torch.float32)).numpy()
    val_buf = (probs_buf @ centers).astype(np.float32)
    v_next = (probs_next @ centers).astype(np.float32)

    scalar_tgt, _ = compute_dual_clock_gae(
        phases, rew, val_buf, v_next, term, trunc,
        combat_lambda=0.95, outer_lambda=0.95, outer_value_lambda=0.985,
        upper_multi_buf=upper_multi, skip_trivial_upper_lambda=True,
        next_phases=next_phases,
    )
    dist_tgt = compute_dual_clock_gmac_dist_targets(
        phases, rew, probs_buf, probs_next, term, trunc,
        value_head=head,
        combat_lambda=0.95, outer_lambda=0.95, outer_value_lambda=0.985,
        upper_multi_buf=upper_multi, skip_trivial_upper_lambda=True,
        next_phases=next_phases,
        shift_quantum=0.002,
        device=torch.device("cpu"),
    )

    assert dist_tgt.shape == (H, B, K)
    assert float(dist_tgt.min()) >= -1e-7
    assert np.allclose(dist_tgt.sum(axis=-1), 1.0, atol=1e-5)
    # Truncated row stays exact p_t
    assert np.allclose(dist_tgt[1, 1], probs_buf[1, 1], atol=1e-6)
    # Row before truncation bootstraps cleanly from probs_buf[1, 1] with zero reward -> exact
    assert np.allclose(dist_tgt[0, 1], probs_buf[1, 1], atol=1e-6)
    # Mean matches scalar dual-clock GAE tightly across quantum + non-quantum rewards!
    dist_means = (dist_tgt @ centers).astype(np.float32)
    assert float(np.max(np.abs(dist_means - scalar_tgt))) < 1e-4

    # Invalid shift_quantum (NaN, inf, negative) must be rejected explicitly
    for bad_q in (float("nan"), float("inf"), -0.002):
        try:
            compute_dual_clock_gmac_dist_targets(
                phases, rew, probs_buf, probs_next, term, trunc,
                value_head=head, shift_quantum=bad_q, device=torch.device("cpu"),
            )
            raise AssertionError(f"expected ValueError for shift_quantum={bad_q}")
        except ValueError:
            pass
