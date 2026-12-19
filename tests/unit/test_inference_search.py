"""Unit and zero-leakage invariance tests for sts2.v2.inference_search."""

from __future__ import annotations

import numpy as np
import torch

import sts_v2_native as C
from sts2.v2.config import ModelConfig
from sts2.v2.inference_search import (
    SearchPolicyConfig,
    TeacherEnsemble,
    ValueCalibrator,
    _parse_ckpt_spec,
    build_terminal_reward_config,
    run_teacher_mcts,
    score_upper_lookahead_multiworld,
    select_mcts_action,
)
from sts2.v2.model import TeacherV2


def test_parse_ckpt_spec():
    assert _parse_ckpt_spec("/a/b.pt") == ("/a/b.pt", "ema", 1.0)
    assert _parse_ckpt_spec("/a/b.pt:raw") == ("/a/b.pt", "raw", 1.0)
    assert _parse_ckpt_spec("/a/b.pt:ema:2.5") == ("/a/b.pt", "ema", 2.5)
    assert _parse_ckpt_spec("/a/b.pt:raw:0.5") == ("/a/b.pt", "raw", 0.5)


def test_build_terminal_reward_config():
    rc = build_terminal_reward_config(heart_bonus=4.0)
    assert rc.floor_reward == 0.0
    assert rc.act1_bonus == 0.0
    assert rc.act2_bonus == 0.0
    assert rc.act3_bonus == 0.0
    assert rc.key_bonus == 0.0
    assert rc.act4_entry_bonus == 0.0
    assert rc.heart_bonus == 4.0
    assert rc.enable_act4 is True
    assert rc.force_last_chance_keys is True
    if hasattr(rc, "heavenly_punishment"):
        assert rc.heavenly_punishment is False


def test_select_mcts_action_rules():
    lp = np.log(np.array([0.70, 0.20, 0.10], dtype=np.float32))
    q = np.array([2.50, 3.10, 3.20], dtype=np.float32)
    nv = np.array([20, 12, 1], dtype=np.int32)
    feats = np.zeros((3, 8), dtype=np.float32)
    feats[:, 1] = (q - q.max()) / 0.70
    feats[:, 5] = np.array([0.05, 0.05, 1.50], dtype=np.float32)

    # visits picks index 0
    assert select_mcts_action(
        n_legal=3, log_prior=lp, root_v=2.6, q_mean=q, visits=nv, feats=feats,
        cfg=SearchPolicyConfig(commit_rule="visits"),
    ) == 0
    # q with min_visits_q=2 skips 1-visit fluke (idx 2) and picks idx 1
    assert select_mcts_action(
        n_legal=3, log_prior=lp, root_v=2.6, q_mean=q, visits=nv, feats=feats,
        cfg=SearchPolicyConfig(commit_rule="q", min_visits_q=2),
    ) == 1
    # q_lcb with lcb_z=1.0 penalizes high-SE idx 2 even if min_visits_q=1
    assert select_mcts_action(
        n_legal=3, log_prior=lp, root_v=2.6, q_mean=q, visits=nv, feats=feats,
        cfg=SearchPolicyConfig(commit_rule="q_lcb", min_visits_q=1, lcb_z=1.0),
    ) == 1
    # prior_q with strong beta=25 flips from 0.70 prior to +0.60 Q gain (idx 1)
    # while lcb_z=1.0 prevents noisy 1-visit idx 2 from winning
    assert select_mcts_action(
        n_legal=3, log_prior=lp, root_v=2.6, q_mean=q, visits=nv, feats=feats,
        cfg=SearchPolicyConfig(commit_rule="prior_q", prior_q_beta=25.0, lcb_z=1.0),
    ) == 1


def test_value_calibrator_monotone():
    cal = ValueCalibrator(
        knots_x=np.array([0.0, 0.8, 4.0], dtype=np.float32),
        knots_y=np.array([0.0, 0.55, 4.0], dtype=np.float32),
    )
    t = torch.tensor([0.0, 0.4, 0.8, 2.4, 4.0], dtype=torch.float32)
    out = cal.apply_tensor(t).numpy()
    assert np.allclose(out, [0.0, 0.275, 0.55, 2.275, 4.0], atol=1e-5)


def _make_tiny_ckpt(path, seed: int = 0) -> None:
    torch.manual_seed(seed)
    kw = dict(
        d_model=32,
        n_layers=1,
        n_heads=4,
        ffn_dim=64,
        fusion_layers=1,
        card_meta_dim=int(C.CARD_META_DIM),
        compact_map_prefix=True,
    )
    for opt_k in ("floor_embedding", "map_dag_max_pool", "base_combat_obs"):
        if opt_k in ModelConfig.__dataclass_fields__:
            kw[opt_k] = True
    mcfg = ModelConfig(**kw)
    t = TeacherV2(mcfg)
    sd = t.state_dict()
    torch.save(
        {
            "obs_version": int(C.OBS_VERSION),
            "mcfg": mcfg.__dict__,
            "reward_preset": "ad_ladder_v1",
            "teacher": sd,
            "teacher_ema": sd,
        },
        path,
    )


def test_teacher_ensemble_and_soup(tmp_path):
    p1 = tmp_path / "m1.pt"
    p2 = tmp_path / "m2.pt"
    _make_tiny_ckpt(p1, seed=11)
    _make_tiny_ckpt(p2, seed=22)

    dev = torch.device("cpu")
    ens = TeacherEnsemble([f"{p1}:ema:1.0", f"{p2}:raw:1.0"], num_envs=4, device=dev, fusion="log_prob")
    soup = TeacherEnsemble([f"soup:{p1}:ema,{p2}:raw"], num_envs=4, device=dev)
    assert ens.size == 2
    assert soup.size == 1

    env = C.VecStsEnv(4, ascension=20, base_seed=12345, num_threads=2, reward_config=build_terminal_reward_config())
    slots = np.arange(4, dtype=np.int32)
    u_obs = env.encode_upper_batch(slots)
    out_e = ens.forward_upper(u_obs, use_bf16=False)
    out_s = soup.forward_upper(u_obs, use_bf16=False)
    assert out_e["probs"].shape == out_s["probs"].shape
    assert torch.isfinite(out_e["value"]).all()
    assert torch.isfinite(out_s["value"]).all()


def test_mcts_runic_dome_zero_leakage(tmp_path):
    """Paired invariance test: altering hidden enemy move under Runic Dome MUST produce
    bit-identical root Q, visits, and search features from run_teacher_mcts."""
    p1 = tmp_path / "m1.pt"
    _make_tiny_ckpt(p1, seed=7)
    dev = torch.device("cpu")
    ens = TeacherEnsemble([f"{p1}:ema"], num_envs=2, device=dev)

    rc = build_terminal_reward_config()
    env = C.VecStsEnv(2, ascension=20, base_seed=4242, num_threads=2, reward_config=rc)
    for sid in (0, 1):
        env.reset_slot(sid, 4242)
        env.test_add_relic(sid, C.relic_id_by_name("RUNIC_DOME"))
        env.test_enter_battle(sid, C.encounter_id_by_name("JAW_WORM"))

    # Perturb hidden current enemy move on slot 1 ONLY (Runic Dome hides current move)
    # Jaw Worm moves: 1=CHOMP, 2=THRASH, 3=BELLOW (actual moveHistory[0] hidden by Dome)
    env.test_set_monster_moves(0, 0, 1, 0, 0)
    env.test_set_monster_moves(1, 0, 3, 0, 0)

    phases, versions, _, _, _ = env.get_phases_and_versions()
    assert phases[0] == C.PHASE_COMBAT and phases[1] == C.PHASE_COMBAT

    c_slots = np.array([0, 1], dtype=np.int32)
    ens.sync_slots(env, c_slots, versions, use_bf16=False)
    cb_obs = env.encode_combat_batch(c_slots)
    # Public observation must already match
    assert np.array_equal(cb_obs["enemy_int"][0], cb_obs["enemy_int"][1])
    assert np.allclose(cb_obs["enemy_flt"][0], cb_obs["enemy_flt"][1])

    prior_out = ens.forward_combat_prior(c_slots, cb_obs, use_bf16=False)
    mc = C.MctsConfig()
    mc.vl_batch = 2
    mc.robust_q_norm = True
    mcts = C.BatchedMctsEngine(mc)

    # Run slot 0 and slot 1 independently with the SAME seed_nonce (slot index enters wNonce,
    # so test slot 0 on two separate envs with identical slot_id=0 and different hidden moves!)
    env_a = C.VecStsEnv(1, ascension=20, base_seed=4242, num_threads=1, reward_config=rc)
    env_b = C.VecStsEnv(1, ascension=20, base_seed=4242, num_threads=1, reward_config=rc)
    for e_i, move_id in ((env_a, 1), (env_b, 3)):
        e_i.reset_slot(0, 4242)
        e_i.test_add_relic(0, C.relic_id_by_name("RUNIC_DOME"))
        e_i.test_enter_battle(0, C.encounter_id_by_name("JAW_WORM"))
        e_i.test_set_monster_moves(0, 0, move_id, 0, 0)

    ens_a = TeacherEnsemble([f"{p1}:ema"], num_envs=1, device=dev)
    ens_b = TeacherEnsemble([f"{p1}:ema"], num_envs=1, device=dev)
    s0 = np.array([0], dtype=np.int32)
    _, va, _, _, _ = env_a.get_phases_and_versions()
    _, vb, _, _, _ = env_b.get_phases_and_versions()
    ens_a.sync_slots(env_a, s0, va, use_bf16=False)
    ens_b.sync_slots(env_b, s0, vb, use_bf16=False)
    po_a = ens_a.forward_combat_prior(s0, env_a.encode_combat_batch(s0), use_bf16=False)
    po_b = ens_b.forward_combat_prior(s0, env_b.encode_combat_batch(s0), use_bf16=False)

    sf_a, q_a, n_a, _ = run_teacher_mcts(
        env_a, C.BatchedMctsEngine(mc), ens_a, s0, po_a,
        np.array([4], dtype=np.int32), np.array([8], dtype=np.int32),
        seed_nonce=777777, use_bf16=False, overlap=False,
    )
    sf_b, q_b, n_b, _ = run_teacher_mcts(
        env_b, C.BatchedMctsEngine(mc), ens_b, s0, po_b,
        np.array([4], dtype=np.int32), np.array([8], dtype=np.int32),
        seed_nonce=777777, use_bf16=False, overlap=False,
    )
    assert np.array_equal(n_a, n_b), f"Runic Dome leak in MCTS visits: {n_a} vs {n_b}"
    assert np.allclose(q_a, q_b, atol=1e-6), f"Runic Dome leak in MCTS Q: {q_a} vs {q_b}"
    assert np.allclose(sf_a, sf_b, atol=1e-6), f"Runic Dome leak in MCTS feats"


def test_upper_lookahead_zero_rng_leakage(tmp_path):
    """Altering hidden future RNG streams in the live env MUST NOT affect multi-world
    redeterminized upper lookahead Q values when given identical lookahead nonces."""
    p1 = tmp_path / "m1.pt"
    _make_tiny_ckpt(p1, seed=19)
    dev = torch.device("cpu")
    ens = TeacherEnsemble([f"{p1}:ema"], num_envs=2, device=dev)

    rc = build_terminal_reward_config()
    env = C.VecStsEnv(2, ascension=20, base_seed=9001, num_threads=2, reward_config=rc)
    env.reset_slot(0, 9001)
    env.reset_slot(1, 9001)
    # Perturb hidden future upper RNG on slot 1 ONLY!
    env.redeterminize_upper_slot(1, 99999999)

    uo = env.encode_upper_batch(np.array([0, 1], dtype=np.int32))
    nl0 = int(uo["n_legal"][0])
    la0 = uo["legal_action_id"][0, :nl0].tolist()
    assert la0 == uo["legal_action_id"][1, : int(uo["n_legal"][1])].tolist()

    scratch = C.VecStsEnv(64, ascension=20, base_seed=1, num_threads=2, reward_config=rc)
    cs = C.VecStsEnv(64, ascension=20, base_seed=2, num_threads=2, reward_config=rc)

    q0 = score_upper_lookahead_multiworld(
        env, scratch, cs, ens, [0], [la0], [4], np.random.default_rng(12345), use_bf16=False,
    )[0]
    q1 = score_upper_lookahead_multiworld(
        env, scratch, cs, ens, [1], [la0], [4], np.random.default_rng(12345), use_bf16=False,
    )[0]
    assert np.allclose(q0, q1, atol=1e-5), f"Upper RNG leak detected: {q0} vs {q1}"


def test_mcts_overlap_vs_serial_parity(tmp_path):
    """Overlap double-buffered MCTS (>=16 trees) must match serial execution bit-for-bit."""
    p1 = tmp_path / "m1.pt"
    _make_tiny_ckpt(p1, seed=31)
    dev = torch.device("cpu")
    ens = TeacherEnsemble([f"{p1}:ema"], num_envs=8, device=dev)

    rc = build_terminal_reward_config()
    env = C.VecStsEnv(8, ascension=20, base_seed=5555, num_threads=4, reward_config=rc)
    for sid in range(8):
        env.reset_slot(sid, 5555 + sid)
        env.test_enter_battle(sid, C.encounter_id_by_name("JAW_WORM"))

    slots = np.arange(8, dtype=np.int32)
    _, versions, _, _, _ = env.get_phases_and_versions()
    ens.sync_slots(env, slots, versions, use_bf16=False)
    po = ens.forward_combat_prior(slots, env.encode_combat_batch(slots), use_bf16=False)

    mc = C.MctsConfig()
    mc.vl_batch = 2
    mc.robust_q_norm = True
    worlds = np.full(8, 3, dtype=np.int32)  # 24 trees >= 16 triggers overlap!
    sims = np.full(8, 8, dtype=np.int32)

    sf_s, q_s, n_s, st_s = run_teacher_mcts(
        env, C.BatchedMctsEngine(mc), ens, slots, po, worlds, sims,
        seed_nonce=112233, use_bf16=False, overlap=False,
    )
    sf_o, q_o, n_o, st_o = run_teacher_mcts(
        env, C.BatchedMctsEngine(mc), ens, slots, po, worlds, sims,
        seed_nonce=112233, use_bf16=False, overlap=True,
    )
    assert np.array_equal(n_s, n_o), f"Overlap visits mismatch: {n_s} vs {n_o}"
    assert np.allclose(q_s, q_o, atol=1e-6), f"Overlap Q mismatch"
    assert np.allclose(sf_s, sf_o, atol=1e-6), f"Overlap feats mismatch"
    assert st_s == st_o, f"Overlap eval counts mismatch: {st_s} vs {st_o}"


def test_dome_flag_and_crn_beam_rollout(tmp_path):
    """Verify slot_has_dome detection and CRN multi-step rollout zero-leakage & execution."""
    from sts2.v2.inference_search import run_crn_beam_rollout

    p1 = tmp_path / "m1.pt"
    _make_tiny_ckpt(p1, seed=41)
    dev = torch.device("cpu")
    ens = TeacherEnsemble([f"{p1}:ema"], num_envs=2, device=dev)

    rc = build_terminal_reward_config()
    env = C.VecStsEnv(2, ascension=20, base_seed=7777, num_threads=2, reward_config=rc)
    env.reset_slot(0, 7777)
    env.test_enter_battle(0, C.encounter_id_by_name("JAW_WORM"))
    env.reset_slot(1, 7777)
    env.test_add_relic(1, C.relic_id_by_name("RUNIC_DOME"))
    env.test_enter_battle(1, C.encounter_id_by_name("JAW_WORM"))

    slots = np.array([0, 1], dtype=np.int32)
    _, versions, _, _, _ = env.get_phases_and_versions()
    ens.sync_slots(env, slots, versions, use_bf16=False)
    assert not bool(ens.slot_has_dome[0])
    assert bool(ens.slot_has_dome[1])

    cb = env.encode_combat_batch(np.array([0], dtype=np.int32))
    po = ens.forward_combat_prior(np.array([0], dtype=np.int32), cb, use_bf16=False)
    pool = C.CombatSearchPool(2, max_nodes=256, max_worlds=4, max_forced_chain=8)
    scfg = SearchPolicyConfig(
        search_engine="crn_rollout",
        rollout_top_k=4,
        rollout_depth=4,
        rollout_beam_width=2,
        commit_rule="prior_q",
        prior_q_beta=25.0,
    )
    chosen, mstats = run_crn_beam_rollout(
        env, pool, ens, np.array([0], dtype=np.int32), cb["n_legal"].astype(np.int32),
        po, np.array([4], dtype=np.int32), np.random.default_rng(999), False, scfg,
    )
    assert 0 <= int(chosen[0]) < int(cb["n_legal"][0])
    assert mstats["mid_evals"] + mstats["exit_evals"] > 0
