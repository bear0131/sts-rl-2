import tempfile
from dataclasses import replace
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
import torch
import torch.nn.functional as F

import sts_v2_native as C
from sts2.v2.config import ModelConfig, SearchConfig, TrainConfig
from sts2.v2.evaluate import evaluate_checkpoint
from sts2.v2.hl_gauss import HLGaussHead
from sts2.v2.model import AgentV2
from sts2.v2.ppo import (
    LocalExchange,
    _normalize_advantages_distributed,
    build_optimizers,
    compute_dual_gae,
    universal_log_floor_loss,
    update_agent,
    weights_sha256,
)
from sts2.v2.probes import run_resource_value_probes
from sts2.v2.rollout import RolloutBatch, RoomPrefixBank, _to_device_dict, collect_rollout


def _tiny_model_cfg() -> ModelConfig:
    return ModelConfig(
        d_model=64,
        n_layers=2,
        n_heads=4,
        ffn_dim=128,
        fusion_layers=1,
        use_map_dag=True,
        value_bins=32,
        student_d=32,
        student_layers=2,
        student_heads=2,
        student_ffn=64,
    )


class TestV2ModelAndTrain(unittest.TestCase):
    def test_hl_gauss_expectation_and_gradients(self):
        head = HLGaussHead(d_in=32, d_hidden=32, n_bins=64, v_min=-0.05, v_max=2.05, init_value=0.015)
        # Zero-bias init must start near init_value (~0.025), NOT uniform midpoint (~1.00)!
        init_logits = head.forward_logits(torch.zeros(2, 32))
        init_mean, _ = head.expectation_and_std(init_logits)
        self.assertLess(abs(float(init_mean[0].detach()) - 0.025), 0.03)

        targets = torch.tensor([0.0, 0.01, 0.25, 0.72, 1.40, 1.86], dtype=torch.float32)
        p = head.target_probs(targets)
        rec = (p * head.centers).sum(dim=-1)
        # Symlog HL-Gauss smoothed expectation matches targets cleanly from 0.01 through Heart win!
        torch.testing.assert_close(rec, targets, atol=3e-3, rtol=0.0)

        logits = torch.randn(6, 64, requires_grad=True)
        loss = head.loss(logits, targets).mean()
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertLessEqual(float(logits.grad.abs().max()), 1.0)

    def test_universal_log_floor_gradient_properties(self):
        # Case A: 2 legal actions with probs [0.985, 0.015], eps=0.02 -> floor=0.01 -> ZERO loss/grad!
        logits_ok = torch.tensor([[4.1846, 0.0]], requires_grad=True)  # softmax ≈ [0.985, 0.015]
        lmask = torch.tensor([[True, True]])
        lp_ok = F.log_softmax(logits_ok, dim=-1)
        loss_ok = universal_log_floor_loss(lp_ok, lmask, eps=0.02, weight=0.002).sum()
        self.assertEqual(float(loss_ok.item()), 0.0)

        # Case B: Collapsed action with p ≈ 1e-6 -> strong positive restoring gradient!
        logits_dead = torch.tensor([[14.0, 0.0]], requires_grad=True)
        lp_dead = F.log_softmax(logits_dead, dim=-1)
        loss_dead = universal_log_floor_loss(lp_dead, lmask, eps=0.02, weight=0.002).sum()
        loss_dead.backward()
        # Gradient on collapsed logit (idx 1) must be negative (so gradient descent increases it!)
        self.assertLess(float(logits_dead.grad[0, 1]), -1e-3)
        self.assertGreater(float(logits_dead.grad[0, 0]), 1e-3)

    def test_zero_search_identity_and_potion_slot_invariance_neural(self):
        torch.manual_seed(7)
        agent = AgentV2(_tiny_model_cfg())
        # Non-zero fusion head weights to rigorously test gating!
        with torch.no_grad():
            agent.teacher.fusion_head[-1].weight.fill_(0.25)
            agent.teacher.fusion_head[-1].bias.fill_(0.1)

        env = C.VecStsEnv(2, ascension=20, base_seed=555, num_threads=1)
        jw = C.encounter_id_by_name("JAW_WORM")
        fire = C.potion_id_by_name("Fire Potion")
        env.test_enter_battle(0, jw)
        env.clone_slot(0, 1)
        env.test_set_potions(0, [fire, 1], capacity=2)
        env.test_set_potions(1, [1, fire], capacity=2)

        slots = np.array([0, 1], dtype=np.int32)
        pref_t = _to_device_dict(env.encode_static_prefixes(slots), torch.device("cpu"))
        pref = agent.teacher.encode_prefix(pref_t)

        # OBS-1015.6: neural exit value (both Teacher & Student!) MUST be invariant across potion slot swap!
        ex_t = _to_device_dict(env.encode_exit_batch(slots), torch.device("cpu"))
        _, v_exit, _ = agent.teacher.forward_exit(pref, ex_t)
        self.assertLess(abs(float((v_exit[0] - v_exit[1]).detach())), 1e-6)
        s_pref = agent.student.project_static_kv(pref)
        _, v_stu_exit = agent.student.forward_exit(s_pref, ex_t)
        self.assertLess(abs(float((v_stu_exit[0] - v_stu_exit[1]).detach())), 1e-6)

        # Zero-search identity: seen==0 -> post_logits == prior_logits identically!
        cb_t = _to_device_dict(env.encode_combat_batch(slots), torch.device("cpu"))
        prior_out = agent.teacher.forward_combat_prior(pref, cb_t)
        K = prior_out["prior_logits"].shape[1]
        sf_zero = torch.zeros((2, K, C.SEARCH_FEAT_DIM))
        post_zero = agent.teacher.forward_combat_fusion(
            prior_out["action_hidden"], prior_out["prior_logits"],
            prior_out["root_summary"], sf_zero, prior_out["legal_mask"],
        )
        torch.testing.assert_close(post_zero, prior_out["prior_logits"], atol=0.0, rtol=0.0)

        # Non-zero search features DO change post_logits!
        sf_seen = torch.zeros((2, K, C.SEARCH_FEAT_DIM))
        sf_seen[:, 0, 0] = 0.8
        sf_seen[:, 0, 7] = 1.0
        post_seen = agent.teacher.forward_combat_fusion(
            prior_out["action_hidden"], prior_out["prior_logits"],
            prior_out["root_summary"], sf_seen, prior_out["legal_mask"],
        )
        self.assertGreater(float((post_seen - prior_out["prior_logits"]).detach().abs().max()), 1e-4)

        # Probes run cleanly and report ~0 potion slot error!
        probes = run_resource_value_probes(agent, torch.device("cpu"), use_bf16=False, n_seeds=4)
        self.assertLess(probes["probe_potion_slot_max_err"], 1e-5)

    def test_dual_gae_exact_hand_check(self):
        # 1 env, 5 steps: upper(0) -> combat(1) -> combat(2) -> exit_anchor(3, rew=0.1) -> upper(4, done=1, rew=1.0)
        phases = np.array([[0], [1], [1], [2], [0]], dtype=np.int8)
        rewards = np.array([[0.0], [0.0], [0.0], [0.1], [1.0]], dtype=np.float32)
        dones = np.array([[0], [0], [0], [0], [1]], dtype=np.int8)
        truncs = np.zeros((5, 1), dtype=np.int8)
        values = np.array([[0.5], [0.6], [0.7], [0.8], [0.9]], dtype=np.float32)
        dummy = RolloutBatch(
            num_envs=1, horizon=5, phases=phases, rewards=rewards, dones=dones, truncs=truncs,
            values=values, logps=np.zeros((5, 1), np.float32), chosen_idx=np.zeros((5, 1), np.int16),
            tail_values=np.zeros(1, np.float32), prefixes=[],
        )
        tgt, adv = compute_dual_gae(dummy, combat_lambda=1.0, outer_lambda=1.0)
        # Step 4 (upper, done): target = 1.0
        self.assertAlmostEqual(float(tgt[4, 0]), 1.0, places=5)
        # Step 3 (exit anchor, transparent): target = 0.1 + 1.0 = 1.1, advantage = 0.0!
        self.assertAlmostEqual(float(tgt[3, 0]), 1.1, places=5)
        self.assertAlmostEqual(float(adv[3, 0]), 0.0, places=5)
        # Step 2 (combat before anchor -> next_ph=exit, not upper, micro_tail carried from t=4):
        # At t=4 micro_tail = 1.0; t=3 exit transparent so micro_tail stays 1.0;
        # wait: t=3 gave reward 0.1! Let's check micro_tail behavior!
        self.assertAlmostEqual(float(tgt[0, 0]), 1.1, places=5)

    def test_dual_gae_decoupled_value_lambda_and_skip_trivial_upper(self):
        # Trajectory: t=0 upper (K>=2, V=0.1), t=1 upper (K==1 forced proceed, V=0.2),
        #             t=2 upper (K>=2, V=0.3, rew=1.0, done=1).
        phases = np.array([[C.PHASE_UPPER], [C.PHASE_UPPER], [C.PHASE_UPPER]], dtype=np.int8)
        upper_multi = np.array([[1], [0], [1]], dtype=np.int8)
        rewards = np.array([[0.0], [0.0], [1.0]], dtype=np.float32)
        dones = np.array([[0], [0], [1]], dtype=np.int8)
        truncs = np.zeros((3, 1), dtype=np.int8)
        values = np.array([[0.1], [0.2], [0.3]], dtype=np.float32)
        dummy = RolloutBatch(
            num_envs=1, horizon=3, phases=phases, rewards=rewards, dones=dones, truncs=truncs,
            values=values, logps=np.zeros((3, 1), np.float32), chosen_idx=np.zeros((3, 1), np.int16),
            tail_values=np.zeros(1, np.float32), prefixes=[], upper_multi=upper_multi,
        )
        # 1) Decoupled outer_value_lambda=1.0 vs outer_lambda=0.5 with skip_trivial_upper_lambda=True:
        #    t=2: ret_v=1.0, ret_a=1.0; macro_v_tail=1.0; macro_a_tail=0.3+0.5*(1.0-0.3)=0.65
        #    t=1 (K==1, skipped!): ret_v=1.0, ret_a=0.65; tails unchanged!
        #    t=0 (K>=2): tgt=1.0, adv=0.65 - 0.1 = 0.55!
        tgt, adv = compute_dual_gae(
            dummy, combat_lambda=0.95, outer_lambda=0.5,
            outer_value_lambda=1.0, skip_trivial_upper_lambda=True,
        )
        self.assertAlmostEqual(float(tgt[0, 0]), 1.0, places=5)
        self.assertAlmostEqual(float(adv[0, 0]), 0.55, places=5)
        # 2) Without skip_trivial_upper_lambda, t=1 DOES decay macro_a_tail:
        #    t=1 -> 0.2 + 0.5*(0.65 - 0.2) = 0.425 -> adv[0] = 0.425 - 0.1 = 0.325
        tgt2, adv2 = compute_dual_gae(
            dummy, combat_lambda=0.95, outer_lambda=0.5,
            outer_value_lambda=1.0, skip_trivial_upper_lambda=False,
        )
        self.assertAlmostEqual(float(tgt2[0, 0]), 1.0, places=5)
        self.assertAlmostEqual(float(adv2[0, 0]), 0.325, places=5)

    def test_upper_lookahead_distill_and_upper_eval_cpu(self):
        from sts2.v2.upper_eval import eval_counterfactual_rollouts, eval_cross_play, eval_upper_audit

        dev = torch.device("cpu")
        cfg = TrainConfig(
            ascension=20,
            num_envs=4,
            horizon=16,
            num_threads=2,
            global_batch_size=32,
            microbatch_size=16,
            ppo_epochs=1,
            outer_lambda=0.985,
            outer_value_lambda=0.995,
            skip_trivial_upper_lambda=True,
            upper_lookahead_distill_weight=0.25,
            use_bf16=False,
            model=_tiny_model_cfg(),
            search=SearchConfig(
                search_start_round=1,
                adaptive_start_round=10,
                normal_worlds=2,
                normal_sims=2,
                elite_worlds=2,
                elite_sims=2,
                boss_worlds=2,
                boss_sims=2,
                quick_worlds=2,
                quick_sims=2,
                no_search_prob=0.5,
                quick_search_prob=0.25,
                upper_lookahead_prob=1.0,
                upper_lookahead_tau=0.003,
                upper_lookahead_clip=2.0,
                upper_lookahead_scratch=64,
            ),
        )
        torch.manual_seed(77)
        agent = AgentV2(cfg.model).to(dev)
        adam, muon = build_optimizers(agent, cfg)
        env = C.VecStsEnv(cfg.num_envs, ascension=20, base_seed=555, num_threads=2)
        scratch = C.VecStsEnv(64, ascension=20, base_seed=556, num_threads=2)
        cs_env = C.VecStsEnv(64, ascension=20, base_seed=557, num_threads=2)
        mcts = C.BatchedMctsEngine(C.MctsConfig())
        bank = RoomPrefixBank(cfg.num_envs, dev)
        rng_r = np.random.default_rng(13)
        rng_u = np.random.default_rng(17)
        ex = LocalExchange()

        batch = collect_rollout(
            env, mcts, agent, bank, cfg, 1, rng_r, dev,
            scratch_env=scratch, cs_env=cs_env,
        )
        self.assertGreater(batch.stats["upper_lookahead_samples"], 0)
        upd = update_agent(agent, adam, muon, batch, cfg, 1, ex, rng_u, dev)
        self.assertGreater(upd["n_upper_lookahead"], 0.0)
        self.assertTrue(np.isfinite(upd["upper_lookahead_kl"]))

        # Also exercise confidence-gated Boltzmann mode cleanly
        cfg.search.upper_lookahead_mode = "boltzmann"
        cfg.search.upper_lookahead_tau = 0.0006
        batch_b = collect_rollout(
            env, mcts, agent, bank, cfg, 2, rng_r, dev,
            scratch_env=scratch, cs_env=cs_env,
        )
        self.assertGreater(batch_b.stats["upper_lookahead_samples"], 0)
        upd_b = update_agent(agent, adam, muon, batch_b, cfg, 2, ex, rng_u, dev)
        self.assertGreater(upd_b["n_upper_lookahead"], 0.0)
        self.assertTrue(np.isfinite(upd_b["upper_lookahead_kl"]))

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "ckpt.pt"
            from dataclasses import asdict
            torch.save({"round": 1, "config": asdict(cfg), "agent": agent.state_dict()}, p)
            r_cp = eval_cross_play(p, p, games=2, slots=2, seed=42, combat_mode="no-search", upper_lookahead=True, num_threads=2, device_str="cpu")
            self.assertEqual(r_cp["games"], 2)
            self.assertGreater(r_cp["lookahead_calls"], 0)
            r_au = eval_upper_audit(p, games=2, slots=2, seed=42, combat_mode="no-search", sample_rate=1.0, num_threads=2, device_str="cpu")
            self.assertEqual(r_au["games"], 2)
            self.assertIn("NEOW", r_au["per_screen"])
            r_cf = eval_counterfactual_rollouts(p, pairs=1, seed=42, combat_mode="no-search", max_collect_steps=40, num_threads=2, device_str="cpu")
            self.assertIn("scenarios", r_cf)

    def test_end_to_end_two_round_train_and_eval_cpu(self):
        dev = torch.device("cpu")
        cfg = TrainConfig(
            ascension=20,
            num_envs=4,
            horizon=24,
            num_threads=2,
            global_batch_size=48,
            microbatch_size=16,
            ppo_epochs=1,
            use_bf16=False,
            model=_tiny_model_cfg(),
            search=SearchConfig(
                search_start_round=1,
                adaptive_start_round=2,
                normal_worlds=2,
                normal_sims=4,
                elite_worlds=2,
                elite_sims=4,
                boss_worlds=2,
                boss_sims=4,
                quick_worlds=2,
                quick_sims=4,
                no_search_prob=0.25,
                quick_search_prob=0.25,
                adaptive_probe_prob=0.5,
            ),
        )
        torch.manual_seed(123)
        agent = AgentV2(cfg.model).to(dev)
        # Note: torch.optim.Muon may not exist on macOS older PyTorch; verify fallback or presence!
        adam, muon = build_optimizers(agent, cfg)
        env = C.VecStsEnv(cfg.num_envs, ascension=20, base_seed=321, num_threads=2)
        mcts = C.BatchedMctsEngine(C.MctsConfig())
        bank = RoomPrefixBank(cfg.num_envs, dev)
        rng_r = np.random.default_rng(11)
        rng_u = np.random.default_rng(22)
        ex = LocalExchange()

        sha0 = weights_sha256(agent)
        for r in (1, 2):
            batch = collect_rollout(env, mcts, agent, bank, cfg, r, rng_r, dev)
            stats = update_agent(agent, adam, muon, batch, cfg, r, ex, rng_u, dev)
            self.assertTrue(np.isfinite(stats["policy_loss"]))
            self.assertTrue(np.isfinite(stats["value_loss"]))
            self.assertTrue(np.isfinite(stats["student_policy_kl"]))
            self.assertGreater(stats["updates"], 0)
        sha2 = weights_sha256(agent)
        self.assertNotEqual(sha0, sha2)

        # Save & evaluate in all 3 modes (no-search, fixed-mcts, adaptive)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "ckpt.pt"
            from dataclasses import asdict
            torch.save({
                "round": 2,
                "config": asdict(cfg),
                "agent": agent.state_dict(),
            }, p)
            for mode in ("no-search", "fixed-mcts", "adaptive"):
                res = evaluate_checkpoint(
                    p, games=2, slots=2, ascension=20, seed=100,
                    mode=mode, normal_worlds=2, normal_sims=4, boss_worlds=2, boss_sims=4,
                    num_threads=2, device_str="cpu",
                )
                self.assertEqual(res["games"], 2)
                self.assertTrue(np.isfinite(res["avg_reward"]))

    def test_policy_sampling_replays_from_rollout_state_and_frozen_seed(self):
        from dataclasses import asdict

        cfg = TrainConfig(num_envs=4, horizon=36, num_threads=1, model=_tiny_model_cfg(),
                          search=SearchConfig(search_start_round=999), use_bf16=False)
        agent = AgentV2(cfg.model)
        dev = torch.device("cpu")
        rng = np.random.default_rng(731)
        env = C.VecStsEnv(cfg.num_envs, ascension=20, base_seed=93, num_threads=1)
        mcts = C.BatchedMctsEngine(C.MctsConfig())
        bank = RoomPrefixBank(cfg.num_envs, dev)
        collect_rollout(env, mcts, agent, bank, cfg, 1, rng, dev)
        env_state, rng_state = env.get_replay_state(), rng.bit_generator.state
        multinomial = torch.multinomial

        def sample(probs, *args, **kwargs):
            # Padded actions are exactly zero. A positive lower bound here would
            # also break the old-log-prob contract on very unlikely legal actions.
            self.assertFalse(torch.any(probs == 1e-12))
            return multinomial(probs, *args, **kwargs)

        with patch("torch.multinomial", side_effect=sample):
            a = collect_rollout(env, mcts, agent, bank, cfg, 2, rng, dev)
            restored = C.VecStsEnv(cfg.num_envs, ascension=20, base_seed=13, num_threads=1)
            restored.load_replay_state(env_state)
            rng.bit_generator.state = rng_state
            torch.manual_seed(19)
            b = collect_rollout(restored, mcts, agent, RoomPrefixBank(cfg.num_envs, dev), cfg, 2, rng, dev)
        np.testing.assert_array_equal(a.chosen_idx, b.chosen_idx)
        np.testing.assert_array_equal(a.rewards, b.rewards)
        for rec in a.upper_records + a.combat_records:
            self.assertTrue(np.all(rec["chosen_idx"] < rec["obs"]["n_legal"]))

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "frozen.pt"
            torch.save({"round": 2, "config": asdict(cfg), "agent": agent.state_dict()}, path)
            args = dict(games=4, slots=2, seed=101, mode="no-search", temperature=1.0,
                        num_threads=1, device_str="cpu")
            first = evaluate_checkpoint(path, **args)
            torch.manual_seed(194)
            replay = evaluate_checkpoint(path, **args)
        self.assertGreater(first["exit_anchors"], 0)
        self.assertEqual(first["simulator_transitions"], first["total_actions"] + first["exit_anchors"])
        for key in ("total_actions", "exit_anchors", "behavior", "avg_floor", "avg_reward"):
            self.assertEqual(first[key], replay[key])

    def test_global_advantage_normalization_counts_samples_across_sparse_ranks(self):
        class SparseRanks(LocalExchange):
            world_size = 4
            def scalars(self, values):
                return dict(values, u_n=0.5, u_sum=1.0, u_sq=2.5)

        adv = np.array([[1.0, 3.0]], dtype=np.float32)
        phases = np.full(adv.shape, C.PHASE_UPPER)
        norm = _normalize_advantages_distributed(adv, phases, SparseRanks())
        np.testing.assert_allclose(norm, [[-1.0, 1.0]], atol=2e-6)

    def test_value_economics_probes_and_micro_autopsy_cpu(self):
        from dataclasses import asdict
        from sts2.v2.probes import run_value_economics_probes
        from sts2.v2.upper_eval import eval_micro_autopsy

        mcfg = _tiny_model_cfg()
        agent = AgentV2(mcfg)
        econ = run_value_economics_probes(agent, torch.device("cpu"), use_bf16=False, n_seeds=2)
        self.assertIn("act2_hp_45_vs_35", econ["teacher_hp"])
        self.assertIn("act2_bloat_plus3_strikes", econ["deck_economics"])
        self.assertIn("act2_upgrade_3cards", econ["deck_economics"])
        self.assertIn("act2_relic_vajra", econ["relic_economics"])
        self.assertIn("act3_red_key_val", econ["key_economics"])
        self.assertTrue(np.isfinite(econ["summary"]["student_exit_mae_vs_teacher"]))

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "tiny.pt"
            torch.save({"agent": agent.state_dict(), "config": asdict(TrainConfig(model=mcfg))}, p)
            ma = eval_micro_autopsy(
                p, games=2, slots=2, ascension=20, seed=123,
                combat_mode="no-search", num_threads=2, device_str="cpu",
            )
            self.assertEqual(ma["games"], 2)
            self.assertIn("end_turn_with_playable_card_rate", ma["combat_micro"])
            self.assertIn("potion_uses_per_run", ma["combat_micro"])
            self.assertIn("death_autopsy_all", ma)

    def test_flt_adapters_zero_init_identity_and_muon_compat(self):
        base_cfg = _tiny_model_cfg()
        adap_cfg = _tiny_model_cfg()
        adap_cfg.use_flt_adapters = True

        torch.manual_seed(77)
        base_ag = AgentV2(base_cfg)
        adap_ag = AgentV2(adap_cfg)
        incompat = adap_ag.load_state_dict(base_ag.state_dict(), strict=False)
        self.assertEqual(incompat.unexpected_keys, [])
        self.assertGreater(len(incompat.missing_keys), 0)
        self.assertTrue(all("_flt_adapter" in k for k in incompat.missing_keys))

        # Muon param groups MUST be strictly unchanged so hot-resume keeps 100% Muon momentum!
        bm_t, bm_s, _, _ = base_ag.split_param_groups()
        am_t, am_s, _, _ = adap_ag.split_param_groups()
        self.assertEqual([p.shape for p in bm_t], [p.shape for p in am_t])
        self.assertEqual([p.shape for p in bm_s], [p.shape for p in am_s])

        def _to_t(d):
            return {k: torch.from_numpy(v) for k, v in d.items()}

        # Exact zero-init bit-for-bit forward identity across Upper, Combat, Exit, and SearchNet!
        env = C.VecStsEnv(2, ascension=20, base_seed=303, num_threads=1)
        shrug = C.card_id_by_name("SHRUG_IT_OFF")
        env.test_add_card(0, shrug, 1)
        env.test_add_card(1, shrug, 0)
        sids = np.array([0, 1], dtype=np.int32)
        u_obs = _to_t(env.encode_upper_batch(sids))
        base_ag.eval(); adap_ag.eval()
        with torch.no_grad():
            ub = base_ag.teacher.forward_upper(u_obs)
            ua = adap_ag.teacher.forward_upper(u_obs)
            self.assertEqual(float((ub["logits"] - ua["logits"]).abs().max()), 0.0)
            self.assertEqual(float((ub["value"] - ua["value"]).abs().max()), 0.0)

        jw = C.encounter_id_by_name("JAW_WORM")
        env.test_enter_battle(0, jw); env.test_enter_battle(1, jw)
        p_obs = _to_t(env.encode_static_prefixes(sids))
        c_obs = _to_t(env.encode_combat_batch(sids))
        e_obs = _to_t(env.encode_exit_batch(sids))
        with torch.no_grad():
            pb = base_ag.teacher.encode_prefix(p_obs); pa = adap_ag.teacher.encode_prefix(p_obs)
            cb = base_ag.teacher.forward_combat_prior(pb, c_obs)
            ca = adap_ag.teacher.forward_combat_prior(pa, c_obs)
            self.assertEqual(float((cb["prior_logits"] - ca["prior_logits"]).abs().max()), 0.0)
            self.assertEqual(float((cb["value"] - ca["value"]).abs().max()), 0.0)
            _, eb, _ = base_ag.teacher.forward_exit(pb, e_obs)
            _, ea, _ = adap_ag.teacher.forward_exit(pa, e_obs)
            self.assertEqual(float((eb - ea).abs().max()), 0.0)
            sb = base_ag.student(base_ag.student.project_static_kv(pb), c_obs)
            sa = adap_ag.student(adap_ag.student.project_static_kv(pa), c_obs)
            self.assertEqual(float((sb["logits"] - sa["logits"]).abs().max()), 0.0)
            self.assertEqual(float((sb["value"] - sa["value"]).abs().max()), 0.0)

        # Verify deck_flt_adapter receives clean non-zero gradient on upgrade supervision!
        adap_ag.train()
        out_u = adap_ag.teacher.forward_upper(u_obs)
        loss = (out_u["value"][0] - 0.5) ** 2 + (out_u["value"][1] - 0.2) ** 2
        loss.backward()
        self.assertIsNotNone(adap_ag.teacher.deck_flt_adapter.out.weight.grad)
        self.assertGreater(float(adap_ag.teacher.deck_flt_adapter.out.weight.grad.norm()), 1e-4)

        # Verify partial AdamW + full Muon state preservation across hot-resume!
        from sts2.v2.train import _load_adam_state_preserving_existing
        base_cfg_t = TrainConfig(model=base_cfg, use_bf16=False)
        adap_cfg_t = TrainConfig(model=adap_cfg, use_bf16=False)
        b_adam, b_muon = build_optimizers(base_ag, base_cfg_t)
        a_adam, a_muon = build_optimizers(adap_ag, adap_cfg_t)
        # Step base optimizers once to populate AdamW & Muon momentum buffers
        base_ag.train()
        out_b = base_ag.teacher.forward_upper(u_obs)
        out_b["value"].sum().backward()
        b_adam.step(); b_muon.step()
        a_muon.load_state_dict(b_muon.state_dict())
        copied = _load_adam_state_preserving_existing(a_adam, b_adam.state_dict(), torch.device("cpu"))
        self.assertGreater(copied, 10)
        # Step adap optimizers cleanly with mixed preserved + fresh adapter states!
        a_adam.step(); a_muon.step()

        # Verify surgical scope="deck" adds ONLY teacher.deck_flt_adapter (0 params added to SearchNetV2!)
        deck_cfg = _tiny_model_cfg()
        deck_cfg.use_flt_adapters = True
        deck_cfg.flt_adapter_scope = "deck"
        deck_ag = AgentV2(deck_cfg)
        inc_d = deck_ag.load_state_dict(base_ag.state_dict(), strict=False)
        self.assertEqual(inc_d.unexpected_keys, [])
        self.assertTrue(len(inc_d.missing_keys) > 0 and all("teacher.deck_flt_adapter" in k for k in inc_d.missing_keys))
        self.assertEqual(
            sum(p.numel() for p in deck_ag.student.parameters()),
            sum(p.numel() for p in base_ag.student.parameters()),
        )

        # Verify scope="upper_deck" adds ONLY deck_flt_adapter + upper_obj_flt_adapter (0 params added to SearchNetV2!)
        ud_cfg = _tiny_model_cfg()
        ud_cfg.use_flt_adapters = True
        ud_cfg.flt_adapter_scope = "upper_deck"
        ud_ag = AgentV2(ud_cfg)
        inc_ud = ud_ag.load_state_dict(base_ag.state_dict(), strict=False)
        self.assertEqual(inc_ud.unexpected_keys, [])
        self.assertTrue(
            len(inc_ud.missing_keys) > 0
            and all(("teacher.deck_flt_adapter" in k or "teacher.upper_obj_flt_adapter" in k) for k in inc_ud.missing_keys)
        )
        self.assertEqual(
            sum(p.numel() for p in ud_ag.student.parameters()),
            sum(p.numel() for p in base_ag.student.parameters()),
        )
        ud_ag.eval(); base_ag.eval()
        with torch.no_grad():
            o_ud = ud_ag.teacher.forward_upper(u_obs)
            o_bs = base_ag.teacher.forward_upper(u_obs)
            self.assertLess(float((o_ud["logits"] - o_bs["logits"]).abs().max()), 1e-6)
            self.assertLess(float((o_ud["value"] - o_bs["value"]).abs().max()), 1e-6)

    def test_student_value_mean_weight_distillation_cpu(self):
        cfg = TrainConfig(
            ascension=20,
            num_envs=4,
            horizon=16,
            num_threads=2,
            base_seed=99,
            global_batch_size=32,
            microbatch_size=16,
            student_value_teacher_mix=0.85,
            student_value_mean_weight=25.0,
            use_bf16=False,
            model=_tiny_model_cfg(),
            search=SearchConfig(search_start_round=99),
        )
        device = torch.device("cpu")
        agent = AgentV2(cfg.model).to(device)
        adam, muon = build_optimizers(agent, cfg)
        env = C.VecStsEnv(cfg.num_envs, ascension=20, base_seed=99, num_threads=2)
        mcts = C.BatchedMctsEngine(C.MctsConfig())
        pb = RoomPrefixBank(cfg.num_envs, device)
        batch = collect_rollout(env, mcts, agent, pb, cfg, 1, np.random.default_rng(1), device)
        res = update_agent(agent, adam, muon, batch, cfg, 1, LocalExchange(), np.random.default_rng(2), device)
        self.assertTrue(np.isfinite(res["student_value_loss"]))
        self.assertTrue(np.isfinite(res["student_value_mae_vs_teacher"]))

    def test_upper_slot_invariant_permutation_equivariance(self):
        """CARD_SELECT, RewardCard, BossRelic, and Shop slots must be strictly permutation-equivariant
        when upper_slot_invariant=True, while semantically distinct actions stay distinct and
        state_dict stays 100% checkpoint-compatible.
        """
        torch.manual_seed(42)
        env = C.VecStsEnv(1, ascension=20, base_seed=42, num_threads=1)
        u_base = env.encode_upper_batch(np.array([0], dtype=np.int32))

        leg_cfg = _tiny_model_cfg()
        leg_cfg.upper_slot_invariant = False
        inv_cfg = _tiny_model_cfg()
        inv_cfg.upper_slot_invariant = True

        leg_ag = AgentV2(leg_cfg).eval()
        inv_ag = AgentV2(inv_cfg).eval()
        # Zero state_dict diff -> strict=True load succeeds both ways!
        inv_ag.load_state_dict(leg_ag.state_dict(), strict=True)
        leg_ag.load_state_dict(inv_ag.state_dict(), strict=True)

        def _make_obs(kind_id: int, aid_base: int, items: list[tuple[int, float, float]], extra_info: bool = False):
            obs = {k: np.array(v, copy=True) for k, v in u_base.items()}
            cap = max(16, len(items) + 2)
            obs["obj_kind"] = np.zeros((1, cap), dtype=obs["obj_kind"].dtype)
            obs["obj_ent1"] = np.zeros((1, cap), dtype=obs["obj_ent1"].dtype)
            obs["obj_ent2"] = np.zeros((1, cap), dtype=obs["obj_ent2"].dtype)
            obs["obj_flt"] = np.zeros((1, cap, obs["obj_flt"].shape[-1]), dtype=obs["obj_flt"].dtype)
            obs["legal_action_id"] = np.zeros((1, cap), dtype=obs["legal_action_id"].dtype)
            obs["legal_obj_idx"] = np.zeros((1, cap), dtype=obs["legal_obj_idx"].dtype)
            no = 0
            if extra_info:
                # Informational already-selected card object (no legal action)
                obs["obj_kind"][0, no] = kind_id
                obs["obj_ent1"][0, no] = 10
                obs["obj_flt"][0, no, 7] = 1.0
                no += 1
            for i, (ent1, f0, f1) in enumerate(items):
                obs["obj_kind"][0, no] = kind_id
                obs["obj_ent1"][0, no] = ent1
                obs["obj_flt"][0, no, 0] = f0
                obs["obj_flt"][0, no, 1] = f1
                obs["legal_action_id"][0, i] = aid_base + i
                obs["legal_obj_idx"][0, i] = no
                no += 1
            obs["n_obj"][0] = no
            obs["n_legal"][0] = len(items)
            return {k: torch.from_numpy(v) for k, v in obs.items()}

        rng = np.random.default_rng(12345)
        # 1. CARD_SELECT: 5 identical Strikes + 4 identical Defends + Bash + upgraded Corruption
        cs_items = (
            [(1, 0.0, 0.0)] * 5
            + [(2, 0.0, 0.0)] * 4
            + [(3, 0.0, 0.0), (50, 0.0, 0.2)]
        )
        with torch.no_grad():
            orig_t = _make_obs(16, C.UPPER_GRID_PICK, cs_items, extra_info=True)
            out_leg = leg_ag.teacher.forward_upper(orig_t)
            out_inv = inv_ag.teacher.forward_upper(orig_t)

            # Legacy model breaks symmetry on identical Strikes; invariant model gives identical logits!
            leg_strikes = out_leg["logits"][0, :5]
            inv_strikes = out_inv["logits"][0, :5]
            inv_defends = out_inv["logits"][0, 5:9]
            self.assertGreater(float(leg_strikes.max() - leg_strikes.min()), 1e-3)
            self.assertLess(float(inv_strikes.max() - inv_strikes.min()), 1e-5)
            self.assertLess(float(inv_defends.max() - inv_defends.min()), 1e-5)

            # 5 random permutations of CARD_SELECT candidates -> exact equivariance + invariant value
            for _ in range(5):
                perm = rng.permutation(len(cs_items))
                perm_items = [cs_items[i] for i in perm]
                out_p = inv_ag.teacher.forward_upper(_make_obs(16, C.UPPER_GRID_PICK, perm_items, extra_info=True))
                expected_logits = out_inv["logits"][0, perm]
                self.assertLess(float((out_p["logits"][0, : len(cs_items)] - expected_logits).abs().max()), 1e-5)
                self.assertLess(float((out_p["value"] - out_inv["value"]).abs().max()), 1e-5)

            # 2. RewardCard (17..21), BossRelic (46..48), ShopCard (49..55), ShopRelic (56..58), ShopPotion (59..61)
            for kind_id, aid_base, items in (
                (5, 17, [(12, 0.0, 0.0), (45, 0.0, 0.2), (88, 0.0, 0.0)]),
                (11, 46, [(5, 0.0, 0.0), (19, 0.0, 0.0), (42, 0.0, 0.0)]),
                (12, 49, [(11, 0.15, 0.0), (27, 0.30, 0.2), (61, 0.22, 0.0), (93, 0.40, 0.0)]),
                (13, 56, [(7, 0.31, 0.0), (24, 0.50, 0.0), (38, 0.42, 0.0)]),
                (14, 59, [(3, 0.10, 0.0), (14, 0.15, 0.0), (22, 0.20, 0.0)]),
            ):
                o0 = inv_ag.teacher.forward_upper(_make_obs(kind_id, aid_base, items))
                perm = rng.permutation(len(items))
                op = inv_ag.teacher.forward_upper(_make_obs(kind_id, aid_base, [items[i] for i in perm]))
                self.assertLess(float((op["logits"][0, : len(items)] - o0["logits"][0, perm]).abs().max()), 1e-5)
                self.assertLess(float((op["value"] - o0["value"]).abs().max()), 1e-5)

            # 3. Semantically distinct ranges (Map col 0..6, Campfire 24..29, Event 30..39) MUST NOT collapse!
            for kind_id, aid_base in ((1, 0), (7, 24), (8, 30), (9, 40)):
                dup = [(1, 0.0, 0.0), (1, 0.0, 0.0)]
                o_dist = inv_ag.teacher.forward_upper(_make_obs(kind_id, aid_base, dup))
                self.assertGreater(float((o_dist["logits"][0, 0] - o_dist["logits"][0, 1]).abs()), 1e-3)

    def test_evaluate_checkpoint_upper_lookahead(self) -> None:
        from dataclasses import asdict

        cfg = TrainConfig(model=_tiny_model_cfg(), use_bf16=False)
        ag = AgentV2(cfg.model)
        with tempfile.TemporaryDirectory() as td:
            ckpt_p = Path(td) / "tiny.pt"
            torch.save({"round": 1, "agent": ag.state_dict(), "config": asdict(cfg)}, ckpt_p)
            res = evaluate_checkpoint(
                ckpt_p, games=2, slots=2, seed=4242, mode="no-search",
                upper_lookahead=True, upper_lookahead_blend=0.5,
                num_threads=2, device_str="cpu",
            )
            self.assertEqual(res["games"], 2)
            self.assertTrue(res["upper_lookahead"])
            self.assertGreater(res["upper_lookahead_calls"], 0)

    def test_bind_map_action_dag_zero_init_identity_and_warm_attach(self) -> None:
        from sts2.v2.train import _load_adam_state_preserving_existing

        torch.manual_seed(111)
        base_mcfg = _tiny_model_cfg()
        bind_mcfg = _tiny_model_cfg()
        bind_mcfg.bind_map_action_dag = True

        base_ag = AgentV2(base_mcfg)
        bind_ag = AgentV2(bind_mcfg)
        incompat = bind_ag.load_state_dict(base_ag.state_dict(), strict=False)
        self.assertEqual(incompat.unexpected_keys, [])
        self.assertTrue(incompat.missing_keys and all("map_act_" in k for k in incompat.missing_keys))

        # Capture a real MAP_SCREEN observation (Floor 0 starting columns)
        env = C.VecStsEnv(2, ascension=20, base_seed=9101, num_threads=2)
        env.reset_slot(0, 9101)
        env.reset_slot(1, 9102)
        # Step past Neow to reach Row-0 MAP_SCREEN
        for _ in range(4):
            ph, _, _, _, _ = env.get_phases_and_versions()
            u_obs = env.encode_upper_batch(np.array([0, 1], dtype=np.int32))
            if int(u_obs["obj_kind"][0, int(u_obs["legal_obj_idx"][0, 0])]) == 1:
                break
            acts = np.array([int(u_obs["legal_action_id"][i, 0]) for i in range(2)], dtype=np.int32)
            env.step_all(acts, False)
        u_obs = env.encode_upper_batch(np.array([0, 1], dtype=np.int32))
        self.assertEqual(int(u_obs["obj_kind"][0, int(u_obs["legal_obj_idx"][0, 0])]), 1)
        u_t = _to_device_dict(u_obs, torch.device("cpu"))

        # 1. Exact zero-init identity before training
        with torch.no_grad():
            o_base = base_ag.teacher.forward_upper(u_t)
            o_bind = bind_ag.teacher.forward_upper(u_t)
            self.assertLess(float((o_base["logits"] - o_bind["logits"]).abs().max()), 1e-6)
            self.assertLess(float((o_base["value"] - o_bind["value"]).abs().max()), 1e-6)

        # 2. Warm-attach preserves 100% Muon + 100% existing AdamW optimizer states
        cfg_base = TrainConfig(model=base_mcfg, use_bf16=False)
        cfg_bind = TrainConfig(model=bind_mcfg, use_bf16=False)
        adam_b, muon_b = build_optimizers(base_ag, cfg_base)
        # Take one dummy step so optimizer states are populated
        loss = base_ag.teacher.forward_upper(u_t)["logits"].sum()
        loss.backward()
        adam_b.step()
        muon_b.step()
        adam_n, muon_n = build_optimizers(bind_ag, cfg_bind)
        muon_n.load_state_dict(muon_b.state_dict())
        n_copied = _load_adam_state_preserving_existing(adam_n, adam_b.state_dict(), torch.device("cpu"))
        self.assertGreater(n_copied, 0)

        # 3. Direct gradient flows into map_act_proj on MAP_SCREEN
        bind_ag.zero_grad()
        out_g = bind_ag.teacher.forward_upper(u_t)
        out_g["logits"][0, 0].backward()
        self.assertIsNotNone(bind_ag.teacher.map_act_proj.weight.grad)
        self.assertGreater(float(bind_ag.teacher.map_act_proj.weight.grad.abs().sum()), 0.0)

    def test_bind_card_select_task_zero_init_equivariance_and_warm_attach(self) -> None:
        from sts2.v2.train import _load_adam_state_preserving_existing

        torch.manual_seed(222)
        base_mcfg = _tiny_model_cfg()
        base_mcfg.upper_slot_invariant = True
        bind_mcfg = _tiny_model_cfg()
        bind_mcfg.upper_slot_invariant = True
        bind_mcfg.bind_card_select_task = True

        base_ag = AgentV2(base_mcfg)
        bind_ag = AgentV2(bind_mcfg)
        incompat = bind_ag.load_state_dict(base_ag.state_dict(), strict=False)
        self.assertEqual(incompat.unexpected_keys, [])
        self.assertEqual(incompat.missing_keys, ["teacher.card_sel_task_emb.weight"])

        env = C.VecStsEnv(1, ascension=20, base_seed=9201, num_threads=1)
        env.reset_slot(0, 9201)
        u_base = env.encode_upper_batch(np.array([0], dtype=np.int32))

        def _make_cs_obs(seltype: int, items: list[tuple[int, float]]) -> dict[str, torch.Tensor]:
            obs = {k: np.array(v, copy=True) for k, v in u_base.items()}
            obs["run_int"][0, 6] = seltype
            cap = max(8, len(items))
            obs["obj_kind"] = np.zeros((1, cap), dtype=obs["obj_kind"].dtype)
            obs["obj_ent1"] = np.zeros((1, cap), dtype=obs["obj_ent1"].dtype)
            obs["obj_ent2"] = np.zeros((1, cap), dtype=obs["obj_ent2"].dtype)
            obs["obj_flt"] = np.zeros((1, cap, obs["obj_flt"].shape[-1]), dtype=obs["obj_flt"].dtype)
            obs["legal_action_id"] = np.zeros((1, cap), dtype=obs["legal_action_id"].dtype)
            obs["legal_obj_idx"] = np.zeros((1, cap), dtype=obs["legal_obj_idx"].dtype)
            for i, (cid, upg) in enumerate(items):
                obs["obj_kind"][0, i] = 16
                obs["obj_ent1"][0, i] = cid
                obs["obj_flt"][0, i, 1] = upg
                obs["legal_action_id"][0, i] = C.UPPER_GRID_PICK + i
                obs["legal_obj_idx"][0, i] = i
            obs["n_obj"][0] = len(items)
            obs["n_legal"][0] = len(items)
            return {k: torch.from_numpy(v) for k, v in obs.items()}

        items = [(1, 0.0), (2, 0.0), (50, 0.2), (1, 0.0)]
        obs_rm = _make_cs_obs(4, items)  # REMOVE
        obs_up = _make_cs_obs(2, items)  # UPGRADE

        # 1. Exact zero-init identity before training
        with torch.no_grad():
            ob = base_ag.teacher.forward_upper(obs_rm)
            on = bind_ag.teacher.forward_upper(obs_rm)
            self.assertLess(float((ob["logits"] - on["logits"]).abs().max()), 1e-6)
            self.assertLess(float((ob["value"] - on["value"]).abs().max()), 1e-6)

        # 2. Warm-attach preserves 100% Muon + 100% existing AdamW optimizer states
        cfg_base = TrainConfig(model=base_mcfg, use_bf16=False)
        cfg_bind = TrainConfig(model=bind_mcfg, use_bf16=False)
        adam_b, muon_b = build_optimizers(base_ag, cfg_base)
        base_ag.teacher.forward_upper(obs_rm)["logits"].sum().backward()
        adam_b.step()
        muon_b.step()
        adam_n, muon_n = build_optimizers(bind_ag, cfg_bind)
        muon_n.load_state_dict(muon_b.state_dict())
        n_copied = _load_adam_state_preserving_existing(adam_n, adam_b.state_dict(), torch.device("cpu"))
        self.assertGreater(n_copied, 0)

        # 3. Direct gradient flows into card_sel_task_emb[4] (and NOT into unused indices)
        bind_ag.zero_grad()
        bind_ag.teacher.forward_upper(obs_rm)["logits"][0, 0].backward()
        g = bind_ag.teacher.card_sel_task_emb.weight.grad
        self.assertIsNotNone(g)
        self.assertGreater(float(g[4].abs().sum()), 0.0)
        self.assertEqual(float(g[2].abs().sum()), 0.0)

        # 4. Non-zero task embedding strictly preserves permutation equivariance while separating subtasks
        with torch.no_grad():
            o_rm_zero = bind_ag.teacher.forward_upper(obs_rm)
            bind_ag.teacher.card_sel_task_emb.weight.normal_(0.0, 0.5)
            o_rm = bind_ag.teacher.forward_upper(obs_rm)
            o_up = bind_ag.teacher.forward_upper(obs_up)
            self.assertGreater(float((o_rm["logits"] - o_rm_zero["logits"]).abs().max()), 1e-3)
            self.assertGreater(float((o_rm["logits"] - o_up["logits"]).abs().max()), 1e-3)
            perm = [2, 3, 0, 1]
            o_perm = bind_ag.teacher.forward_upper(_make_cs_obs(4, [items[i] for i in perm]))
            self.assertLess(float((o_perm["logits"][0, :4] - o_rm["logits"][0, perm]).abs().max()), 1e-5)
            self.assertLess(float((o_perm["value"] - o_rm["value"]).abs().max()), 1e-5)

    def test_deterministic_rollout_budget_thresholds_and_probes(self) -> None:
        torch.manual_seed(333)
        mcfg = _tiny_model_cfg()
        scfg = SearchConfig(
            search_start_round=1,
            adaptive_start_round=1,
            adaptive_probe_prob=0.25,
            deterministic_rollout_budget=True,
            adaptive_t1=0.35,
            adaptive_t2=0.43,
            normal_worlds=2,
            normal_sims=4,
            boss_worlds=2,
            boss_sims=4,
            vl_batch=2,
        )
        cfg = TrainConfig(
            num_envs=4,
            horizon=24,
            num_threads=2,
            global_batch_size=32,
            microbatch_size=16,
            use_bf16=False,
            model=mcfg,
            search=scfg,
        )
        agent = AgentV2(mcfg)
        # Force budget_head bias so P(search)=1-P(T0) is cleanly ~0.95 (>= 0.43 -> Tier 2!)
        with torch.no_grad():
            for p in agent.teacher.budget_head.parameters():
                p.zero_()
            agent.teacher.budget_head[-1].bias[:] = torch.tensor([-3.0, 0.0, 2.0])
        env = C.VecStsEnv(cfg.num_envs, ascension=20, base_seed=777, num_threads=2)
        mcts = C.BatchedMctsEngine()
        prefix_bank = RoomPrefixBank(cfg.num_envs, torch.device("cpu"))
        batch = collect_rollout(
            env, mcts, agent, prefix_bank, cfg,
            round_idx=2, device=torch.device("cpu"),
            rng=np.random.default_rng(77),
        )
        tc = batch.stats["budget_tier_counts"]
        # With P(search) ≈ 0.99 >> 0.43, deterministic mode must assign 100% of roots to Tier 2 (0 in T0/T1)!
        self.assertGreater(tc[2], 0)
        self.assertEqual(tc[0], 0)
        self.assertEqual(tc[1], 0)
        self.assertGreaterEqual(batch.stats["voi_samples"], 0)

    def test_publish_inventory_archives_act4_and_wins_without_duplicates(self) -> None:
        import json
        import tempfile
        from pathlib import Path
        from sts2.v2.train import _publish_inventory

        class _FakeEnv:
            ascension = 20
            num_envs = 3
            def __init__(self, rows, notable=None):
                self._rows = rows
                self._notable = list(notable or [])
            def inventory_rows(self):
                return self._rows
            def drain_notable_inventories(self):
                out, self._notable = self._notable, []
                return out

        win_row = {
            "slot": 0, "seed": "79689741", "act": 4, "floor": 56, "hp": 21, "max_hp": 92,
            "gold": 120, "actions": 616, "terminal": True, "phase": "game_over",
            "source": "last_completed", "result": "won", "finished_at": 1001.5,
            "deck": [["Perfected Strike", 1]], "relics": ["Burning Blood"],
            "action_history": [40, 0, 17, 63],
        }
        overwritten_win = {
            "slot": 2, "seed": "2079689847", "act": 4, "floor": 56, "hp": 14, "max_hp": 94,
            "gold": 88, "actions": 765, "terminal": True, "phase": "game_over",
            "source": "last_completed", "result": "won", "finished_at": 1001.8,
            "deck": [["Perfected Strike", 1]], "relics": ["Runic Dome"],
            "action_history": [41, 2, 10, 0],
        }
        a4_loss = {
            "slot": 1, "seed": "20271228", "act": 4, "floor": 56, "hp": 0, "max_hp": 80,
            "gold": 50, "actions": 580, "terminal": True, "phase": "game_over",
            "source": "last_completed", "result": "lost", "finished_at": 1002.0,
            "deck": [["Strike_R", 0]], "relics": ["Burning Blood"],
        }
        a2_loss = {
            "slot": 2, "seed": "12345", "act": 2, "floor": 33, "hp": 0, "max_hp": 80,
            "gold": 10, "actions": 250, "terminal": True, "phase": "game_over",
            "source": "last_completed", "result": "lost", "finished_at": 1003.0,
            "deck": [["Strike_R", 0]], "relics": ["Burning Blood"],
        }
        with tempfile.TemporaryDirectory() as td:
            rdir = Path(td)
            # Round 10: win + a4_loss + a2_loss, plus overwritten_win preserved via drain_notable_inventories!
            _publish_inventory(_FakeEnv([win_row, a4_loss, a2_loss], notable=[overwritten_win, win_row]), rdir, "run1", 0, 10, "sha10")
            # Rounds 11..14: win_row lingers as last_completed; round-10.json gets rotated out!
            for r in range(11, 15):
                _publish_inventory(_FakeEnv([win_row, a2_loss]), rdir, "run1", 0, r, f"sha{r}")
            inv_dir = rdir / "inventories"
            self.assertFalse((inv_dir / "round-10.json").exists())
            self.assertTrue((inv_dir / "round-14.json").exists())
            lines = (inv_dir / "act4_archive.jsonl").read_text(encoding="utf8").splitlines()
            self.assertEqual(len(lines), 3)
            recs = [json.loads(x) for x in lines]
            self.assertEqual([r["seed"] for r in recs], ["2079689847", "79689741", "20271228"])
            self.assertEqual([r["result"] for r in recs], ["won", "won", "lost"])
            self.assertEqual(recs[0]["action_history"], [41, 2, 10, 0])
            self.assertEqual(recs[1]["action_history"], [40, 0, 17, 63])
            self.assertEqual([r["round"] for r in recs], [10, 10, 10])

    def test_student_exit_independent_norm_scales_gradient_by_exit_count(self) -> None:
        torch.manual_seed(123)
        mcfg = _tiny_model_cfg()
        scfg = SearchConfig(search_start_round=999, adaptive_start_round=999)
        cfg_base = TrainConfig(
            ascension=0,
            num_envs=8,
            horizon=48,
            num_threads=1,
            global_batch_size=384,
            microbatch_size=64,
            ppo_epochs=1,
            use_bf16=False,
            student_value_weight=1.0,
            student_exit_independent_norm=False,
            student_exit_value_weight=0.5,
            model=mcfg,
            search=scfg,
        )
        device = torch.device("cpu")
        env = C.VecStsEnv(cfg_base.num_envs, ascension=0, base_seed=7777, num_threads=1)
        mcts = C.BatchedMctsEngine(C.MctsConfig())
        prefix_bank = RoomPrefixBank(cfg_base.num_envs, device)
        agent0 = AgentV2(mcfg).to(device)
        batch = collect_rollout(
            env, mcts, agent0, prefix_bank, cfg_base, round_idx=0, device=device, rng=np.random.default_rng(7)
        )
        n_exit = sum(len(r["slots"]) for r in batch.exit_records)
        n_total = cfg_base.num_envs * cfg_base.horizon
        self.assertGreater(n_exit, 0, "Rollout must contain exit anchors to test exit gradient scaling")
        self.assertLess(n_exit, n_total)

        class _SnapExchange(LocalExchange):
            def __init__(self):
                super().__init__()
                self.exit_grad: torch.Tensor | None = None
                self.teacher_v_grad: torch.Tensor | None = None

            def gradients(self, ag: AgentV2) -> None:
                self.exit_grad = torch.cat(
                    [p.grad.detach().clone().flatten() for p in ag.student.exit_value_head.parameters() if p.grad is not None]
                )
                self.teacher_v_grad = torch.cat(
                    [p.grad.detach().clone().flatten() for p in ag.teacher.value_head.parameters() if p.grad is not None]
                )

        # Legacy (/ denom)
        a_leg = AgentV2(mcfg).to(device)
        a_leg.load_state_dict(agent0.state_dict())
        adam_l, muon_l = build_optimizers(a_leg, cfg_base)
        ex_leg = _SnapExchange()
        update_agent(a_leg, adam_l, muon_l, batch, cfg_base, 0, ex_leg, np.random.default_rng(11), device)

        # Independent exit norm (/ len(g_exit), weighted by student_exit_value_weight=0.5)
        cfg_ind = TrainConfig(
            ascension=0,
            num_envs=8,
            horizon=48,
            num_threads=1,
            global_batch_size=384,
            microbatch_size=64,
            ppo_epochs=1,
            use_bf16=False,
            student_value_weight=1.0,
            student_exit_independent_norm=True,
            student_exit_value_weight=0.5,
            model=mcfg,
            search=scfg,
        )
        a_ind = AgentV2(mcfg).to(device)
        a_ind.load_state_dict(agent0.state_dict())
        adam_i, muon_i = build_optimizers(a_ind, cfg_ind)
        ex_ind = _SnapExchange()
        update_agent(a_ind, adam_i, muon_i, batch, cfg_ind, 0, ex_ind, np.random.default_rng(11), device)

        assert ex_leg.exit_grad is not None and ex_ind.exit_grad is not None
        assert ex_leg.teacher_v_grad is not None and ex_ind.teacher_v_grad is not None
        expected_scale = (cfg_ind.student_exit_value_weight / cfg_base.student_value_weight) * (n_total / n_exit)
        torch.testing.assert_close(ex_ind.exit_grad, ex_leg.exit_grad * expected_scale, rtol=1e-4, atol=1e-6)
        torch.testing.assert_close(ex_ind.teacher_v_grad, ex_leg.teacher_v_grad, rtol=1e-5, atol=1e-6)

        # Only rank zero saw exit anchors. Its contribution after ring averaging
        # must equal the single-rank gradient over exactly those same anchors.
        class SparseExitExchange(_SnapExchange):
            world_size = 4
            def scalars(self, values):
                if "0" in values:
                    return {k: n / self.world_size for k, n in values.items()}
                return super().scalars(values)

        cfg_ring = replace(cfg_ind, global_batch_size=cfg_ind.global_batch_size * 4)
        ring_agent = AgentV2(mcfg)
        ring_agent.load_state_dict(agent0.state_dict())
        adam_r, muon_r = build_optimizers(ring_agent, cfg_ring)
        ring = SparseExitExchange()
        update_agent(ring_agent, adam_r, muon_r, batch, cfg_ring, 0, ring, np.random.default_rng(11), device)
        torch.testing.assert_close(ring.exit_grad / ring.world_size, ex_ind.exit_grad)

    def test_clean_arch_init_scale_no_decay_and_rollout(self) -> None:
        torch.manual_seed(42)
        base_mcfg = ModelConfig(d_model=128, n_layers=2, n_heads=4, ffn_dim=256, student_d=64, student_layers=2, student_heads=2, student_ffn=128)
        clean_mcfg = ModelConfig(
            d_model=128, n_layers=2, n_heads=4, ffn_dim=256,
            student_d=64, student_layers=2, student_heads=2, student_ffn=128,
            upper_slot_invariant=True, bind_map_action_dag=True, bind_card_select_task=True,
            clean_arch_init=True,
        )
        a_base = AgentV2(base_mcfg)
        a_clean = AgentV2(clean_mcfg)

        # 1) Small-variance embeddings: ||role_emb|| and ||card_emb|| are O(0.2-0.3), not sqrt(d)~11.3
        self.assertGreater(float(a_base.teacher.role_emb.weight.detach().norm(dim=-1).mean().item()), 8.0)
        self.assertLess(float(a_clean.teacher.role_emb.weight.detach().norm(dim=-1).mean().item()), 0.5)
        self.assertLess(float(a_clean.teacher.card_emb.weight.detach().norm(dim=-1).mean().item()), 0.5)

        # 2) Deck upgrade signal ratio: flipping upgraded 0->1 (flt[0]=0.2) must be >= 10x stronger than legacy!
        def _deck_upg_ratio(teacher) -> float:
            cid = torch.tensor([[10]])
            f0 = torch.zeros(1, 1, C.DECK_FLT_DIM)
            f1 = f0.clone()
            f1[0, 0, 0] = 0.2
            with torch.no_grad():
                ce = teacher.card_emb(cid)
                t0 = teacher.deck_proj(torch.cat([ce, f0], dim=-1)) + teacher.role_emb.weight[2]
                t1 = teacher.deck_proj(torch.cat([ce, f1], dim=-1)) + teacher.role_emb.weight[2]
                return float((t1 - t0).norm().item() / t0.norm().item())

        r_base = _deck_upg_ratio(a_base.teacher)
        r_clean = _deck_upg_ratio(a_clean.teacher)
        self.assertLess(r_base, 0.02)
        self.assertGreater(r_clean, 0.30)

        # 3) Campfire REST heal24 signal ratio vs upper_act_id_emb must jump >= 8x!
        def _rest_heal_ratio(teacher) -> float:
            k_e = teacher.upper_kind_emb(torch.tensor([7]))
            m_e = teacher.upper_obj_ent2_misc(torch.tensor([0]))
            fdim = C.UPPER_OBJ_FLT_DIM + (1 if teacher.clean_arch_init else 0)
            f0 = torch.zeros(1, fdim)
            f1 = f0.clone()
            f1[0, 0] = 0.24
            with torch.no_grad():
                d = (teacher.upper_obj_base(torch.cat([k_e, m_e, f1], dim=-1)) - teacher.upper_obj_base(torch.cat([k_e, m_e, f0], dim=-1))).norm().item()
                aid_n = teacher.upper_act_id_emb.weight[24].norm().item()
                return float(d / aid_n)

        h_base = _rest_heal_ratio(a_base.teacher)
        h_clean = _rest_heal_ratio(a_clean.teacher)
        self.assertLess(h_base, 0.03)
        self.assertGreater(h_clean, h_base * 8.0)

        # 4) Optimizer no_decay grouping: embeddings, norms, biases, value_token have weight_decay=0.0
        cfg_clean = TrainConfig(
            ascension=0, num_envs=4, horizon=32, num_threads=1,
            global_batch_size=128, microbatch_size=32, ppo_epochs=1, use_bf16=False,
            student_exit_independent_norm=True,
            model=clean_mcfg, search=SearchConfig(search_start_round=999, adaptive_start_round=999),
        )
        adam, muon = build_optimizers(a_clean, cfg_clean)
        self.assertEqual(len(adam.param_groups), 4)
        no_decay_ptrs = {id(p) for g in adam.param_groups if g["weight_decay"] == 0.0 for p in g["params"]}
        self.assertIn(id(a_clean.teacher.card_emb.weight), no_decay_ptrs)
        self.assertIn(id(a_clean.teacher.relic_emb.weight), no_decay_ptrs)
        self.assertIn(id(a_clean.teacher.neow_bonus_emb.weight), no_decay_ptrs)
        self.assertIn(id(a_clean.teacher.select_zone_emb.weight), no_decay_ptrs)
        self.assertIn(id(a_clean.teacher.role_emb.weight), no_decay_ptrs)
        self.assertIn(id(a_clean.teacher.value_token), no_decay_ptrs)
        self.assertIn(id(a_clean.teacher.final_norm.weight), no_decay_ptrs)
        self.assertIn(id(a_clean.student.card_emb.weight), no_decay_ptrs)
        self.assertIn(id(a_clean.student.select_zone_emb.weight), no_decay_ptrs)
        decay_ptrs = {id(p) for g in adam.param_groups if g["weight_decay"] > 0.0 for p in g["params"]}
        self.assertIn(id(a_clean.teacher.deck_proj.emb_proj.weight), decay_ptrs)
        self.assertIn(id(a_clean.teacher.deck_proj.flt_proj.weight), decay_ptrs)

        # 5) End-to-end 1-round rollout + PPO update runs cleanly with finite losses
        device = torch.device("cpu")
        env = C.VecStsEnv(4, ascension=0, base_seed=2026, num_threads=1)
        mcts = C.BatchedMctsEngine(C.MctsConfig())
        pb = RoomPrefixBank(4, device)
        batch = collect_rollout(env, mcts, a_clean, pb, cfg_clean, round_idx=0, device=device, rng=np.random.default_rng(5))
        metrics = update_agent(a_clean, adam, muon, batch, cfg_clean, 0, LocalExchange(), np.random.default_rng(6), device)
        self.assertTrue(np.isfinite(metrics["policy_loss"]))
        self.assertTrue(np.isfinite(metrics["value_loss"]))

    def test_clean_arch_audit_fixes_events_neow_upg_player_pot(self) -> None:
        torch.manual_seed(77)
        mcfg = ModelConfig(
            d_model=128, n_layers=2, n_heads=4, ffn_dim=256,
            student_d=64, student_layers=4, student_heads=4, student_ffn=128,
            upper_slot_invariant=True, bind_map_action_dag=True, bind_card_select_task=True,
            clean_arch_init=True,
        )
        ag = AgentV2(mcfg)
        t, s = ag.teacher, ag.student

        def _uobs(kind: int, e1: int, e2: int, flt_vals: dict[int, float] | None = None) -> dict[str, torch.Tensor]:
            flt = torch.zeros(1, 1, C.UPPER_OBJ_FLT_DIM)
            for k, v in (flt_vals or {}).items():
                flt[0, 0, k] = v
            return {
                "obj_kind": torch.tensor([[kind]], dtype=torch.long),
                "obj_ent1": torch.tensor([[e1]], dtype=torch.long),
                "obj_ent2": torch.tensor([[e2]], dtype=torch.long),
                "obj_flt": flt,
                "n_obj": torch.tensor([1], dtype=torch.long),
                "run_int": torch.zeros(1, C.RUN_INT_DIM, dtype=torch.long),
            }

        # 1) Event::FALLING / NLOTH ent2 > 63 MUST stay distinct (no clamp(0, 63) collapse!)
        with torch.no_grad():
            o_card_a, _ = t._build_upper_objects(_uobs(8, 12, 120, {3: 1.0}))
            o_card_b, _ = t._build_upper_objects(_uobs(8, 12, 260, {3: 1.0}))
            self.assertGreater(float((o_card_a - o_card_b).norm().item()), 0.05)

            o_rel_a, _ = t._build_upper_objects(_uobs(8, 25, 100, {3: 2.0}))
            o_rel_b, _ = t._build_upper_objects(_uobs(8, 25, 170, {3: 2.0}))
            self.assertGreater(float((o_rel_a - o_rel_b).norm().item()), 0.05)

            # 2) CardReward upgraded (flt[1]=0.2) gets explicit is_upgraded SNR (>0.25 of token norm)
            o_r0, _ = t._build_upper_objects(_uobs(5, 80, 0, {1: 0.0}))
            o_r1, _ = t._build_upper_objects(_uobs(5, 80, 0, {1: 0.2}))
            self.assertGreater(float((o_r1 - o_r0).norm().item() / o_r0.norm().item()), 0.25)

        # 3) NEOW (kind==9) must actively route gradients into neow_bonus_emb AND neow_drawback_emb!
        ag.zero_grad()
        o_neow, _ = t._build_upper_objects(_uobs(9, 5, 3))
        o_neow.pow(2).sum().backward()
        self.assertIsNotNone(t.neow_bonus_emb.weight.grad)
        self.assertGreater(float(t.neow_bonus_emb.weight.grad[5].abs().sum().item()), 0.0)
        self.assertIsNotNone(t.neow_drawback_emb.weight.grad)
        self.assertGreater(float(t.neow_drawback_emb.weight.grad[3].abs().sum().item()), 0.0)

        # 4) Combat select_task & select_zone SNR in BOTH Teacher and 4-layer SearchNet!
        with torch.no_grad():
            pf = torch.zeros(1, C.PLAYER_FLT_DIM)
            pt = torch.zeros(1, 3)
            for mod, t_emb, z_emb, proj in [
                (t, t.select_task_emb, t.select_zone_emb, t.player_proj),
                (s, s.select_task_emb, s.select_zone_emb, s.player_proj),
            ]:
                p0 = proj(torch.cat([t_emb(torch.tensor([0])), z_emb(torch.tensor([0])), pf, pt], dim=-1))
                p_task = proj(torch.cat([t_emb(torch.tensor([3])), z_emb(torch.tensor([0])), pf, pt], dim=-1))
                p_zone = proj(torch.cat([t_emb(torch.tensor([0])), z_emb(torch.tensor([2])), pf, pt], dim=-1))
                self.assertGreater(float((p_task - p0).norm().item() / p0.norm().clamp_min(1e-6).item()), 0.15)
                self.assertGreater(float((p_zone - p0).norm().item() / p0.norm().clamp_min(1e-6).item()), 0.15)

            # 5) SearchNet pot_act_enc potion_emb SNR must NOT be drowned by unit-RMS p_out!
            p_out = torch.randn(1, 1, mcfg.student_d)
            f_pot1 = s.pot_act_enc(torch.cat([s.potion_emb(torch.tensor([[2]])), p_out], dim=-1))
            f_pot2 = s.pot_act_enc(torch.cat([s.potion_emb(torch.tensor([[10]])), p_out], dim=-1))
            self.assertGreater(float((f_pot2 - f_pot1).norm().item() / f_pot1.norm().item()), 0.25)

    def test_mcts_two_group_overlap_exact_equivalence(self) -> None:
        from sts2.v2.rollout import run_batched_mcts

        torch.manual_seed(314)
        mcfg = _tiny_model_cfg()
        scfg = SearchConfig(vl_batch=4, search_start_round=0)
        cfg = TrainConfig(num_envs=16, horizon=16, num_threads=2, use_bf16=False, model=mcfg, search=scfg)
        device = torch.device("cpu")
        agent = AgentV2(mcfg).to(device).eval()

        env = C.VecStsEnv(16, ascension=20, base_seed=202612, num_threads=2)
        rng = np.random.default_rng(9)
        for _ in range(20):
            ph, _, _, _, _ = env.get_phases_and_versions()
            acts = np.zeros(16, dtype=np.int32)
            for p, fn in ((C.PHASE_UPPER, env.encode_upper_batch), (C.PHASE_COMBAT, env.encode_combat_batch)):
                ids = np.where(ph == p)[0].astype(np.int32)
                if len(ids):
                    ob = fn(ids)
                    for k, sid in enumerate(ids):
                        acts[sid] = int(ob["legal_action_id"][k, rng.integers(0, max(1, int(ob["n_legal"][k])))])
            env.step_all(acts, True)

        ph, ver, _, _, _ = env.get_phases_and_versions()
        cids = np.where(ph == C.PHASE_COMBAT)[0].astype(np.int32)
        self.assertGreaterEqual(len(cids), 4)
        pb = RoomPrefixBank(16, device)
        pb.sync_slots(env, agent, cids, ver, False)
        cb_obs = env.encode_combat_batch(cids)
        cb_t = {k: torch.from_numpy(v) for k, v in cb_obs.items()}
        with torch.no_grad():
            prior_out = agent.teacher.forward_combat_prior(pb.gather_teacher(cids), cb_t)
            # Break exact ties between identical duplicate cards (e.g. Strike #1 vs Strike #2)
            # so 1e-7 BLAS batch-size rounding cannot flip an exact argmax tie.
            K_leg = prior_out["prior_logits"].shape[1]
            tie_break = torch.linspace(0.0, 0.02, K_leg, device=device).unsqueeze(0)
            prior_out["prior_logits"] = prior_out["prior_logits"] + tie_break * prior_out["legal_mask"].float()

        worlds = np.full(len(cids), 6, dtype=np.int32)  # >= 24 trees -> activates 2-group overlap!
        sims = np.full(len(cids), 12, dtype=np.int32)
        mc = C.MctsConfig()
        mc.vl_batch = 4
        mcts_seq = C.BatchedMctsEngine(mc)
        mcts_ov = C.BatchedMctsEngine(mc)

        f0, q0, n0, sf0, sn0, c0 = run_batched_mcts(
            env, mcts_seq, agent, pb, cids, prior_out, worlds, sims,
            seed_nonce=987654321, cfg=cfg, device=device, snapshot_sims=8, overlap=False,
        )
        f1, q1, n1, sf1, sn1, c1 = run_batched_mcts(
            env, mcts_ov, agent, pb, cids, prior_out, worlds, sims,
            seed_nonce=987654321, cfg=cfg, device=device, snapshot_sims=8, overlap=True,
        )
        self.assertGreaterEqual(c0["mcts_trees"], 16)
        self.assertEqual(c0["mcts_waves"], c1["mcts_waves"])
        self.assertEqual(c0["mcts_mid_evals"], c1["mcts_mid_evals"])
        self.assertEqual(c0["mcts_exit_evals"], c1["mcts_exit_evals"])
        np.testing.assert_array_equal(n0, n1)
        np.testing.assert_array_equal(sn0, sn1)
        np.testing.assert_allclose(q0, q1, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(f0, f1, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(sf0, sf1, atol=1e-5, rtol=1e-5)

    def test_ppo_prefix_grouping_and_state_dict_invariance(self) -> None:
        torch.manual_seed(2026)
        mcfg = ModelConfig(
            d_model=64, n_layers=2, n_heads=4, ffn_dim=128,
            student_d=48, student_layers=3, student_heads=4, student_ffn=96,
            clean_arch_init=True, upper_slot_invariant=True,
            bind_map_action_dag=True, bind_card_select_task=True,
        )
        scfg = SearchConfig(search_start_round=999, adaptive_start_round=999)
        cfg_mb = TrainConfig(
            ascension=0, num_envs=8, horizon=32, num_threads=1,
            global_batch_size=256, microbatch_size=32, ppo_epochs=1, use_bf16=False,
            model=mcfg, search=scfg,
        )
        cfg_full = TrainConfig(
            ascension=0, num_envs=8, horizon=32, num_threads=1,
            global_batch_size=256, microbatch_size=256, ppo_epochs=1, use_bf16=False,
            model=mcfg, search=scfg,
        )
        device = torch.device("cpu")
        a0 = AgentV2(mcfg).to(device)
        # Verify non-persistent caches never pollute state_dict
        self.assertFalse(any("_arange" in k or "_compiled" in k for k in a0.state_dict()))

        env = C.VecStsEnv(8, ascension=0, base_seed=5151, num_threads=1)
        mcts = C.BatchedMctsEngine(C.MctsConfig())
        pb = RoomPrefixBank(8, device)
        batch = collect_rollout(env, mcts, a0, pb, cfg_mb, round_idx=0, device=device, rng=np.random.default_rng(3))

        class _GradSnap(LocalExchange):
            def __init__(self):
                super().__init__()
                self.g: torch.Tensor | None = None
            def gradients(self, ag: AgentV2) -> None:
                self.g = torch.cat([
                    (p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p)).flatten()
                    for p in ag.parameters() if p.requires_grad
                ])

        a1 = AgentV2(mcfg).to(device)
        a1.load_state_dict(a0.state_dict())
        ad1, mu1 = build_optimizers(a1, cfg_mb)
        ex1 = _GradSnap()
        update_agent(a1, ad1, mu1, batch, cfg_mb, 1, ex1, np.random.default_rng(17), device)

        a2 = AgentV2(mcfg).to(device)
        a2.load_state_dict(a0.state_dict())
        ad2, mu2 = build_optimizers(a2, cfg_full)
        ex2 = _GradSnap()
        update_agent(a2, ad2, mu2, batch, cfg_full, 1, ex2, np.random.default_rng(17), device)

        assert ex1.g is not None and ex2.g is not None
        torch.testing.assert_close(ex1.g, ex2.g, rtol=1e-4, atol=1e-5)

    def test_decoupled_teacher_student_backward_matches_coupled(self) -> None:
        from sts2.v2.model import PrefixCache

        torch.manual_seed(909)
        mcfg = ModelConfig(
            d_model=64, n_layers=2, n_heads=4, ffn_dim=128,
            student_d=48, student_layers=3, student_heads=4, student_ffn=96,
            clean_arch_init=True, upper_slot_invariant=True,
            bind_map_action_dag=True, bind_card_select_task=True,
        )
        device = torch.device("cpu")
        env = C.VecStsEnv(8, ascension=0, base_seed=4242, num_threads=1)
        rng = np.random.default_rng(7)
        for _ in range(18):
            ph, _, _, _, _ = env.get_phases_and_versions()
            acts = np.zeros(8, dtype=np.int32)
            for p, fn in ((C.PHASE_UPPER, env.encode_upper_batch), (C.PHASE_COMBAT, env.encode_combat_batch)):
                ids = np.where(ph == p)[0].astype(np.int32)
                if len(ids):
                    ob = fn(ids)
                    for k, sid in enumerate(ids):
                        acts[sid] = int(ob["legal_action_id"][k, rng.integers(0, max(1, int(ob["n_legal"][k])))])
            env.step_all(acts, True)
        ph, _, _, _, _ = env.get_phases_and_versions()
        cids = np.where(ph == C.PHASE_COMBAT)[0].astype(np.int32)
        self.assertGreater(len(cids), 0)
        pref_t = {k: torch.from_numpy(v) for k, v in env.encode_static_prefixes(cids).items()}
        obs_t = {k: torch.from_numpy(v) for k, v in env.encode_combat_batch(cids).items()}
        inv_t = torch.arange(len(cids), dtype=torch.long)
        tgt_v = torch.linspace(0.05, 0.35, len(cids))

        a_coupled = AgentV2(mcfg).to(device).train()
        a_decoupled = AgentV2(mcfg).to(device).train()
        a_decoupled.load_state_dict(a_coupled.state_dict())

        # Coupled forward + single backward
        up = a_coupled.teacher.encode_prefix(pref_t)
        po = a_coupled.teacher.forward_combat_prior(up.gather(inv_t), obs_t)
        sp = a_coupled.student.project_static_kv(up).gather(inv_t)
        so = a_coupled.student(sp, obs_t)
        t_loss = a_coupled.teacher.value_head.loss(po["value_logits"], tgt_v).mean() + po["prior_logits"].masked_fill(~po["legal_mask"], 0.0).mean()
        s_loss = a_coupled.student.value_head.kl_to_teacher(so["value_logits"], po["value_logits"]).mean() + so["logits"].masked_fill(~so["legal_mask"], 0.0).mean()
        (t_loss + s_loss).backward()

        # Decoupled: Teacher backward FIRST, then Student backward on detached PrefixCache + value_logits
        up2 = a_decoupled.teacher.encode_prefix(pref_t)
        po2 = a_decoupled.teacher.forward_combat_prior(up2.gather(inv_t), obs_t)
        sp_det = PrefixCache(s_hidden=up2.s_hidden.detach(), k_layers=[], v_layers=[], s_valid=up2.s_valid)
        tv_det = po2["value_logits"].detach()
        t_loss2 = a_decoupled.teacher.value_head.loss(po2["value_logits"], tgt_v).mean() + po2["prior_logits"].masked_fill(~po2["legal_mask"], 0.0).mean()
        t_loss2.backward()
        del up2, po2, t_loss2
        sp2 = a_decoupled.student.project_static_kv(sp_det).gather(inv_t)
        so2 = a_decoupled.student(sp2, obs_t)
        s_loss2 = a_decoupled.student.value_head.kl_to_teacher(so2["value_logits"], tv_det).mean() + so2["logits"].masked_fill(~so2["legal_mask"], 0.0).mean()
        s_loss2.backward()

        for (n1, p1), (n2, p2) in zip(a_coupled.named_parameters(), a_decoupled.named_parameters()):
            self.assertEqual(n1, n2)
            if p1.grad is None:
                self.assertIsNone(p2.grad)
            else:
                self.assertIsNotNone(p2.grad)
                torch.testing.assert_close(p1.grad, p2.grad, rtol=1e-5, atol=1e-6)

    def test_room_grouped_prefix_splits_and_adaptive_combat_chunking(self) -> None:
        from sts2.v2.ppo import _build_room_grouped_splits, _chunk_combat_indices

        # 1. Exact coverage & intact room preservation in _build_room_grouped_splits
        rng = np.random.default_rng(123)
        combat_prefs = [r for r in range(20) for _ in range(10)]  # 20 rooms x 10 combat turns = 200
        exit_prefs = list(range(20))                              # 1 exit anchor per room
        splits = _build_room_grouped_splits(80, combat_prefs, exit_prefs, n_groups=4, rng=rng)
        self.assertEqual(len(splits), 4)
        seen_u, seen_c, seen_e = [], [], []
        pref_to_group: dict[int, int] = {}
        for g_idx, (gu, gc, ge) in enumerate(splits):
            seen_u.extend(gu)
            seen_c.extend(gc)
            seen_e.extend(ge)
            for ci in gc:
                p = combat_prefs[ci]
                if p in pref_to_group:
                    self.assertEqual(pref_to_group[p], g_idx)
                pref_to_group[p] = g_idx
            for ei in ge:
                p = exit_prefs[ei]
                self.assertEqual(pref_to_group[p], g_idx)
        self.assertEqual(sorted(seen_u), list(range(80)))
        self.assertEqual(sorted(seen_c), list(range(200)))
        self.assertEqual(sorted(seen_e), list(range(20)))
        sizes = [len(gu) + len(gc) + len(ge) for gu, gc, ge in splits]
        self.assertLessEqual(max(sizes) - min(sizes), 15)

        # 2. Adaptive Act 4 VRAM guardrail in _chunk_combat_indices
        # Normal Act 1/2 (S=80, 100 rooms x 12 turns = 1200) stays intact at mb=1280
        norm_prefs = [r for r in range(100) for _ in range(12)]
        norm_s = [80] * 100
        norm_chunks = _chunk_combat_indices(list(range(1200)), norm_prefs, norm_s, mb_size=1280)
        self.assertEqual([len(c) for c in norm_chunks], [1200])
        # Act 4 giant prefixes (S=145) cap at <= 640
        act4_s = [145] * 100
        act4_chunks = _chunk_combat_indices(list(range(1200)), norm_prefs, act4_s, mb_size=1280)
        self.assertTrue(all(len(c) <= 640 for c in act4_chunks))
        self.assertEqual([x for c in act4_chunks for x in c], list(range(1200)))
        # High unique-prefix count (U > 240, e.g. ungrouped shuffle) caps at <= 768
        hi_u_prefs = [r for r in range(400) for _ in range(3)]
        hi_u_chunks = _chunk_combat_indices(list(range(1200)), hi_u_prefs, [80] * 400, mb_size=1280)
        self.assertTrue(all(len(c) <= 768 for c in hi_u_chunks))
        self.assertEqual([x for c in hi_u_chunks for x in c], list(range(1200)))

        # 3. End-to-end update_agent with group_by_prefix=True + student_exit_independent_norm=True
        torch.manual_seed(55)
        mcfg = _tiny_model_cfg()
        scfg = SearchConfig(search_start_round=999, adaptive_start_round=999)
        cfg_grp = TrainConfig(
            ascension=0, num_envs=8, horizon=48, num_threads=1,
            global_batch_size=96, microbatch_size=48, ppo_epochs=1, use_bf16=False,
            student_exit_independent_norm=True, group_by_prefix=True,
            model=mcfg, search=scfg,
        )
        device = torch.device("cpu")
        env = C.VecStsEnv(8, ascension=0, base_seed=6060, num_threads=1)
        mcts = C.BatchedMctsEngine(C.MctsConfig())
        pb = RoomPrefixBank(8, device)
        ag = AgentV2(mcfg).to(device)
        batch = collect_rollout(env, mcts, ag, pb, cfg_grp, round_idx=0, device=device, rng=np.random.default_rng(7))
        adam, muon = build_optimizers(ag, cfg_grp)
        out = update_agent(ag, adam, muon, batch, cfg_grp, 1, LocalExchange(), np.random.default_rng(8), device)
        self.assertTrue(np.isfinite(out["policy_loss"]))
        self.assertTrue(np.isfinite(out["value_loss"]))
        self.assertEqual(out["updates"], 4)

    def test_compiled_training_state_dict_invariance(self) -> None:
        from sts2.v2.ppo import weights_sha256

        torch.manual_seed(77)
        mcfg = _tiny_model_cfg()
        ag = AgentV2(mcfg)
        sha0 = weights_sha256(ag)
        keys0 = list(ag.state_dict().keys())
        ag.teacher.enable_compiled_training()
        ag.student.enable_compiled_training()
        self.assertEqual(list(ag.state_dict().keys()), keys0)
        self.assertEqual(weights_sha256(ag), sha0)
        ag.teacher.disable_compiled_training()
        ag.student.disable_compiled_training()
        self.assertEqual(list(ag.state_dict().keys()), keys0)
        self.assertEqual(weights_sha256(ag), sha0)

    def test_flat_preconcat_collate_and_adaptive_upper_chunking(self) -> None:
        from sts2.v2.ppo import (
            _OBS_TRIM_GROUPS,
            _chunk_combat_indices,
            _chunk_upper_indices,
            _collate_padded_dicts_np,
            _flatten_obs_dicts,
            _gather_flat_obs_np,
        )

        torch.manual_seed(93)
        device = torch.device("cpu")
        mcfg = _tiny_model_cfg()
        scfg = SearchConfig(search_start_round=999, adaptive_start_round=999)
        cfg = TrainConfig(
            ascension=0, num_envs=8, horizon=32, num_threads=1,
            global_batch_size=64, microbatch_size=32, ppo_epochs=1, use_bf16=False,
            model=mcfg, search=scfg,
        )
        env = C.VecStsEnv(8, ascension=0, base_seed=7171, num_threads=1)
        mcts = C.BatchedMctsEngine(C.MctsConfig())
        pb = RoomPrefixBank(8, device)
        ag = AgentV2(mcfg).to(device)
        batch = collect_rollout(env, mcts, ag, pb, cfg, round_idx=0, device=device, rng=np.random.default_rng(11))

        # Check exact valid-entry parity vs _collate_padded_dicts_np on both upper and combat records
        for records in (batch.upper_records, batch.combat_records):
            self.assertGreater(len(records), 0)
            flat = _flatten_obs_dicts([r["obs"] for r in records])
            row_map = [(r_i, k) for r_i, r in enumerate(records) for k in range(len(r["slots"]))]
            rng = np.random.default_rng(19)
            sample_idx = rng.choice(len(row_map), size=min(24, len(row_map)), replace=False).astype(np.intp)
            got = _gather_flat_obs_np(flat, sample_idx)
            ref = _collate_padded_dicts_np([(records[row_map[i][0]]["obs"], row_map[i][1]) for i in sample_idx])
            self.assertEqual(set(got.keys()), set(ref.keys()))
            key_to_ck = {ak: ck for ck, aks in _OBS_TRIM_GROUPS for ak in aks}
            for k, arr_g in got.items():
                self.assertTrue(arr_g.flags["C_CONTIGUOUS"], f"{k} must be C-contiguous")
                arr_r = ref[k]
                self.assertEqual(arr_g.dtype, arr_r.dtype)
                if arr_g.ndim == 1 or k not in key_to_ck:
                    np.testing.assert_array_equal(arr_g, arr_r)
                else:
                    self.assertLessEqual(arr_g.shape[1], arr_r.shape[1])
                    cnts = ref[key_to_ck[k]]
                    for b_i in range(len(sample_idx)):
                        c = int(cnts[b_i])
                        if c > 0:
                            np.testing.assert_array_equal(arr_g[b_i, :c], arr_r[b_i, :c])

        # Check _chunk_upper_indices adaptive cap (short T<=115 -> up to 1024; long T>115 -> <=512)
        seq_lens = [80] * 1100 + [150] * 700
        u_chunks = _chunk_upper_indices(list(range(1800)), seq_lens, mb_size=1280)
        self.assertEqual([x for c in u_chunks for x in c], list(range(1800)))
        self.assertEqual(len(u_chunks[0]), 1024)
        for c in u_chunks:
            if max(seq_lens[i] for i in c) > 115:
                self.assertLessEqual(len(c), 512)

        # Check tightened _chunk_combat_indices Act 3/4 thresholds (S>105 -> <=768, S>125 -> <=640)
        prefs_100 = [r for r in range(100) for _ in range(12)]
        c_s110 = _chunk_combat_indices(list(range(1200)), prefs_100, [110] * 100, mb_size=1280)
        self.assertTrue(all(len(c) <= 768 for c in c_s110))
        c_s130 = _chunk_combat_indices(list(range(1200)), prefs_100, [130] * 100, mb_size=1280)
        self.assertTrue(all(len(c) <= 640 for c in c_s130))

    def test_indexed_student_prefix_parity_mid_and_exit(self) -> None:
        torch.manual_seed(2027)
        device = torch.device("cpu")
        mcfg = _tiny_model_cfg()
        ag = AgentV2(mcfg).to(device).eval()
        env = C.VecStsEnv(8, ascension=20, base_seed=4242, num_threads=1)
        pb = RoomPrefixBank(8, device)
        for _ in range(20):
            ph, ver, _, _, _ = env.get_phases_and_versions()
            acts = np.zeros(8, dtype=np.int32)
            u = np.where(ph == C.PHASE_UPPER)[0].astype(np.int32)
            c = np.where(ph == C.PHASE_COMBAT)[0].astype(np.int32)
            if len(u):
                acts[u] = env.encode_upper_batch(u)["legal_action_id"][:, 0]
            if len(c):
                acts[c] = env.encode_combat_batch(c)["legal_action_id"][:, 0]
            env.step_all(acts, True)
        ph, ver, _, _, _ = env.get_phases_and_versions()
        c = np.where(ph == C.PHASE_COMBAT)[0].astype(np.int32)
        self.assertGreater(len(c), 0)
        pb.sync_slots(env, ag, c, ver, use_bf16=False)
        cb = env.encode_combat_batch(c)
        cb_t = {k: torch.from_numpy(v) for k, v in cb.items()}
        with torch.no_grad():
            for has_sel in (False, True):
                v_ref, p_ref = ag.student.infer_mid_probs(pb.gather_student(c), cb_t, has_sel=has_sel)
                v_idx, p_idx = ag.student.infer_mid_probs(pb.view_student_indexed(c), cb_t, has_sel=has_sel)
                torch.testing.assert_close(v_idx, v_ref, rtol=1e-4, atol=1e-5)
                torch.testing.assert_close(p_idx, p_ref, rtol=1e-4, atol=1e-5)
            ex = env.encode_exit_batch(c)
            ex_t = {k: torch.from_numpy(v) for k, v in ex.items()}
            ve_ref = ag.student.infer_exit_value(pb.gather_student(c), ex_t)
            ve_idx = ag.student.infer_exit_value(pb.view_student_indexed(c), ex_t)
            torch.testing.assert_close(ve_idx, ve_ref, rtol=1e-4, atol=1e-5)

        # Verify release_gpu_cache frees tensors and subsequent sync_slots rebuilds identically
        pb.release_gpu_cache()
        self.assertIsNone(pb.s_kv)
        self.assertIsNone(pb.t_kv)
        self.assertEqual(pb.s_cap, 0)
        pb.sync_slots(env, ag, c, ver, use_bf16=False)
        with torch.no_grad():
            v_after, p_after = ag.student.infer_mid_probs(pb.view_student_indexed(c), cb_t, has_sel=False)
            v_ref0, p_ref0 = ag.student.infer_mid_probs(pb.gather_student(c), cb_t, has_sel=False)
            torch.testing.assert_close(v_after, v_ref0, rtol=1e-4, atol=1e-5)
            torch.testing.assert_close(p_after, p_ref0, rtol=1e-4, atol=1e-5)

    def test_ppo_teacher_student_overlap_sync_equivalence(self) -> None:
        torch.manual_seed(515)
        device = torch.device("cpu")
        mcfg = _tiny_model_cfg()
        scfg = SearchConfig(search_start_round=999, adaptive_start_round=999)
        cfg = TrainConfig(
            ascension=0,
            num_envs=8,
            horizon=36,
            num_threads=1,
            global_batch_size=192,
            microbatch_size=48,
            ppo_epochs=1,
            use_bf16=False,
            student_exit_independent_norm=True,
            model=mcfg,
            search=scfg,
        )
        env = C.VecStsEnv(8, ascension=0, base_seed=8181, num_threads=1)
        mcts = C.BatchedMctsEngine(C.MctsConfig())
        pb = RoomPrefixBank(8, device)
        ag0 = AgentV2(mcfg).to(device)
        batch = collect_rollout(env, mcts, ag0, pb, cfg, round_idx=0, device=device, rng=np.random.default_rng(7))

        class _SerialExchange:
            rank = 0
            world_size = 2

            def scalars(self, values):
                return {k: float(v) for k, v in values.items()}

            def gradients(self, core):
                for p in core.parameters():
                    if p.requires_grad and p.grad is not None:
                        p.grad.mul_(0.5)

        class _OverlapExchange(_SerialExchange):
            def __init__(self):
                self.events: list[str] = []

            def start_gradients(self, core):
                raw = core.parameters() if isinstance(core, torch.nn.Module) else core
                params = [p for p in raw if p.requires_grad]
                self.events.append(f"start:{len(params)}")
                # Snapshot bucket grads immediately (verifies each bucket was finalized before later phases!)
                snap = [
                    (p, (p.grad.detach().clone() * 0.5) if p.grad is not None else torch.zeros_like(p))
                    for p in params
                ]
                return snap

            def finish_gradients(self, handle):
                self.events.append(f"finish:{len(handle)}")
                for p, g in handle:
                    p.grad = g

        ag_ser = AgentV2(mcfg).to(device)
        ag_ser.load_state_dict(ag0.state_dict())
        adam_s, muon_s = build_optimizers(ag_ser, cfg)
        out_ser = update_agent(ag_ser, adam_s, muon_s, batch, cfg, 0, _SerialExchange(), np.random.default_rng(13), device)

        ag_ov = AgentV2(mcfg).to(device)
        ag_ov.load_state_dict(ag0.state_dict())
        adam_o, muon_o = build_optimizers(ag_ov, cfg)
        ex_ov = _OverlapExchange()
        out_ov = update_agent(ag_ov, adam_o, muon_o, batch, cfg, 0, ex_ov, np.random.default_rng(13), device)

        t_cb, t_rest = ag_ov.teacher.split_combat_only_parameters()
        s_all = [p for p in ag_ov.student.parameters() if p.requires_grad]
        self.assertGreater(len(ex_ov.events), 0)
        self.assertEqual(
            ex_ov.events[:6],
            [
                f"start:{len(t_cb)}",
                f"start:{len(t_rest)}",
                f"start:{len(s_all)}",
                f"finish:{len(t_cb)}",
                f"finish:{len(t_rest)}",
                f"finish:{len(s_all)}",
            ],
        )
        for k in ("policy_loss", "value_loss", "student_policy_kl", "student_value_loss", "student_exit_vmae_vs_teacher"):
            self.assertAlmostEqual(out_ser[k], out_ov[k], places=5, msg=f"mismatch in {k}")
        for (n1, p1), (n2, p2) in zip(ag_ser.named_parameters(), ag_ov.named_parameters()):
            self.assertEqual(n1, n2)
            torch.testing.assert_close(p1, p2, rtol=1e-5, atol=1e-6, msg=f"param mismatch in {n1}")

    def test_teacher_combat_only_parameter_partition_zero_upper_exit_grad(self) -> None:
        torch.manual_seed(707)
        device = torch.device("cpu")
        for use_flt in (False, True):
            mcfg = _tiny_model_cfg()
            mcfg.clean_arch_init = True
            mcfg.bind_map_action_dag = True
            mcfg.bind_card_select_task = True
            mcfg.use_flt_adapters = use_flt
            ag = AgentV2(mcfg).to(device).train()
            t_cb, t_rest = ag.teacher.split_combat_only_parameters()
            all_t = [p for p in ag.teacher.parameters() if p.requires_grad]
            self.assertEqual(len(t_cb) + len(t_rest), len(all_t))
            self.assertEqual(len({id(p) for p in t_cb} & {id(p) for p in t_rest}), 0)
            self.assertGreater(sum(p.numel() for p in t_cb), 0)

            env = C.VecStsEnv(8, ascension=20, base_seed=3030, num_threads=1)
            for _ in range(15):
                ph, _, _, _, _ = env.get_phases_and_versions()
                acts = np.zeros(8, dtype=np.int32)
                u = np.where(ph == C.PHASE_UPPER)[0].astype(np.int32)
                c = np.where(ph == C.PHASE_COMBAT)[0].astype(np.int32)
                if len(u):
                    acts[u] = env.encode_upper_batch(u)["legal_action_id"][:, 0]
                if len(c):
                    acts[c] = env.encode_combat_batch(c)["legal_action_id"][:, 0]
                env.step_all(acts, True)
            ph, _, _, _, _ = env.get_phases_and_versions()
            u = np.where(ph == C.PHASE_UPPER)[0].astype(np.int32)
            c = np.where(ph == C.PHASE_COMBAT)[0].astype(np.int32)
            loss = torch.zeros((), device=device)
            if len(u):
                uo = ag.teacher.forward_upper({k: torch.from_numpy(v) for k, v in env.encode_upper_batch(u).items()})
                loss = loss + uo["logits"].sum() + uo["value_logits"].sum()
            if len(c):
                pr = ag.teacher.encode_prefix({k: torch.from_numpy(v) for k, v in env.encode_static_prefixes(c).items()})
                ex_l, ex_v, _ = ag.teacher.forward_exit(pr, {k: torch.from_numpy(v) for k, v in env.encode_exit_batch(c).items()})
                loss = loss + ex_l.sum() + ex_v.sum()
            loss.backward()
            cb_ids = {id(p) for p in t_cb}
            touched = [n for n, p in ag.teacher.named_parameters() if id(p) in cb_ids and p.grad is not None]
            self.assertEqual(touched, [], f"upper/exit unexpectedly touched combat_only params: {touched}")

    def test_ring_allreduce_fp16_blk1024_bit_exact_across_4_ranks(self) -> None:
        import socket
        from concurrent.futures import ThreadPoolExecutor
        from sts2.learning.ring import ParallelRingAllReduce, RingAllReduce, _pack_fp16_blk, _unpack_fp16_blk

        # Edge cases for block-scaled FP16 codec
        for n in (0, 1, 7, 1024, 2500):
            rng = np.random.default_rng(n + 11)
            arr = rng.standard_normal(n).astype(np.float32)
            if n >= 10:
                arr[:3] = 0.0
                arr[3] = 1e-22
                arr[4] = -1e18
            rt = _unpack_fp16_blk(_pack_fp16_blk(arr), n)
            self.assertEqual(rt.shape, arr.shape)
            self.assertTrue(np.all(np.isfinite(rt)))
            if n >= 10:
                self.assertEqual(float(rt[0]), 0.0)
            elif n > 0:
                self.assertTrue(np.allclose(rt, arr, rtol=2e-3, atol=1e-6))
        z = np.zeros(1025, dtype=np.float32)
        self.assertTrue(np.array_equal(_unpack_fp16_blk(_pack_fp16_blk(z), z.size), z))

        # Real 4-rank x 2-link loopback ParallelRingAllReduce!
        W = 4
        n_links = 2
        rank_links: list[list[RingAllReduce]] = [[] for _ in range(W)]
        for _ in range(n_links):
            pairs = [socket.socketpair() for _ in range(W)]
            for r in range(W):
                outgoing = pairs[r][0]
                incoming = pairs[(r - 1) % W][1]
                rank_links[r].append(
                    RingAllReduce(rank=r, world_size=W, outgoing=outgoing, incoming=incoming, timeout=10.0)
                )
        rings = [ParallelRingAllReduce(rank_links[r]) for r in range(W)]
        try:
            N = 131075  # > 65536 (exercises parallel striping) and non-multiple of 1024 & 4!
            inputs = []
            for r in range(W):
                g = torch.Generator().manual_seed(900 + r)
                v = torch.randn(N, generator=g, dtype=torch.float32)
                v[:1024] *= 1e-18      # tiny-scale block (must not underflow!)
                v[1024:2048] *= 1e12   # huge-scale block (must not overflow!)
                v[2048:3072] = 0.0     # exact zero block
                inputs.append(v)

            with ThreadPoolExecutor(max_workers=W) as pool:
                futs_fp32 = [pool.submit(rings[r].average, inputs[r].clone(), codec="fp32") for r in range(W)]
                res_fp32 = [f.result() for f in futs_fp32]
                futs_q = [pool.submit(rings[r].average, inputs[r].clone(), codec="fp16_blk1024") for r in range(W)]
                res_q = [f.result() for f in futs_q]
                # Scalar schema collective stays exact FP32 even if codec is passed
                s_in = [torch.tensor([float(r + 1), float(r * 10)], dtype=torch.float32) for r in range(W)]
                futs_sc = [pool.submit(rings[r].average, s_in[r], schema=["a", "b"], codec="fp16_blk1024") for r in range(W)]
                res_sc = [f.result()[0] for f in futs_sc]

            for r in range(1, W):
                self.assertTrue(torch.equal(res_q[0][0], res_q[r][0]), f"rank{r} fp16_blk1024 output not bit-exact with rank0")
                torch.testing.assert_close(res_sc[r], torch.tensor([2.5, 15.0]))
            self.assertLess(res_q[0][1], res_fp32[0][1] * 0.52)
            # Check relative error across normal, tiny, huge, and zero blocks!
            ref = res_fp32[0][0]
            got = res_q[0][0]
            self.assertTrue(torch.isfinite(got).all())
            rel_normal = (got[3072:] - ref[3072:]).norm() / ref[3072:].norm()
            rel_tiny = (got[:1024] - ref[:1024]).norm() / ref[:1024].norm()
            rel_huge = (got[1024:2048] - ref[1024:2048]).norm() / ref[1024:2048].norm()
            self.assertLess(float(rel_normal), 5e-4)
            self.assertLess(float(rel_tiny), 5e-4)
            self.assertLess(float(rel_huge), 5e-4)
            self.assertEqual(float(got[2048:3072].abs().max()), 0.0)
        finally:
            for ring in rings:
                ring.close()


if __name__ == "__main__":
    unittest.main()
