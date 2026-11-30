"""Unit tests for research/search L0 sandbox, strict splits, and CPU Fast mirror."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from research.search.analyze import audit_wave0_and_late_bloomers, summarize_cf_results
from research.search.bank import RootLeafBank, assign_group_splits
from research.search.policies import (
    CpuRacePolicy,
    FAST_CONFIG,
    FAST_VARGUARD_CONFIG,
    RaceConfig,
    UniformBudgetPolicy,
    verify_cpu_fast_vs_gpu,
)
from research.search.sandbox import (
    RootQuerySession,
    evaluate_root_decision,
    pack_teacher_search_inputs,
    run_policy_on_bank,
)


def _make_synthetic_bank() -> RootLeafBank:
    """Create a 3-root synthetic bank including an A/B/C late-bloomer root."""
    # Root 0: normal fight, 3 actions (A=0, B=1, C=2), w_search=24, w_eval=16.
    # A trails B on worlds 0..2 by (0.3, 0.4, 0.3) -> Fast eliminates A after Wave 0!
    # On worlds 3..7 and eval worlds, A actually beats B.
    sv0 = np.zeros((3, 24), dtype=np.float32)
    sv0[0, :8] = [0.2, 0.1, 0.2, 0.9, 0.9, 0.9, 0.9, 0.9]
    sv0[0, 8:] = 0.75
    sv0[1, :8] = [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]
    sv0[1, 8:] = 0.50
    sv0[2, :] = 0.10

    ev0 = np.zeros((3, 16), dtype=np.float32)
    ev0[0, :] = 0.65
    ev0[1, :] = 0.50
    ev0[2, :] = 0.10

    # Root 1: same fight_id as Root 0 (must stay in the same split!).
    sv1 = np.full((2, 32), 0.4, dtype=np.float32)
    sv1[0, :] = 0.6
    ev1 = np.full((2, 16), 0.4, dtype=np.float32)
    ev1[0, :] = 0.6

    # Root 2: different game_id & fight_id, boss fight, 2 actions, all-zero Wave 0!
    sv2 = np.zeros((2, 80), dtype=np.float32)
    sv2[1, 5:] = 0.8
    ev2 = np.zeros((2, 16), dtype=np.float32)
    ev2[1, :] = 0.75

    search_mats = [sv0, sv1, sv2]
    eval_mats = [ev0, ev1, ev2]
    n_actions = np.array([3, 2, 2], dtype=np.int32)
    w_search = np.array([24, 32, 80], dtype=np.int32)
    w_eval = np.array([16, 16, 16], dtype=np.int32)
    is_boss = np.array([0, 0, 1], dtype=np.uint8)
    budget = np.array([256, 256, 1024], dtype=np.int32)

    public_orders = [
        np.array([6, 12, 0], dtype=np.int32),
        np.array([0, 6], dtype=np.int32),
        np.array([12, 18], dtype=np.int32),
    ]
    prior_logps = [
        np.log(np.array([0.4, 0.4, 0.2], dtype=np.float32)),
        np.log(np.array([0.7, 0.3], dtype=np.float32)),
        np.log(np.array([0.5, 0.5], dtype=np.float32)),
    ]

    # Run CpuRacePolicy(FAST_CONFIG) to populate synthetic "GPU" fields for roundtrip test
    fast = CpuRacePolicy(FAST_CONFIG)
    gpu_visits, gpu_means, gpu_used, gpu_ww, gpu_wi, gpu_sc = [], [], [], [], [], []
    gpu_surv, gpu_specs, gpu_lvals = [], [], []
    for i in range(3):
        sess = RootQuerySession(
            root_id=i,
            n_actions=int(n_actions[i]),
            w_search=int(w_search[i]),
            is_boss=bool(is_boss[i]),
            budget=int(budget[i]),
            no_search_logp=prior_logps[i],
            meta={},
            search_values=search_mats[i],
        )
        res = fast.run(sess)
        gpu_visits.append(res.visits)
        gpu_means.append(res.means)
        gpu_used.append(res.leaves_used)
        gpu_ww.append(res.trace["wave_worlds"])
        gpu_wi.append(res.trace["wave_index"])
        surv = np.array(res.trace["survivors"], dtype=np.uint8)
        gpu_sc.append(len(surv))
        gpu_surv.append(surv)
        gpu_specs.append(np.array([(w << 8) | a for a, w, _ in sess.query_log], dtype=np.uint32))
        gpu_lvals.append(np.array([v for _, _, v in sess.query_log], dtype=np.float32))

    action_offsets = np.zeros(4, dtype=np.int64)
    np.cumsum(n_actions, out=action_offsets[1:])
    search_offsets = np.zeros(4, dtype=np.int64)
    np.cumsum(n_actions * w_search, out=search_offsets[1:])
    eval_offsets = np.zeros(4, dtype=np.int64)
    np.cumsum(n_actions * w_eval, out=eval_offsets[1:])
    surv_offsets = np.zeros(4, dtype=np.int64)
    np.cumsum(gpu_sc, out=surv_offsets[1:])
    leaf_offsets = np.zeros(4, dtype=np.int64)
    np.cumsum(gpu_used, out=leaf_offsets[1:])

    tot_act = int(action_offsets[-1])
    tot_search = int(search_offsets[-1])
    tot_eval = int(eval_offsets[-1])

    arrays = {
        "n_actions": n_actions,
        "w_search": w_search,
        "w_eval": w_eval,
        "is_boss": is_boss,
        "budget": budget,
        "action_offsets": action_offsets,
        "public_order": np.concatenate(public_orders),
        "search_offsets": search_offsets,
        "search_values": np.concatenate([m.ravel() for m in search_mats]),
        "search_outcomes": np.ones(tot_search, dtype=np.uint8),
        "search_transitions": np.full(tot_search, 10, dtype=np.uint16),
        "search_draws": np.full(tot_search, 5, dtype=np.uint16),
        "eval_offsets": eval_offsets,
        "eval_values": np.concatenate([m.ravel() for m in eval_mats]),
        "eval_outcomes": np.ones(tot_eval, dtype=np.uint8),
        "gpu_fast_visits": np.concatenate(gpu_visits),
        "gpu_fast_means": np.concatenate(gpu_means),
        "gpu_fast_used_leaves": np.array(gpu_used, dtype=np.int32),
        "gpu_fast_wave_worlds": np.array(gpu_ww, dtype=np.int32),
        "gpu_fast_wave_index": np.array(gpu_wi, dtype=np.int32),
        "gpu_fast_survivor_count": np.array(gpu_sc, dtype=np.int32),
        "gpu_fast_survivor_offsets": surv_offsets,
        "gpu_fast_survivors": np.concatenate(gpu_surv),
        "gpu_fast_leaf_offsets": leaf_offsets,
        "gpu_fast_leaf_specs": np.concatenate(gpu_specs),
        "gpu_fast_leaf_values": np.concatenate(gpu_lvals),
        "gpu_fast_logp": np.concatenate(prior_logps),
        "gpu_fast_value": np.array([0.5, 0.5, 0.2], dtype=np.float32),
        "gpu_fast_chosen_idx": np.array([1, 0, 1], dtype=np.int32),
        "gpu_normal_visits": np.full(tot_act, 10, dtype=np.int32),
        "gpu_normal_means": np.concatenate([m.mean(1) for m in search_mats]).astype(np.float32),
        "gpu_normal_logp": np.concatenate(prior_logps),
        "gpu_normal_value": np.array([0.5, 0.5, 0.2], dtype=np.float32),
        "gpu_normal_chosen_idx": np.array([0, 0, 1], dtype=np.int32),
        "no_search_logp": np.concatenate(prior_logps),
        "no_search_value": np.array([0.5, 0.5, 0.2], dtype=np.float32),
        "ref_high_logp": np.concatenate(
            [
                np.log(np.array([0.85, 0.10, 0.05], dtype=np.float32)),
                np.log(np.array([0.90, 0.10], dtype=np.float32)),
                np.log(np.array([0.10, 0.90], dtype=np.float32)),
            ]
        ),
        "ref_high_value": np.array([0.5, 0.5, 0.2], dtype=np.float32),
    }
    meta = {
        "format": "sts2.search_research.root_leaf_bank/1",
        "num_roots": 3,
        "roots": [
            {"root_id": 0, "slot": 0, "game_id": "g0", "fight_id": "f0", "player_hp": 30, "player_max_hp": 80},
            {"root_id": 1, "slot": 1, "game_id": "g0", "fight_id": "f0", "player_hp": 28, "player_max_hp": 80},
            {"root_id": 2, "slot": 2, "game_id": "g1", "fight_id": "f1", "player_hp": 50, "player_max_hp": 80},
        ],
    }
    return RootLeafBank(arrays, meta)


class SearchResearchTests(unittest.TestCase):
    def test_fast_eliminates_late_bloomer_a_and_backfills_paired_diff(self):
        bank = _make_synthetic_bank()
        r0 = bank.root(0)
        session = RootQuerySession.from_root(r0)
        res = CpuRacePolicy(FAST_CONFIG).run(session)
        # Wave 0 runs 3 worlds x 3 actions = 9 leaves; A (0) and C (2) are eliminated, leaving only B (1) -> early stop!
        self.assertEqual(res.leaves_used, 9)
        self.assertEqual(res.visits.tolist(), [3, 3, 3])
        self.assertEqual(res.trace["stop_reason"], "single_survivor")
        eliminated = [e["action"] for e in res.trace["waves"][0]["eliminated"]]
        self.assertIn(0, eliminated)
        # On disjoint eval worlds, A (0.65) beats B (0.50), so Q-regret is +0.15
        ev = evaluate_root_decision(r0, res.means, res.visits, teacher_logp=r0.gpu_fast_logp)
        self.assertEqual(ev["eval_best_idx"], 0)
        self.assertEqual(ev["q_pick"], 1)
        self.assertAlmostEqual(ev["q_regret"], 0.15, places=5)

    def test_all_zero_wave0_forces_wave1_in_boss_root(self):
        bank = _make_synthetic_bank()
        r2 = bank.root(2)
        session = RootQuerySession.from_root(r2)
        res = CpuRacePolicy(FAST_CONFIG).run(session)
        # Wave 0 (5 worlds) is all zeros -> allZero disables early stop -> continues to Wave 1 (80 worlds)
        self.assertGreater(res.leaves_used, 10)
        self.assertEqual(res.trace["wave_worlds"], 80)
        self.assertEqual(int(np.argmax(res.means)), 1)

    def test_query_session_enforces_no_duplicate_and_exact_billing(self):
        bank = _make_synthetic_bank()
        sess = RootQuerySession.from_root(bank.root(0))
        v = sess.query(0, 0)
        self.assertAlmostEqual(v, 0.2, places=6)
        self.assertEqual(sess.leaves_used, 1)
        self.assertEqual(sess.transitions_used, 10)
        with self.assertRaises(ValueError):
            sess.query(0, 0)

    def test_strict_group_split_keeps_same_fight_and_game_together(self):
        bank = _make_synthetic_bank()
        for seed in range(10):
            dev, holdout = assign_group_splits(bank, group_key="game_id", holdout_fraction=0.5, seed=seed)
            # Roots 0 and 1 share game_id="g0" and fight_id="f0": never split apart
            self.assertEqual(0 in dev, 1 in dev)
            self.assertEqual(0 in holdout, 1 in holdout)

    def test_save_load_and_parity_and_teacher_packing(self):
        bank = _make_synthetic_bank()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bank"
            bank.save(path)
            loaded = RootLeafBank.load(path)
            parity = verify_cpu_fast_vs_gpu(loaded, mode="exact_leaves")
            self.assertEqual(parity["mismatch_count"], 0)
            self.assertEqual(parity["exact_visits_match"], 3)
            self.assertEqual(parity["exact_survivors_match"], 3)
            self.assertLessEqual(parity["max_abs_mean_diff"], 1e-6)

            res = run_policy_on_bank(loaded, UniformBudgetPolicy(fixed_leaves=8))
            dense = pack_teacher_search_inputs(loaded, res)
            self.assertEqual(dense.shape, (3, 198, 2))
            # Root 0 has 3 actions in public_order [6, 12, 0]; 8 leaves -> all 3 visited
            self.assertEqual(dense[0, 6, 1], 1.0)
            self.assertEqual(dense[0, 12, 1], 1.0)
            self.assertEqual(dense[0, 0, 1], 1.0)
            self.assertEqual(dense[0, 1, 1], 0.0)

    def test_varguard_blocks_wave0_high_spread_tie_stop(self):
        # Two actions identical on Wave 0 (4 wins + 1 death -> best_spread = 0.60), diverging afterwards.
        sv = np.zeros((2, 80), dtype=np.float32)
        sv[:, :5] = [0.75, 0.0, 0.75, 0.75, 0.75]
        sv[0, 5:] = 0.75
        sv[1, 5:] = 0.55
        prior = np.log(np.array([0.5, 0.5], dtype=np.float32))
        s_fast = RootQuerySession(
            root_id=0, n_actions=2, w_search=80, is_boss=True, budget=1024,
            no_search_logp=prior, meta={}, search_values=sv,
        )
        r_fast = CpuRacePolicy(FAST_CONFIG).run(s_fast)
        self.assertEqual(r_fast.trace["stop_reason"], "tie_margin")
        self.assertEqual(r_fast.trace["wave_worlds"], 5)

        s_vg = RootQuerySession(
            root_id=0, n_actions=2, w_search=80, is_boss=True, budget=1024,
            no_search_logp=prior, meta={}, search_values=sv,
        )
        r_vg = CpuRacePolicy(FAST_VARGUARD_CONFIG).run(s_vg)
        self.assertEqual(r_vg.trace["wave_worlds"], 80)
        self.assertEqual(int(np.argmax(r_vg.means)), 0)

    def test_varguard_releases_cap_once_on_high_se_boss_root(self):
        # High binary variance across 160 worlds so paired SE at W=80 exceeds 0.020 while budget remains.
        rng = np.random.default_rng(7)
        sv = np.zeros((4, 160), dtype=np.float32)
        sv[0] = rng.choice([0.0, 1.0], size=160, p=[0.45, 0.55])
        sv[1] = rng.choice([0.0, 1.0], size=160, p=[0.50, 0.50])
        sv[2] = rng.choice([0.0, 1.0], size=160, p=[0.52, 0.48])
        sv[3] = 0.0
        prior = np.log(np.full(4, 0.25, dtype=np.float32))

        r_fast = CpuRacePolicy(FAST_CONFIG).run(
            RootQuerySession(root_id=0, n_actions=4, w_search=160, is_boss=True, budget=1024,
                             no_search_logp=prior, meta={}, search_values=sv)
        )
        self.assertEqual(r_fast.trace["wave_worlds"], 80)
        self.assertFalse(r_fast.trace["cap_extended"])

        r_vg = CpuRacePolicy(FAST_VARGUARD_CONFIG).run(
            RootQuerySession(root_id=0, n_actions=4, w_search=160, is_boss=True, budget=1024,
                             no_search_logp=prior, meta={}, search_values=sv)
        )
        self.assertTrue(r_vg.trace["cap_extended"])
        self.assertGreater(r_vg.trace["wave_worlds"], 80)
        self.assertLessEqual(r_vg.leaves_used, 1024)

    def test_audit_wave0_and_cf_summary(self):
        bank = _make_synthetic_bank()
        idxs = [0, 1, 2]
        fast_res = run_policy_on_bank(bank, CpuRacePolicy(FAST_CONFIG), idxs)
        fast_rows = [
            evaluate_root_decision(bank.root(i), res.means, res.visits, teacher_logp=bank.root(i).gpu_fast_logp)
            for i, res in zip(idxs, fast_res, strict=True)
        ]
        audit = audit_wave0_and_late_bloomers(bank, idxs, fast_res, fast_rows)
        self.assertEqual(audit["a_type_roots_count"], 1)
        self.assertEqual(audit["best_eval_eliminated_roots"], 1)

        with tempfile.TemporaryDirectory() as tmp:
            cf_path = Path(tmp) / "cf.json"
            payload = {
                "continuation": "off",
                "replicas": 2,
                "results": [
                    {"case_idx": 0, "root_id": 0, "button": 12, "label": "fast", "replica": 0,
                     "start_hp": 30, "start_potions": 1, "done": True, "outcome": "lost", "end_hp": 0, "end_potions": 1, "exit_value": 0.0, "steps_to_end": 10},
                    {"case_idx": 0, "root_id": 0, "button": 12, "label": "fast", "replica": 1,
                     "start_hp": 30, "start_potions": 1, "done": True, "outcome": "won", "end_hp": 20, "end_potions": 1, "exit_value": 0.6, "steps_to_end": 12},
                    {"case_idx": 0, "root_id": 0, "button": 6, "label": "ref", "replica": 0,
                     "start_hp": 30, "start_potions": 1, "done": True, "outcome": "won", "end_hp": 25, "end_potions": 1, "exit_value": 0.7, "steps_to_end": 11},
                    {"case_idx": 0, "root_id": 0, "button": 6, "label": "ref", "replica": 1,
                     "start_hp": 30, "start_potions": 1, "done": True, "outcome": "won", "end_hp": 22, "end_potions": 0, "exit_value": 0.65, "steps_to_end": 11},
                ],
            }
            cf_path.write_text(json.dumps(payload), encoding="utf-8")
            summary = summarize_cf_results(cf_path, bank)
            paired = summary["cases"][0]["paired"]["ref_minus_fast"]
            self.assertEqual(paired["alt_survives_fast_dies"], 1)
            self.assertEqual(paired["fast_survives_alt_dies"], 0)
            self.assertAlmostEqual(paired["delta_exit_value_mean"], 0.375, places=6)
            self.assertAlmostEqual(paired["delta_hp_mean"], 13.5, places=6)


if __name__ == "__main__":
    unittest.main()
