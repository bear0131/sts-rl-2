"""Unit tests for tools/gae_lambda_audit.py."""

from __future__ import annotations

import unittest
import numpy as np

from tools.gae_lambda_audit import (
    PHASE_COMBAT,
    PHASE_EXIT_ANCHOR,
    PHASE_UPPER,
    analyze_fixed_model_targets,
    apply_terminal_mix_rewards,
    compute_chunked_episode_targets,
    compute_exact_mc_returns,
)


class TestGaeLambdaAudit(unittest.TestCase):
    def test_exact_mc_returns(self) -> None:
        r = np.array([1.0, 0.5, -0.25, 2.0], dtype=np.float64)
        mc = compute_exact_mc_returns(r)
        np.testing.assert_allclose(mc, [3.25, 2.25, 1.75, 2.0], atol=1e-12)

    def test_whole_lam1_terminal_matches_exact_mc(self) -> None:
        T = 10
        phases = np.array([PHASE_UPPER, PHASE_COMBAT, PHASE_COMBAT, PHASE_EXIT_ANCHOR, PHASE_UPPER] * 2, dtype=np.int8)
        rewards = np.linspace(0.1, 1.0, T, dtype=np.float64)
        v_pred = np.full(T, 99.0, dtype=np.float64)  # deliberately biased V_pred
        multi = np.ones(T, dtype=bool)
        tgt, trunc, dist = compute_chunked_episode_targets(
            phases, rewards, v_pred, multi, horizon=32, offset=0, mode="whole", lam=1.0
        )
        mc = compute_exact_mc_returns(rewards)
        np.testing.assert_allclose(tgt, mc, atol=1e-12)
        self.assertFalse(bool(trunc.any()))
        self.assertEqual(dist[-1], 0)

    def test_whole_lam1_truncated_bootstraps_only_at_boundary(self) -> None:
        # Episode of length 6, horizon=4, offset=0 -> chunk [0..3] truncated with v_next=v_pred[4]
        rewards = np.array([1.0, 1.0, 1.0, 1.0, 10.0, 10.0], dtype=np.float64)
        phases = np.full(6, PHASE_UPPER, dtype=np.int8)
        v_pred = np.array([0.0, 0.0, 0.0, 0.0, 5.0, 0.0], dtype=np.float64)
        multi = np.ones(6, dtype=bool)
        tgt, trunc, dist = compute_chunked_episode_targets(
            phases, rewards, v_pred, multi, horizon=4, offset=0, mode="whole", lam=1.0
        )
        # In truncated chunk [0..3], v_next = 5.0 instead of true tail 20.0 -> bias = -15.0
        np.testing.assert_allclose(tgt[:4], [9.0, 8.0, 7.0, 6.0], atol=1e-12)
        # In terminal chunk [4..5], exact MC [20.0, 10.0]
        np.testing.assert_allclose(tgt[4:], [20.0, 10.0], atol=1e-12)
        np.testing.assert_array_equal(trunc, [True, True, True, True, False, False])
        np.testing.assert_array_equal(dist, [3, 2, 1, 0, 1, 0])

    def test_dual_lam1_still_bootstraps_at_combat_exit_cut(self) -> None:
        # Combat -> Exit -> Upper inside one terminal chunk: dual lam=1.0 cuts micro_v at Exit->Upper
        phases = np.array([PHASE_COMBAT, PHASE_EXIT_ANCHOR, PHASE_UPPER], dtype=np.int8)
        rewards = np.array([0.0, 0.0, 10.0], dtype=np.float64)
        v_pred = np.array([1.0, 2.0, 3.0], dtype=np.float64)
        multi = np.ones(3, dtype=bool)
        tgt_dual, _, _ = compute_chunked_episode_targets(
            phases, rewards, v_pred, multi, horizon=16, offset=0, mode="dual", lam=1.0
        )
        # Upper at t=2 gets 10.0; Exit at t=1 uses macro_v -> 10.0;
        # Combat at t=0 sees cut at t=1 (is_exit & next_ph==UPPER) -> micro_v bootstraps next_val at t=1->2 = v_pred[2] = 3.0!
        self.assertAlmostEqual(tgt_dual[2], 10.0, places=12)
        self.assertAlmostEqual(tgt_dual[1], 10.0, places=12)
        self.assertAlmostEqual(tgt_dual[0], 3.0, places=12)

    def test_fixed_model_report_detects_systematic_overestimation(self) -> None:
        T = 600
        rewards = np.zeros(T, dtype=np.float64)
        rewards[-1] = 5.0
        mc = compute_exact_mc_returns(rewards)
        ep = {
            "seed": 1,
            "rewards": rewards,
            "phases": np.full(T, PHASE_UPPER, dtype=np.int8),
            "acts": np.array([1] * 150 + [2] * 150 + [3] * 150 + [4] * 150, dtype=np.int8),
            "multi_choice": np.ones(T, dtype=bool),
            "v_pred": mc + 1.0,  # constant +1.0 overestimation
            "mc_returns": mc,
            "won": True,
        }
        rep = analyze_fixed_model_targets([ep], horizon=256, offset_seed=7)
        self.assertAlmostEqual(rep["fixed_model_vs_true_mc"]["overall"]["signed_bias"], 1.0, places=4)
        self.assertAlmostEqual(rep["regimes"]["fullep_lam100_MC"]["target_vs_true_mc"]["overall"]["mae"], 0.0, places=6)
        # Under constant +1.0 overestimate, near H=256 truncation cut whole_lam100 target is biased by +1.0!
        self.assertAlmostEqual(
            rep["regimes"]["whole_lam100_H256"]["target_vs_true_mc"]["by_dist_to_cut_in_trunc_win"]["dist_0_15"]["signed_bias"],
            1.0,
            places=4,
        )
        # Meanwhile val_mae (|V - G_tgt|) in truncated window under whole_lam100 is 0.0! Hiding the +1.0 bias!
        self.assertAlmostEqual(
            rep["regimes"]["whole_lam100_H256"]["model_vs_own_target"]["by_window_type"]["truncated_window"]["mae"],
            0.0,
            places=4,
        )

    def test_dual_clock_parity_with_wmt_stage2(self) -> None:
        try:
            from sts2.v2.wmt_stage2 import compute_dual_clock_gae
        except Exception:
            return
        rng = np.random.default_rng(12345)
        H = 64
        phases = rng.choice([PHASE_UPPER, PHASE_COMBAT, PHASE_EXIT_ANCHOR], size=H, p=[0.25, 0.70, 0.05]).astype(np.int8)
        rewards = rng.normal(0.05, 0.3, size=H).astype(np.float64)
        v_pred = rng.normal(4.0, 1.0, size=H).astype(np.float64)
        multi = rng.random(H) < 0.75
        for terminal in (False, True):
            for lam in (0.85, 0.95, 0.985, 1.0):
                tgt, _, _ = compute_chunked_episode_targets(
                    phases, rewards, v_pred, multi,
                    horizon=H if terminal else H - 1,
                    offset=0, mode="dual", lam=lam,
                )
                if terminal:
                    term_buf = np.zeros((H, 1), dtype=bool)
                    term_buf[-1, 0] = True
                    ref_tgt, _ = compute_dual_clock_gae(
                        phases[:, None], rewards[:, None].astype(np.float32), v_pred[:, None].astype(np.float32),
                        np.zeros(1, dtype=np.float32), term_buf, np.zeros((H, 1), dtype=bool),
                        combat_lambda=lam, combat_value_lambda=lam,
                        outer_lambda=lam, outer_value_lambda=lam,
                        upper_multi_buf=multi[:, None], skip_trivial_upper_lambda=True,
                        combat_multi_buf=multi[:, None], skip_trivial_combat_lambda=True,
                        next_phases=np.array([PHASE_UPPER], dtype=np.int8),
                    )
                    np.testing.assert_allclose(tgt, ref_tgt[:, 0], atol=1e-5)
                else:
                    # First H-1 steps truncated with v_next=v_pred[H-1], next_phase=phases[H-1]
                    ref_tgt, _ = compute_dual_clock_gae(
                        phases[:-1, None], rewards[:-1, None].astype(np.float32), v_pred[:-1, None].astype(np.float32),
                        np.array([v_pred[-1]], dtype=np.float32), np.zeros((H - 1, 1), dtype=bool), np.zeros((H - 1, 1), dtype=bool),
                        combat_lambda=lam, combat_value_lambda=lam,
                        outer_lambda=lam, outer_value_lambda=lam,
                        upper_multi_buf=multi[:-1, None], skip_trivial_upper_lambda=True,
                        combat_multi_buf=multi[:-1, None], skip_trivial_combat_lambda=True,
                        next_phases=np.array([phases[-1]], dtype=np.int8),
                    )
                    np.testing.assert_allclose(tgt[:-1], ref_tgt[:, 0], atol=1e-5)

    def test_apply_terminal_mix_rewards(self) -> None:
        raw_win = np.array([0.0, 0.02, 0.25, 0.75, 1.5, 0.5, 4.0], dtype=np.float64)
        raw_loss = np.array([0.0, 0.02, 0.25, 0.0], dtype=np.float64)
        np.testing.assert_allclose(
            apply_terminal_mix_rewards(raw_win, heart_bonus=4.0, terminal_mix=0.0), raw_win
        )
        np.testing.assert_allclose(
            apply_terminal_mix_rewards(raw_win, heart_bonus=4.0, terminal_mix=1.0),
            np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4.0]),
        )
        np.testing.assert_allclose(
            apply_terminal_mix_rewards(raw_loss, heart_bonus=4.0, terminal_mix=1.0),
            np.zeros_like(raw_loss),
        )
        np.testing.assert_allclose(
            apply_terminal_mix_rewards(raw_win, heart_bonus=4.0, terminal_mix=0.5),
            np.array([0.0, 0.01, 0.125, 0.375, 0.75, 0.25, 4.0]),
        )
        try:
            from sts2.v2.config import get_reward_preset
            from sts2.v2.outcome import ramp_rewards
        except Exception:
            return
        rs = get_reward_preset("ad_ladder_v1")
        for raw in (raw_win, raw_loss):
            done = np.zeros(len(raw), dtype=bool)
            done[-1] = True
            trunc = np.zeros(len(raw), dtype=bool)
            for mix in (0.0, 0.35, 1.0):
                got = apply_terminal_mix_rewards(raw, heart_bonus=float(rs.heart_bonus), terminal_mix=mix)
                ref, _, _ = ramp_rewards(raw.astype(np.float32), done, trunc, rs, mix)
                np.testing.assert_allclose(got, ref, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
