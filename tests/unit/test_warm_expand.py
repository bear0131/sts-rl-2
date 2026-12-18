"""Unit tests for sts2.v2.warm_expand (USER-9c6cda27 cold-start-free slot expansion)."""

from __future__ import annotations

import unittest
import numpy as np

from sts2.v2.warm_expand import (
    build_burnin_init_replay,
    merge_warm_env_replay,
    stagger_warm_env_replay,
    summarize_slot_infos,
)


def _make_fake_replay(
    n: int,
    n_mid: int,
    seed_base: int,
    *,
    action_len: int = 0,
    start_act_mid: int = 3,
    pool_rng: int = 12345,
) -> dict:
    n_full = n - n_mid
    mask = np.zeros(n, dtype=np.uint8)
    mask[n_full:] = 1
    ep_seeds = np.arange(seed_base, seed_base + n, dtype=np.uint64)
    nx_seeds = np.arange(seed_base + 10000, seed_base + 10000 + n, dtype=np.uint64)
    start_acts = np.ones(n, dtype=np.int8)
    if action_len > 0:
        start_acts[n_full:] = start_act_mid
    offs = np.arange(n + 1, dtype=np.int32) * int(action_len)
    acts = np.arange(n * action_len, dtype=np.int32) + seed_base % 97
    return {
        "format": "sts2-v2-env-replay-v1",
        "num_envs": n,
        "ascension": 20,
        "character": "ironclad",
        "run_rules_version": 2,
        "mid_start_mask": mask,
        "episode_seeds": ep_seeds,
        "next_seeds": nx_seeds,
        "heavenly_punishment_start_actions": np.zeros(n, dtype=np.int32),
        "episode_rewards": np.linspace(0.0, 5.0, n, dtype=np.float32),
        "fork_steps": np.full(n, -1, dtype=np.int32),
        "fork_redet_nonces": np.zeros(n, dtype=np.uint64),
        "fork_redet_versions": np.zeros(n, dtype=np.int8),
        "fork_prefix_hp_starts": np.zeros(n, dtype=np.int32),
        "start_acts": start_acts,
        "action_offsets": offs,
        "action_history": acts,
        "mid_start_enabled": True,
        "mid_start_max_per_bucket": 1024,
        "mid_start_max_uses": 2,
        "mid_start_min_bucket": 16,
        "mid_start_rng_state": pool_rng,
        "mid_start_weights": np.array([1.0, 1.0, 1.0], dtype=np.float64),
        "pool_action_history": np.array([1, 2, 3, 4], dtype=np.int32),
        "pool_action_offsets": np.array([0, 2, 4], dtype=np.int32),
        "pool_acts": np.array([2, 3], dtype=np.int8),
        "pool_hp_starts": np.array([70, 65], dtype=np.int32),
        "pool_seeds": np.array([101, 102], dtype=np.uint64),
        "pool_uses_left": np.array([2, 1], dtype=np.int32),
    }


class WarmExpandTests(unittest.TestCase):
    def test_build_and_merge_preserves_old_bitexact_and_staggers_new_slots(self):
        old_r = _make_fake_replay(8, 3, seed_base=1000, action_len=4, start_act_mid=3, pool_rng=999)
        target_fresh = _make_fake_replay(16, 6, seed_base=100000, action_len=0, pool_rng=111)
        burn_fresh = _make_fake_replay(8, 3, seed_base=500000, action_len=0, pool_rng=222)

        burn_init, add_full, add_mid = build_burnin_init_replay(
            old_r, target_fresh, burn_fresh, burn_mid_rng_seed=77777
        )
        self.assertEqual((add_full, add_mid), (5, 3))
        # Burn init gets exact disjoint seeds [8:16] from target_fresh and copy of old pool
        np.testing.assert_array_equal(burn_init["episode_seeds"], target_fresh["episode_seeds"][8:16])
        np.testing.assert_array_equal(burn_init["next_seeds"], target_fresh["next_seeds"][8:16])
        np.testing.assert_array_equal(burn_init["pool_seeds"], old_r["pool_seeds"])
        self.assertEqual(burn_init["mid_start_rng_state"], 77777)

        # Simulate 3 staggered post-burn snapshots with distinct per-snapshot action lengths & seeds
        snaps = []
        for s_idx in range(3):
            sn = _make_fake_replay(
                8, 3, seed_base=200000 + s_idx * 1000, action_len=5 + s_idx, start_act_mid=2 + (s_idx % 3)
            )
            sn["next_seeds"] = target_fresh["next_seeds"][8:16] + np.uint64(100 * (s_idx + 1))
            snaps.append(sn)

        snap_choices = [0, 1, 2, 0, 2, 1, 2, 0]
        merged, old_dsts, new_dsts = merge_warm_env_replay(old_r, target_fresh, snaps, snap_choices)
        self.assertEqual(len(old_dsts), 8)
        self.assertEqual(len(new_dsts), 8)
        self.assertEqual(merged["num_envs"], 16)
        # Original pool & RNG preserved bit-exact
        self.assertEqual(merged["mid_start_rng_state"], 999)
        np.testing.assert_array_equal(merged["pool_seeds"], old_r["pool_seeds"])
        # Old full slots [0..4] and old mid slots [10..12] preserved bit-exact
        for dst, src in zip(old_dsts, [0, 1, 2, 3, 4, 5, 6, 7]):
            self.assertEqual(int(merged["episode_seeds"][dst]), int(old_r["episode_seeds"][src]))
            self.assertEqual(int(merged["next_seeds"][dst]), int(old_r["next_seeds"][src]))
            a0, a1 = int(merged["action_offsets"][dst]), int(merged["action_offsets"][dst + 1])
            oa0, oa1 = int(old_r["action_offsets"][src]), int(old_r["action_offsets"][src + 1])
            np.testing.assert_array_equal(merged["action_history"][a0:a1], old_r["action_history"][oa0:oa1])
        # New slots receive exact chosen staggered snapshot state & non-empty warm action histories
        for j, dst in enumerate(new_dsts):
            chosen_sn = snaps[snap_choices[j]]
            self.assertEqual(int(merged["episode_seeds"][dst]), int(chosen_sn["episode_seeds"][j]))
            a0, a1 = int(merged["action_offsets"][dst]), int(merged["action_offsets"][dst + 1])
            self.assertEqual(a1 - a0, 5 + snap_choices[j])

    def test_merge_rejects_seed_overlap(self):
        old_r = _make_fake_replay(4, 1, seed_base=1000, action_len=2)
        target_fresh = _make_fake_replay(8, 2, seed_base=100000, action_len=0)
        sn = _make_fake_replay(4, 1, seed_base=200000, action_len=3)
        sn["next_seeds"][0] = old_r["next_seeds"][0]  # force collision
        with self.assertRaises(ValueError):
            merge_warm_env_replay(old_r, target_fresh, [sn], [0, 0, 0, 0])

    def test_summarize_slot_infos(self):
        infos = [
            {"seed": 1, "act": 1, "floor": 5, "hp": 70, "gold": 99, "phase": 1, "start_act": 1},
            {"seed": 2, "act": 3, "floor": 42, "hp": 60, "gold": 200, "phase": 0, "start_act": 2},
        ]
        s = summarize_slot_infos(infos, [10, 55])
        self.assertEqual(s["count"], 2)
        self.assertEqual(s["act_pct"]["1"], 50.0)
        self.assertEqual(s["act_pct"]["3"], 50.0)
        self.assertEqual(s["start_source_pct"]["natural_act1"], 50.0)
        self.assertEqual(s["start_source_pct"]["mid_total"], 50.0)
        self.assertEqual(s["state_diversity_pct"], 100.0)

    def test_stagger_warm_env_replay_refresh_all(self):
        snaps = [
            _make_fake_replay(8, 3, seed_base=500000 + k * 100, action_len=4 + k)
            for k in range(3)
        ]
        snaps[-1]["mid_start_rng_state"] = 999999
        choices = [0, 2, 1, 0, 2, 1, 2, 0]
        refreshed = stagger_warm_env_replay(snaps, choices)
        self.assertEqual(int(refreshed["num_envs"]), 8)
        self.assertEqual(int(refreshed["mid_start_rng_state"]), 999999)
        for i, c in enumerate(choices):
            self.assertEqual(int(refreshed["episode_seeds"][i]), int(snaps[c]["episode_seeds"][i]))
            a0, a1 = int(refreshed["action_offsets"][i]), int(refreshed["action_offsets"][i + 1])
            self.assertEqual(a1 - a0, 4 + c)


if __name__ == "__main__":
    unittest.main()
