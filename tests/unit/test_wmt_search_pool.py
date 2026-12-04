"""Native C++ CombatSearchPool regression & zero-leakage tests for Wave-WMT."""

from __future__ import annotations

import unittest
import numpy as np

import sts_v2_native as nv


def _advance_to_multi_action_combat(env: nv.VecStsEnv, slot: int = 0, max_steps: int = 200) -> int:
    """Step `slot` until it reaches an undecided combat decision with >= 2 legal actions."""
    slot_arr = np.array([slot], dtype=np.int32)
    for _ in range(max_steps):
        phases = env.get_phases_and_versions()[0]
        ph = int(phases[slot])
        if ph == 1:  # kPhaseCombat
            cobs = env.encode_combat_batch(slot_arr)
            if int(cobs["n_legal"][0]) >= 2:
                return int(cobs["n_legal"][0])
            aid = int(cobs["legal_action_id"][0, 0])
            env.test_step_slot(slot, aid, True)
        elif ph == 2:  # kPhaseExitAnchor
            env.test_step_slot(slot, 0, True)
        else:
            uobs = env.encode_upper_batch(slot_arr)
            aid = int(uobs["legal_action_id"][0, 0])
            env.test_step_slot(slot, aid, True)
    raise RuntimeError("Failed to reach multi-action combat root")


class TestCombatSearchPool(unittest.TestCase):
    def test_isolation_duplicate_blocking_multiworld_and_subtree_carry(self) -> None:
        env = nv.VecStsEnv(2, 20, 424242, 4, nv.RewardConfig())
        n_legal = _advance_to_multi_action_combat(env, 0)
        self.assertGreaterEqual(n_legal, 2)

        slots = np.array([0], dtype=np.int32)
        obs_before = env.encode_combat_batch(slots)

        pool = nv.CombatSearchPool(2, max_nodes=24, max_worlds=4, max_forced_chain=8)
        w0_nonces = np.array([100001], dtype=np.uint64)
        root_obs = pool.reset_roots(env, slots, w0_nonces)
        self.assertEqual(int(root_obs["n_legal"][0]), n_legal)
        np.testing.assert_array_equal(
            root_obs["legal_action_id"][0, :n_legal],
            obs_before["legal_action_id"][0, :n_legal],
        )

        # Wave 0 available edges: n_legal in world 0 + n_legal virtual new-world edges
        avail0 = pool.get_available_edges(slots, allow_new_world=True)
        self.assertEqual(len(avail0["node_idx"]), 2 * n_legal)
        self.assertEqual(int((avail0["is_new_world"] == 0).sum()), n_legal)
        self.assertEqual(int((avail0["is_new_world"] == 1).sum()), n_legal)

        # Wave 1: 2 distinct root actions in world 0 + 1 duplicate (must be blocked!) + 1 new world
        res1 = pool.expand_batch(
            env,
            slot_ids=np.array([0, 0, 0, 0], dtype=np.int32),
            parent_nodes=np.array([0, 0, 0, 0], dtype=np.int32),
            legal_indices=np.array([0, 1, 0, 0], dtype=np.int32),
            world_ids=np.array([0, 0, 0, -1], dtype=np.int32),
            open_new_world=np.array([0, 0, 0, 1], dtype=np.int8),
            world_nonces=np.array([0, 0, 0, 200002], dtype=np.uint64),
            wave_idx=1,
        )
        self.assertEqual(int(res1["new_node_ids"][0]), 1)
        self.assertEqual(int(res1["new_node_ids"][1]), 2)
        self.assertEqual(int(res1["new_node_ids"][2]), -1, "Duplicate edge in same wave was NOT blocked!")
        self.assertEqual(int(res1["new_node_ids"][3]), 3)
        self.assertEqual(int(res1["world_ids"][3]), 1)
        self.assertGreaterEqual(int(res1["atomic_steps"][0]), 1)

        # Real env must NOT be mutated a single bit by simulations!
        obs_after = env.encode_combat_batch(slots)
        for k in ["player_flt", "hand_id", "enemy_int", "enemy_flt", "legal_action_id"]:
            np.testing.assert_array_equal(obs_before[k], obs_after[k], err_msg=f"Real env mutated on {k}!")

        # Depth-2 expansion from node 1 if MID_COMBAT
        if int(res1["node_types"][0]) == 1 and int(res1["mid_obs"]["n_legal"][0]) > 0:
            res2 = pool.expand_batch(
                env,
                slot_ids=np.array([0], dtype=np.int32),
                parent_nodes=np.array([1], dtype=np.int32),
                legal_indices=np.array([0], dtype=np.int32),
                world_ids=np.array([0], dtype=np.int32),
                open_new_world=np.array([0], dtype=np.int8),
                world_nonces=np.array([0], dtype=np.uint64),
                wave_idx=2,
            )
            self.assertEqual(int(res2["new_node_ids"][0]), 4)
            self.assertEqual(int(res2["depths"][0]), 2)
            self.assertEqual(int(res2["world_ids"][0]), 0)
            self.assertEqual(int(res2["root_action_slots"][0]), 0)

        # Persistent-WMT match_subtree_after_commit on a deterministic play (Strike/Defend/Bash)
        legal_ids = root_obs["legal_action_id"][0, :n_legal]
        play_slots = [i for i, aid in enumerate(legal_ids) if 1 <= int(aid) <= 60]
        self.assertTrue(len(play_slots) > 0, "Expected at least one starter card play")
        ps = play_slots[0]
        if ps not in (0, 1):
            pool.expand_batch(
                env,
                slot_ids=np.array([0], dtype=np.int32),
                parent_nodes=np.array([0], dtype=np.int32),
                legal_indices=np.array([ps], dtype=np.int32),
                world_ids=np.array([0], dtype=np.int32),
                open_new_world=np.array([0], dtype=np.int8),
                world_nonces=np.array([0], dtype=np.uint64),
                wave_idx=3,
            )
        env.test_step_slot(0, int(legal_ids[ps]), False)
        phases_post = env.get_phases_and_versions()[0]
        if int(phases_post[0]) == 1:
            kept = pool.match_subtree_after_commit(env, 0, ps)
            self.assertGreaterEqual(len(kept), 1, "Starter deterministic play should match cached subtree!")

    def test_zero_hidden_draw_and_runic_dome_leakage(self) -> None:
        """Codex gold-standard POMDP zero-leakage test:
        Clone slot 0 -> slot 1, scramble slot 1's REAL hidden draw pile & RNG via
        test_redeterminize_slot(1, 987654321). Under the same world0_nonce,
        reset_roots + expand_batch(END_TURN) MUST produce bit-for-bit identical child obs!
        """
        env = nv.VecStsEnv(2, 20, 999111, 2, nv.RewardConfig())
        _advance_to_multi_action_combat(env, 0)
        env.clone_slot(0, 1)
        # Scramble slot 1's hidden draw pile order and hidden combat RNGs!
        env.test_redeterminize_slot(1, 987654321)

        pool = nv.CombatSearchPool(2, max_nodes=16, max_worlds=2)
        slots = np.array([0, 1], dtype=np.int32)
        nonces = np.array([777888999, 777888999], dtype=np.uint64)
        robs = pool.reset_roots(env, slots, nonces)
        np.testing.assert_array_equal(robs["hand_id"][0], robs["hand_id"][1])

        # Find END_TURN (action_id == 0) so expanding draws 5 cards from draw pile!
        end_idx = int(np.where(robs["legal_action_id"][0, : int(robs["n_legal"][0])] == 0)[0][0])
        res = pool.expand_batch(
            env,
            slot_ids=np.array([0, 1], dtype=np.int32),
            parent_nodes=np.array([0, 0], dtype=np.int32),
            legal_indices=np.array([end_idx, end_idx], dtype=np.int32),
            world_ids=np.array([0, 0], dtype=np.int32),
            open_new_world=np.array([0, 0], dtype=np.int8),
            world_nonces=np.array([0, 0], dtype=np.uint64),
            wave_idx=1,
        )
        self.assertEqual(int(res["node_types"][0]), int(res["node_types"][1]))
        if res["mid_obs"] is not None and len(res["mid_query_idx"]) == 2:
            for k in ["player_flt", "hand_id", "hand_flt", "enemy_int", "enemy_flt", "legal_action_id"]:
                np.testing.assert_array_equal(
                    res["mid_obs"][k][0],
                    res["mid_obs"][k][1],
                    err_msg=f"Hidden draw/RNG leakage detected in {k}!",
                )

        # Also test Runic Dome zero intent leakage! (Add Runic Dome BEFORE entering combat so bc sees it!)
        env_d = nv.VecStsEnv(2, 20, 999222, 2, nv.RewardConfig())
        dome_id = nv.relic_id_by_name("RUNIC_DOME")
        env_d.test_add_relic(0, dome_id, -1)
        _advance_to_multi_action_combat(env_d, 0)
        env_d.clone_slot(0, 1)
        # Give slot 0 and slot 1 DIFFERENT hidden current monster moves (moveHistory[0]) while keeping [1..2] identical!
        env_d.test_set_monster_moves(0, 0, 1, -1, -1)
        env_d.test_set_monster_moves(1, 0, 2, -1, -1)
        pool_d = nv.CombatSearchPool(2, max_nodes=16, max_worlds=2)
        robs_d = pool_d.reset_roots(env_d, slots, nonces)
        np.testing.assert_array_equal(robs_d["enemy_int"][0], robs_d["enemy_int"][1])
        end_idx_d = int(np.where(robs_d["legal_action_id"][0, : int(robs_d["n_legal"][0])] == 0)[0][0])
        res_d = pool_d.expand_batch(
            env_d,
            slot_ids=np.array([0, 1], dtype=np.int32),
            parent_nodes=np.array([0, 0], dtype=np.int32),
            legal_indices=np.array([end_idx_d, end_idx_d], dtype=np.int32),
            world_ids=np.array([0, 0], dtype=np.int32),
            open_new_world=np.array([0, 0], dtype=np.int8),
            world_nonces=np.array([0, 0], dtype=np.uint64),
            wave_idx=1,
        )
        self.assertEqual(int(res_d["node_types"][0]), int(res_d["node_types"][1]))
        if res_d["mid_obs"] is not None and len(res_d["mid_query_idx"]) == 2:
            for k in ["player_flt", "hand_id", "enemy_int", "enemy_flt"]:
                np.testing.assert_array_equal(
                    res_d["mid_obs"][k][0],
                    res_d["mid_obs"][k][1],
                    err_msg=f"Runic Dome hidden intent leakage detected in {k}!",
                )


if __name__ == "__main__":
    unittest.main()
