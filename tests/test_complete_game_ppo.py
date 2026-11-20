from types import SimpleNamespace
import unittest

import numpy as np

from tools.complete_game_ppo import ROW_FIELDS, compact, distributed_cut_metrics, offset_diagnostic, optimizer_groups, reserve
from tools.monitor_lineage import original_continuation, original_saved_round


class CompleteGamePPO(unittest.TestCase):
    def test_only_played_rows_and_their_teacher_survive_compaction(self):
        arr = np.zeros((2, 3), np.float32)
        buffer = SimpleNamespace(**{k: arr.copy() for k in ROW_FIELDS}, observations={
            "phase": arr[..., None].copy(), "combat_exit_anchor": np.zeros((2, 3, 2), bool)})
        reserve(buffer, 6, 3)
        lengths = np.array([3, 1, 5])
        buffer.episode_starts.fill(0)
        buffer.episode_starts[0] = 1
        buffer.rewards.fill(np.nan)
        for slot, n in enumerate(lengths):
            buffer.rewards[:n, slot] = np.arange(n)+10*slot
        buffer.search_targets = {(1, 2): "teacher"}
        buffer.search_actions = {(2, 0): (123, -.5), (1, 2): (33, -.1)}
        np.testing.assert_array_equal(compact(buffer, lengths), [0, 3, 4, 9])
        self.assertEqual(buffer.search_targets, {(5, 0): "teacher"})
        self.assertEqual(buffer.search_actions, {(2, 0): (123, -.5), (5, 0): (33, -.1)})
        np.testing.assert_array_equal(buffer.rewards[:, 0], [0, 1, 2, 10, 20, 21, 22, 23, 24])
        self.assertEqual((buffer.pos,buffer.buffer_size,buffer.n_envs), (9,9,1))

    def test_global_batch_and_true_sample_weight_with_unequal_rank_lengths(self):
        for counts, batch in [([17, 6], 8), ([20, 21], 8), ([3, 4, 2], 9),
                              ([140100,135000],16384), ([10],8), ([1,10],4)]:
            schedule = optimizer_groups(counts, batch)
            np.testing.assert_array_equal(np.sum(schedule, axis=0), counts)
            self.assertTrue(all(min(group) >= 1 for group in schedule))
            for group in schedule:
                values = [np.arange(n)+100*i for i,n in enumerate(group)]
                gradient = np.mean([v.mean()*len(group)*len(v)/sum(group) for v in values])
                self.assertAlmostEqual(gradient, np.concatenate(values).mean())
        self.assertEqual([sum(g) for g in optimizer_groups([140100,135000],16384)],
                         [16384]*16 + [12956])

    def test_hypothetical_cut_uses_only_the_remaining_rewards_in_that_game(self):
        buffer = SimpleNamespace(rewards=np.array([[0.], [1.], [2.], [10.]]),
            values=np.array([[0.], [1.5], [4.], [100.]]),
            observations={"phase": np.zeros((4,1,1)), "combat_exit_anchor": np.zeros((4,1,2), bool)})
        result = offset_diagnostic(buffer, [0,3,4], 2, [1, 1], 0)
        self.assertEqual(result["fresh/combat"], dict(cuts=1,error_sum=2.,absolute_error_sum=2.,squared_error_sum=4.))
        self.assertEqual(result["slot_grid/combat"], dict(cuts=1,error_sum=-1.5,absolute_error_sum=1.5,squared_error_sum=2.25))
        self.assertEqual(result["slot_grid/terminal"], dict(cuts=2,error_sum=0.,absolute_error_sum=0.,squared_error_sum=0.))
        def pair(local):
            other = {"slot_grid/combat/cuts": 2, "slot_grid/combat/squared_error_sum": 2.,
                     "slot_grid/combat/absolute_error_sum": 2., "slot_grid/combat/error_sum": -2.}
            return {k: (v+other.get(k, 0))/2 for k, v in local.items()}
        pooled = distributed_cut_metrics(result, pair, 2)
        self.assertEqual(pooled["episode_rollout/cuts/slot_grid/combat/count"], 3)
        self.assertAlmostEqual(pooled["episode_rollout/cuts/slot_grid/combat/mse"], 4.25/3)

    def test_monitor_uses_real_actions_and_validates_every_optimizer_group(self):
        state = dict(rows=[dict(rollout_round=501,global_timesteps=1000)], history_through=501,
                     history_step=1000, target_round=None, rollout_mode="complete_games")
        config = dict(iteration_steps=512,run_id="games",rollout_mode="complete_games")
        row = dict(rollout_round=502,global_timesteps=1289,transitions_global=289,
                   ppo_game_update=dict(global_batch_sizes=[200,89]),optimizer_steps=2,
                   games_per_rollout_global=5,ppo_game_collection_rank=dict(rollout_tail_bootstraps=0))
        row.update({"episode_rollout/completed_games_global":5,"episode_rollout/censored_games_global":0,
                    "game/episodes_window":400,"game/win_rate":.4})
        rows = original_continuation(state,[row],config)
        self.assertEqual(rows[0]["training_wins"],160)
        self.assertEqual(original_saved_round(state,1289,512),502)
        self.assertEqual(original_saved_round(state,1200,512),501)
        with self.assertRaises(ValueError):
            original_continuation(state,[dict(row,transitions_global=290)],config)


if __name__ == "__main__":
    unittest.main()
