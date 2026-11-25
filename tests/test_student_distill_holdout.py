"""Offline student fitting keeps the holdout independent and the online Adam cadence."""

from collections import Counter
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from sts2.checkpoint import observation_digest
from sts2.decision.entity_action_playout import EntityBlock
from sts2.decision.upper_tokens import EXIT
from tools.student_distill_holdout import (
    compare,
    double_ffn,
    replay,
    split_games,
    update_groups,
)


class StudentHoldout(unittest.TestCase):
    def test_replay_uses_recorded_actions_and_verifies_endpoint(self):
        obs = [
            {
                "phase": np.array([EXIT]),
                "combat_legal": np.array(mask, dtype=bool),
                "combat_exit_anchor": np.array([0, 0]),
            }
            for mask in ([1, 1], [1, 0], [0, 1])
        ]

        class Game:
            env = SimpleNamespace(
                thick=SimpleNamespace(gc=SimpleNamespace(relic_ids=lambda: []))
            )

            def reset(self, seed):
                self.i = 0
                return obs[0]

            def step(self, action, *, previous_observation):
                self.i += 1
                return (
                    obs[self.i],
                    0,
                    False,
                    False,
                    {"simulator_transition": self.i == 2},
                )

        record = {
            "base": {
                "backend_seed": 12,
                "actions": [
                    {"kind": "thin", "action": 1},
                    {"kind": "thin", "action": 0},
                ],
            },
            "visible_observation_sha256": observation_digest(obs[-1]),
        }
        counts = Counter()
        roots = list(replay(record, Game(), 1, 23, counts))
        self.assertEqual([r[1:] for r in roots], [(12, 0, True)])
        self.assertEqual(
            counts, {"replayed_decisions": 2, "replayed_simulator_transitions": 1}
        )
        with self.assertRaisesRegex(ValueError, "mismatch"):
            list(
                replay(
                    dict(record, visible_observation_sha256="wrong"),
                    Game(),
                    1,
                    23,
                    Counter(),
                )
            )

    def test_split_by_game_seed_within_rank(self):
        seeds = [list(range(12)), list(range(24, 40))]
        split = split_games(seeds, 42)
        self.assertEqual([len(split.intersection(g)) for g in seeds], [3, 4])
        self.assertEqual(split, split_games([list(reversed(g)) for g in seeds], 42))
        with self.assertRaises(ValueError):
            split_games([[0, 1], [1, 2]], 42)

    def test_repeated_passes_preserve_only_training_rows_and_root_counts(self):
        ids = np.array([1, 3, 4, 9, 11])
        groups = list(
            update_groups(ids, total_choices=31, online_steps=4, updates=4, seed=19)
        )
        self.assertEqual([len(g) for g in groups], [8, 8, 7, 8])
        stream = np.concatenate(groups)
        for epoch in range(6):
            np.testing.assert_array_equal(
                np.sort(stream[epoch * 5 : (epoch + 1) * 5]), ids
            )
        self.assertIn(stream[-1], ids)

    def test_paired_difference_weights_roots_but_resamples_games(self):
        base = np.array([0.5, 0.5, 0.5, 0.5])
        current = np.array([0.25, 0.25, 0.25, 0.6])
        result = compare(base, current, np.array([5, 5, 5, 100]))
        self.assertAlmostEqual(result["change"], -0.1625)
        np.testing.assert_allclose(result["ci95"], [-0.25, 0.1])
        self.assertEqual((result["games_better"], result["games"]), (1, 2))

    def test_widening_preserves_function_and_existing_adam_moments(self):
        torch.manual_seed(9)
        block = EntityBlock(8, 2)
        x = torch.randn(5, 8)
        opt = torch.optim.Adam(block.parameters(), lr=0.001)

        def ffn():
            return block.ff2(torch.relu(block.ff1(x)))

        ffn().square().sum().backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        reference = ffn().detach()
        old = block.ff1.weight
        momentum = opt.state[old]["exp_avg"].clone()
        added = double_ffn([block], opt, 859012)
        self.assertEqual(added, 8 * 16 + 16 + 16 * 8)
        torch.testing.assert_close(ffn(), reference, rtol=0, atol=0)
        self.assertIs(block.ff1.original.weight, old)
        torch.testing.assert_close(opt.state[old]["exp_avg"], momentum)
        self.assertNotIn(block.ff2.extra.weight, opt.state)
        ffn().square().sum().backward()
        self.assertGreater(block.ff2.extra.weight.grad.norm().item(), 0.0)
        opt.step()
        self.assertEqual(opt.state[block.ff2.extra.weight]["step"].item(), 1)
        self.assertEqual(opt.state[old]["step"].item(), 2)


if __name__ == "__main__":
    unittest.main()
