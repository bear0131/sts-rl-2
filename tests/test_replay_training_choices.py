import unittest
from types import SimpleNamespace

import numpy as np
import torch

from sts2.checkpoint import observation_digest
from sts2.decision.upper_tokens import EXIT
from tools.replay_training_choices import choices_and_gaps, episode_draws, recorded_rows


class TrainingChoiceReplay(unittest.TestCase):
    def test_short_long_empty_and_unrelated_random_streams(self):
        rng = np.random.default_rng(27)
        before = rng.bit_generator.state
        draws = rng.random(8)
        after = rng.bit_generator.state
        for length, offset, expected in ((3, 0, draws[5:]), (11, 3, draws), (0, 0, draws[8:])):
            with self.subTest(length=length):
                first, actual = episode_draws(before, after, 8, length)
                self.assertEqual(first, offset)
                np.testing.assert_array_equal(actual, expected)
        rng.random()
        with self.assertRaisesRegex(ValueError, "one uniform"):
            episode_draws(before, rng.bit_generator.state, 8, 2)

    def test_action_masks_cdf_boundary_and_distance(self):
        logits = torch.tensor([[-torch.inf, 0., -torch.inf, 0.]]).repeat(4, 1)
        actual = np.array([1, 1, 1, 3])
        uniforms = np.array([0., .5, .9, .2])
        result = choices_and_gaps(logits, actual, uniforms)
        self.assertEqual([x[0] for x in result], [1, 3, 3, 1])
        np.testing.assert_allclose([x[1] for x in result], [0., 0., .4, .3], atol=1e-12)

    def test_actual_journal_alignment_and_scope_across_anchor_switch(self):
        rng = np.random.default_rng(33)
        before = rng.bit_generator.state
        draws = rng.random(8)
        obs = {"phase": np.array([EXIT]), "combat_legal": np.array([True, True]),
               "combat_exit_anchor": np.array([False]), "combat_is_boss": np.array([True])}
        transitions = []
        step = transitions.append
        env = SimpleNamespace(_obs=lambda: obs, _step_impl=step,
                              thick=SimpleNamespace(gc=SimpleNamespace(relic_ids=lambda: [])))

        def restore(record):
            for action in record["base"]["actions"]:
                env._step_impl(action["action"])
            return obs

        episode = {
            "base": {"actions": [{"kind": "thin", "action": a} for a in (0, 1, 1)]},
            "wrappers": [{"kind": "time_limit", "state": {"elapsed_steps": 3}}],
            "visible_observation_sha256": observation_digest(obs),
        }
        previous = {"signature": {"config": {"horizon": 8, "anchor_round": 65}}, "rng": [before]}
        current = {"rank": 0, "games": [episode], "rng": [rng.bit_generator.state]}
        game = SimpleNamespace(env=env, restore=restore)
        for n, scope in ((64, "control"), (65, "boss")):
            with self.subTest(n=n):
                current["round"] = n
                rows, verified, forced = recorded_rows(game, previous, current, slot_stride=1,
                                                       action_stride=1, tail=2)
                self.assertEqual((verified, forced), (1, 0))
                self.assertEqual([r[2:6] for r in rows], [(6, 1, draws[6], scope), (7, 1, draws[7], scope)])
                self.assertIs(env._step_impl, step)
        self.assertEqual(transitions, [0, 1, 1, 0, 1, 1])
