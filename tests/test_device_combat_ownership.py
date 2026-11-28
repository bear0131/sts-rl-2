import unittest
from collections import Counter
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from sts2.game import native_actions
from sts2.game.vocab import PHASE_VOCAB_INDEX
from tests.integration.device_combat_reference import ResidentCombat


def observation(phase, *, anchor=False):
    return {"phase": np.array([PHASE_VOCAB_INDEX[phase]]), "combat_exit_anchor": np.array([anchor])}


class DeviceCombatOwnership(unittest.TestCase):
    def test_rejects_whole_mixed_batch_before_import_or_rng(self):
        owner = ResidentCombat.__new__(ResidentCombat)
        owner.actor = Mock()
        owner.bridge = Mock()
        batch = [observation("combat"), observation("combat_reward"), observation("map"),
                 observation("combat", anchor=True), observation("combat_reward")]
        with self.assertRaisesRegex(RuntimeError, "combat_reward=2, exit_anchor=1, map=1"):
            owner.prepare(batch)
        owner.actor.admit.assert_not_called()
        owner.actor.draw.assert_not_called()
        owner.bridge.assert_not_called()

    def test_live_action_and_unsupported_boundaries_never_call_a_host_game(self):
        for outcome, limit, expected in ((0, 3, None), (2, 3, "GPU room settlement"), (0, 1, "GPU episode reset")):
            with self.subTest(outcome=outcome, limit=limit):
                env = SimpleNamespace(_episode_action_journal=[], _nosl_cpp_pending=None)
                game = SimpleNamespace(env=env, steps=0, max_steps=limit)
                owner = ResidentCombat.__new__(ResidentCombat)
                owner.games = [game]
                owner.slots = {0: {"prefix": native_actions.SPLIT_MODE}}
                owner.inputs = {0: (np.array([0], dtype=np.int32),)}
                owner.arena = SimpleNamespace(versions={0: (4, 7)})
                successor = {"example": np.array([19])}
                owner.published = lambda slots: ({0: successor}, {0: outcome})
                owner.counts = Counter()
                if expected:
                    with self.assertRaisesRegex(RuntimeError, expected):
                        owner.advance([0], [None])
                    self.assertEqual(env._episode_action_journal, [])
                else:
                    result = owner.advance([0], [None])
                    self.assertIs(result[0][0], successor)
                    self.assertEqual(owner.arena.versions[0], (4, 8))
                    self.assertEqual(game.steps, 1)
                    self.assertEqual(owner.counts["resident_real_native"], 1)
