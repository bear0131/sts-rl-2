"""Exercise the qualified learner's return function inside its execution environment."""

from importlib.util import find_spec
from types import SimpleNamespace
import unittest

import numpy as np


@unittest.skipUnless(find_spec("rl") and find_spec("env"), "requires the native training checkout")
class NativeWholeGameReturns(unittest.TestCase):
    def test_terminal_labels_preserve_combat_exit_and_episode_boundaries(self):
        import torch
        from env.core import vocab
        from rl.algorithms.room_returns import apply_room_returns

        combat = vocab.PHASE_VOCAB_INDEX["combat"]
        upper = next(v for v in vocab.PHASE_VOCAB_INDEX.values() if v != combat)
        observations = {
            "phase": np.array([upper, combat, combat, upper, upper, combat]).reshape(6, 1, 1),
            "act": np.zeros((6, 1, 1)), "floor": np.zeros((6, 1, 1)),
            "combat_exit_anchor": np.array([[0, 0], [0, 0], [1, 0], [0, 0], [0, 0], [0, 0]]).reshape(6, 1, 2),
        }
        def buffer(n):
            return SimpleNamespace(
                n_envs=1, observations={k: v[:n] for k, v in observations.items()},
                rewards=np.array([.1, .02, .03, 1., .1, .2])[:n, None],
                episode_starts=np.array([1, 0, 0, 0, 1, 0], dtype=bool)[:n, None],
                values=np.array([.8, .71, .67, .41, .51, .44])[:n, None],
                returns=np.empty((n, 1)), advantages=np.empty((n, 1)))

        def no_terminal_inference(_):
            self.fail("a completed game requested a rollout-tail prediction")

        model = SimpleNamespace(
            policy=SimpleNamespace(room_lambda=1., combat_value_target="pre-reward-anchor",
                                   predict_values=no_terminal_inference),
            device=torch.device("cpu"), logger=SimpleNamespace(record=lambda *_: None))
        complete = buffer(6)
        apply_room_returns(model, complete, complete=True)
        np.testing.assert_allclose(complete.returns[:, 0], [1.15, .69, 1.03, 1., .30, .20])
        model._last_obs = {k: v[3] for k, v in observations.items()}
        model._last_episode_starts = np.array([False])
        model.policy.predict_values = lambda _: torch.tensor([.41])
        cut = buffer(3)
        apply_room_returns(model, cut)
        np.testing.assert_allclose(cut.returns[:, 0], [.56, .69, .44])


if __name__ == "__main__":
    unittest.main()
