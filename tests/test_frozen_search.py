import unittest
from unittest.mock import patch

import numpy as np

from sts2.evaluate import FrozenStreams, main
from sts2.game.vocab import PHASE_VOCAB_INDEX
from sts2.search.randoms import GameRandomStreams


class FrozenSearch(unittest.TestCase):
    @patch("builtins.print")
    def test_cli_selects_evaluation_temperature_with_search(self, _print):
        base = ["sts2.evaluate", "checkpoint", "--seed", "19"]
        for extra, expected in [([], 0.5), (["--upper-temperature", "1"], 1.0)]:
            with patch("sys.argv", base + ["--kernels", "kernels"] + extra), \
                    patch("sts2.evaluate.evaluate_search", return_value={}) as search:
                main()
                self.assertEqual(search.call_args.kwargs["upper_temperature"], expected)
        with patch("sys.argv", base), patch("sts2.evaluate.evaluate", return_value={}) as greedy:
            main()
            greedy.assert_called_once()

    def test_sampling_temperature_uses_the_current_phase_and_preserves_the_rng(self):
        obs = [{"phase": [PHASE_VOCAB_INDEX["map"]]}]
        rng = FrozenStreams(81, 234, obs, 0.5)
        reference = GameRandomStreams(81, 234, 1)
        p = np.array([0.35, 0, 0.65])
        for phase in ("map", "combat", "combat_reward", "combat"):
            obs[0] = {"phase": [PHASE_VOCAB_INDEX[phase]]}
            expected = p if phase == "combat" else p**2
            self.assertEqual([rng.action(0, p) for _ in range(100)],
                             [reference.action(0, expected) for _ in range(100)])
        self.assertEqual(rng.nonce(0), reference.nonce(0))

    def test_invalid_upper_temperature(self):
        for t in (0.0, -1.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                FrozenStreams(1, 1, [{"phase": [0]}], t)
