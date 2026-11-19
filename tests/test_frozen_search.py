from collections import Counter
import importlib.util
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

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

    @patch("builtins.print")
    def test_exit_score_is_opt_in_and_requires_search(self, _print):
        base = ["sts2.evaluate", "checkpoint", "--seed", "19"]
        flag = ["--combat-exit-evaluator", "hp-boss-win"]
        for extra, expected in [([], "learned"), (flag, "hp-boss-win")]:
            with patch("sys.argv", base + ["--kernels", "kernels"] + extra), \
                    patch("sts2.evaluate.evaluate_search", return_value={}) as search:
                main()
                self.assertEqual(search.call_args.kwargs["combat_exit_evaluator"], expected)
        with patch("sys.argv", base + flag), patch("sys.stderr"), self.assertRaises(SystemExit):
            main()

    @unittest.skipUnless(torch.cuda.is_available() and importlib.util.find_spec("triton"),
                         "requires the CUDA search runtime")
    def test_manual_scoring_keeps_terminal_values_and_bootstraps_only_cutoffs(self):
        from sts2.search.frame_pipeline import FramePipeline

        device = torch.device("cuda")
        values = torch.tensor([.75, float("nan"), .5, 1., 0., float("nan")], device=device)
        owners = torch.tensor([0, 0, 0, 1, 1, 1], device=device)
        pool = SimpleNamespace(
            budget_cap=3, bank=[{"budget": 3}, {"budget": 3}], values=values,
            outcomes=torch.tensor([1, 0, 3, 1, 2, 0], device=device), job_roots=owners,
            upload=lambda jobs, dtype: torch.as_tensor(jobs.astype(dtype), device=device),
        )

        def bootstrap(rows, roots):
            self.assertEqual(rows.tolist(), [1, 5])
            self.assertEqual(roots.tolist(), [0, 1])
            values[rows.long()] = .375

        pipeline = SimpleNamespace(pool=pool, F=16, counts=Counter(), bootstrap_cutoffs=Mock(side_effect=bootstrap))
        FramePipeline.complete_values(pipeline, [SimpleNamespace(slot=0), SimpleNamespace(slot=1)], terminal_hp=True)
        pipeline.bootstrap_cutoffs.assert_called_once()
        self.assertEqual(values.tolist(), [.75, .375, .5, 1., 0., .375])
        self.assertEqual((pipeline.counts["manual_exit_rows"], pipeline.counts["cutoff_rows"]), (4, 2))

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
