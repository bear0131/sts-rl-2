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
        for extra, expected in [([], "learned"), (flag, "hp-boss-win"),
                                (["--combat-exit-evaluator", "learned-hp-only"], "learned-hp-only")]:
            with patch("sys.argv", base + ["--kernels", "kernels"] + extra), \
                    patch("sts2.evaluate.evaluate_search", return_value={}) as search:
                main()
                self.assertEqual(search.call_args.kwargs["combat_exit_evaluator"], expected)
        with patch("sys.argv", base + flag), patch("sys.stderr"), self.assertRaises(SystemExit):
            main()

    @unittest.skipUnless(importlib.util.find_spec("gpu_search_bridge"), "requires the native collector")
    def test_fight_openings_are_owned_by_the_battle_across_rollouts(self):
        from sts2.decision.deck_latent import RunContextEncoder
        from sts2.learning.collect import FightOpeningAnchors

        tracker = FightOpeningAnchors(2)
        keys = (*RunContextEncoder.keys, "run_keys", "gold", "potions", "relic_counters")
        obs = {k: np.zeros(1, np.float32) for k in keys}
        obs["combat_exit_anchor"] = np.zeros(2, np.float32)
        first, second = object(), object()
        opening = tracker.observe(0, first, obs)
        for key in keys:
            obs[key][:] = 1
        self.assertIs(tracker.observe(0, first, obs), opening)
        for key in keys:
            self.assertEqual(opening[key].item(), 0)
        np.testing.assert_array_equal(opening["combat_exit_anchor"], [1, 0])
        self.assertEqual(tracker.observe(1, second, obs)["gold"].item(), 1)
        self.assertIsNone(tracker.observe(0, None, obs))
        self.assertEqual(tracker.observe(0, second, obs)["gold"].item(), 1)
        self.assertEqual(tracker.fights, 3)

    @unittest.skipUnless(torch.cuda.is_available() and importlib.util.find_spec("triton"),
                         "requires the CUDA search runtime")
    def test_hp_only_forwards_opening_context_and_only_branch_hp_for_both_exit_kinds(self):
        from sts2.search.frame_pipeline import FramePipeline

        opening = dict(potions=np.array([2, 3, 0, 0, 0]), gold=np.array([.2]), relics=np.array([1]),
                       relic_counters=np.array([.1]), run_keys=np.array([1, 0, 0]),
                       combat_exit_anchor=np.array([1, 0]), outer_deck_misc=np.array([.15]))
        pool = SimpleNamespace(
            bank=[{"budget": 3, "anchor_opening": opening}], budget_cap=3,
            flat=SimpleNamespace(core=SimpleNamespace(context=SimpleNamespace(keys=("relics", "outer_deck_misc"))),
                                 input_tables=SimpleNamespace(bindings=None)),
            job_roots=torch.zeros(3, dtype=torch.int32, device="cuda"), outcomes=torch.tensor([1, 3, 2], device="cuda"),
            values=torch.zeros(3, device="cuda"), upload=lambda x, dtype: torch.as_tensor(x.astype(dtype), device="cuda"),
            root_relics=torch.tensor([[1]], device="cuda"), root_counters=None, arena=None,
            active_count=0, dynamic_context_roots={0})
        def pack(name, args, sizes, grid):
            self.assertEqual(name, "deck_anchor_inputs")
            raw = args[-1]
            raw[0] = 9
            raw[1] = 8
            raw[:, :2] = torch.tensor([[.25, .4], [.3, .45]], device="cuda")

        for grouped in (True, False):
            deck = Mock(worker_snapshot=grouped, native_anchor_cache=True)
            inference = Mock(deck=deck)
            inference.search_context.return_value.anchor = torch.tensor([[.625]])
            deck.grouped_anchor_values.return_value = inference.anchor_values.return_value = np.array([.3, .7])
            pipeline = SimpleNamespace(pool=pool, F=8, counts=Counter(), completion_inference=lambda: inference,
                                       modules=SimpleNamespace(launch=pack))
            FramePipeline.complete_values(pipeline, [SimpleNamespace(slot=0)], opening_only=True)
            np.testing.assert_allclose(inference.search_context.call_args.args[0]["outer_deck_misc"], [[.15]])
            if grouped:
                raw, owners, context, relics, keys = deck.grouped_anchor_values.call_args.args
                np.testing.assert_allclose(raw[:, 2:], [[2, 3, 0, 0, 0, .2, 1, 0, .1]] * 2)
                hp = raw[:, :2]
            else:
                inputs, projected = inference.anchor_values.call_args.args
                for key in ("gold", "potions", "combat_exit_anchor", "relic_counters", "run_keys", "relics"):
                    np.testing.assert_allclose(inputs[key], np.stack([opening[key]] * 2))
                np.testing.assert_allclose(projected, [[.625]] * 2)
                hp = inputs["player_scalars"]
            np.testing.assert_allclose(hp, [[.25, .4], [.3, .45]])
            np.testing.assert_allclose(pool.values.cpu().numpy(), [.3, .7, 0])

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
