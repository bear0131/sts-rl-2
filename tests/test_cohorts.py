import gzip
import json
from pathlib import Path
import tempfile
import unittest

from tools.compare_cohorts import compare, load, load_blocks


class FrozenCohorts(unittest.TestCase):
    def test_independent_batches_on_one_rank_can_be_pooled(self):
        with tempfile.TemporaryDirectory() as folder:
            def write(batch, game, strategy, **extra):
                path = Path(folder) / f"{batch}.json"
                result = dict(seed=game, win=1, act=3, outcome="PLAYER_VICTORY", truncated=False)
                path.write_text(json.dumps(dict(
                    rank=0, seed=batch, game_seeds=[game], first_completed={"0": result},
                    games=1, natural=1, wins=1, updates=0, unfinished=0, model_digest="same",
                    tolerance=0.005, search_budget=[256, 256, 1024],
                    action_selection="search-filter-policy-rank-v1", value_mix=0.0,
                    acting_spec_sha256=strategy, **extra,
                )))
                return path

            first = write(100, 73, "base")
            second = write(228, 27, "base")
            self.assertEqual(load([first, second])[0], {73: 1, 27: 1})
            captured = first.with_suffix(".json.gz")
            captured.write_bytes(gzip.compress(json.dumps({"rollout": json.loads(first.read_bytes()),
                                                          "roots": []}).encode()))
            self.assertEqual(load([captured, second]), load([first, second]))
            blocks = [(p.stem, json.loads(p.read_bytes())) for p in (first, second)]
            self.assertEqual(load_blocks(reversed(blocks)), load([first, second]))
            self.assertEqual(set(load_blocks(blocks)[0]), {73, 27})
            with self.assertRaisesRegex(ValueError, "repeated batch"):
                load_blocks([blocks[0], blocks[0]])
            self.assertEqual(load([first, write(228, 27, "base", combat_exit_evaluator="learned")])[0],
                             {73: 1, 27: 1})
            with self.assertRaisesRegex(ValueError, "mixed evaluations"):
                load([first, write(228, 27, "base", combat_exit_evaluator="hp-boss-win")])
            with self.assertRaisesRegex(ValueError, "repeated batch"):
                load([first, first])
            with self.assertRaisesRegex(ValueError, "bad seed"):
                load([first, write(228, 73, "base")])
            with self.assertRaisesRegex(ValueError, "mixed evaluations"):
                load([first, write(228, 27, "learned")])

    def test_tier_specific_choice_cannot_be_mixed_between_ranks(self):
        with tempfile.TemporaryDirectory() as folder:
            files = []
            for rank in range(2):
                path = Path(folder) / f"rank{rank}.json"
                seed = 100 + rank
                result = dict(seed=seed, win=1, act=3, outcome="PLAYER_VICTORY", truncated=False)
                arm = dict(
                    rank=rank, games=1, updates=0, natural=1, unfinished=0, wins=1,
                    game_seeds=[seed], first_completed={"0": result}, model_digest="same",
                    tolerance=0.005, search_budget=[256, 256, 1024],
                    action_selection="search-filter-policy-rank-v1", value_mix=0.0,
                )
                path.write_text(json.dumps(arm))
                files.append(path)
            outcomes, spec = load(files)
            self.assertEqual(spec["boss_tolerance"], 0.005)
            self.assertEqual(compare(outcomes, outcomes)["delta_percentage_points"], 0)
            arm["effective_boss_tolerance"] = 0.0
            files[-1].write_text(json.dumps(arm))
            with self.assertRaisesRegex(ValueError, "mixed evaluations"):
                load(files)
            arm["games"] = 2
            files[-1].write_text(json.dumps(arm))
            with self.assertRaisesRegex(ValueError, "incomplete"):
                load([files[-1]])
