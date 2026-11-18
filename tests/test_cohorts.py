import json
from pathlib import Path
import tempfile
import unittest

from tools.compare_cohorts import compare, load


class FrozenCohorts(unittest.TestCase):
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
