import gzip
from importlib.util import find_spec
import itertools
import json
from pathlib import Path
import unittest

import numpy as np

from tools.analyze_branch_panel import ARMS, advantage, squared_mean


class BranchPanel(unittest.TestCase):
    def test_independent_repeats_remove_conditional_return_noise(self):
        draws = np.asarray(list(itertools.product((-.3, .7), repeat=4)))
        self.assertAlmostEqual(squared_mean(draws).mean(), .2**2)
        self.assertAlmostEqual((draws**2).mean() - squared_mean(draws).mean(), .25)

    def test_paired_advantage_compares_against_equal_value_at_same_root(self):
        delta = np.array([-.2, .1, -.3, .4])
        returns = np.tile(delta[:, None], (1, 4))
        shard = [0, 0, 1, 1]
        design = dict(bootstrap_seed=11, bootstrap_draws=100)
        good = advantage(delta, returns, shard, design)
        bad = advantage(-delta, returns, shard, design)
        self.assertAlmostEqual(good["mse_gain_over_equal"]["estimate"], np.mean(delta**2))
        self.assertAlmostEqual(bad["mse_gain_over_equal"]["estimate"], -3 * np.mean(delta**2))

    @unittest.skipUnless(find_spec("slaythespire"), "native game runtime required")
    def test_complete_forks_own_sequential_reward_cursors(self):
        from sts2.game.run_env import SlayTheSpireEnv
        env = SlayTheSpireEnv(combat_action_contract="autoregressive-v2", reward_flow="sequential-v1")
        env.reset(seed=45)
        first, second = env.fork_run(), env.fork_run()
        try:
            first._sequential_rewards.cursors["gold"] += 1
            first._sequential_rewards.stage = "done"
            self.assertEqual(second._sequential_rewards.cursors, env._sequential_rewards.cursors)
            self.assertNotEqual(first._sequential_rewards.cursors, env._sequential_rewards.cursors)
            self.assertNotEqual(first._sequential_rewards.stage, second._sequential_rewards.stage)
        finally:
            env.close()
            first.close()
            second.close()

    def test_published_panel_matches_each_exit_and_each_seed(self):
        folder = Path(__file__).resolve().parents[1] / "worklog"
        report = json.loads((folder / "branch-panel-520-summary-20261121.json").read_bytes())
        raw = json.loads(gzip.decompress((folder / "branch-panel-520-20261121.json.gz").read_bytes()))
        rows = [r for r in raw["games"] if "exclusion" not in r]
        self.assertEqual(len({r["seed"] for r in raw["games"]}), 512)
        self.assertEqual(len(rows), report["reproduced_root_choices"])
        self.assertTrue(all(r["reproduced"] and r["chosen"] != r["alternate"] for r in rows))
        count = actions = searches = 0
        for r in rows:
            if r["control"]:
                self.assertEqual(r["control"], dict(before=[], after=[]))
            for a in ARMS:
                b = r["arms"][a]
                self.assertEqual(len(b.get("returns", [])), 4 * int(b["live"]))
                count += len(b.get("wins", []))
                actions += sum(b.get("actions", []))
                searches += sum(b.get("searches", []))
        self.assertEqual(count, report["continuations"])
        self.assertEqual(actions, raw["work"]["continuations"]["game_actions"])
        self.assertEqual(searches, raw["work"]["continuations"]["search_roots"])
        for name, c in report["contrasts"].items():
            a, b = name.split("_to_")
            both = [r for r in rows if all(r["arms"][x]["live"] for x in (a, b))]
            self.assertEqual(len(both), c["roots"])
            residuals = [np.array([r["arms"][x]["returns"] for r in both]) -
                         np.array([r["arms"][x]["value"] for r in both])[:, None] for x in (a, b)]
            diff = np.mean(squared_mean(residuals[1]) - squared_mean(residuals[0]))
            self.assertAlmostEqual(diff, c["alternative_minus_original_mse"]["estimate"])


if __name__ == "__main__":
    unittest.main()
