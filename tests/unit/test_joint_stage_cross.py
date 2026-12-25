"""Crossed stage policies must keep combat prefixes and paired uncertainty intact."""
import copy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[2] / "research/joint_prediction"),
                str(Path(__file__).resolve().parent)]
try:
    from stage_cross import crossed, StagePair
    from paired_hearts import collect, compare
    from test_joint_paired_hearts import chunk
finally:
    del sys.path[:2]


class Policy:
    def __init__(self, label):
        self.cfg = SimpleNamespace(base_combat_obs=True)
        self.training = False
        self.compact_map_prefix = label == "combat"
        self.label = label

    def forward_upper(self, x, *, map_max_len):
        return self.label, x, map_max_len

    def forward_combat_prior(self, cache, x):
        return self.label, cache, x

    def encode_prefix(self, sample, need_hidden):
        return self.label, sample, need_hidden


class StageCrossTests(unittest.TestCase):
    def test_prefix_and_policy_ownership(self):
        u, c = Policy("route"), Policy("combat")
        pair = StagePair(u, c).eval()
        self.assertTrue(pair.compact_map_prefix)
        self.assertEqual(pair.forward_upper(5, map_max_len=7), ("route", 5, 7))
        prefix = pair.encode_prefix(9, need_hidden=False)
        self.assertEqual(pair.forward_combat_prior(prefix, 12), ("combat", ("combat", 9, False), 12))
        self.assertEqual(pair.calls, {"upper": 1, "combat": 1, "prefix": 1})
        c.training = True
        with self.assertRaises(ValueError):
            pair.eval()
        c.training = False
        u.cfg.base_combat_obs = False
        with self.assertRaises(ValueError):
            StagePair(u, c)

    def sample(self):
        values = {"NN": [4, 4, 4, 4], "ON": [5, 5, 4, 4],
                  "NO": [4, 4, 5, 4], "OO": [5, 5, 4, 5]}
        hashes = {"N": "a", "O": "b"}
        rounds = {"N": 11760, "O": 13440}
        groups = {}
        for label, scores in values.items():
            up, cmb = label
            part = chunk(501, hashes[cmb], scores)
            part["round"] = rounds[cmb]
            if up != cmb:
                part.update(upper_checkpoint=hashes[up]*64, upper_round=rounds[up])
            groups[label] = [part]
        return groups

    def test_averages_and_interaction(self):
        gr = self.sample()
        scores = crossed(gr, draws=300)["stages"]["heart_win"]
        s = scores["difference"]
        self.assertEqual(scores["hits"], {"NN": 0, "ON": 2, "NO": 1, "OO": 3})
        self.assertEqual(s["upper_average"]["pp"], 50)
        self.assertEqual(s["combat_average"]["pp"], 25)
        self.assertEqual(s["interaction"]["pp"], 0)
        self.assertIn("ci95_pp", s["interaction"])
        self.assertNotIn("ci95_pp", crossed(gr, draws=20)["stages"]["act1_clear"]["difference"]["old_vs_new"])
        self.assertEqual(compare(gr["NN"], gr["ON"], draws=20)["difference"]["heart_win"]["delta_pp"], 50)
        gr["OO"][0]["eval"]["episodes"][0]["heart_win"] = 0
        gr["OO"][0]["eval"]["heart_wins"] = 2
        s = crossed(gr, draws=300)["stages"]["heart_win"]["difference"]
        self.assertEqual(s["upper_average"]["pp"], 37.5)
        self.assertEqual(s["combat_average"]["pp"], 12.5)
        self.assertEqual(s["interaction"]["pp"], -25)

    def test_reject_mismatched_roles(self):
        groups = self.sample()
        for key, value in (("upper_checkpoint", "a"*64), ("engine_sha256", "d"*64),
                           ("upper_round", 10000), ("round", 0)):
            trial = copy.deepcopy(groups)
            trial["ON"][0][key] = value
            with self.assertRaises(ValueError):
                crossed(trial)
        with self.assertRaises(ValueError):
            crossed({"NN": groups["NN"]})
        del groups["ON"][0]["upper_round"]
        with self.assertRaises(ValueError):
            collect(groups["ON"])


if __name__ == "__main__":
    unittest.main()
