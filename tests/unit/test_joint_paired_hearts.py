"""Unconditional paired deltas and stage-specific denominators from simulated outcomes."""
import copy
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "research/joint_prediction"))
try:
    from paired_hearts import compare, describe
finally:
    sys.path.pop(0)


def record(seed, clears):
    return dict(seed=seed, start_act=1, truncated=0, steps=seed,
                act1_clear=int(clears >= 1), act2_clear=int(clears >= 2),
                act3_clear=int(clears >= 3), act4_entry=int(clears >= 4),
                heart_win=int(clears == 5), trace_sha256=f"{seed+100*clears:064x}",
                end_act=min(1+clears, 3)+int(clears >= 4), end_floor=50+clears)


def chunk(first, model, results):
    episodes = [record(first+i, v) for i, v in enumerate(results)]
    return dict(readout="raw", device="cpu", precision="fp32", native_sha256="d"*64,
                engine_sha256="e"*64, round=12000, checkpoint=model*64, initial_seed=first,
                eval=dict(games=len(results), episodes=episodes, avg_nodes=0, truncations=0,
                          heart_wins=results.count(5),
                          act1_clears=sum(n >= 1 for n in results),
                          act2_clears=sum(n >= 2 for n in results),
                          act3_clears=sum(n >= 3 for n in results),
                          rules=dict(enable_act4=True, character="ironclad", ascension=20,
                                     heavenly_punishment=False, run_rules_version=2)))


class StageTests(unittest.TestCase):
    def setUp(self):
        self.a = [chunk(40, "a", [5, 3]), chunk(42, "a", [4, 1])]
        self.b = [chunk(42, "b", [5, 5]), chunk(40, "b", [4, 3])]

    def test_stage_denominators_and_pairing(self):
        x = compare(self.a, self.b)
        self.assertEqual(x["a"]["not_entered_after_act3"], 1)
        self.assertEqual(x["a"]["act4_losses_by_floor"], {"54": 1})
        self.assertEqual(x["a"]["stages"]["heart_win"]["conditional_pct"], 50)
        self.assertEqual(x["a"]["stages"]["heart_win"]["pct"], 25)
        self.assertEqual(x["a"]["recorded_steps"], 166)
        self.assertEqual(x["shared_entry"], dict(games=2, wins_a=1, wins_b=1))
        self.assertEqual(x["identical_traces"], 1)
        r = x["difference"]["heart_win"]
        self.assertEqual([r["only_a"], r["only_b"], r["delta_pp"]], [1, 2, 25])
        self.assertEqual(json.loads(json.dumps(x, allow_nan=False)), x)

    def test_zero_denominators_or_discordances(self):
        a = [chunk(10, "a", [0, 1])]
        b = [chunk(10, "b", [0, 1])]
        self.assertIsNone(describe(a)["stages"]["heart_win"]["conditional_pct"])
        self.assertNotIn("ci95_pp", compare(a, b)["difference"]["heart_win"])

    def test_bad_game_reports(self):
        for bad in ([], self.a + self.a, self.a + self.b, [dict(self.a[0], precision="fp16")]):
            with self.assertRaises(ValueError):
                describe(bad)
        for k, value in (("truncated", 1), ("start_act", 2), ("act4_entry", 0), ("seed", 44)):
            x = copy.deepcopy(self.a)
            x[0]["eval"]["episodes"][0][k] = value
            with self.assertRaises(ValueError):
                describe(x)
        x = copy.deepcopy(self.a)
        x[0]["eval"]["heart_wins"] = 2
        with self.assertRaises(ValueError):
            describe(x)
        for other in (self.a, self.b[:1], [dict(p, engine_sha256="c"*64) for p in self.b]):
            with self.assertRaises(ValueError):
                compare(self.a, other)
