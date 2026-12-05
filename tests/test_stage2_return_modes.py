"""Regression checks for exact-state critic/continuation comparisons."""

import json
from pathlib import Path
import unittest


class ReturnModesTest(unittest.TestCase):
    def test_selected_roots_terminal_outcomes_and_disjoint_sampling(self):
        path = (
            Path(__file__).resolve().parents[1]
            / "worklog/stage2-return-modes-r450-20261205.json"
        )
        data = json.loads(path.read_bytes())
        roots = data["roots"]
        self.assertEqual(len({r["seed"] for r in roots}), 4)
        best = {}
        for p in data["pilot"]:
            self.assertNotEqual(p["sampling_seed"], data["seed"])
            if 0 < p["wins"] < p["n"]:
                pair = (abs(p["wins"] / p["n"] - 0.5), p["key"])
                best[p["game_seed"]] = min(pair, best.get(p["game_seed"], pair))
        self.assertEqual(
            {v[1] for v in sorted(best.values())[:4]}, set(data["results"])
        )
        for r in roots:
            k = f"{r['checkpoint']}-{r['rank']}-{r['slot']}-{len(r['actions'])}"
            c = data["results"][k]
            samples = c["samples"]
            v = c["production_crosscheck"]
            self.assertEqual({s["trial"] for s in samples}, set(range(256)))
            self.assertEqual(v["matched"], len(samples))
            self.assertEqual(v["return_max_error"], 0)
            self.assertEqual({s["outcome"] for s in samples}, {"won", "lost"})
            pred = c["prediction"]
            self.assertEqual(len(pred["probs"]), 64)
            self.assertEqual(len(pred["edges"]), 65)
            self.assertAlmostEqual(sum(pred["probs"]), 1, places=5)
            self.assertAlmostEqual(
                sum(p * x for p, x in zip(pred["probs"], pred["centers"])),
                pred["mean"],
                places=5,
            )
            for s in samples:
                self.assertEqual(s["steps"], len(s["actions"]))
                self.assertEqual(s["floor"], 56)
                expected = (56 - r["floor"]) * 0.002 + (s["outcome"] == "won")
                self.assertAlmostEqual(s["return_to_go"], expected, places=6)
