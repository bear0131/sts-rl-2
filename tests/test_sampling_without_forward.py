"""Verify the full-budget, fixed-output timing contract from archived measurements."""

import gzip
import json
import unittest
from pathlib import Path
from statistics import median


class FixedOutputSampling(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = (
            Path(__file__).resolve().parents[1]
            / "worklog/sampling-residual-568.json.gz"
        )
        with gzip.open(path, "rt", encoding="utf8") as stream:
            cls.data = json.load(stream)

    def test_each_timing_has_the_same_full_rollout(self):
        baseline = self.data["runs"]["production"]
        self.assertEqual([run["rank"] for run in baseline], [0, 1, 2, 3])
        expected = {run["rank"]: run["results"][0] for run in baseline}
        for variant, runs in self.data["runs"].items():
            self.assertEqual([run["rank"] for run in runs], [0, 1, 2, 3], variant)
            for run in runs:
                base = expected[run["rank"]]
                self.assertEqual(
                    [r["mode"] for r in run["results"][:3]],
                    ["normal", "record", "replay"],
                )
                self.assertEqual(
                    (run["round"], run["slots"], run["steps"]), (568, 128, 768)
                )
                self.assertEqual(
                    (run["normal_budget"], run["boss_budget"]), (256, 1024)
                )
                for result in run["results"]:
                    with self.subTest(
                        variant=variant, rank=run["rank"], mode=result["mode"]
                    ):
                        for key in ("work", "hashes", "ends"):
                            self.assertEqual(result[key], base[key], key)
                        self.assertEqual(result["optimizer_updates"], 0)
                        self.assertEqual(result["real_actions"], 128 * 768)
                        self.assertAlmostEqual(
                            result["sample_seconds"] + result["transfer_seconds"],
                            result["wall_seconds"],
                            places=6,
                        )
        for key in (
            "actions",
            "behavior",
            "search_mean",
            "search_seen",
            "rewards",
            "returns",
        ):
            self.assertIn(key, expected[0]["hashes"])

    def test_work_budget_records_native_transitions_separately_from_decisions(self):
        results = [r["results"][0] for r in self.data["runs"]["production"]]
        self.assertEqual(sum(r["real_actions"] for r in results), 393_216)
        totals = {k: sum(r["work"][k] for r in results) for k in results[0]["work"]}
        self.assertEqual(totals["transitions"], 284_478)
        self.assertEqual(totals["search_transitions"], 1_502_133_215)
        self.assertEqual(totals["search_game_actions"], 2_217_091_566)
        self.assertEqual(totals["search_roots"], 191_900)
        self.assertEqual(totals["search_leaves"], 83_545_856)

    def test_half_time_is_based_on_the_slowest_card_over_repeated_replays(self):
        ranks = self.data["runs"]["production"]
        repeats = [
            [r["sample_seconds"] for r in rank["results"] if r["mode"] == "replay"]
            for rank in ranks
        ]
        self.assertTrue(all(len(r) >= 2 for r in repeats))
        reference = median(max(times) for times in zip(*repeats, strict=True))
        self.assertAlmostEqual(self.data["reference_seconds"], reference)
        self.assertAlmostEqual(self.data["target_seconds"], reference / 2)

    def test_branch_input_release_matches_the_original_actions_and_endings(self):
        report = Path(__file__).resolve().parents[1] / "worklog/branch-maskfull-568-20261128.json.gz"
        with gzip.open(report, "rt", encoding="utf8") as stream:
            ranks = json.load(stream)["ranks"]
        reference = self.data["runs"]["production"]
        self.assertEqual(len(ranks), len(reference))
        for entry, original in zip(ranks, reference, strict=True):
            run = entry["result"]["candidate"]
            self.assertEqual((run["rank"], run["round"], run["steps"], run["slots"]), (original["rank"], 568, 768, 128))
            self.assertEqual((run["normal_budget"], run["boss_budget"]), (256, 1024))
            self.assertEqual(entry["module_sha256"], ranks[0]["module_sha256"])
            self.assertEqual(entry["source_sha256"], ranks[0]["source_sha256"])
            self.assertEqual([r["mode"] for r in run["results"]], ["normal", "record", "replay", "control", "replay"])
            for r in run["results"]:
                self.assertEqual(r["branch_input_sha256"], entry["module_sha256"])
                self.assertGreater(r["branch_input_bytes"], 0)
                for key in ("work", "ends", "hashes", "optimizer_updates", "real_actions"):
                    self.assertEqual(r[key], original["results"][0][key], (run["rank"], r["mode"], key))

    def test_live_chain_profile_covers_the_same_work_in_all_three_modes(self):
        self.assertEqual([run["rank"] for run in self.data["load_profile"]], [0, 2, 3])
        for run in self.data["load_profile"]:
            self.assertEqual(run["steps"], 96)
            base = run["results"][0]
            groups = base["live_chain_groups"]
            for result in run["results"]:
                self.assertEqual(result["work"], base["work"])
                self.assertEqual(result["hashes"], base["hashes"])
                self.assertEqual(result["ends"], base["ends"])
                for bound, data in result["live_chain_groups"].items():
                    self.assertGreater(data["seconds"], 0)
                    for count in ("rows", "frames", "submissions"):
                        self.assertEqual(data[count], groups[bound][count])
