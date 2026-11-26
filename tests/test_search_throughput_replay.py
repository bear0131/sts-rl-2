"""Recheck the archived 536 search/optimizer contract without renting four GPUs."""
import gzip
import json
from pathlib import Path
import unittest


class MatchedSearchReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / "worklog/search-throughput-536.json.gz"
        with gzip.open(path, "rt", encoding="utf8") as stream:
            cls.replay = json.load(stream)

    def test_selected_kernel_preserves_branch_targets_and_game_history(self):
        data = self.replay
        reference = data["full_reports"]["base-repeat"]
        candidate = data["full_reports"][data["selected_release"] + "-full"]
        self.assertEqual([r["rank"] for r in candidate], [0, 1, 2, 3])
        for a, b in zip(reference, candidate, strict=True):
            with self.subTest(rank=a["rank"]):
                for key in ("rows", "adam_steps", "normal_budget", "boss_budget", "microbatch",
                            "endings", "latest_slots", "recent", "moments"):
                    self.assertEqual(a[key], b[key], key)
                for key in ("transitions", "search_roots", "search_leaves", "search_decisions",
                            "search_game_actions", "search_transitions", "search_cutoff", "search_exit"):
                    self.assertEqual(a["stats"][key], b["stats"][key], key)
                self.assertEqual(b["rows"], 128 * 768)

    def test_compact_and_direct_observations_agree_step_by_step(self):
        probes = self.replay["short_probes"]
        for rank in range(4):
            base = probes[f"base-short-{rank}"]
            for label in ("worldnative1-release", "worldnative2-queue-release",
                          "worldnative1-queue-release-halves", "worldchoice-queue-release-split",
                          "worldnative3-queue-release"):
                with self.subTest(rank=rank, label=label):
                    probe = probes[f"{label}-short-{rank}"]
                    for field in ("hashes", "ends", "counts"):
                        self.assertEqual(base[field], probe[field], field)
