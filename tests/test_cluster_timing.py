import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools.run_cluster import timing_report


class ClusterTimingTest(unittest.TestCase):
    def test_global_rows_rank_local_roots_and_incomplete_run(self):
        with TemporaryDirectory() as temp:
            logs = Path(temp)
            for rank, (sample, total) in enumerate([(6, 13), (2, 18), (4, 15), (3, 10)]):
                start = dict(event="start", rank=rank, source_sha256="same",
                             search_config=dict(seed=101 + rank, normal_budget=256))
                result = dict(round=502, global_step=100, rows=64, adam_steps=8, search_rows=rank + 1,
                              collection_seconds=sample, update_seconds=total-sample-1,
                              save_seconds=1, round_seconds=total)
                (logs / f"rank{rank}.log").write_text(
                    "\n".join((json.dumps(start), "worker ready", json.dumps(result))), encoding="utf-8"
                )
            report = timing_report(logs, [0] * 4, 21.5, 1)
            self.assertTrue(report["complete"])
            self.assertTrue(timing_report(logs, [0] * 4, 21.5, 0)["complete"])
            summary = report["rounds"][0]
            self.assertEqual((summary["global_rows"], summary["search_roots"]), (64, 10))
            self.assertEqual(summary["second_slowest"]["round_seconds"], 15)
            self.assertEqual(summary["second_slowest"]["collection_seconds"], 4)
            self.assertEqual(report["group_wall_seconds"], 21.5)
            last = logs / "rank3.log"
            last.write_text(last.read_text().replace('"normal_budget": 256', '"normal_budget": 64'))
            mismatch = timing_report(logs, [0] * 4, 20.0, 1)
            self.assertFalse(mismatch["complete"])
            self.assertIn("source or training configuration differs across ranks", mismatch["errors"])
            extra = dict(result, round=503, global_step=164)
            with last.open("a") as stream:
                stream.write("\n" + json.dumps(extra))
            self.assertIn("ranks did not report the same rounds",
                          timing_report(logs, [0] * 4, 24.0, 0)["errors"])
            (logs / "rank2.log").write_text('{"event":"start","rank":2}\n{"round":', encoding="utf-8")
            partial = timing_report(logs, [0, 0, 1, 0], 17.0, 1)
            self.assertFalse(partial["complete"])
            self.assertEqual(partial["rounds"], [])
            self.assertTrue(partial["errors"])
