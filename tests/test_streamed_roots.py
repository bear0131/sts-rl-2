from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, nullcontext
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

import torch

from tests.integration.streamed_roots import OrderedFeed
from tests.integration.sampler_ready_work import complete_exit_batch, value_while_reaping
from tools.root_availability import account, timeline


class StreamedRoots(unittest.TestCase):
    def test_exit_handoff_requires_complete_leaf_coverage_and_all_leases(self):
        owners = [SimpleNamespace(slot=n) for n in range(2)]
        search = SimpleNamespace(
            exits=SimpleNamespace(rows=[torch.empty(1)]),
            values=torch.zeros(8),
            pool=SimpleNamespace(ledger=owners, bank=[{"budget": 3}, {"budget": 5}]),
        )
        self.assertFalse(complete_exit_batch(search, owners[:1]))
        self.assertTrue(complete_exit_batch(search, owners))
        search.values = torch.empty(9)
        self.assertFalse(complete_exit_batch(search, owners))
        search.exits.rows.clear()
        self.assertFalse(complete_exit_batch(search, owners))

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_exit_scores_start_on_another_stream_and_original_consumer_waits_for_the_result(self):
        from sts2.search.paired_roots import PairedTokenRoots
        from sts2.search.token_leaf import ExitValues

        began, allow_finish = Event(), Event()
        exits = ExitValues.__new__(ExitValues)
        exits.rows = [torch.arange(3, device="cuda")]
        handles = [SimpleNamespace(slot=0)]
        pool = SimpleNamespace(ledger=handles, bank=[{"budget": 3}])
        search = SimpleNamespace(
            exits=exits, pool=pool, values=torch.zeros(3, device="cuda"), teacher_precision=nullcontext
        )
        foreground = torch.cuda.current_stream()

        def score(obj, values):
            self.assertIs(obj, exits)
            self.assertNotEqual(torch.cuda.current_stream(), foreground)
            self.assertFalse(torch.is_grad_enabled())
            began.set()
            if not allow_finish.wait(10):
                raise AssertionError("foreground work waited on the scorer")
            values.add_(7)
            return 2

        stats = []
        with (
            patch.object(PairedTokenRoots, "complete_values", return_value=None),
            patch.object(ExitValues, "finish", score),
            value_while_reaping(stats),
        ):
            PairedTokenRoots.complete_values(search, handles)
            self.assertTrue(began.wait(10))
            allow_finish.set()
            self.assertEqual(exits.finish(search.values), 2)
            self.assertEqual(search.values.tolist(), [7.0, 7.0, 7.0])
        self.assertEqual(len(stats), 1)
        self.assertEqual(stats[0]["exit_rows"], 3)

    def test_first_root_is_available_while_later_root_is_still_being_built(self):
        proceed = Event()

        def generate():
            yield 19
            if not proceed.wait(2):
                raise RuntimeError("consumer waited for the full batch")
            yield 3

        with ThreadPoolExecutor(1) as executor:
            feed = OrderedFeed(executor, generate)
            self.assertEqual(feed.take(), [19])
            proceed.set()
            self.assertEqual(feed.take(), [3])
            self.assertEqual(feed.take(), [])

    def test_pending_batch_preserves_original_order_and_propagates_producer_error(self):
        def broken():
            raise ValueError("unusable root")
            yield

        with ThreadPoolExecutor(1) as executor:
            feed = OrderedFeed(executor, lambda: iter([5, 1, 4]))
            feed.future.result()
            self.assertEqual(feed.take(), [5, 1, 4])
            with self.assertRaisesRegex(ValueError, "unusable root"):
                OrderedFeed(executor, broken).take()

    def test_idle_with_known_work_excludes_overlapping_kernels_and_transfers(self):
        markers = [
            (10, "open"),
            (20, "ready.0.256"),
            (30, "prefix"),
            (50, "take.0.1"),
            (60, "ready.1.1024"),
            (70, "issued"),
            (75, "take.1.1"),
            (80, "issued"),
            (85, "closed"),
        ]
        out = account(0, 100, [(33, 47), (35, 40), (61, 65)], [(t, "root_feed.1." + s) for t, s in markers])
        self.assertAlmostEqual(out["idle_ms"], 82e-6)
        idle = out["idle_by_stage_ms"]
        self.assertAlmostEqual(idle["ready_before_submission"], 11e-6)
        self.assertAlmostEqual(idle["more_ready_during_submission"], 6e-6)
        self.assertAlmostEqual(idle["ready_before_prefix"], 10e-6)
        self.assertAlmostEqual(idle["outside_root_admission"], 25e-6)
        self.assertEqual(out["max_ready_leaf_budget"], 1024)
        self.assertEqual(out["roots"], 2)

    def test_missing_ready_event_is_detected(self):
        with self.assertRaisesRegex(ValueError, "before its plan"):
            account(
                0, 10, [], [(1, "root_feed.1.open"), (2, "root_feed.1.prefix"), (3, "root_feed.1.take.0.1")]
            )

    def test_native_opening_can_be_issued_before_prefix_once(self):
        order = ["open", "independent", "ready.0.256", "take.0.1", "issued", "prefix", "closed"]
        markers = [(i + 1, "root_feed.8." + action) for i, action in enumerate(order)]
        result = account(0, 10, [], markers)
        self.assertEqual(result["steps"], 1)
        self.assertEqual(result["idle_by_stage_ms"]["ready_before_independent_native_submission"], 1e-6)
        markers.pop(1)
        with self.assertRaisesRegex(ValueError, "before prerequisites"):
            account(0, 10, [], markers)

    def test_known_real_actions_and_exits_use_only_the_idle_union(self):
        roots = [
            (1, "open"),
            (2, "prefix"),
            (3, "ready.0.8"),
            (4, "take.0.1"),
            (5, "issued"),
            (6, "closed"),
        ]
        tasks = [
            (10, "exits.8"),
            (20, "take_exits"),
            (24, "actions.2"),
            (30, "valued"),
            (32, "take_action.9"),
            (40, "take_action.4"),
        ]
        out = account(
            0,
            48,
            [(12, 15), (27, 29)],
            [(t, "root_feed.3." + s) for t, s in roots] + [(t, "work_ready.3." + s) for t, s in tasks],
        )
        facts = out["published_work"]
        self.assertEqual(facts["counts"]["confirmed_actions"], 2)
        self.assertAlmostEqual(facts["idle_ms"]["confirmed_actions_pending"], 14e-6)
        self.assertAlmostEqual(facts["idle_ms"]["all_exit_inputs_ready_before_call"], 7e-6)
        self.assertAlmostEqual(facts["idle_ms"]["inside_exit_value_call"], 8e-6)
        self.assertAlmostEqual(facts["idle_ms"]["union"], 25e-6)
        self.assertAlmostEqual(facts["idle_ms"]["unclaimed_ready_work"], 22e-6)

    def test_memory_copy_activity_in_another_cupti_table_is_counted(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "trace.sqlite"
            with closing(sqlite3.connect(path)) as db, db:
                db.execute("CREATE TABLE NVTX_EVENTS(start, end, text)")
                db.execute("INSERT INTO NVTX_EVENTS VALUES(0,100,'sampler_steps_65_80')")
                labels = ["open", "prefix", "ready.0.256", "take.0.1", "issued", "closed"]
                db.executemany(
                    "INSERT INTO NVTX_EVENTS VALUES(?,NULL,?)",
                    [(i * 10, "root_feed.1." + v) for i, v in enumerate(labels, 1)],
                )
                db.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY2(start,end,deviceId)")
                db.executemany(
                    "INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY2 VALUES(?,?,?)", [(35, 45, 0), (0, 100, 1)]
                )
            facts = timeline(path)
            self.assertEqual(facts["activity_counts"], {"MEMCPY2": 1})
            self.assertAlmostEqual(facts["idle_ms"], 90e-6)
            self.assertAlmostEqual(facts["published_work"]["idle_ms"]["unclaimed_ready_work"], 5e-6)
