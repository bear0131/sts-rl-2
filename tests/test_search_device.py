import unittest
from unittest.mock import Mock, call, patch

from sts2.search import run_device
from sts2.search.artifacts import battle_layout


class FirstSearch(unittest.TestCase):
    def test_compiled_layout_and_previous_training_formats(self):
        self.assertEqual(battle_layout({}), [16864, 112])
        training = dict(training_battle=True, training_sources={})
        self.assertEqual(battle_layout(training), [8248, 56])
        training["training_sources"]["training/event_queue.h"] = "old"
        self.assertEqual(battle_layout(training), [6512, 56])
        self.assertEqual(battle_layout(dict(training, rule_program_layout=[13008, 128])), [13008, 128])
        for invalid in (None, [], [13008, 0], [True, 128], [13008, "128"]):
            with self.assertRaises(ValueError):
                battle_layout(dict(training, rule_program_layout=invalid))

    def test_first_search_after_ppo_releases_idle_memory_and_can_retry(self):
        with (
            patch.object(run_device, "torch") as torch,
            patch.object(run_device, "lib", Mock()) as driver,
            patch.object(run_device, "_stack_limit", return_value=1024),
            patch.object(run_device, "_context_anchor", None),
            patch.object(run_device, "_stack_before_search", None),
        ):
            def set_limit(kind, value):
                if (kind, value) == (0, 65536):
                    torch.cuda.synchronize.assert_called()
                    torch.cuda.empty_cache.assert_called()
                if kind == 2 and driver.cuCtxSetLimit.call_count == 2:
                    return 2
                return 0

            driver.cuCtxSetLimit.side_effect = set_limit
            with self.assertRaisesRegex(RuntimeError, "device heap limit"):
                run_device.initialize()
            self.assertIsNone(run_device._context_anchor)
            self.assertIsNone(run_device._stack_before_search)
            self.assertEqual(driver.cuCtxSetLimit.call_args, call(0, 1024))

            run_device.initialize()
            run_device.initialize()
            self.assertEqual(driver.cuCtxSetLimit.call_count, 5)
            self.assertEqual(torch.cuda.empty_cache.call_count, 2)
            self.assertEqual(run_device._stack_before_search, 1024)
