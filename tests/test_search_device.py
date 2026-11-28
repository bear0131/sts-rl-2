import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, call, patch

import torch

from sts2.search import frame_modules, run_device
from sts2.search.artifacts import battle_layout, branch_layout


class FirstSearch(unittest.TestCase):
    def test_branch_turn_layout_matches_rules_and_reader(self):
        from types import SimpleNamespace
        from sts2.search.frame_pipeline import FramePipeline

        frame = FramePipeline.__new__(FramePipeline)
        frame.pool = SimpleNamespace(modules=SimpleNamespace(identity={}))
        frame.modules = SimpleNamespace(functions={})
        for version, width in ((1, 8), (2, 16), (3, 96)):
            info = branch_layout(13008, [version, 13008, width])
            frame.pool.modules.identity["rules"] = info
            self.assertEqual(info["normal_turn_bytes"], 0 if version == 1 else width)
            for reader in (False, True):
                frame.modules.functions = {"branch_turn_decision": object()} if reader else {}
                self.assertEqual(frame.uses_normal_turns(), version >= 2 and reader)
                self.assertFalse(frame.uses_policy_sources())
                frame.modules.functions["branch_policy_vectors"] = object()
                self.assertEqual(frame.uses_policy_sources(), version == 3 and reader)
        for words in ([1, 13008, 16], [2, 13008, 8], [2, 13024, 16], [3, 13008, 16], [3, 13008, 88]):
            with self.assertRaisesRegex(ValueError, "unsupported native branch layout"):
                branch_layout(13008, words)

    def test_release_loads_both_branch_action_layouts_and_rejects_missing_writer(self):
        layout = [13008, 128]
        build = dict(training_battle=True, training_sources={}, rule_program_layout=layout,
                     files={"branch_inputs.cubin": "approved"})
        driver = Mock()
        driver.cuModuleLoad.return_value = driver.cuFuncSetAttribute.return_value = driver.cuModuleUnload.return_value = 0
        empty = torch.empty

        def cpu_empty(*args, **kwargs):
            return empty(*args, **dict(kwargs, device="cpu"))

        branch_size, cache_slots = 32768, 26
        def launch(module, name, tensors, *args, **kwargs):
            values = {"observer_layout": layout, "packed_layout": [1, layout[0], 8],
                      "successor_layout": layout, "branch_live_size": [branch_size], "branch_live_legal_layout": [4],
                      "branch_frame_selection_layout": [cache_slots]}
            tensors[0].copy_(torch.tensor(values[name]))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "build.json").write_text(json.dumps(build))
            with (patch.object(frame_modules, "P", root), patch.object(frame_modules, "lib", driver),
                  patch.object(frame_modules.FrameModules, "launch", launch),
                  patch.object(torch, "empty", cpu_empty), patch.object(torch.cuda, "synchronize"),
                  patch('sts2.search.artifacts.binary', return_value=(root / "module", "approved")),
                  patch('sts2.search.artifacts.schema_digest', return_value=hashlib.sha256(b"schema").hexdigest())):
                for packed in (True, False):
                    for buttons in (True, False):
                        def lookup(ptr, handle, key):
                            present = {b"branch_live_legal_layout": packed, b"branch_button_decision": buttons,
                                       b"branch_frame_selection_layout": False}
                            return 0 if present.get(key, True) else 500

                        driver.cuModuleGetFunction.side_effect = lookup
                        modules = frame_modules.FrameModules(layout, deck=True, schema="schema")
                        self.assertEqual(modules.branch_mask_word, 4 if packed else None)
                        self.assertEqual("branch_button_decision" in modules.functions, buttons)
                        self.assertIn("branch_live_input_view" if packed else "branch_live_vectors", modules.functions)
                        self.assertEqual(modules.identity["branch_inputs"]["sha256"], "approved")
                        if buttons:
                            driver.cuModuleGetFunction.side_effect = lambda p, h, key: 500 if key in (
                                b"branch_button_decision", b"branch_frame_selection_layout") else 0
                            modules.bind_branch_functions(None, "replacement", layout, allow_dense_mask=True)
                            self.assertNotIn("branch_button_decision", modules.functions)
                        modules.close()
                driver.cuModuleGetFunction.side_effect = None
                driver.cuModuleGetFunction.return_value = 0
                branch_size = 8216
                modules = frame_modules.FrameModules(layout, deck=True, schema="schema")
                self.assertTrue(modules.branch_frame_selections)
                self.assertEqual(modules.branch_bytes, branch_size)
                cache_slots = 25
                with self.assertRaisesRegex(ValueError, "selection vector layout"):
                    modules.bind_branch_functions(None, "incompatible", layout)
                driver.cuModuleGetFunction.side_effect = lambda p, h, key: 500 if key == b"branch_frame_selection_layout" else 0
                with self.assertRaisesRegex(ValueError, "per-branch student input layout"):
                    modules.bind_branch_functions(None, "truncated", layout)
                self.assertFalse(modules.branch_frame_selections)
                modules.close()
                driver.cuModuleGetFunction.side_effect = lambda ptr, h, key: 500 if key in (b'branch_live_legal_layout', b'branch_live_vectors') else 0
                with self.assertRaisesRegex(RuntimeError, "branch_live_vectors"):
                    frame_modules.FrameModules(layout, deck=True, schema="schema")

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
