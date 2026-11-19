import os
import tempfile
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from sts2.search.dispatch import RootQueue, search_slots
from sts2.search.initial_joint_encoder import joint_initial
from sts2.search.split_service import GpuService, SplitService, search_service_type


class Owner:
    def __init__(self, capacity, policy, *, split_id, **options):
        self.capacity = capacity
        self.side = split_id
        self.active = {}
        self.queue = RootQueue(search_slots(capacity, calibrated=True))
        self.outstanding = self.queue.outstanding

    def wait_startup(self):
        pass

    def send(self, kind, rows):
        assert kind == "submit"
        assert len(self.active) + len(rows) <= self.queue.capacity
        self.active.update(rows)

    def submit(self, rows):
        self.queue.submit(rows, self.send)

    def receive(self):
        if not self.active:
            return {}
        i, result = self.active.popitem()
        reply = {i: result}
        self.queue.complete(reply, self.send)
        return reply


class SearchDispatchTest(unittest.TestCase):
    def test_parent_releases_only_after_workers_receive_every_initial_context(self):
        events = []
        parameter = SimpleNamespace(is_cuda=True, device="cuda:0")
        core = SimpleNamespace(context=SimpleNamespace(keys=["k"]))
        policy = SimpleNamespace(training=False, core=core, parameters=lambda: iter([parameter]))

        def receiver(index):
            def send(kind, payload):
                obs, latent = payload
                self.assertEqual(kind, "initial_context")
                np.testing.assert_equal(obs["k"], latent)
                events.append((index, len(latent)))
            return SimpleNamespace(frozen_policy=policy, send=send)

        with patch("sts2.search.upper.UpperPolicyInference") as upper, \
             patch("torch.cuda.get_device_properties", return_value=SimpleNamespace(multi_processor_count=170)), \
             patch("torch.cuda.device", return_value=nullcontext()), \
             patch("torch.cuda.memory_reserved", side_effect=[100, 20]), \
             patch("torch.cuda.empty_cache", side_effect=lambda: events.append("released")):
            context = upper.return_value
            context.__enter__.return_value.deck.context.side_effect = lambda obs: [obs["k"]]
            context.__exit__.side_effect = lambda *args: events.append("closed")
            rows = {i: {"observation": {"k": np.array([i])}} for i in range(257)}
            joint_initial([receiver(0), receiver(1)], rows)
        self.assertEqual(events, [(0, 256), (1, 256), (0, 1), (1, 1), "closed", "released"])

    def test_one_entry_for_odd_even_and_more_games_than_gpu_slots(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {
            "STS_FULL480_RUN_DIR": tmp, "STS_FULL480_MPS_PLANS": tmp,
        }), patch("sts2.search.split_service.GpuService", Owner), \
             patch("sts2.search.initial_joint_encoder.joint_initial"):
            self.assertIs(search_service_type(1), Owner)
            for n in (2, 3, 17, 63, 128, 129, 255, 256, 257, 513):
                with self.subTest(n=n):
                    factory = search_service_type(n)
                    self.assertIs(factory, SplitService)
                    service = factory(n, None, frame=32768)
                    self.assertEqual([o.capacity for o in service.owners], [(n + 1) // 2, n // 2])
                    rows = {i: dict(mirror=(i, 7, 9), budget=1024 if i % 3 == 0 else 256, nonce=i)
                            for i in range(n)}
                    service.submit(rows)
                    self.assertEqual(service.outstanding, set(rows))
                    results = {}
                    while service.outstanding:
                        replies = service.receive()
                        self.assertTrue(replies and results.keys().isdisjoint(replies))
                        results.update(replies)
                    for i, row in rows.items():
                        self.assertEqual(results[i], dict(row, mirror=(i // 2, 7, 9)))
        with patch.dict(os.environ, {"STS_FULL480_MPS_PLANS": ""}):
            self.assertIs(search_service_type(513), GpuService)
            self.assertEqual(search_slots(513, calibrated=False), 128)

    def test_queued_rows_own_their_inputs_and_survive_failed_dispatch(self):
        queue = RootQueue(1)
        sent = []
        def send(kind, rows):
            sent.append(dict(rows))
        bits = bytearray(b"a")
        queue.submit({8: b"first", 3: bits, 7: b"last"}, send)
        bits[0] = ord("b")
        with self.assertRaises(ValueError):
            queue.submit({3: b"duplicate"}, send)
        with self.assertRaises(ValueError):
            queue.complete({7: None}, send)
        def failed(kind, rows):
            raise OSError("transport unavailable")
        with self.assertRaises(OSError):
            queue.complete({8: None}, failed)
        self.assertEqual(queue.outstanding, {8, 3, 7})
        for i in (8, 3, 7):
            queue.complete({i: None}, send)
        self.assertEqual(sent, [{8: b"first"}, {3: b"a"}, {7: b"last"}])
        self.assertFalse(queue.outstanding)
