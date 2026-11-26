import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from sts2.search.device_loop import DeviceLoop, load_library


class ConditionalFrameTests(unittest.TestCase):
    def test_old_receipt_and_library_checksum(self):
        with TemporaryDirectory() as tmp, patch.object(torch.cuda.CUDAGraph, "raw_cuda_graph", create=True):
            directory = Path(tmp)
            manifest = directory / "build.json"
            manifest.write_text(json.dumps({"files": {}}))
            self.assertIsNone(load_library(directory))
            name = "libsts_device_loop.so"
            (directory / name).write_bytes(b"wrong library")
            manifest.write_text(json.dumps({"files": {name: "0" * 64}}))
            with self.assertRaisesRegex(ValueError, "checksum"):
                load_library(directory)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA conditional graphs")
    def test_gated_frames_and_rebuild(self):
        from sts2.search.run_device import artifact_directory

        lib = load_library(artifact_directory())
        if lib is None:
            self.skipTest("requires the conditional graph build")
        for remaining in (12, 6):
            status = torch.zeros(32, dtype=torch.int64, device="cuda")
            graph = torch.cuda.CUDAGraph(keep_graph=True)
            with torch.cuda.graph(graph):
                status[0].sub_(1)
                status[5].add_(1)
                status[1].zero_()
                status[27].copy_(status[5] == status[6])
            big = DeviceLoop(lib, graph, status, 4)
            small = DeviceLoop(lib, graph, status, 0)
            try:
                for pause_flag in (3, 27):
                    status.zero_()
                    status[0], status[2], status[28], status[pause_flag] = remaining, 1, 20, 1
                    big.run()
                    small.run()
                    self.assertEqual(status[5].item(), 0)
                status.zero_()
                status[0], status[1], status[2], status[28] = 4, 1, 1, 20
                big.run()
                self.assertEqual(status[0].item(), 3)

                status.zero_()
                status[0], status[2], status[6], status[28] = remaining, 1, 2, 20
                big.run()
                small.run()
                self.assertEqual(status[5].item(), 2)

                for limit in (3, 64):
                    status.zero_()
                    status[0], status[2], status[28] = remaining, 1, limit
                    big.run()
                    self.assertEqual(status[0].item(), max(4, remaining - limit))
                    small.run()
                    self.assertEqual(status[5].item(), min(limit, remaining))
                    small.run()
                    self.assertEqual(status[5].item(), min(limit, remaining))
            finally:
                torch.cuda.synchronize()
                small.close()
                big.close()
                graph.reset()
