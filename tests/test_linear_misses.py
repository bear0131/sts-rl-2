from collections import Counter
import unittest
from unittest.mock import Mock, patch

import torch

from sts2.search.calibrated_linear import FrozenLinear


class LinearMisses(unittest.TestCase):
    def test_fallback_output_and_optional_capture_accounting(self):
        x = Mock(is_cuda=True, dtype=torch.float32, ndim=2, shape=(8, 4))
        w = Mock(dtype=torch.float32, ndim=2, shape=(3, 4))
        x.stride.return_value = w.stride.return_value = (4, 1)
        x.data_ptr.return_value = w.data_ptr.return_value = 4096
        x.numel.return_value = 32
        layer = FrozenLinear.__new__(FrozenLinear)
        layer.mode, layer.plans, layer.counts = "use", {}, Counter()
        layer.native = Mock(return_value=object())
        layer.missing_shapes = None
        with patch.object(torch.cuda, "is_current_stream_capturing") as capture:
            self.assertIs(layer(x, w), layer.native.return_value)
            capture.assert_not_called()
            self.assertEqual(layer.missing_plan_rows(), [])
            layer.missing_shapes = Counter()
            capture.return_value = False
            self.assertIs(layer(x, w), layer.native.return_value)
            entry, = layer.missing_plan_rows()
            self.assertFalse(entry["listed"])
            self.assertEqual((entry["graph_capture"], entry["calls"]), (False, 1))
            layer.plans[entry["key"]] = None
            capture.return_value = True
            self.assertIs(layer(x, w), layer.native.return_value)
            self.assertIs(layer(x, w), layer.native.return_value)
        captured = next(row for row in layer.missing_plan_rows() if row["graph_capture"])
        self.assertTrue(captured["listed"])
        self.assertEqual(captured["calls"], 2)
        self.assertEqual(layer.counts["missing"], layer.native.call_count)
