import unittest
from collections import Counter
from unittest.mock import patch

import numpy as np

from sts2.learning import token_rollout


class ObservationRows(unittest.TestCase):
    def setUp(self):
        self.rows = [
            dict(phase=np.array(i, dtype=np.int32), board=np.arange(6, dtype=np.float32) + i)
            for i in range(3)
        ]
        self.storage = {
            k: np.full((2, len(self.rows), *v.shape), -3, dtype=v.dtype)
            for k, v in self.rows[0].items()
        }

    def check_pack(self, counter):
        stats = Counter()
        result = token_rollout.pack_step(self.rows, self.storage, 1, stats)
        self.assertEqual(stats, {counter: 1})
        for key, field in result.items():
            self.assertTrue(np.shares_memory(field, self.storage[key]))
            np.testing.assert_array_equal(field, np.stack([row[key] for row in self.rows]))
            self.assertTrue((self.storage[key][0] == -3).all())

    @unittest.skipIf(token_rollout.copy_rows is None, "native observation packer unavailable")
    def test_native_and_partial_fallback(self):
        self.check_pack("native_observation_batches")
        self.rows[-1]["board"] = np.arange(12, dtype=np.float32)[1::2]
        self.rows[0]["phase"][()] = 9
        self.check_pack("fallback_observation_batches")

    def test_numpy_without_extension(self):
        with patch.object(token_rollout, "copy_rows", None):
            self.check_pack("fallback_observation_batches")

    @unittest.skipIf(token_rollout.copy_rows is None, "native observation packer unavailable")
    def test_reject_unsafe_buffers(self):
        target = np.empty((1, 3), dtype=np.float32)
        for source in [np.zeros(3, dtype=np.int32), np.zeros(2, dtype=np.float32),
                       np.zeros(3, dtype='>f4'), np.array([1, 2, 3], dtype=object)]:
            self.assertFalse(token_rollout.copy_rows([dict(x=source)], dict(x=target)))
        target.flags.writeable = False
        self.assertFalse(token_rollout.copy_rows([dict(x=np.zeros(3, np.float32))], dict(x=target)))
