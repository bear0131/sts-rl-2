import gzip
import tempfile
import unittest
from pathlib import Path

import numpy as np

from prepare_rule_ablation import select


class RuleAblationSelection(unittest.TestCase):
    def test_end_turns_only_preserves_native_buttons(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            keys = np.arange(160, dtype="<u8")
            kinds = np.where(keys % 3, 4, 0).astype("<u8")
            records = np.uint64(1 << 63) | (kinds << 29) | (keys % 5)
            records[::11] = 0
            records.tofile(path / "trace")
            self.assertEqual(select(path / "trace", path / "cases", 32, turns_only=True), 32)
            indexes, buttons, masks = np.fromfile(path / "cases", dtype="<u4").reshape(3, 32)
            self.assertTrue(np.all(indexes[1:] > indexes[:-1]))
            self.assertTrue(np.all((buttons >> 29) == 4))
            np.testing.assert_array_equal(records[indexes].astype("<u4"), buttons)
            self.assertFalse(np.any(masks))

    def test_same_transitions_and_matched_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            # Empty rows, policy-only buttons, cards, turns, potions and selections.
            types = np.tile(np.array([0, 7, 0, 4, 0, 5, 1, 2], dtype="<u8"), 32)
            loops = np.arange(len(types), dtype="<u8")
            trace = np.uint64(1 << 63) | (loops << 32) | (types << 29) | (loops % 3)
            trace[::13] = 0
            with gzip.open(path / "work.gz", "wb") as f:
                f.write(trace.tobytes())
            sizes = select(path / "work.gz", path / "selection", 80)
            keys, actions, masks = np.fromfile(path / "selection", dtype="<u4").reshape(3, 80)
            self.assertTrue(np.all(keys[1:] > keys[:-1]))
            np.testing.assert_array_equal(actions, trace[keys].astype("<u4"))
            self.assertTrue(np.all((trace[keys] >> 63) == 1))
            self.assertFalse(np.isin(types[keys], [5, 7]).any())
            omitted = lambda mode: np.flatnonzero((masks >> mode) & 1)
            self.assertEqual(sizes[5:8], [8, 8, 8])
            self.assertEqual(sizes[2], sizes[10])
            self.assertEqual(sizes[8], sizes[1] + sizes[2])
            self.assertEqual(sizes[9], 80)
            self.assertTrue(np.all(types[keys[omitted(10)]] == 0))
            np.testing.assert_array_equal(omitted(5), np.arange(72, 80))
            np.testing.assert_array_equal(omitted(6), np.arange(8))


if __name__ == "__main__":
    unittest.main()
