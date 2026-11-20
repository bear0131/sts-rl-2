import unittest

from tools.paired_study_queue import evaluation_finished


class PairedStudyQueue(unittest.TestCase):
    def test_each_pair_can_release_before_the_other_finishes(self):
        good = dict(code=0, complete=8)
        first = [dict(rank=1, exit=good), dict(rank=0, exit=good)]
        second = [dict(rank=2, exit=good), dict(rank=3, exit=None)]
        self.assertTrue(evaluation_finished(first, [0, 1], 8))
        self.assertFalse(evaluation_finished(second, [2, 3], 8))
        second[1]["exit"] = dict(code=0, complete=7)
        with self.assertRaisesRegex(RuntimeError, "rank 3"):
            evaluation_finished(second, [2, 3], 8)
        second[1]["exit"] = dict(code=1, complete=8)
        with self.assertRaisesRegex(RuntimeError, "rank 3"):
            evaluation_finished(second, [2, 3], 8)
        with self.assertRaises(ValueError):
            evaluation_finished([first[1], second[0]], [0, 1], 8)
