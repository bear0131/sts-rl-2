import unittest

import numpy as np

from tools.analyze_native_student_packets import schedule


class PacketDemandTest(unittest.TestCase):
    def test_next_root_and_next_draw_wait_for_their_predecessors(self):
        lengths = np.array([[[3, 1], [1, 0]], [[2, 1], [0, 0]]])
        # Both games fit. The first game's next decision waits three packets,
        # then needs two more. No leaf gets a second draw in the same packet.
        report = schedule(lengths, pages=4, rows=8)
        self.assertEqual(report["waves"], 5)
        self.assertEqual(report["mean_rows"], 8 / 5)

    def test_page_lease_and_empty_root(self):
        lengths = np.array([[[2, 0], [1, 0]], [[0, 0], [1, 0]]])
        self.assertEqual(schedule(lengths, pages=2, rows=8)["waves"], 4)
        self.assertEqual(schedule(np.zeros_like(lengths), pages=2, rows=8)["waves"], 0)
        with self.assertRaises(ValueError):
            schedule(lengths, pages=1, rows=8)
