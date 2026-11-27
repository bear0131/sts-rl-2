import unittest
from tools.search_refill_workload import compare


class SearchRefillTest(unittest.TestCase):
    def test_swapping_long_and_short_roots_can_overlap(self):
        one, long = [0, 1], [0, 0, 0, 0, 1]
        roots = [dict(step=step, env=env, hist=h) for step, pair in enumerate(((one, long), (long, one)))
                 for env, h in enumerate(pair)]
        result = compare(roots, 2)
        self.assertEqual((result['barrier']['waves'], result['refill']['waves']), (8, 5))
        self.assertEqual(result['refill']['rows'], 10)
        self.assertEqual(result['peak_refill_roots'], 2)

    def test_one_game_is_sequential_and_immediate_leaves_consume_no_wave(self):
        roots = [dict(step=i, env=0, hist=h) for i, h in enumerate(([0, 0, 1], [3], [0, 0, 1]))]
        result = compare(roots, 1)
        self.assertEqual(result['barrier'], result['refill'])
        self.assertEqual(result['refill']['waves'], 4)

    def test_reject_overbooked_cohort(self):
        with self.assertRaises(ValueError):
            compare([dict(step=0, env=i, hist=[1]) for i in range(2)], 1)
