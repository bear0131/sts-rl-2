"""Regress the distinction between a search root's dependency and lockstep slots."""
import unittest

import numpy as np

from tests.integration.inspect_fixed_student_tape import count


class SearchDependencyTest(unittest.TestCase):
    def test_independent_roots_and_sequential_games(self):
        tape = np.zeros((2, 2, 3, 6), dtype=np.uint8)
        tape[0, 0, 0, 1:4] = 1
        tape[0, 0, 1, 1] = 4
        tape[0, 1, 0, 1:3] = 2
        tape[1, 0, 1, 2:4] = 1
        budgets = np.array([[3, 1], [2, 0]])
        result = count(tape, budgets)
        self.assertEqual((result["roots"], result["leaves"], result["student_choices"]), (3, 6, 8))
        self.assertEqual(result["longest_leaf"], 3)
        self.assertEqual(result["longest_game_chain"], 5)
        self.assertEqual(result["synchronized_slots"], 15)
        self.assertEqual(result["roots_detail"][0]["forced_only"], 1)
        tape[1, 0, 2, 1] = 1
        with self.assertRaises(ValueError):
            count(tape, budgets)


if __name__ == "__main__":
    unittest.main()
