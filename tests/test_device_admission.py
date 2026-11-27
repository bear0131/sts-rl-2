import copy
from pathlib import Path
import sys
import unittest

from tools.analyze_device_admission import occupancy


class AdmissionTests(unittest.TestCase):
    def setUp(self):
        self.roots = [dict(step=1, env=0, hist=[1, 1, 1]), dict(step=2, env=0, hist=[0, 1]),
                      dict(step=2, env=1, hist=[2])]
        self.window = dict(row_limit=4, root_order=[[1, 0], [2, 0], [2, 1]],
                           audits={'gpu': dict(start_wave=[0, 2, 0], waves=3, peak_live=2, branch_rows=4)})

    def test_unequal_lifetimes_and_terminal_first_action(self):
        data = occupancy(self.roots, self.window, 'gpu')
        self.assertEqual(data['wave_counts'], [3, 0, 0, 0, 0, 0, 0])
        self.assertEqual(data['rows'], 4)
        self.assertEqual(data['last_root'], dict(step=2, env=0, start=2, duration=1, end=3))

    def test_rejects_early_successor_and_invalid_receipts(self):
        for change in [dict(start_wave=[0, 1, 0]), dict(branch_rows=5), dict(peak_live=3),
                       dict(start_wave=[0, 4, 0]), dict(waves=4)]:
            w = copy.deepcopy(self.window)
            w['audits']['gpu'].update(change)
            with self.assertRaises(ValueError):
                occupancy(self.roots, w, 'gpu')

    def test_every_leaf_finishes_on_the_forced_action(self):
        data = occupancy([self.roots[-1]], dict(root_order=[[2, 1]], row_limit=0,
                         audits={'gpu':dict(start_wave=[0], waves=0, peak_live=0, branch_rows=0)}), 'gpu')
        self.assertEqual((data['rows'], data['peak'], sum(data['wave_counts'])), (0, 0, 0))

    def test_device_admission_respects_dependencies_and_live_capacity(self):
        try:
            import torch
            import triton
        except ImportError:
            self.skipTest('requires Torch and Triton on CUDA')
        if not torch.cuda.is_available():
            self.skipTest('requires a CUDA device')
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
        self.addCleanup(sys.path.pop, 0)
        from replay_device_admission import decide, open_lanes
        def vector(v):
            return torch.tensor(v, device='cuda', dtype=torch.int32)
        # A's first root has retired, B is running, A's second root costs two
        # surviving lanes (three originally requested), C is dead on arrival.
        pred, step = vector([-1,-1,0,-1,2]), vector([1,1,2,2,3])
        budgets, done, costs = vector([4,4,3,1,2]), vector([4,2,1,1,0]), vector([4,4,2,0,2])
        control = vector([2,0,0,0,0,7])
        initial = [[1]*4, [1]*4, [1,0,1,0], [0]*4, [1,1,0,0]]
        first = vector([v for row in initial for v in row])
        for fixed, expected in ((True,[0,0,0,0,0]), (False,[0,0,1,1,0])):
            phase, new, left = vector([1,1,0,0,0]), vector([-1]*5), vector([-1])
            start = vector([-1]*5)
            decide[(1,)](phase,pred,step,budgets,done,costs,control,new,left,start,5,4,fixed,8,True)
            self.assertEqual(new.tolist(), expected)
            self.assertEqual(int(left.item()), 4)
            self.assertEqual(start.tolist(), [7 if yes else -1 for yes in expected])
            alive = torch.zeros_like(first)
            open_lanes[(5,)](new,first,alive,4,4)
            self.assertEqual(alive.tolist(), [v*yes for yes, row in zip(expected, initial) for v in row])
