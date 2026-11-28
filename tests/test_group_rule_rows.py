import unittest

import torch


@unittest.skipUnless(torch.cuda.is_available(), "requires Triton on CUDA")
class RuleRowTests(unittest.TestCase):
    def test_turn_work_is_scoped_to_a_successful_frame(self):
        for counters in (2, 4, 8):
            with self.subTest(counters=counters):
                self.check_turn_work(counters)

    def check_turn_work(self, counters):
        from sts2.search.step_kernels import frame_commit, frame_prepare

        live = torch.arange(13, dtype=torch.int32, device="cuda")
        out_live, out_world = torch.empty_like(live), torch.empty_like(live)
        dispatch, summary = live.new_zeros(1), live.new_zeros(10)
        control = torch.zeros(32 + counters, dtype=torch.int64, device="cuda")
        control[0], control[2], control[28] = 13, 1, 2
        work = live.new_full((counters + 16,), -27)

        def prepare():
            frame_prepare[(1,)](live, live, out_live, out_world, dispatch, control, 8, 16, work, counters)
            self.assertEqual(work[:counters].tolist(), [0] * counters)
            self.assertTrue((work[counters:] == -27).all().item())

        prepare()
        self.assertEqual(dispatch.item(), 8)
        work[:counters] = live.new_tensor([7, 3, 2, 1, 1, 2, 0, 1][:counters])
        summary[2] = 1
        frame_commit[(1,)](summary, dispatch, control, work, counters)
        self.assertEqual(control[32:].tolist(), [0] * counters)
        self.assertEqual(control[1].item(), 0)
        control[3], summary[2] = 0, 0
        prepare()
        work[:counters] = live.new_tensor([6, 2, 2, 0, 1, 1, 0, 1][:counters])
        frame_commit[(1,)](summary, dispatch, control, work, counters)
        self.assertEqual(control[32:].tolist(), [6, 2, 2, 0, 1, 1, 0, 1][:counters])
        prepare()
        self.assertEqual(dispatch.item(), 5)
        self.assertEqual(out_live[:5].tolist(), list(range(8, 13)))
        work[:counters] = live.new_tensor([3, 1, 0, 2, 0, 1, 2, 0][:counters])
        frame_commit[(1,)](summary, dispatch, control, work, counters)
        self.assertEqual(control[32:].tolist(), [9, 3, 2, 2, 1, 2, 2, 1][:counters])

    def test_wide_groups_keep_physical_lanes_and_metadata_together(self):
        from sts2.search.step_kernels import group_rule_rows

        for width in (1024, 4096, 8192):
            with self.subTest(width=width):
                n = width + 17
                rows = torch.arange(n + 3, dtype=torch.int32, device="cuda")
                groups = torch.where(rows % 3 == 0, 32767, rows % 9)
                live = 2 * (n + 2 - rows)
                meta = 11 * rows[:, None] + rows[:4]
                out_live, out_meta = torch.empty_like(live), torch.empty_like(meta)
                dispatch = rows.new_tensor([n])
                summary = rows.new_zeros(4)
                status = rows.new_tensor([0, 0, 1, 0])
                for interleave in (False, True):
                    out_live.fill_(-1)
                    out_meta.fill_(-1)
                    group_rule_rows[(2,)](groups, live, meta, out_live, out_meta,
                                         dispatch, summary, status, width, interleave)
                    order = []
                    for start in range(0, n, width):
                        tile = sorted(range(start, min(start + width, n)), key=lambda i: 32767 if i % 3 == 0 else i % 9)
                        if interleave:
                            tile = [tile[i // 2] if i % 2 == 0 else tile[-1 - i // 2] for i in range(len(tile))]
                        order.extend(tile)
                    self.assertTrue(torch.equal(out_live[:n], live[order]))
                    self.assertTrue(torch.equal(out_meta[:n], meta[order]))
                    self.assertTrue(torch.all(out_live[n:] == -1).item())
                    self.assertTrue(torch.all(out_meta[n:] == -1).item())

    def test_partial_tile_ties_and_gated_frames(self):
        from sts2.search.step_kernels import group_rule_rows

        rows = torch.arange(512, dtype=torch.int32, device="cuda")
        groups = (rows * 11) % 5
        live = 2 * rows + 3
        meta = rows[:, None] * 4 + rows[:4]
        out_live, out_meta = torch.empty_like(live), torch.empty_like(meta)
        dispatch = torch.tensor([269], device="cuda")
        status = torch.zeros(4, device="cuda", dtype=torch.int64)
        summary = torch.zeros_like(status)
        for enabled, error, overflow in [(0, 0, 0), (1, 1, 0), (1, 0, 1), (1, 0, 0)]:
            out_live.fill_(-1)
            out_meta.fill_(-1)
            status[2], status[3], summary[2] = enabled, error, overflow
            group_rule_rows[(2,)](groups, live, meta, out_live, out_meta, dispatch, summary, status, 256)
            expected = []
            if enabled and not (error or overflow):
                for start, end in [(0, 256), (256, 269)]:
                    expected.extend(sorted(range(start, end), key=lambda row: row * 11 % 5))
            n = len(expected)
            if n:
                self.assertTrue(torch.equal(out_live[:n], live[expected]))
                self.assertTrue(torch.equal(out_meta[:n], meta[expected]))
            self.assertTrue(torch.all(out_live[n:] == -1).item())
            self.assertTrue(torch.all(out_meta[n:] == -1).item())

        for size in (1, 2, 255, 256, 269):
            dispatch[0] = size
            out_live.fill_(-1)
            out_meta.fill_(-1)
            group_rule_rows[(2,)](groups, live, meta, out_live, out_meta, dispatch, summary, status, 256, True)
            expected = []
            for start in range(0, size, 256):
                group = sorted(range(start, min(start + 256, size)), key=lambda row: row * 11 % 5)
                expected.extend(group[i // 2] if i % 2 == 0 else group[-1 - i // 2] for i in range(len(group)))
            self.assertTrue(torch.equal(out_live[:size], live[expected]))
            self.assertTrue(torch.equal(out_meta[:size], meta[expected]))
            self.assertTrue(torch.all(out_live[size:] == -1).item())
            self.assertTrue(torch.all(out_meta[size:] == -1).item())
