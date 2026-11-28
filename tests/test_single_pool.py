import unittest

import torch
import triton

from tests.integration.single_pool import (
    cancel_failed_preview,
    enable_pair,
    gather_rows,
    mark_rows,
    restore_retry_order,
    sample_readiness,
    split_ticket,
    publish_finished_tile,
    unfinished_before_stage,
)


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class SinglePool(unittest.TestCase):
    def tensor(self, values, dtype=torch.int32):
        return torch.tensor(values, dtype=dtype, device="cuda")

    def setUp(self):
        self.control = self.tensor([0] * 32, torch.int64)
        self.control[2] = 1
        self.control[28] = 2
        self.enabled = self.tensor([1])
        self.summary = self.tensor([0] * 10)
        self.audit = self.tensor([0] * 9, torch.int64)

    def gather(self, ids, ready, claimed, capacity, *, early):
        blocks = max(1, triton.cdiv(len(ids), 256))
        counts = self.tensor([len(ids)])
        source = self.tensor(ids or [-1])
        tmp = self.tensor([0] * (256 * blocks))
        totals = self.tensor([0] * blocks)
        live = torch.empty_like(tmp)
        worlds = torch.empty_like(tmp)
        dispatch = self.tensor([-1])
        mark_rows[(blocks,)](
            source,
            counts,
            ready,
            claimed,
            tmp,
            totals,
            self.enabled,
            self.summary,
            self.control,
            early,
            256,
        )
        gather_rows[(blocks,)](
            source,
            counts,
            tmp,
            totals,
            live,
            worlds,
            dispatch,
            claimed,
            self.audit,
            blocks * 256,
            capacity,
            8,
            early,
            256,
            triton.next_power_of_2(blocks),
        )
        n = int(dispatch.item())
        self.assertEqual(worlds[:n].tolist(), [job // 8 for job in live[:n].tolist()])
        return live[:n].tolist()

    def test_survivors_are_handed_off_once_across_a_block_boundary(self):
        ids = list(range(769))[::2][::-1]
        ready = self.tensor([1 if i % 5 in (0, 1) else 2 if i % 5 == 2 else 0 for i in range(769)])
        claimed = torch.zeros_like(ready)
        expected = [job for job in ids if job % 5 in (0, 1)][:88]
        early = self.gather(ids, ready, claimed, 88, early=True)
        self.assertEqual(early, expected)
        survivors = [job for job in reversed(ids) if job % 5 != 2]
        late = self.gather(survivors, ready, claimed, len(ids), early=False)
        self.assertEqual(late, [job for job in survivors if job not in set(early)])
        self.assertEqual(sorted(early + late), sorted(survivors))
        self.assertEqual(self.audit[5:7].tolist(), [len(early), len(late)])

    def test_failed_early_score_reissues_once_and_terminal_rows_stay_out(self):
        ids = [4, 2, 1]
        ready = self.tensor([0, 1, 2, 0, 1])
        claimed = torch.zeros_like(ready)
        self.assertEqual(self.gather(ids, ready, claimed, 8, early=True), [4, 1])
        self.summary[2] = 32
        count = self.tensor([2])
        cancel_failed_preview[(1,)](count, self.summary)
        self.assertEqual(count.item(), 0)
        self.assertEqual(self.gather([1, 4], ready, claimed, 8, early=False), [1, 4])
        self.control[27] = 1
        self.assertEqual(self.gather([1, 4], ready, claimed, 8, early=False), [])
        self.assertEqual(self.gather([], ready, claimed, 8, early=True), [])

    def test_pair_needs_complete_first_step_and_room_for_a_second(self):
        self.control[0] = 8
        for cursor, count, steps, target, expected in (
            (0, 8, 0, 2, 1),
            (3, 5, 0, 2, 1),
            (0, 7, 0, 2, 0),
            (0, 8, 1, 2, 0),
            (0, 0, 0, 2, 0),
        ):
            with self.subTest(cursor=cursor, count=count, steps=steps, target=target):
                self.control[1], self.control[5], self.control[28] = cursor, steps, target
                enable_pair[(1,)](self.control, self.tensor([count]), self.summary, self.enabled)
                self.assertEqual(self.enabled.item(), expected)

    def test_device_loop_only_pairs_a_complete_dense_set_with_static_context(self):
        self.control[0], self.control[1], self.control[28] = 12, 8, 2
        gate = self.tensor([1])
        enable_pair[(1,)](self.control, self.tensor([4]), self.summary, self.enabled, 8, gate)
        self.assertEqual(self.enabled.item(), 0)
        self.control[0], self.control[1] = 8, 0
        enable_pair[(1,)](self.control, self.tensor([8]), self.summary, self.enabled, 8, gate)
        self.assertEqual(self.enabled.item(), 1)
        gate.zero_()
        enable_pair[(1,)](self.control, self.tensor([8]), self.summary, self.enabled, 8, gate)
        self.assertEqual(self.enabled.item(), 0)

    def test_no_wait_snapshot_and_real_score_overlap_counters(self):
        finished, first, early = self.tensor([4]), self.tensor([10]), self.tensor([2])
        sample_readiness[(1,)](finished, first, self.enabled, self.audit, 50, False, num_warps=1)
        self.assertEqual(self.audit[:5].tolist(), [1, 1, 0, 10, 4])
        self.summary[9] = 2
        unfinished_before_stage[(1,)](finished, first, early, self.summary, self.audit, 7, num_warps=1)
        finished.fill_(10)
        unfinished_before_stage[(1,)](finished, first, early, self.summary, self.audit, 8, num_warps=1)
        self.assertEqual(self.audit[7:].tolist(), [1, 0])

    def test_event_handoff_uses_actual_rows_and_preserves_the_tail_metadata(self):
        source = self.tensor([3, 0, 5, 4, 1])
        meta = torch.arange(20, dtype=torch.int32, device="cuda")
        tail = torch.empty_like(source)
        second = torch.empty_like(meta)
        first_count, second_count = self.tensor([-1]), self.tensor([-1])
        split_ticket[(1,)](source, meta, self.tensor([5]), first_count, tail, second, second_count, 50, 256)
        self.assertEqual((first_count.item(), second_count.item()), (3, 2))
        self.assertEqual(tail[:2].tolist(), [4, 1])
        self.assertEqual(second[:8].tolist(), list(range(12, 20)))
        flags = self.tensor([0] * 6)
        ended = self.tensor([0])
        alive = self.tensor([0, 1, 1, 1, 1, 0])
        publish_finished_tile[(1,)](
            source, first_count, alive, flags, ended, self.summary, self.control, 256
        )
        self.assertEqual(flags.tolist(), [2, 0, 0, 1, 0, 2])
        self.assertEqual(ended.item(), 3)

    def test_retry_preserves_exact_unpaid_rows_after_paid_rows(self):
        live = self.tensor([22, 33, 44, 55, 66])
        worlds = torch.zeros_like(live)
        paid, unpaid = self.tensor([33, 55]), self.tensor([66, 22, 44])
        self.summary[2] = 1
        restore_retry_order[(1,)](
            live, worlds, paid, self.tensor([2]), unpaid, self.tensor([3]), self.summary, 8, 256
        )
        self.assertEqual(live.tolist(), [33, 55, 66, 22, 44])
        self.assertEqual(worlds.tolist(), [v // 8 for v in live.tolist()])


if __name__ == "__main__":
    unittest.main()
