from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
import torch

from tests.integration.queued_rank import BorrowedRootPrefix, RootBatchQueues, changed
from tests.integration.queued_search_frames import disjoint_overlap, graph_dependencies, subset
from sts2.decision.upper_tokens import TokenMemory
from sts2.search.entity_prefix import EntityPrefixBank


class SearchQueues(unittest.TestCase):
    def test_device_group_orders_each_branch_and_each_stage(self):
        jobs = [[("A0s", "A0r"), ("A1s", "A1r")], [("B0s", "B0r")]]
        graphs, same_stage, same_branch = graph_dependencies(jobs)
        self.assertEqual(graphs, ["A0s", "A0r", "B0s", "B0r", "A1s", "A1r"])
        self.assertEqual(same_stage, [-1, -1, 0, 1, 2, 3])
        self.assertEqual(same_branch, [-1, 0, -1, 2, 1, 4])
        self.assertNotIn(graphs.index("A0r"), (same_stage[2], same_branch[2]))

    def test_frozen_keys_are_shared_until_the_first_permanent_change(self):
        search = SimpleNamespace(cfg=SimpleNamespace(slots=2))
        owner = EntityPrefixBank(search)
        first, second = BorrowedRootPrefix(search), BorrowedRootPrefix(search)
        keys = torch.ones(2, 1, 3, 4)
        owner.roots(TokenMemory([(keys, keys)], torch.ones(2, 3, dtype=torch.bool)))
        for bank in (first, second):
            bank.borrow(owner)
            self.assertEqual(bank.layers[0][0].data_ptr(), owner.layers[0][0].data_ptr())
        new_keys = torch.full((1, 1, 3, 4), 5.0)
        first.store(TokenMemory([(new_keys, new_keys)], torch.ones(1, 3, dtype=torch.bool)), owner.used)
        self.assertEqual(first.copies, 1)
        self.assertEqual(second.used, 2)
        self.assertEqual(first.used, 3)
        self.assertNotEqual(first.layers[0][0].data_ptr(), owner.layers[0][0].data_ptr())
        self.assertEqual(second.layers[0][0].data_ptr(), owner.layers[0][0].data_ptr())
        with self.assertRaises(ValueError):
            second.store(TokenMemory([(keys, keys)], torch.ones(2, 3, dtype=torch.bool)), 0)

    def test_each_root_keeps_its_original_owner_and_leaf_offset(self):
        pools = [Mock(m=3), Mock(m=2)]
        parent = SimpleNamespace(
            cfg=SimpleNamespace(slots=5), children=[SimpleNamespace(pool=p) for p in pools]
        )
        queues = RootBatchQueues(parent, "shared", None, [])
        rows = {owner: {"leaf_offset": i * 256} for i, owner in enumerate([7, 2, 21, 35, 8])}
        queues.submit(rows)
        received = [list(p.submit.call_args.args[0].items()) for p in pools]
        self.assertEqual([len(requests) for requests in received], [3, 2])
        self.assertEqual(received[0] + received[1], list(rows.items()))
        for p in pools:
            p.submit.reset_mock()
        with self.assertRaises(ValueError):
            queues.submit(dict.fromkeys(range(6)))
        for p in pools:
            p.submit.assert_not_called()

    def test_collect_from_correct_native_workspace_and_restore_owner_on_failure(self):
        pools = [Mock(m=1, pending=True), Mock(m=1, pending=True)]
        parent = SimpleNamespace(
            cfg=SimpleNamespace(slots=2), children=[SimpleNamespace(pool=p) for p in pools]
        )
        queues = RootBatchQueues(parent, "shared", None, [])
        parent.pool = queues

        def first():
            self.assertIs(parent.pool, pools[0])
            return {47: 101}

        def second():
            self.assertIs(parent.pool, pools[1])
            return {99: 12}

        pools[0].receive.side_effect = first
        pools[1].receive.side_effect = second
        self.assertEqual(queues.receive(), {47: 101, 99: 12})
        self.assertIs(parent.pool, queues)
        pools[1].receive.side_effect = lambda: {47: 12}
        with self.assertRaisesRegex(ValueError, "twice"):
            queues.receive()
        self.assertIs(parent.pool, queues)

    def test_overlap_counts_only_concurrent_intervals(self):
        self.assertEqual(disjoint_overlap([(8, 11), (1, 4)], [(0, 2), (3, 10)]), 4)
        self.assertEqual(disjoint_overlap([(1, 2)], [(2, 3)]), 0)
        self.assertEqual(disjoint_overlap([], [(2, 3)]), 0)

    def test_test_cohorts_keep_their_game_rng_and_both_search_rngs(self):
        state = dict(
            games=list(range(8)),
            rng=list("abcdefghXY"),
            starts=np.arange(8),
            balances=np.arange(8),
            signature={"config": {"slots": 8}},
        )
        picked = subset(state, 3, 4)
        self.assertEqual(picked["games"], [3, 4, 5, 6])
        self.assertEqual(picked["rng"], list("defgXY"))
        self.assertEqual(picked["signature"]["config"]["slots"], 4)
        self.assertEqual(state["signature"]["config"]["slots"], 8)
        with self.assertRaises(ValueError):
            subset(state, 6, 4)

    def test_one_changed_search_transition_or_training_field_fails_equality(self):
        a = dict(work={"search_transitions": 9}, hashes={"behavior": "a"}, ends=[])
        b = dict(work={"search_transitions": 8}, hashes={"behavior": "b"}, ends=[])
        self.assertEqual(changed(a, b), ["work.search_transitions", "hashes.behavior"])
