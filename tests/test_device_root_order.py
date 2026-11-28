import unittest

import numpy as np
import torch


@unittest.skipUnless(torch.cuda.is_available(), "requires the CUDA root scheduler")
class DeviceRootOrderTests(unittest.TestCase):
    def test_numpy_checkpoint_order_and_partial_last_world(self):
        from sts2.search.device_root_order import DeviceRootOrder, rank_words

        masks = np.random.default_rng(81)
        rank = np.random.default_rng(163559)
        rank.integers(17, dtype=np.uint32)
        slots, width = 29, 198
        plan = DeviceRootOrder(rank.bit_generator.state, slots, width, device="cuda", normal_budget=256, boss_budget=1024)
        for t in range(16):
            legal = masks.random((slots, width)) < masks.uniform(0.01, 1., (slots,1))
            eligible = masks.random(slots) < (0 if t == 6 else 0.8)
            boss = masks.random(slots) < 0.2
            legal[0] = False
            legal[0,13] = True
            plan.advance(*(torch.as_tensor(a,device="cuda") for a in (legal,eligible,boss)))
            sizes,budgets,offsets,nonces,order = (v.cpu().numpy() for v in
                                                (plan.sizes,plan.budgets,plan.offsets,plan.nonce,plan.order))
            leaf = 0
            for slot in range(slots):
                self.assertEqual(leaf,offsets[slot])
                buttons = np.flatnonzero(legal[slot])
                if not eligible[slot] or len(buttons)<2:
                    self.assertEqual((sizes[slot], budgets[slot], nonces[slot]), (0,0,-1))
                    continue
                self.assertEqual(nonces[slot],rank.integers(2**63-1))
                np.testing.assert_array_equal(order[slot,:sizes[slot]],buttons[rank.permutation(len(buttons))])
                self.assertEqual(budgets[slot],1024 if boss[slot] else 256)
                leaf += budgets[slot]
            np.testing.assert_array_equal(plan.state.cpu().numpy().view(np.uint64),rank_words(rank.bit_generator.state))
        resumed = np.random.default_rng(1)
        plan.restore_generator(resumed)
        self.assertEqual(resumed.bit_generator.state,rank.bit_generator.state)
        np.testing.assert_array_equal(resumed.permutation(198),rank.permutation(198))
