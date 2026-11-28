import unittest
from copy import deepcopy
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import numpy as np
import torch

from sts2.decision.upper_tokens import EXIT
from sts2.search.root_ledger import RootLedger
from sts2.search.step_kernels import compact_finish
from sts2.search.successor_roots import SuccessorOpenings


class NextStepTests(unittest.TestCase):
    def setUp(self):
        if not torch.cuda.is_available():
            self.skipTest("requires a CUDA device")

    def test_one_device_handoff_after_half_of_original_roots_complete(self):
        control = torch.zeros(32, dtype=torch.int64, device="cuda")
        totals = torch.tensor([8, 0], dtype=torch.int32, device="cuda")
        done = torch.tensor([256, 1000, 30, 0], dtype=torch.int32, device="cuda")
        due = torch.tensor([256, 1024, 256, 0, 0], dtype=torch.int32, device="cuda")

        def frame(tick):
            control[4], control[5], control[28] = 1, tick, 128
            compact_finish[(1,)](totals, control, 1, 1, done, due, 4, 4, True)
            return int(control[28])

        self.assertEqual(frame(10), 128)
        self.assertEqual(due.tolist(), [256, 1024, 256, 0, 0])
        done[1] = 1024
        self.assertEqual(frame(11), 11)
        self.assertEqual(due.tolist(), [0, 0, 0, 0, 1])
        done[2] = 256
        self.assertEqual(frame(12), 128)

    def test_only_confirmed_slots_consume_rng_and_a_lease_moves_once(self):
        pool = NS(m=3, budget_cap=8, ledger=RootLedger(3), page_leases={}, bank=[None]*3, pending=True,
                  alive=torch.zeros(24, dtype=torch.int32, device="cuda"),
                  root_done=torch.zeros(3, dtype=torch.int32, device="cuda"),
                  upload=lambda data, dtype: torch.as_tensor(np.asarray(data, dtype), device="cuda"),
                  dynamic_context_roots=set(), frame_pipeline=NS(score_roots=Mock()), refresh=Mock())
        old = pool.ledger.claim([0, 1])
        for h in old:
            pool.bank[h.slot] = {"budget": 8}
            pool.page_leases[h.slot] = h
        search = NS(steps=1, pool=pool, random=np.random.default_rng(491),
                    cfg=NS(normal_budget=4, boss_budget=8))
        original_rng = deepcopy(search.random)
        games = [NS(env=NS(thick=NS(gc=NS(relic_ids=lambda: [])))) for _ in range(3)]
        build = Mock(side_effect=lambda env, obs, nonce, budget, **args: dict(
            nonce=nonce, budget=budget, boss=args["boss"], prefix=0, snapshot={"words": np.array([3, 1])},
            action_bits=np.array(args["button_order"]), semantic=np.array([7, 8]), worlds=np.array([[nonce]])))

        def submit(view, requests):
            handles = view.ledger.claim(requests)
            for h in handles:
                view.page_leases[h.slot] = h
                view.alive[h.slot*8:h.slot*8+requests[h.key]["budget"]] = 1
            return {h.key: h for h in handles}

        runner = SuccessorOpenings(search, build, submit)
        def obs(buttons):
            return dict(phase=np.array([EXIT]), combat_exit_anchor=np.array([False]),
                        combat_is_boss=np.array([False]), combat_legal=np.array(buttons))
        ready = {1: (obs([True, False, True]), 0, False, False, {})}
        runner.offer(games, ready, [], None)
        ready[0] = (obs([True, False, False]), 0, False, False, {})
        runner.offer(games, ready, [], None)
        build.assert_not_called()
        self.assertEqual(search.random.bit_generator.state, original_rng.bit_generator.state)
        pool.ledger.release(old[0])
        del pool.page_leases[0]
        # The real scheduler calls back from an inference context, then adopts
        # the same buffers from a no-grad caller outside that context.
        with torch.inference_mode():
            runner.offer(games, ready, [], None)
        slot, buttons, early = runner.plans[0]
        self.assertEqual(slot, 1)
        self.assertEqual(early["nonce"], int(original_rng.integers(2**63-1)))
        self.assertEqual(buttons, np.array([0, 2])[original_rng.permutation(2)].tolist())
        self.assertFalse(pool.alive.any().item())
        pool.ledger.release(old[1])
        del pool.page_leases[1]
        pool.pending = False
        search.steps = 2
        actual = dict(early, observation=NS(index=1))
        with self.assertRaisesRegex(RuntimeError, "early search input differs"):
            runner.admit(pool, {0: dict(actual, nonce=early["nonce"]+1)})
        self.assertFalse(pool.ledger.pending)
        with patch.object(pool.ledger, "generations", [90, 90, 90]):
            with self.assertRaisesRegex(RuntimeError, "generation"):
                runner.admit(pool, {0: actual})
        self.assertFalse(pool.ledger.pending)
        handles = runner.admit(pool, {0: actual})
        self.assertEqual(handles[0], pool.page_leases[0])
        self.assertEqual(pool.alive.tolist(), [1]*4+[0]*20)
        self.assertEqual(runner.report()["leaves"], 4)
        self.assertEqual(runner.report()["waves"][0]["unfinished"], 1)
        self.assertFalse(runner.view.page_leases)
