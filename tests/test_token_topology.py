from copy import deepcopy
from unittest import TestCase
from unittest.mock import Mock

import numpy as np
import torch

from sts2.learning.cluster import Cluster
from tools.merge_token_checkpoints import common_weights, merge, split


class TokenTopologyTest(TestCase):
    def shard(self, rank):
        return dict(rank=rank, round=569, signature=dict(world=4, run_id="old",
                    config=dict(slots=2, batch=32768), fork_from=dict(run_id="ancestor", round=504)),
                    precision={"ppo": "float32"}, agent={"p": torch.ones(1)},
                    adam={"state": {1: {"exp_avg": torch.ones(1)}}}, muon={"state": {}},
                    delta=torch.zeros(3), completed=10+rank,
                    games=[f"game-{rank}-0", f"game-{rank}-1"], starts=np.array([False, True]),
                    balances=np.array([0., float(rank)]), rng=[10*rank+i for i in range(4)],
                    recent=[(0, 2, 0.1, 1, 0), (1, 51, 1.4, 3, 1)],
                    recent_slots={0: (0, 2, 0.1, 1, 0), 1: (1, 51, 1.4, 3, 1)})

    def test_handoff_preserves_envs_rng_moments_and_slots(self):
        a, b = self.shard(2), self.shard(3)
        m = merge([a, b], "new", 2)
        self.assertEqual(m["rank"], 1)
        self.assertEqual(m["signature"], dict(world=2, run_id="new", config=dict(slots=4, batch=32768)))
        self.assertEqual(m["games"], a["games"] + b["games"])
        self.assertEqual(m["rng"], [20, 21, 30, 31, 22, 23])
        self.assertEqual(m["completed"], 25)
        self.assertEqual([r[-1] for r in m["recent"]], [0, 2, 1, 3])
        self.assertEqual(m["recent_slots"][3], (1, 51, 1.4, 3, 3))
        self.assertEqual(m["balances"].tolist(), [0., 2., 0., 3.])
        self.assertEqual(m["starts"].tolist(), [False, True, False, True])
        self.assertEqual(a["signature"]["config"]["slots"], 2)
        self.assertTrue(torch.equal(m["adam"]["state"][1]["exp_avg"], torch.ones(1)))

    def test_mismatched_moment_or_shard_is_rejected(self):
        a, b = self.shard(0), self.shard(1)
        other = deepcopy(b)
        other["adam"]["state"][1]["exp_avg"].zero_()
        for pair in ([a, other], [b, a], [a, a]):
            with self.assertRaises(ValueError):
                merge(pair, "new", 2)

    def test_expand_preserves_games_and_separates_rank_rng(self):
        src = self.shard(1)
        src["rng"][-2:] = [np.random.PCG64(seed).state for seed in (17, 19)]
        a, b = [split(src, "new", 8, rank) for rank in (2, 3)]
        self.assertEqual(a["games"] + b["games"], src["games"])
        self.assertEqual(a["rng"][:-2] + b["rng"][:-2], src["rng"][:-2])
        self.assertEqual(a["rng"][-2:], src["rng"][-2:])
        self.assertEqual(b["rng"][-1], np.random.PCG64(19).jumped().state)
        self.assertEqual(a["completed"] + b["completed"], src["completed"])
        np.testing.assert_array_equal(np.concatenate([a["balances"], b["balances"]]), src["balances"])
        self.assertEqual(b["recent_slots"][0], (*src["recent_slots"][1][:-1], 0))
        self.assertEqual(a["recent"], [a["recent_slots"][0]])
        self.assertEqual(a["signature"]["config"]["slots"], 1)
        self.assertNotIn("fork_from", a["signature"])
        self.assertTrue(torch.equal(a["delta"], b["delta"]))
        with self.assertRaises(ValueError):
            split(src, "new", 8, 1)

    def test_expansion_attests_the_weight_digest_used_by_trajectories(self):
        states = [self.shard(0), self.shard(1)]
        reports = [dict(run_id="old", world=4, round=569, rank=i, weight_sha256="e" * 64) for i in (0, 1)]
        self.assertEqual(common_weights(states, reports), "e" * 64)
        with self.assertRaises(ValueError):
            common_weights(states, reports[::-1])
        reports[1]["weight_sha256"] = "a" * 64
        with self.assertRaises(ValueError):
            common_weights(states, reports)

    def test_gather_exchanges_one_peer_on_a_two_rank_ring(self):
        c = Cluster.__new__(Cluster)
        c.rank, c.world_size, c.link = 1, 2, Mock()
        def exchange(sent, recv):
            recv[:] = len(b"abc") if sent.dtype == np.int64 else list(b"abc")
        c.link._exchange.side_effect = exchange
        self.assertEqual(c.gather(b"other"), {1: b"other", 0: b"abc"})
        self.assertEqual(c.link._exchange.call_count, 2)
