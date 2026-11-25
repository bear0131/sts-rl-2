"""Offline student fitting keeps the holdout independent and the online update cadence."""

from collections import Counter
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from sts2.checkpoint import observation_digest
from sts2.decision.entity_action_playout import EntityBlock
from sts2.decision.upper_tokens import EXIT
from sts2.learning.token_ppo import transformer_matrices
from tools.student_distill_holdout import (
    compare,
    double_ffn,
    replay,
    split_games,
    switch_student_matrices,
    update_groups,
)
from tools import student_capacity


class StudentHoldout(unittest.TestCase):
    def test_capacity_batches_share_presentations_and_update_checkpoints(self):
        plans={b:student_capacity.update_budget(1012345,4,b) for b in (512,2048,8192)}
        self.assertEqual(len({b*plan[0] for b,plan in plans.items()}),1)
        for other in (2048,8192):
            self.assertIn(plans[other][0],plans[512][1])

    def test_physical_batches_accumulate_one_mean_gradient(self):
        import copy
        from sts2.decision.token_distillation import TokenPlayoutStudent

        ref = torch.nn.Linear(2, 3, dtype=torch.float64)
        acc = copy.deepcopy(ref)
        x = torch.arange(14,dtype=torch.float64).reshape(7,2)/10
        labels = torch.rand(7,3,dtype=torch.float64)
        def score(ids, student, teacher):
            return student(x[ids]), labels[ids], torch.ones_like(labels[ids],dtype=torch.bool)
        for net,micro in ((ref,7),(acc,3)):
            net.policy_divergence=TokenPlayoutStudent.policy_divergence
            student_capacity.backward_batch(SimpleNamespace(scores=score),np.arange(7),net,None,micro)
        for original,actual in zip(ref.parameters(),acc.parameters(),strict=True):
            torch.testing.assert_close(actual.grad,original.grad,atol=1e-7,rtol=1e-6)

    def test_capacity_gain_resamples_games_and_preserves_relative_scale(self):
        base = np.array([.1,.1,.6,.3,.3,.2])
        result = student_capacity.paired_gain(base, base * .75,
                    np.array([1,1,2,3,3,4]), np.array([0,0,0,1,1,1]))
        self.assertAlmostEqual(result["kl_reduction"], base.mean()*.25)
        self.assertAlmostEqual(result["relative_reduction"], .25)
        np.testing.assert_allclose(result["relative_ci95"], [.25,.25])

    def test_offline_dictionary_preserves_bits_and_repeated_rows(self):
        signs = np.zeros((250, 12), dtype=np.float32)
        signs[1::3, 3] = -0.
        signs[2::3, 8] = np.inf
        table, ids = student_capacity.pack_rows(signs)
        self.assertEqual(len(table), 3)
        self.assertEqual(table[ids].tobytes(), signs.tobytes())
        different = np.arange(1000, dtype=np.int32).reshape(100, 10)
        table, ids = student_capacity.pack_rows(different)
        np.testing.assert_array_equal(table[ids], different)

    def test_capacity_split_keeps_every_game_across_shards_and_nests_training_sets(self):
        seeds = np.tile(np.arange(100, 160, dtype=np.uint64), 3)
        ranks = (seeds >= 130).astype(int)
        full, valid, test = student_capacity.split_games(seeds, ranks, 11)
        quarter = student_capacity.training_subset(full, seeds, ranks, .25, 13)
        for a, b in ((full, valid), (full, test), (valid, test)):
            self.assertFalse(set(seeds[a]) & set(seeds[b]))
        np.testing.assert_array_equal(np.sort(np.r_[full, valid, test]), np.arange(len(seeds)))
        self.assertTrue(set(quarter) < set(full))
        np.testing.assert_array_equal(np.flatnonzero(np.isin(seeds, seeds[quarter])), quarter)
        self.assertEqual(set(ranks[quarter]), {0, 1})
        full, valid, test = student_capacity.split_games(seeds, ranks, 11, [103, 130, 141])
        self.assertTrue({103, 130, 141} <= set(seeds[full]))
        self.assertFalse({103, 130, 141} & set(seeds[np.r_[valid,test]]))
        with self.assertRaises(ValueError):
            student_capacity.split_games(np.tile(np.arange(30), 2), np.repeat([0, 1], 30), 11)

    def test_middle_block_is_identity_and_can_learn_from_teacher_layer_three(self):
        from tests import test_token_distillation as fixtures
        from sts2.decision.token_distillation import EntityPlayoutStudent

        fixtures.TokenDistillation.setUpClass()
        teacher = fixtures.TokenDistillation.teacher
        obs = fixtures.TokenDistillation().obs()
        student = EntityPlayoutStudent(fixtures.TokenDistillation.space).eval()
        prefix = teacher.prepare_prefix(obs, EXIT)
        reference = student(obs, student._project(prefix)).softmax(1).detach()
        first, last = student.combat.blocks
        student_capacity.deepen(student)
        self.assertIs(student.combat.blocks[0], first)
        self.assertIs(student.combat.blocks[2], last)
        self.assertEqual(student.teacher_layers, (1, 2, 3))
        logits = student(obs, student._project(prefix))
        torch.testing.assert_close(logits.softmax(1), reference, rtol=0., atol=0.)
        logits.softmax(1)[:, 0].sum().backward()
        self.assertGreater(student.combat.blocks[1].ff2.weight.grad.abs().sum().item(), 0.)

    def test_replay_uses_recorded_actions_and_verifies_endpoint(self):
        obs = [
            {
                "phase": np.array([EXIT]),
                "combat_legal": np.array(mask, dtype=bool),
                "combat_exit_anchor": np.array([0, 0]),
            }
            for mask in ([1, 1], [1, 0], [0, 1])
        ]

        class Game:
            env = SimpleNamespace(
                thick=SimpleNamespace(gc=SimpleNamespace(relic_ids=lambda: []))
            )

            def reset(self, seed):
                self.i = 0
                return obs[0]

            def step(self, action, *, previous_observation):
                self.i += 1
                return (
                    obs[self.i],
                    0,
                    False,
                    False,
                    {"simulator_transition": self.i == 2},
                )

        record = {
            "base": {
                "backend_seed": 12,
                "actions": [
                    {"kind": "thin", "action": 1},
                    {"kind": "thin", "action": 0},
                ],
            },
            "visible_observation_sha256": observation_digest(obs[-1]),
        }
        counts = Counter()
        roots = list(replay(record, Game(), 1, 23, counts))
        self.assertEqual([r[1:] for r in roots], [(12, 0, True)])
        self.assertEqual(
            counts, {"replayed_decisions": 2, "replayed_simulator_transitions": 1}
        )
        with self.assertRaisesRegex(ValueError, "mismatch"):
            list(
                replay(
                    dict(record, visible_observation_sha256="wrong"),
                    Game(),
                    1,
                    23,
                    Counter(),
                )
            )

    def test_split_by_game_seed_within_rank(self):
        seeds = [list(range(12)), list(range(24, 40))]
        split = split_games(seeds, 42)
        self.assertEqual([len(split.intersection(g)) for g in seeds], [3, 4])
        self.assertEqual(split, split_games([list(reversed(g)) for g in seeds], 42))
        with self.assertRaises(ValueError):
            split_games([[0, 1], [1, 2]], 42)

    def test_repeated_passes_preserve_only_training_rows_and_root_counts(self):
        ids = np.array([1, 3, 4, 9, 11])
        groups = list(
            update_groups(ids, total_choices=31, online_steps=4, updates=4, seed=19)
        )
        self.assertEqual([len(g) for g in groups], [8, 8, 7, 8])
        stream = np.concatenate(groups)
        for epoch in range(6):
            np.testing.assert_array_equal(
                np.sort(stream[epoch * 5 : (epoch + 1) * 5]), ids
            )
        self.assertIn(stream[-1], ids)

    def test_paired_difference_weights_roots_but_resamples_games(self):
        base = np.array([0.5, 0.5, 0.5, 0.5])
        current = np.array([0.25, 0.25, 0.25, 0.6])
        result = compare(base, current, np.array([5, 5, 5, 100]))
        self.assertAlmostEqual(result["change"], -0.1625)
        np.testing.assert_allclose(result["ci95"], [-0.25, 0.1])
        self.assertEqual((result["games_better"], result["games"]), (1, 2))

    def test_widening_preserves_function_and_existing_adam_moments(self):
        torch.manual_seed(9)
        block = EntityBlock(8, 2)
        x = torch.randn(5, 8)
        opt = torch.optim.Adam(block.parameters(), lr=0.001)

        def ffn():
            return block.ff2(torch.relu(block.ff1(x)))

        ffn().square().sum().backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        reference = ffn().detach()
        old = block.ff1.weight
        momentum = opt.state[old]["exp_avg"].clone()
        added = double_ffn([block], opt, 859012)
        self.assertEqual(added, 8 * 16 + 16 + 16 * 8)
        torch.testing.assert_close(ffn(), reference, rtol=0, atol=0)
        self.assertIs(block.ff1.original.weight, old)
        torch.testing.assert_close(opt.state[old]["exp_avg"], momentum)
        self.assertNotIn(block.ff2.extra.weight, opt.state)
        ffn().square().sum().backward()
        self.assertGreater(block.ff2.extra.weight.grad.norm().item(), 0.0)
        opt.step()
        self.assertEqual(opt.state[block.ff2.extra.weight]["step"].item(), 1)
        self.assertEqual(opt.state[old]["step"].item(), 2)

    @unittest.skipUnless(hasattr(torch.optim, "Muon"), "requires native Muon")
    def test_student_muon_moves_only_block_matrices_and_inherits_gradient_emas(self):
        from sts2.learning.muon import Float32Muon

        torch.manual_seed(29)
        blocks = torch.nn.ModuleList([EntityBlock(8, 2) for _ in range(2)])
        frozen = torch.nn.Parameter(torch.randn(8, 8), requires_grad=False)
        teacher_before = frozen.detach().clone()
        adam = torch.optim.Adam(blocks.parameters(), lr=3.75e-5)
        muon = Float32Muon(
            [frozen], lr=7.5e-5, weight_decay=0.0, adjust_lr_fn="match_rms_adamw"
        )
        for p in blocks.parameters():
            p.grad = torch.randn_like(p)
        adam.step()
        weights = transformer_matrices(blocks)
        self.assertEqual(len(weights), 8)
        gradient_emas = [adam.state[p]["exp_avg"].clone() for p in weights]
        bias = blocks[0].ff1.bias
        bias_state = adam.state[bias]
        switch_student_matrices(adam, muon, weights, 6e-5)
        self.assertIs(adam.state[bias], bias_state)
        self.assertEqual(muon.param_groups[-1]["lr"], 6e-5)
        self.assertEqual(muon.param_groups[0]["lr"], 7.5e-5)
        selected_ids = {id(p) for p in weights}
        self.assertEqual({id(p) for p in muon.param_groups[-1]["params"]}, selected_ids)
        self.assertEqual(
            {id(p) for p in adam.param_groups[0]["params"]},
            {id(p) for p in blocks.parameters()} - selected_ids,
        )
        for p, previous in zip(weights, gradient_emas):
            self.assertNotIn(p, adam.state)
            torch.testing.assert_close(
                muon.state[p]["momentum_buffer"], previous, rtol=0, atol=0
            )
        with self.assertRaises(ValueError):
            switch_student_matrices(adam, muon, weights, 6e-5)
        old_weight = weights[0].detach().clone()
        old_bias = bias.detach().clone()
        adam.step()
        self.assertFalse(torch.equal(bias, old_bias))
        self.assertTrue(torch.equal(weights[0], old_weight))
        new_bias = bias.detach().clone()
        muon.step()
        self.assertFalse(torch.equal(weights[0], old_weight))
        self.assertTrue(torch.equal(bias, new_bias))
        self.assertTrue(torch.equal(frozen, teacher_before))


if __name__ == "__main__":
    unittest.main()
