from dataclasses import replace
import base64
import importlib.util
import json
from pathlib import Path
import pickle
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import torch
from gymnasium import spaces

from sts2.decision.token_distillation import TokenPlayoutStudent, WholeGameTokenPolicy
from sts2.decision.upper_tokens import EXIT
from sts2.game import action_space as A, deck_context, encode, native_actions as C, vocab


class TokenDistillation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(2211)
        space = encode.obs_space(global_map_view=True, upper_public_context=True,
                                 neow_observation=True, event_option_observation=True)
        deck_context.extend_space(space)
        space.spaces["combat_legal"] = spaces.MultiBinary(C.AUTOREGRESSIVE_SIZE)
        space.spaces["reward_stage"] = spaces.Box(0., 1., (7,))
        space.spaces["combat_exit_anchor"] = spaces.Box(0., 1., (2,))
        cls.space = space
        cls.teacher = WholeGameTokenPolicy(space).eval()
        cls.student = TokenPlayoutStudent().eval()

    def obs(self):
        o = {k: torch.zeros(3, *s.shape) for k, s in self.space.spaces.items()}
        o["phase"].fill_(EXIT)
        o["hand_ids"][:, :2] = torch.tensor([4, 5])
        o["deck_ids"][:, 0] = torch.tensor([3, 2, 1])
        o["player_scalars"][:, :2] = torch.tensor([.18, .4])
        o["potions"][:, 2] = 2
        o["monster_id"][:, :2] = torch.tensor([2, 4])
        o["select_native_indices"][:, 12] = 80
        o["draw_counts"][:, 4] = 2
        o["pile_upgraded_counts"][:, 0, 4] = 1
        o["pile_upgrade_sums"][:, 0, 4] = .2
        ids = [C.AUTOREGRESSIVE_END, C.AUTOREGRESSIVE_PLAY, C.AUTOREGRESSIVE_PLAY + 1,
               C.AUTOREGRESSIVE_PLAY + 11, C.AUTOREGRESSIVE_POTION + 17,
               C.AUTOREGRESSIVE_PICK + 12, C.AUTOREGRESSIVE_MULTI + 1, C.AUTOREGRESSIVE_STOP]
        o["combat_legal"][:, ids] = 1
        return o

    def test_one_teacher_forward_exports_the_actual_prefix_and_action_labels(self):
        obs = self.obs()
        with patch.object(self.teacher.layers[0].qkv, "forward",
                          wraps=self.teacher.layers[0].qkv.forward) as project:
            root = self.teacher.combat_root(obs)
            self.assertEqual(project.call_count, 1)
        ref = self.teacher.prepare_prefix(obs, EXIT)
        self.assertTrue(torch.equal(root.prefix.present, ref.present))
        for actual, expected in zip(root.prefix.layers, ref.layers, strict=True):
            for a, b in zip(actual, expected, strict=True):
                torch.testing.assert_close(a, b)
        inputs = root.decision
        self.assertTrue(torch.equal(root.logits.isfinite(), inputs.legal))
        different_buttons = self.obs()
        different_buttons["combat_legal"] = torch.zeros_like(obs["combat_legal"])
        different_buttons["combat_legal"][:, [0, C.AUTOREGRESSIVE_PICK + 50]] = 1
        torch.testing.assert_close(root.value, self.teacher.value(different_buttons), atol=1e-5, rtol=1e-5)
        obs["combat_exit_anchor"][1, 0] = 1
        obs["phase"][2] = vocab.PHASE_VOCAB_INDEX["combat_reward"]
        obs["offer_card_ids"][2, 0] = 2
        obs["combat_legal"][1:].zero_()
        obs["combat_legal"][1, 0] = 1
        obs["combat_legal"][2, [A._RCARD, A._RSKIP]] = 1
        with torch.no_grad():
            scores, value = self.teacher.actor_critic(obs)
            torch.testing.assert_close(self.teacher.value(obs), value)
            torch.testing.assert_close(value[0], root.value[0])
            self.assertTrue(torch.equal(scores.isfinite(), obs["combat_legal"].bool()))
        self.teacher.zero_grad(set_to_none=True)
        scores, value = self.teacher(obs)
        (-scores.log_softmax(1)[[0, 2], [C.AUTOREGRESSIVE_PLAY, A._RCARD]].mean() + value.mean()).backward()
        for weight in (self.teacher.layers[0].qkv.weight, self.teacher.policy_head.weight,
                       self.teacher.value_head[0].weight, self.teacher.combat_verb.weight, self.teacher.verb.weight):
            self.assertGreater(weight.grad.abs().sum().item(), 0.)
        self.teacher.zero_grad(set_to_none=True)

    def test_student_uses_individual_tokens_and_only_student_receives_kl_gradients(self):
        root = self.teacher.combat_root(self.obs())
        self.student.zero_grad(set_to_none=True)
        self.teacher.zero_grad(set_to_none=True)
        # Poison the cached value sum. Every student output must stay identical.
        changed = replace(root, prefix=replace(root.prefix, total=torch.full_like(root.prefix.total, torch.nan)))
        cache = self.student.prepare_prefix(changed.prefix)
        self.assertEqual(cache.memory.present.shape, root.prefix.present.shape)
        self.assertEqual(cache.memory.layers[0][0].shape, (3, 4, root.prefix.present.shape[1], 16))
        actual = self.student(changed.decision, cache.memory)
        torch.testing.assert_close(actual, self.student(root.decision, self.student.prepare_prefix(root.prefix).memory))
        loss = self.student.distillation_loss(changed)
        self.assertTrue(loss.isfinite())
        loss.backward()
        self.assertTrue(all(p.grad is None for p in self.teacher.parameters()))
        for tensor in (self.student.keys[0].weight, self.student.values[1].weight,
                       self.student.layers[0].qkv.weight, self.student.head.weight):
            self.assertGreater(tensor.grad.abs().sum().item(), 0.)
        obs = self.obs()
        obs["combat_legal"].zero_()
        obs["combat_legal"][:, 0] = 1
        self.assertEqual(self.student.distillation_loss(self.teacher.combat_root(obs)).item(), 0.)

    def test_last_layer_can_read_only_action_queries(self):
        obs = self.obs()
        obs["combat_legal"][0, 1:] = 0
        root = self.teacher.combat_root(obs)
        memory = self.student.prepare_prefix(root.prefix).memory
        with torch.no_grad():
            for prefix in (None, memory):
                expected = self.student(root.decision, prefix)
                actual = self.student(root.decision, prefix, action_queries_only=True)
                torch.testing.assert_close(expected, actual, rtol=2e-5, atol=2e-5)

    def test_larger_students_project_the_selected_teacher_layers_and_train(self):
        root = self.teacher.combat_root(self.obs())
        for depth, width, expansion, sources in ((2, 96, 4, (1, 3)), (3, 64, 2, (1, 2, 3)),
                                                (4, 128, 2, (0, 1, 2, 3))):
            with self.subTest(depth=depth, width=width, expansion=expansion):
                student = TokenPlayoutStudent(depth=depth, width=width, ffn_multiplier=expansion).eval()
                self.assertEqual(student.teacher_layers, sources)
                self.assertEqual(student.layers[0].ff1.out_features, width * expansion)
                prefix = student.prepare_prefix(root.prefix).memory
                for i, source in enumerate(sources):
                    torch.testing.assert_close(prefix.layers[i][0], student.keys[i](root.prefix.layers[source][0]))
                    self.assertEqual(prefix.layers[i][1].shape[-1], width // 4)
                scores = student(root.decision, prefix)
                torch.testing.assert_close(student(root.decision, prefix, action_queries_only=True), scores)
                student.distillation_loss(root).backward()
                for layer in student.layers:
                    self.assertGreater(layer.qkv.weight.grad.abs().sum().item(), 0.)

    @unittest.skipUnless(torch.cuda.is_available() and importlib.util.find_spec("triton"), "CUDA Triton required")
    def test_packed_students_cover_wider_heads_and_deeper_networks(self):
        from sts2.search.combat_tokens import FrozenCombatTokenizer
        from tools.benchmark_upper_tokens import compare_policy_scores

        teacher = WholeGameTokenPolicy(self.space).cuda().eval()
        roots = {k: v.cuda() for k, v in self.obs().items()}
        owners = torch.tensor([1, 0, 2, 2, 1, 0, 2], device="cuda")
        obs = {k: v[owners] for k, v in roots.items()}
        obs["combat_legal"][0, 1:] = 0
        obs["exhaust_counts"][2, 1:30] = 1
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            prefix = teacher.combat_root(roots).prefix
            tokenizer = FrozenCombatTokenizer(teacher)
            for depth, width, expansion in ((3, 64, 2), (2, 80, 2), (3, 96, 4), (4, 128, 2)):
                with self.subTest(depth=depth, width=width, expansion=expansion):
                    student = TokenPlayoutStudent(depth=depth, width=width, ffn_multiplier=expansion).cuda().eval()
                    cache = student.prepare_prefix(prefix)
                    packed = tokenizer.bind_student(student, cache, obs, owners, head_tile=32)
                    try:
                        ordinary = student.branch_logits(teacher, cache, obs, owners, action_queries_only=True)
                        compare_policy_scores(ordinary, packed(obs, owners), obs["combat_legal"].bool())
                    finally:
                        packed.close()

    def test_length_grouped_profile_preserves_every_row_and_legal_action(self):
        from tools.profile_student_stages import buckets, select_decision

        obs = self.obs()
        obs["combat_legal"][0, 1:] = 0
        obs["exhaust_counts"][1, 3:8] = 1
        obs["potions"][2, 2] = 0
        owners = torch.tensor([1, 2, 1, 0, 1, 0, 2])
        with torch.no_grad():
            root = self.teacher.combat_root(obs)
            memory = self.student.prepare_prefix(root.prefix).memory
            decision = self.teacher.combat_decision({k: v[owners] for k, v in obs.items()})
            scores = self.student(decision, memory.rows(owners), action_queries_only=True)
            indices, sizes, restore = buckets(decision)
            pieces = [self.student(select_decision(decision, ix, w), memory.rows(owners[ix]), action_queries_only=True)
                      for ix, w in zip(indices, sizes, strict=True)]
            actual = torch.cat(pieces)[restore]
            self.assertTrue(torch.equal(actual.isfinite(), decision.legal))
            torch.testing.assert_close(scores, actual, rtol=2e-5, atol=2e-5)

    def test_branch_updates_reuse_only_static_tokens_and_reject_obsolete_weights(self):
        obs = self.obs()
        root = self.teacher.combat_root(obs)
        cache = self.student.prepare_prefix(root.prefix)
        owners = torch.tensor([2, 0, 2, 1])
        branch = {k: v[owners] for k, v in obs.items()}
        branch["hand_ids"][:, 0] = 7
        branch["player_scalars"][:, 0] = .06
        branch["monster_scalars"][:, 0, 1] = .3
        with patch.object(self.teacher.layers[0].qkv, "forward",
                          wraps=self.teacher.layers[0].qkv.forward) as project:
            scores = self.student.branch_logits(self.teacher, cache, branch, owners)
            self.assertEqual(project.call_count, 0)
            branch["outer_deck_misc"][2, 0] = .22
            revised = self.student.branch_logits(self.teacher, cache, branch, owners)
            self.assertEqual(project.call_count, 1)
        reference = self.teacher.combat_root(branch)
        torch.testing.assert_close(revised, self.student(reference.decision, self.student.prepare_prefix(reference.prefix).memory))
        torch.testing.assert_close(scores[:2], revised[:2])
        self.assertFalse(torch.equal(scores[0], self.student(root.decision, cache.memory)[2]))
        with torch.no_grad():
            self.student.head.bias.add_(.01)
        with self.assertRaisesRegex(ValueError, "frozen"):
            self.student.branch_logits(self.teacher, cache, branch, owners)

    def test_throughput_with_more_lanes_than_checkpoint_roots(self):
        from tools.benchmark_upper_tokens import branch_throughput

        obs = {k: v.numpy() for k, v in self.obs().items()}
        data = {"observation_space": self.space, "_last_obs": obs}
        serialized = {k: {":serialized:": base64.b64encode(pickle.dumps(v)).decode()}
                      for k, v in data.items()}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.zip"
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("data", json.dumps(serialized))
            result = branch_throughput(path, torch.device("cpu"), [5], 1, False, prefix_cost=True)
        self.assertEqual(result["roots"], 3)
        self.assertEqual(result["checkpoint_input"], ["observation_space", "_last_obs"])
        self.assertGreater(result["milliseconds"][5]["from_observation"], 0.)
        self.assertGreater(result["milliseconds"][5]["from_ready_tokens"], 0.)
        profile = result["prefix_cost"][5]
        bytes_per_token = 2 * 2 * 64 * profile["kv_element_bytes"]
        self.assertEqual(profile["root_kv_bytes"], 3 * profile["static_padded"] * bytes_per_token)
        self.assertEqual(profile["expanded_kv_bytes"], 5 * profile["static_padded"] * bytes_per_token)
        self.assertLess(profile["masked_empty_max_logit_error"], 2e-5)
        self.assertGreater(result["milliseconds"][5]["observation_prefix_0"], 0.)

    def test_matched_native_inputs_keep_query_only_slots(self):
        from tools.benchmark_combat_branches import native_layout

        obs = self.obs()
        obs["select_hand_mask"][:, 7] = 1
        present = torch.zeros(3, 40, dtype=torch.bool)
        present[:, 21:25] = True
        kept, query = native_layout(present, obs)
        # The chosen actions include hand 0/1, potion 2, targets 0/1 and pick 12.
        self.assertEqual(query[0].nonzero().flatten().tolist(), [0, 1, 2, 8, 11, 12, 18, 37])
        self.assertTrue(torch.equal(kept, present | query))
        with self.assertRaisesRegex(ValueError, "outside"):
            native_layout(present[:, :32], obs)

    @unittest.skipUnless(torch.cuda.is_available() and importlib.util.find_spec("triton"), "CUDA Triton required")
    def test_packed_student_scores_live_rows_and_checks_root_owners(self):
        from sts2.search.combat_tokens import FrozenCombatTokenizer
        from tools.benchmark_upper_tokens import compare_policy_scores

        teacher = WholeGameTokenPolicy(self.space).cuda().eval()
        student = TokenPlayoutStudent().cuda().eval()
        root_obs = {k: v.cuda() for k, v in self.obs().items()}
        owners = torch.tensor([0, 2, 1, 0, 2, 0, 1], device="cuda")
        obs = {k: v[owners] for k, v in root_obs.items()}
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            cache = student.prepare_prefix(teacher.combat_root(root_obs).prefix)
            tokenizer = FrozenCombatTokenizer(teacher)
            packed = tokenizer.bind_student(student, cache, obs, owners)
            self.addCleanup(packed.close)

            def check(inputs):
                dense = student.branch_logits(teacher, cache, inputs, owners, tokenizer=tokenizer,
                                               action_queries_only=True)
                return compare_policy_scores(dense, packed(inputs, owners), inputs["combat_legal"].bool())

            check(obs)
            padded_prefix = replace(cache.memory, present=torch.nn.functional.pad(cache.memory.present, (0, 512)),
                                    layers=[tuple(torch.nn.functional.pad(x, (0, 0, 0, 512)) for x in kv)
                                            for kv in cache.memory.layers])
            long_rows = tokenizer.bind_student(student, replace(cache, memory=padded_prefix), obs, owners)
            try:
                self.assertIsNone(long_rows.score_graph)
                compare_policy_scores(packed(obs, owners), long_rows(obs, owners), obs["combat_legal"].bool())
            finally:
                long_rows.close()
            owners.copy_(owners.roll(2))
            for key in cache.fields:
                obs[key].copy_(root_obs[key][owners])
            obs["hand_ids"][0, 7] = 15
            obs["player_scalars"][1, 0] = .01
            obs["exhaust_counts"][1, 1:45] = 1
            obs["combat_legal"][2, 1:] = 0
            obs["combat_legal"][3, C.AUTOREGRESSIVE_PICK + 61] = 1
            check(obs)
            obs["exhaust_counts"].zero_()
            obs["combat_legal"][:, 1:] = 0
            check(obs)
            obs["combat_legal"].copy_(root_obs["combat_legal"][owners])
            obs["outer_deck_misc"][0, 0] = .75
            with patch.object(teacher, "prepare_prefix", wraps=teacher.prepare_prefix) as refresh:
                packed(obs, owners)
                self.assertEqual(refresh.call_count, 1)
            check(obs)
            check(dict(obs, gold=obs["gold"].clone() + .1))
            owners[0] = len(root_obs["phase"])
            with self.assertRaisesRegex(ValueError, "owner"):
                packed(obs, owners)
            owners[0] = 0
            obs["combat_exit_anchor"][1, 0] = 1
            with self.assertRaisesRegex(ValueError, "live combat"):
                packed(obs, owners)
            student.head.bias.add_(.03)
            with self.assertRaisesRegex(ValueError, "frozen"):
                packed(obs, owners)

    @unittest.skipUnless(torch.cuda.is_available() and importlib.util.find_spec("triton"), "CUDA Triton required")
    def test_frozen_gpu_tokenizer_tracks_live_rows_and_action_only_sources(self):
        from sts2.search.combat_tokens import FrozenCombatTokenizer
        from tools.benchmark_upper_tokens import compare_tokenizers

        teacher = WholeGameTokenPolicy(self.space).cuda().eval()
        student = TokenPlayoutStudent().cuda().eval()
        obs = {k: v.cuda() for k, v in self.obs().items()}
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            fast = FrozenCombatTokenizer(teacher)
            cache = student.prepare_prefix(teacher.combat_root(obs).prefix)
            owners = torch.arange(3, device="cuda")
            graph = fast.bind(obs)
            self.addCleanup(graph.close)
            for changed in (False, True):
                if changed:
                    obs["hand_ids"][0, 8] = 3
                    obs["hand_upgrades"][:, 0] = torch.tensor([0.25, 2., 7.], device="cuda")
                    obs["pending_card_slot"][0] = 9
                    obs["relics"][:, 5] = 7
                    obs["relic_counters"][:, 5] = torch.tensor([0., -.25, 2.], device="cuda")
                    obs["discard_counts"][1, 13] = 2
                    obs["exhaust_counts"][2, 16] = 3
                    obs["combat_legal"][0, C.AUTOREGRESSIVE_PICK + 90] = 1
                    obs["select_native_indices"][1, 95] = 12
                    obs["select_card_ids"][1, 95] = 2
                    obs["select_card_upgrades"][1, 95] = .5
                    obs["outer_deck_misc"][1, 0] = 1
                compare_tokenizers(teacher.combat_decision(obs), fast(obs), student, cache.memory)
                compare_tokenizers(teacher.combat_decision(obs), graph(obs), student, cache.memory)
                a = student.branch_logits(teacher, cache, obs, owners)
                b = student.branch_logits(teacher, cache, obs, owners, tokenizer=fast)
                torch.testing.assert_close(a, b, rtol=.01, atol=.01)
            obs["select_native_indices"].zero_()
            obs["select_card_ids"].zero_()
            obs["combat_legal"][:, C.AUTOREGRESSIVE_PICK:C.AUTOREGRESSIVE_MULTI] = 0
            compare_tokenizers(teacher.combat_decision(obs), graph(obs), student, cache.memory)
            other = dict(obs, gold=obs["gold"].clone() + 1)
            compare_tokenizers(teacher.combat_decision(other), graph(other), student, cache.memory)
            obs["combat_exit_anchor"][0, 0] = 1
            with self.assertRaisesRegex(ValueError, "live combat"):
                graph(obs)
            teacher.hand_slot.weight.add_(1.)
            with self.assertRaisesRegex(ValueError, "rebuild"):
                graph(obs)


if __name__ == "__main__":
    unittest.main()
