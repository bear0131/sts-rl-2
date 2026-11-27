import unittest

import torch
from gymnasium import spaces

from sts2.decision.upper_tokens import EXIT, UpperTokens
from sts2.game import action_space as A, deck_context, encode, vocab


class UpperTokenContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(20261122)
        cls.space = encode.obs_space(global_map_view=True, upper_public_context=True,
                                     neow_observation=True, event_option_observation=True)
        deck_context.extend_space(cls.space)
        cls.space.spaces["reward_stage"] = spaces.Box(0., 1., (7,))
        cls.space.spaces["combat_exit_anchor"] = spaces.Box(0., 1., (2,))
        cls.net = UpperTokens(cls.space).eval()

    def obs(self, screen):
        obs = {k: torch.zeros(2, *s.shape, dtype=torch.float32) for k, s in self.space.spaces.items()}
        obs["phase"].fill_(screen)
        obs["deck_ids"][:, 0] = 1
        obs["deck_ids"][1, 2] = 3
        obs["map_full_rooms"][:, 8] = 2
        obs["run_hp"][:] = torch.tensor([.20, .40, .50])
        obs["player_scalars"][:, :2] = torch.tensor([.2, .4])
        if screen == EXIT:
            obs["combat_exit_anchor"][:, 0] = 1
        return obs

    def test_public_offers_enter_value_and_legal_actions_only_enter_policy(self):
        phase = vocab.PHASE_VOCAB_INDEX["combat_reward"]
        obs = self.obs(phase)
        obs["offer_card_ids"][:, :2] = torch.tensor([2, 3])
        legal = torch.zeros(2, 198, dtype=torch.bool)
        legal[:, [A._RCARD, A._RCARD + 1, A._RSKIP]] = True
        with torch.no_grad():
            logits, value = self.net(obs, phase, legal)
            self.assertTrue(torch.equal(torch.isfinite(logits), legal))
            self.assertFalse(torch.equal(logits[:, A._RCARD], logits[:, A._RCARD + 1]))
            legal[0, A._RCARD + 1] = False
            legal[1, :] = False
            legal[1, A._RSKIP] = True
            new_logits, masked = self.net(obs, phase, legal)
            self.assertTrue(torch.equal(torch.isfinite(new_logits), legal))
            torch.testing.assert_close(masked, value)
            torch.testing.assert_close(self.net.value(obs, phase), value)
            cache = self.net.prepare_prefix(obs, phase)
            obs["offer_card_ids"][0, 0] = 4
            changed = self.net.value(obs, phase)
            self.assertGreater(abs((changed - value)[0].item()), 1e-5)
            torch.testing.assert_close(self.net.value_from_prefix(cache, obs), changed)

    def test_mixed_precision_preserves_both_value_head_layers(self):
        total = torch.linspace(-3., 3., 256).repeat(2, 1)
        total[1, :16] += 0.0002
        obs = self.obs(EXIT)
        with torch.no_grad():
            expected = self.net.value_head(total)
            self.assertNotEqual(expected[0].item(), expected[1].item())
            with torch.autocast("cpu", dtype=torch.bfloat16):
                actual = self.net._read(total)
                cache = self.net.prepare_prefix(obs, EXIT)
                cached = self.net.value_from_prefix(cache, obs)
                dense = self.net.value(obs, EXIT)
        self.assertEqual(cache.layers[0][0].dtype, torch.bfloat16)
        self.assertEqual(cached.dtype, torch.float32)
        self.assertEqual(dense.dtype, torch.float32)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_exit_owners_expiry_real_hp_and_partial_invalidation(self):
        obs = self.obs(EXIT)
        obs["relics"][:, :2] = torch.tensor([vocab.RELIC_VOCAB_INDEX[k] for k in ("Shuriken", "Pen Nib")])
        cache = self.net.prepare_prefix(obs, EXIT)
        owners = torch.tensor([1, 0, 1, 1, 0])
        branches = {k: v[owners] for k, v in obs.items()}
        initial = self.net.value_from_prefix(cache, branches, owners)
        branches["relic_counters"][:, 0] = .2
        branches["run_hp"][:, 0] = .9
        branches["offer_card_ids"][:, 0] = 4
        torch.testing.assert_close(self.net.value_from_prefix(cache, branches, owners), initial)
        branches["player_scalars"][0, 0] -= .04
        branches["gold"][1, 0] += .2
        branches["relic_counters"][2, 1] += .5
        branches["potions"][3, 1] = 2
        branches["outer_deck_misc"][4, 0] += .25
        result = self.net.value_from_prefix(cache, branches, owners)
        with torch.no_grad():
            torch.testing.assert_close(result, self.net.value(branches, EXIT), atol=5e-6, rtol=1e-5)
        self.assertTrue(((result - initial).abs() > 1e-6).all())
        with self.assertRaisesRegex(ValueError, "exit"):
            self.net.value({**obs, "combat_exit_anchor": obs["combat_exit_anchor"] * 0}, EXIT)

    def test_exit_blocks_preserve_per_block_resource_widths_and_model_inputs(self):
        source = self.obs(EXIT)
        source["relics"][:, :2] = torch.tensor([vocab.RELIC_VOCAB_INDEX[k] for k in ("Shuriken", "Pen Nib")])
        cache = self.net.prepare_prefix(source, EXIT)
        owners = torch.tensor([0, 1, 1, 0, 1, 0, 0])
        branches = {key: field[owners] for key, field in source.items()}
        branches["relic_counters"][3:5, 1] = 0.4
        branches["potions"][3:5, :2] = 1
        branches["outer_deck_misc"][4, 0] += 1
        original = []
        for begin in range(0, len(owners), 3):
            rows = slice(begin, begin + 3)
            part = {key: field[rows] for key, field in branches.items()}
            original.append(self.net.value_from_prefix(cache, part, owners[rows]))
        actual = self.net.exit_values_in_blocks(cache, branches, owners, 3)
        torch.testing.assert_close(actual, torch.cat(original), rtol=0, atol=0)
        branches["combat_exit_anchor"][-1] = 0
        with self.assertRaisesRegex(ValueError, "anchor"):
            self.net.exit_values_in_blocks(cache, branches, owners, 3)

    def test_public_map_columns_and_handle_only_selection(self):
        phase = vocab.PHASE_VOCAB_INDEX["map"]
        obs = self.obs(phase)
        columns = [0, 2, 4, 6]
        for x in columns:
            obs["map_full_rooms"][:, 7 + x] = 1 + x % 4
            obs["map_full_features"][:, 7 + x, 0] = x / encode.MAP_X_SCALE
            obs["map_full_features"][:, 7 + x, 3] = 1
        mask = torch.zeros(2, A.N_ACTIONS, dtype=torch.bool)
        mask[:, [A._MAP + x for x in columns]] = True
        with torch.no_grad():
            logits, _ = self.net(obs, phase, mask)
            self.assertTrue(torch.equal(logits.isfinite(), mask))
            self.assertNotEqual(logits[0, A._MAP].item(), logits[0, A._MAP + 6].item())
        phase = vocab.PHASE_VOCAB_INDEX["card_select"]
        obs = self.obs(phase)
        obs["select_card_ids"][:, 0] = 1
        obs["select_native_indices"][:, :2] = torch.tensor([1, 91])
        mask.zero_()
        mask[:, A._PICK:A._PICK + 2] = True
        with torch.no_grad():
            logits, value = self.net(obs, phase, mask)
            obs["select_native_indices"][:, 1] = 42
            aligned, same_value = self.net(obs, phase, mask)
            self.assertTrue(torch.equal(logits.isfinite(), mask))
            torch.testing.assert_close(aligned, logits)
            torch.testing.assert_close(same_value, value)

    def test_cache_lifetime_and_gradients(self):
        phase = vocab.PHASE_VOCAB_INDEX["rest"]
        obs = self.obs(phase)
        cache = self.net.prepare_prefix(obs, phase)
        legal = torch.zeros(2, A.N_ACTIONS, dtype=torch.bool)
        legal[:, A._CAMP:A._CAMP + 2] = True
        self.net.train()
        try:
            with self.assertRaisesRegex(ValueError, "mode"):
                self.net.value_from_prefix(cache, obs)
            logits, value = self.net(obs, phase, legal)
            (value.mean() - logits.log_softmax(1)[:, A._CAMP].mean()).backward()
            for weight in (self.net.layers[0].qkv.weight, self.net.policy_head.weight,
                           self.net.hp.weight, self.net.value_head[0].weight):
                self.assertGreater(weight.grad.abs().sum().item(), 0.)
        finally:
            self.net.eval()
            self.net.zero_grad(set_to_none=True)
        with torch.no_grad():
            self.net.hp.weight.add_(.001)
        with self.assertRaisesRegex(ValueError, "weights"):
            self.net.value_from_prefix(cache, obs)


if __name__ == "__main__":
    unittest.main()
