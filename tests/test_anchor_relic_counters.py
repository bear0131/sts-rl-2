import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from gymnasium import spaces

from sts2.decision.combat_summary import AdditiveCombatInputs
from sts2.decision.deck_latent import DeckLatentCore, FastAnchorValue
from sts2.game.entity_ids import PHASE_RELIC_COUNTER_DOMAINS
from sts2.game.vocab import RELIC_VOCAB_CAPACITY, RELIC_VOCAB_INDEX


class AnchorRelicCounters(unittest.TestCase):
    def test_padded_relic_sum_preserves_values_and_gradients(self):
        terms = AdditiveCombatInputs(torch.nn.Embedding(4, 8), 6)
        for ids in (torch.tensor([[0, 1, 0, 2, 0], [2, 0, 2, 0, 3]]),
                    torch.zeros(2, 5, dtype=torch.long)):
            counters = torch.linspace(-1., 1., ids.numel()).reshape_as(ids).requires_grad_()
            inputs = (terms.relic_counter.weight, terms.relic_identity.weight, counters)
            expected = terms.relic_terms(ids, counters).sum(1)
            actual = terms._relic_sum(ids, counters)
            weights = torch.arange(actual.numel(), dtype=torch.float32).reshape_as(actual)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            a = torch.autograd.grad((actual * weights).sum(), inputs)
            b = torch.autograd.grad((expected * weights).sum(), inputs)
            for x, y in zip(a, b, strict=True):
                torch.testing.assert_close(x, y)

    def test_exit_discards_expired_progress_and_keeps_persistent_counters(self):
        names = [*PHASE_RELIC_COUNTER_DOMAINS, 'Centennial Puzzle',
                 'Pen Nib', 'Incense Burner', 'Sundial', 'Lizard Tail']
        ids = torch.tensor([[RELIC_VOCAB_INDEX[name] for name in names]]).repeat(2, 1)
        count = len(PHASE_RELIC_COUNTER_DOMAINS)
        live = torch.zeros_like(ids, dtype=torch.float32)
        live[0, :count], live[1, :count] = .1, .2
        live[1, count] = 1
        live[:, count + 1:] = torch.tensor([-.1, .4, .2, 0.])
        original = live.clone()
        space = {k: spaces.Box(0, 8, shape=(n,)) for k, n in
                 [('potions', 5), ('gold', 1), ('run_keys', 3), ('combat_exit_anchor', 2)]}
        anchor = FastAnchorValue(space, 8)
        self.assertNotIn('fixed_exit_counters', anchor.state_dict())
        terms = AdditiveCombatInputs(torch.nn.Embedding(2, 8), RELIC_VOCAB_CAPACITY)
        core = SimpleNamespace(anchor=anchor, combat=SimpleNamespace(summaries=terms))
        obs = {k: torch.zeros(2, *v.shape) for k, v in space.items()}
        obs.update(player_scalars=torch.full((2, 6), .4), relics=ids, relic_counters=live)
        projected = torch.zeros(2, 256)
        combat_summary = terms.relic_terms(ids, live).sum(1)
        self.assertFalse(torch.equal(*combat_summary.unbind()))
        with patch.object(terms, 'relic_terms', wraps=terms.relic_terms) as score:
            result = DeckLatentCore.anchor_with_context(core, obs, projected)
            ids_at_exit, counters = score.call_args.args
        torch.testing.assert_close(ids_at_exit, ids)
        torch.testing.assert_close(counters[:, :count], torch.zeros(2, count))
        torch.testing.assert_close(counters[:, count], torch.ones(2))
        torch.testing.assert_close(counters[:, count + 1:], live[:, count + 1:])
        torch.testing.assert_close(counters[0], counters[1], rtol=0, atol=0)
        torch.testing.assert_close(result[0], result[1], rtol=1e-6, atol=1e-7)
        from_cache = DeckLatentCore.anchor_with_context(core, obs, projected, combat_summary)
        torch.testing.assert_close(from_cache, result)
        torch.testing.assert_close(obs['relic_counters'], original)


if __name__ == '__main__':
    unittest.main()
