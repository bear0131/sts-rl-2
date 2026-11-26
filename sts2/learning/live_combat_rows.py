"""Publish consecutive normal-combat observations using the native compact codec."""

import numpy as np
import torch

from sts2.game import encode
from sts2.game.combat_state import _sim_card_id
from sts2.game.outer_return import permanent_misc
from sts2.search.token_leaf import TokenLeafDecoder


def _legacy_pile_rows(battles):
    for battle in battles:
        state = battle.to_dict()
        yield [(zone, card, upgrades)
               for zone, name in enumerate(("draw", "discard", "exhaust"))
               for card, upgrades in state[name] if upgrades]


class LiveCombatRows:
    def __init__(self):
        import slaythespire

        self.upgraded_pile_rows = getattr(slaythespire, "upgraded_pile_rows", _legacy_pile_rows)
        self.decoder = TokenLeafDecoder("cpu")
        self.card_ids = {name: encode._card_id_idx(_sim_card_id(name))
                         for name in self.decoder.layout["card_names"] if name != "INVALID"}

    def publish(self, slots, games, observations):
        previous = [observations[i] for i in slots]
        native = [games[i].env.thick.bc for i in slots]
        payload = [bc.compact_leaf_arrays() for bc in native]
        scalars, categories = (torch.from_numpy(np.stack([p[key] for p in payload]))
                               for key in ("scalars", "categorical"))
        roots = {key: torch.from_numpy(np.stack([o[key] for o in previous]))
                 for key in ("relics", "relic_counters", "outer_deck_misc", "pending_card_slot",
                             "pending_potion_slot", "arg_step", "player_buffs", "monster_buffs")}
        size = len(slots)
        piles = np.zeros((size, 6, encode.N_CARDS), np.float32)
        for row, entries in enumerate(self.upgraded_pile_rows(native)):
            for zone, card, upgrades in entries:
                idx = self.card_ids[card]
                piles[row, zone, idx] += 1
                piles[row, zone + 3, idx] += upgrades / encode.UPGRADE_SCALE
        legal = np.stack([games[i].env.action_masks()[games[i].env._policy_offset:] for i in slots])
        zeros = torch.zeros(size, dtype=torch.long)
        decoded = self.decoder.decode(
            roots, torch.arange(size), scalars, categories, torch.from_numpy(piles),
            torch.full_like(roots["outer_deck_misc"], -1), torch.from_numpy(legal), zeros, zeros, ())
        # The public codec leaves absent monsters at positive zero, including
        # slots with a negative debuff immediately before the monster vanishes.
        decoded["monster_buffs"].masked_fill_(decoded["monster_scalars"][:, :, :1] == 0, 0.)
        # Fractional upgrades are accumulated card by card by the public codec.
        decoded["pile_upgrade_sums"] = torch.from_numpy(piles[:, 3:])
        decoded["run_hp"] = decoded["player_scalars"][:, (0, 1, 5)]
        arrays = {key: value.numpy().astype(previous[0][key].dtype, copy=False)
                  for key, value in decoded.items()}
        for r, slot in enumerate(slots):
            env = games[slot].env
            result = dict(previous[r])
            result.update((k, v[r]) for k, v in arrays.items())
            result["outer_deck_misc"] = permanent_misc(env.thick.gc, native[r])
            observations[slot] = result
