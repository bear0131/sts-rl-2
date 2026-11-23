"""Decode native compact battle observations into the same public token inputs as real play."""

import numpy as np
import torch

from sts2.game import encode, vocab


def exit_inputs(packed, relics, deck_misc):
    """Public fields emitted by the production deck_anchor_inputs and deck_context_misc kernels."""
    if packed.shape[1] != 10 + relics.shape[1]:
        raise ValueError("native exit resource width differs from the root observation")
    return dict(player_scalars=packed[:, :2], potions=packed[:, 2:7].long(), gold=packed[:, 7:8],
                combat_exit_anchor=packed[:, 8:10], relics=relics, relic_counters=packed[:, 10:],
                outer_deck_misc=deck_misc)


def read_pool_exits(pool, jobs, physical_roots, bindings, dynamic_deck):
    """Read published battle exits directly, using the same frozen public codec for either policy."""
    n = len(jobs)
    indices = physical_roots.long()
    packed = pool.root_counters.new_empty((n, 10 + pool.root_relics.shape[1]))
    pool.launch("deck_anchor_inputs",
                [pool.arena, jobs, physical_roots, bindings, pool.root_relics, pool.root_counters, packed],
                [n], grid=n)
    if dynamic_deck:
        width = pool.root_misc.shape[1]
        misc = pool.root_misc.new_empty((n, width))
        pool.launch("deck_context_misc", [pool.arena, jobs, physical_roots, pool.root_misc, misc], [n, width], grid=n)
    else:
        misc = pool.root_misc[indices]
    return exit_inputs(packed, pool.root_relics[indices], misc)


class ExitValues:
    """Evaluate distinct public exits of each root after its playouts have finished."""

    fields = (
        "player_scalars",
        "gold",
        "combat_exit_anchor",
        "potions",
        "relic_counters",
        "outer_deck_misc",
    )

    def __init__(self, teacher, prefix, roots):
        self.teacher, self.prefix, self.roots = teacher, prefix, roots
        self.rows, self.features = [], []

    def add(self, lanes, owners, observation):
        part = dict(observation)
        part["player_scalars"] = part["player_scalars"][:, :2]
        reset = self.teacher.exit_counters[part["relics"].long()]
        part["relic_counters"] = torch.where(reset >= 0, reset, part["relic_counters"])
        self.rows.append(lanes)
        self.features.append(
            torch.cat(
                (owners[:, None].float(), *(part[k].float() for k in self.fields)), 1
            )
        )

    def finish(self, values):
        if not self.rows:
            return 0
        features = torch.cat(self.features)
        # Root identity covers the static state and keys. The remaining columns
        # contain every changing input read by the pre-reward value head,
        # including permanent card growth and the kind of exit.
        varies = (features != features[:1]).any(0)
        varies[0] = True
        unique, inverse = torch.unique(
            features[:, varies].contiguous(), dim=0, return_inverse=True
        )
        representatives = inverse.new_full((len(unique),), len(inverse))
        representatives.scatter_reduce_(
            0, inverse, torch.arange(len(inverse), device=inverse.device), "amin"
        )
        values[torch.cat(self.rows)] = self.score_features(features[representatives])[inverse]
        return len(unique)

    def score_features(self, features):
        widths = [
            2,
            1,
            2,
            self.roots["potions"].shape[1],
            self.roots["relics"].shape[1],
            self.roots["outer_deck_misc"].shape[1],
        ]
        scored = []
        for rows in features.split(128):
            owners = rows[:, 0].long()
            root_fields = set(self.prefix.fields) | {"run_keys", "relics"}
            obs = {key: self.roots[key].index_select(0, owners) for key in root_fields}
            obs.update(zip(self.fields, rows[:, 1:].split(widths, 1), strict=True))
            obs["potions"] = obs["potions"].long()
            scored.append(
                self.teacher.value_from_prefix(self.prefix, obs, owners)
                .flatten()
                .float()
            )
        return torch.cat(scored)


class ExitScopes:
    """A persistent ID for identical static teacher inputs in each real environment."""

    def __init__(self):
        self.slots = {}
        self.serial = 0

    def select(self, slots, source, run_keys):
        ids = []
        for slot, static, keys in zip(slots, source, run_keys, strict=True):
            key = static.tobytes(), keys.tobytes()
            if slot not in self.slots or self.slots[slot][0] != key:
                self.serial += 1
                self.slots[slot] = key, self.serial
            ids.append(self.slots[slot][1])
        return np.asarray(ids, np.int64)


class CachedTokenExits(ExitValues):
    """Use the native exact-value cache across steps of the frozen teacher."""

    def __init__(self, teacher, prefix, roots, cache, scopes):
        super().__init__(teacher, prefix, roots)
        self.cache, self.scopes = cache, scopes

    def score_features(self, features):
        rows = features.cpu().numpy()
        order = np.argsort(self.scopes)
        sorted_scopes = self.scopes[order]
        evaluate = super().score_features

        def score(missing):
            owners = order[np.searchsorted(sorted_scopes, missing["context"])]
            restored = np.column_stack((owners.astype(np.float32), missing["resources"]))
            return evaluate(torch.as_tensor(restored, device=features.device)).cpu().numpy()

        scored = self.cache.forward_arrays(
            dict(context=self.scopes[rows[:, 0].astype(np.int64)], resources=rows[:, 1:]), score
        )
        return torch.as_tensor(scored, device=features.device)


class TokenLeafDecoder:
    def __init__(self, device):
        from sts2.game.run_env import _nosl_compact_lut

        self.lut = _nosl_compact_lut()
        self.layout = self.lut["layout"]
        self.tables = {
            k: torch.as_tensor(self.lut[k], device=device, dtype=torch.long)
            for k in (
                "card",
                "monster",
                "move",
                "potion",
                "select_context",
                "binary_counters",
            )
        }
        self.status_columns = {
            name: tuple(torch.as_tensor(idx, dtype=torch.long, device=device) for idx in self.lut[name])
            for name in ("player_status_columns", "monster_status_columns")
        }
        ps = self.layout["player_status_count"]
        self.counter = 6 + ps
        self.monster = self.counter + encode.COMBAT_COUNTERS + 1
        self.hand = self.monster + 30 + 5 * self.layout["monster_status_count"]
        self.pick = self.hand + 20 + 3 * self.layout["card_count"]
        rules = torch.zeros((vocab.RELIC_VOCAB_CAPACITY + 1, 5), dtype=torch.int32)
        rules[:, 2] = 1
        for rid, column, mod, stop in zip(
            *(
                self.lut[k]
                for k in (
                    "live_relic_ids",
                    "live_relic_counter_columns",
                    "live_relic_counter_moduli",
                    "live_relic_counter_stop_turns",
                )
            ),
            strict=True,
        ):
            if column >= 0:
                source = self.counter + column
            elif column == -3:
                source = 4
            else:
                source = (
                    self.layout["scalar_width"]
                    + {-5: -1, -4: -2, -2: -3, -1: -4}[column]
                )
            scale = 1 if column in (-1, -2) else encode.COUNTER_SCALE
            rules[rid] = torch.tensor(
                [source, int(column == -3), max(1, mod), stop, scale]
            )
        self.relic_rules = rules.to(device)
        self.card_stats = {}
        self.stat_tables(128, device)

    def stat_tables(self, needed, device):
        from sts2.game.run_env import _nosl_card_stats

        tables = _nosl_card_stats(needed)
        self.card_stats = {
            k: torch.as_tensor(tables[k], device=device) for k in ("damage", "block")
        }

    def resources(self, o, f, c, misc, status):
        o["gold"] = f[:, 5:6] / encode.GOLD_SCALE
        o["potions"] = self.tables["potion"][c[:, 25:30].long()]
        o["combat_exit_anchor"] = torch.stack((status == 1, status == 3), 1).float()
        o["outer_deck_misc"] = torch.where(
            misc >= 0, misc.float() / 100.0, o["outer_deck_misc"]
        )
        hp, max_hp = f[:, 0], f[:, 1]
        o["player_scalars"] = torch.stack(
            (
                hp.clamp_max(encode.HP_SCALE) / encode.HP_SCALE,
                max_hp.clamp_max(encode.HP_SCALE) / encode.HP_SCALE,
                f[:, 2] / encode.BLOCK_SCALE,
                f[:, 3] / encode.ENERGY_SCALE,
                (f[:, 4] + 1) / encode.TURN_SCALE,
                hp / max_hp.clamp_min(1),
            ),
            1,
        )
        source, turn, mod, stop, scale = self.relic_rules[o["relics"].long()].unbind(-1)
        value = f.gather(1, source.long()) + turn
        value = torch.where(mod > 1, value % mod, value)
        value = torch.where((stop > 0) & (value >= stop), 0.0, value)
        o["relic_counters"] = torch.where(
            scale > 0, value / scale.clamp_min(1), o["relic_counters"]
        )
        return o

    def exit_observation(self, roots, owners, f, c, misc, status, static_fields):
        keys = set(static_fields) | {
            "run_keys",
            "relics",
            "relic_counters",
            "outer_deck_misc",
        }
        o = {k: roots[k].index_select(0, owners) for k in keys}
        return self.resources(o, f, c, misc, status)

    def ensure_card_stats(self, upgrades):
        needed = int(upgrades.max()) + 1
        if needed > self.card_stats["damage"].shape[1]:
            self.stat_tables(needed, upgrades.device)

    def decode(self, roots, owners, f, c, piles, misc, legal, prefix, status, fields, *, check_upgrades=True):
        cols = self.tables
        n = len(owners)
        # Start with just the root inputs needed to decode resources. Hand, piles,
        # legal actions and other live fields come from the simulator below.
        inherited = ("relics", "relic_counters", "outer_deck_misc")
        o = self.resources({k: roots[k].index_select(0, owners) for k in inherited}, f, c, misc, status)
        card = cols["card"]
        o.update(
            combat_legal=legal,
            hand_ids=card[c[:, :10].long()],
            monster_id=cols["monster"][c[:, 10:15].long()],
            monster_move=cols["move"][c[:, 15:20].long()],
            monster_intent_cat=c[:, 20:25].long(),
            select_context=cols["select_context"][c[:, 30:31].long()],
            select_card_ids=card[c[:, 31:127].long()],
            select_native_indices=c[:, 127:223],
            select_zone=c[:, 223:224],
        )
        group = (prefix[:, None] >> 10) & 15
        o["pending_card_slot"] = torch.where(group <= 10, group, 0).to(roots["pending_card_slot"].dtype)
        o["pending_potion_slot"] = (group - 10).clamp_min(0).to(roots["pending_potion_slot"].dtype)
        o["arg_step"] = torch.where(group > 0, vocab.ARG_STEP_VOCAB_INDEX["pick_target"],
                                    vocab.ARG_STEP_VOCAB_INDEX["root"]).to(roots["arg_step"].dtype)
        for key in ("player_buffs", "monster_buffs"):
            o[key] = roots[key].new_zeros((n, *roots[key].shape[1:]))
        native, target = self.status_columns["player_status_columns"]
        o["player_buffs"][:, target] = (
            f[:, 6 : self.counter][:, native] / encode.BUFF_SCALE
        )
        counters = f[:, self.counter : self.monster - 1]
        o["combat_counters"] = counters / encode.COUNTER_SCALE
        binary = cols["binary_counters"]
        o["combat_counters"][:, binary] = (counters[:, binary] != 0).float()
        o["post_enemy_turn_boundary"] = f[:, self.monster - 1 : self.monster]
        m = f[:, self.monster : self.monster + 30].reshape(n, 5, 6)
        ms = torch.stack(
            (
                m[:, :, 0],
                m[:, :, 1].clamp_max(encode.HP_SCALE) / encode.HP_SCALE,
                m[:, :, 1] / m[:, :, 2].clamp_min(1),
                m[:, :, 3] / encode.BLOCK_SCALE,
                m[:, :, 4] / encode.DMG_SCALE,
                m[:, :, 5] / encode.HITS_SCALE,
            ),
            -1,
        )
        explode = o["monster_move"] == vocab.MOVE_VOCAB_INDEX["EXPLODER_EXPLODE"]
        o["monster_intent_cat"] = o["monster_intent_cat"].masked_fill(explode, 0)
        ms[:, :, 4:].masked_fill_(explode[:, :, None], 0.0)
        o["monster_scalars"] = ms
        native, target = self.status_columns["monster_status_columns"]
        o["monster_buffs"][:, :, target] = (
            f[:, self.monster + 30 : self.hand].reshape(n, 5, -1)[:, :, native]
            * (m[:, :, :1] > 0)
            / encode.BUFF_SCALE
        )
        h = f[:, self.hand : self.hand + 20].reshape(n, 10, 2)
        up = h[:, :, 0].long()
        if check_upgrades:
            self.ensure_card_stats(up)

        def cost(x):
            return torch.where(x == -3.0, -2.0, x) / encode.ENERGY_SCALE

        o.update(
            hand_upgrades=h[:, :, 0] / encode.UPGRADE_SCALE,
            hand_costs=cost(h[:, :, 1]),
            hand_damage=self.card_stats["damage"][o["hand_ids"], up] / encode.DMG_SCALE,
            hand_block=self.card_stats["block"][o["hand_ids"], up] / encode.BLOCK_SCALE,
        )
        o["draw_counts"], o["discard_counts"], o["exhaust_counts"] = (
            f[:, self.hand + 20 : self.pick].reshape(n, 3, -1).unbind(1)
        )
        o["pile_upgraded_counts"] = piles[:, :3]
        o["pile_upgrade_sums"] = piles[:, 3:] / encode.UPGRADE_SCALE
        o["select_hand_mask"] = (
            (prefix[:, None] >> torch.arange(10, device=f.device)) & 1
        ).float()
        o["pick_remaining"] = (
            f[:, self.pick] - o["select_hand_mask"].sum(1)
        ).clamp_min(0)[:, None] / encode.PICK_SCALE
        o["can_pick_zero"] = f[:, self.pick + 1 : self.pick + 2]
        o["can_pick_any"] = f[:, self.pick + 2 : self.pick + 3]
        o["select_card_upgrades"] = (
            f[:, self.pick + 4 : self.pick + 100] / encode.UPGRADE_SCALE
        )
        o["select_card_costs"] = cost(f[:, self.pick + 100 : self.pick + 196])
        for key in fields:
            if key not in o:
                o[key] = roots[key].index_select(0, owners)
        return o
