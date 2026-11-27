"""Opt-in four-layer upper policy and pre-reward exit value, using the public observation ABI."""
from dataclasses import dataclass

import torch
from torch import nn

from sts2.game import action_space as A, encode, vocab
from .deck_latent import RunContextEncoder, exit_counter_lookup
from .entity_action_playout import EntityBlock
from .shared_wholerun import LearnedCardTable
from .split_policy import OverworldScreenInputs, SharedSemanticTokenizer, UPPER_ACTION_ENTITIES


EXIT = vocab.PHASE_VOCAB_INDEX["combat"]
WIDTH = 256
POINTERS = {"MAP_NODE": "map_choice", **dict(UPPER_ACTION_ENTITIES)}


def _indices(present, width=None):
    """Retain every occupied slot, including holes, with minimal batch padding."""
    if width is None:
        width = int(present.sum(1).max().item())
    return torch.argsort(~present, dim=1, stable=True)[:, :width]


def _gather(tokens, indices):
    return tokens.gather(1, indices[..., None].expand(-1, -1, tokens.shape[-1]))


@dataclass
class Tokens:
    vectors: torch.Tensor
    present: torch.Tensor

    @classmethod
    def pack(cls, blocks, width=None):
        vectors = torch.cat([block[0] for block in blocks], dim=1)
        valid = torch.cat([block[1] for block in blocks], dim=1)
        index = _indices(valid, width)
        return cls(_gather(vectors, index), valid.gather(1, index))


@dataclass
class TokenMemory:
    layers: list
    present: torch.Tensor

    def rows(self, owners):
        return TokenMemory([(k.index_select(0, owners), v.index_select(0, owners))
                            for k, v in self.layers], self.present.index_select(0, owners))


def encode_groups(layers, groups, *, prefix=None, capture_first=False, last_group_only=False,
                  independent_readouts=False):
    """Block attention. Optionally retain the first block's K/V in the same forward."""
    x = torch.cat([g.vectors for g in groups], 1)
    valid = torch.cat([g.present for g in groups], 1)
    sizes = [g.present.shape[1] for g in groups]
    tags = torch.cat([valid.new_full((size,), i, dtype=torch.long) for i, size in enumerate(sizes)])
    allowed = (tags[:, None] >= tags[None, :]) & valid[:, None, None, :]
    if independent_readouts:
        # The final value query and the preceding legal actions both read the state.
        # Neither may read the other, including when search scores are present.
        allowed[..., -sizes[-1]:, sum(sizes[:-2]):sum(sizes[:-1])] = False
    if prefix is not None:
        previous = prefix.present[:, None, None, :].expand(-1, 1, x.shape[1], -1)
        allowed = torch.cat((previous, allowed), -1)
    saved = []
    for index, layer in enumerate(layers):
        q, k, v = layer.project(x)
        if capture_first:
            saved.append((k[:, :, :sizes[0]].contiguous(), v[:, :, :sizes[0]].contiguous()))
        if prefix is not None:
            pk, pv = prefix.layers[index]
            k, v = torch.cat((pk, k), 2), torch.cat((pv, v), 2)
        if last_group_only and index == len(layers) - 1:
            # Every last-group query sees the same full set of valid keys.
            start = sum(sizes[:-1])
            x, q = x[:, start:], q[:, :, start:]
            allowed = allowed[:, :, -1:, :]
        x = layer.attend(x, q, k, v, allowed)
    output = x.split(sizes[-1:] if last_group_only else sizes, 1)
    return output, TokenMemory(saved, groups[0].present) if capture_first else None


def action_logits(head, encoded, actions, ids, legal):
    scores = head(encoded).squeeze(-1).masked_fill(~actions.present, -torch.inf)
    return scores.new_full(legal.shape, -torch.inf).scatter(1, ids, scores)


@dataclass
class UpperPrefix(TokenMemory):
    phase: int
    fields: tuple[str, ...]
    source: torch.Tensor
    signature: tuple
    total: torch.Tensor | None


class UpperTokens(OverworldScreenInputs, nn.Module):
    """S sees S, resources see S+R, legal actions see S+R+A. Blocks are internally bidirectional."""

    def __init__(self, space, *, value_token=False):
        super().__init__()
        self.observation_space = space
        cards = LearnedCardTable(int(space["deck_ids"].high.max()) + 1)
        self.entities = SharedSemanticTokenizer(space, WIDTH, card_language=False, card_embedding=cards)
        self.map_dag_enabled = False
        self._init_screen_inputs(space, WIDTH)
        self.map_features = nn.Linear(space["map_full_features"].shape[-1], WIDTH, bias=False)
        self.map_room = nn.Linear(self.room_embedding.embedding_dim, WIDTH, bias=False)
        self.card_misc = nn.Linear(1, WIDTH, bias=False)
        self.select_cost = nn.Linear(1, WIDTH, bias=False)
        self.run_features = nn.Linear(3, WIDTH)
        self.categories = nn.ModuleDict({
            key: nn.Embedding(int(space[key].high.max()) + 1, WIDTH)
            for key in ("phase", "character", "next_boss", "arg_step", "select_zone", "select_context", "event_id")
        })
        self.menu_scalars = tuple(k for k in ("pick_remaining", "can_pick_zero", "can_pick_any",
                                               "shop_remove_cost", "reward_stage") if k in space.spaces)
        self.menu_features = nn.Linear(sum(space[k].shape[0] for k in self.menu_scalars), WIDTH)
        roles = ("run", "deck", "relic", "map_full", "map", "selected") + tuple(
            role for role in POINTERS.values() if role != "map_choice")
        self.roles = nn.ParameterDict({k: nn.Parameter(torch.randn(WIDTH) * .02) for k in roles})
        self.hp = nn.Linear(3, WIDTH)
        self.gold = nn.Linear(1, WIDTH)
        self.keys_and_exit = nn.Linear(5, WIDTH)
        self.counter_role = nn.Parameter(torch.randn(WIDTH) * .02)
        self.register_buffer("exit_counters", exit_counter_lookup(), persistent=False)
        verbs = torch.arange(A.N_ACTIONS)
        for name, width in A._SEGMENTS:
            if name in POINTERS and name not in ("EVENT_OPT", "NEOW"):
                base = A.seg_base(name)
                verbs[base:base + width] = base
        distinct, compact = torch.unique(verbs, return_inverse=True)
        self.verb = nn.Embedding(len(distinct), WIDTH)
        self.register_buffer("verbs", compact, persistent=False)
        self.layers = nn.ModuleList([EntityBlock(WIDTH, 4) for _ in range(4)])
        self.value_head = nn.Sequential(nn.Linear(WIDTH, 128), nn.GELU(), nn.Linear(128, 1))
        self.policy_head = nn.Linear(WIDTH, 1)
        # Match other role vectors' scale without changing the actor's initialization stream.
        self.value_token = nn.Parameter(self.roles["run"].detach().reshape(1, 1, WIDTH).clone()) if value_token else None

    def _prefix_fields(self, obs, phase):
        keys = set(RunContextEncoder.keys)
        if phase != EXIT:
            keys.update(encode.upper_observation_keys(phase, obs))
            keys.add("select_zone")
            if phase == vocab.PHASE_VOCAB_INDEX["card_select"]:
                keys.add("select_card_costs")
            keys.difference_update(("run_hp", "gold", "run_keys", "potions", "relic_counters"))
        return tuple(sorted(keys.intersection(obs)))

    @staticmethod
    def _source_key(obs, fields):
        # The native ABI uses FP32 scalars and categorical IDs exactly representable in FP32.
        return torch.cat([obs[k].flatten(1).float() for k in fields], 1)

    def _state(self, obs, phase):
        token = self.run_features(torch.cat([obs[k].float() for k in ("ascension", "act", "floor")], 1))
        token = token + self.categories["phase"].weight[phase]
        for key in ("character", "next_boss"):
            token = token + self.categories[key](obs[key][:, 0].long())
        if phase != EXIT:
            if not (obs["phase"].reshape(-1) == phase).all():
                raise ValueError("upper batch must contain the requested screen")
            token = token + self.menu_features(torch.cat([obs[k].float() for k in self.menu_scalars], 1))
            for key in ("arg_step", "select_zone", "select_context", "event_id"):
                token = token + self.categories[key](obs[key][:, 0].long())
        blocks = [("run", token[:, None], torch.zeros_like(obs["act"], dtype=torch.bool))]
        blocks.append(self._card_block(obs, self.entities, "deck", "deck_ids", "deck_upgrades",
                                       self.card_misc(obs["outer_deck_misc"].float().unsqueeze(-1)),
                                       trim_trailing_padding=True))
        blocks.append(self._relic_block(obs, self.entities, "relic", "relics", trim_trailing_padding=True))
        features = obs["map_full_features"].float()
        rooms = obs["map_full_rooms"].long()
        full_map = self.map_room(self.room_embedding(rooms)) + self.map_features(features) + self.position["map_full"]
        blocks.append(("map_full", full_map, (rooms == 0) & ~features.any(-1)))
        if phase != EXIT:
            for role, obj, pad in self._screen_blocks(obs, self.entities, phase):
                if role == "select":
                    obj = obj + self.select_cost(obs["select_card_costs"].float().unsqueeze(-1))
                blocks.append((role, obj, pad))
        objects = {role: obj + self.roles[role] for role, obj, _ in blocks}
        state = Tokens.pack([(objects[role], ~pad) for role, _, pad in blocks])
        if phase == vocab.PHASE_VOCAB_INDEX["map"]:
            choices = objects["map_full"] * (features[..., 3:4] > .5)
            objects["map_choice"] = choices.reshape(len(rooms), encode.MAP_ROWS, A.N_COLS, WIDTH).sum(1)
        return state, objects

    def _resources(self, obs, phase, *, live_combat=False, exit_widths=None):
        flags = torch.zeros_like(obs["run_keys"][:, :2])
        ids, counters = obs["relics"].long(), obs["relic_counters"].float()
        if phase == EXIT:
            flags = obs["combat_exit_anchor"].float()
            if live_combat:
                if flags.any():
                    raise ValueError("live combat cannot include a pre-reward exit")
            else:
                if exit_widths is None and not flags.any(1).all():
                    raise ValueError("exit value requires a live pre-reward anchor in every row")
                fixed = self.exit_counters[ids]
                counters = torch.where(fixed >= 0, fixed, counters)
            current, maximum = obs["player_scalars"][:, :2].float().unbind(1)
            fraction = torch.where(maximum > 0, current / maximum.clamp_min(1e-8), 0.)
            hp = torch.stack((current, maximum, fraction), 1)
        else:
            hp = obs["run_hp"].float()
        base = torch.stack((self.hp(hp), self.gold(obs["gold"].float()),
                            self.keys_and_exit(torch.cat((obs["run_keys"].float(), flags), 1))), 1)
        # S identifies every held relic. An absent counter token denotes its zero state.
        active = (ids != 0) & (counters != 0)
        idx = _indices(active, None if exit_widths is None else exit_widths[0])
        relic = self.entities.relics(ids.gather(1, idx), counters.gather(1, idx))
        relic = relic + self.counter_role + self.position["relic"][idx]
        _, potion, potion_pad = self._potion_block(obs, self.entities, "potion", "potions")
        potion = potion + self.roles["potion"]
        resources = Tokens.pack([(base, torch.ones_like(base[..., 0], dtype=torch.bool)),
                                 (relic, active.gather(1, idx)), (potion, ~potion_pad)],
                                None if exit_widths is None else exit_widths[1])
        return resources, potion

    def _actions(self, legal, objects):
        legal = legal.bool()
        if legal.shape[1] < A.N_ACTIONS or legal[:, A.N_ACTIONS:].any() or not legal.any(1).all():
            raise ValueError("expected a nonempty upper legal mask in the native policy layout")
        ids = _indices(legal)
        token = self.verb(self.verbs[ids.clamp_max(A.N_ACTIONS - 1)])
        for name, role in POINTERS.items():
            if role in objects:
                obj = objects[role]
                slot = ids - A.seg_base(name)
                refers = (slot >= 0) & (slot < obj.shape[1])
                token = token + _gather(obj, slot.clamp(0, obj.shape[1] - 1)) * refers.unsqueeze(-1)
        return Tokens(token, legal.gather(1, ids)), ids

    @staticmethod
    def _sum(x, present):
        return (x * present.unsqueeze(-1)).sum(1, dtype=torch.float32)

    def _read(self, total):
        # One HP can change a combat exit's value by less than one BF16 step.
        # Keep both readout layers in the precision of the state representation.
        with torch.autocast(total.device.type, enabled=False):
            return self.value_head(total.to(self.value_head[0].weight.dtype))

    def _state_readouts(self, states, actions=None, *, capture=False, prefix=None):
        groups = list(states)
        if actions is not None:
            groups.append(actions)
        if self.value_token is not None:
            query = self.value_token.expand(states[0].present.shape[0], -1, -1)
            groups.append(Tokens(query, torch.ones_like(query[..., 0], dtype=torch.bool)))
        encoded, memory = encode_groups(self.layers, groups, prefix=prefix, capture_first=capture,
                                       independent_readouts=self.value_token is not None and actions is not None)
        static_total = None
        if self.value_token is not None:
            features = encoded[-1][:, 0]
        else:
            static_total = self._sum(encoded[0], states[0].present)
            features = static_total
            for vectors, group in zip(encoded[1:len(states)], states[1:], strict=True):
                features = features + self._sum(vectors, group.present)
        action_vectors = encoded[len(states)] if actions is not None else None
        return self._read(features), action_vectors, memory, static_total

    def forward(self, obs, phase, legal=None):
        """Upper logits in the environment action layout, and [batch, 1] values."""
        if phase == EXIT:
            raise ValueError("use value() for pre-reward combat exits")
        state, objects = self._state(obs, phase)
        resources, objects["potion"] = self._resources(obs, phase)
        if legal is None:
            legal = obs["combat_legal"]
        actions, ids = self._actions(legal, objects)
        value, encoded, _, _ = self._state_readouts((state, resources), actions)
        return action_logits(self.policy_head, encoded, actions, ids, legal), value

    def value(self, obs, phase):
        state, _ = self._state(obs, phase)
        resources, _ = self._resources(obs, phase)
        return self._state_readouts((state, resources))[0]

    def _signature(self):
        weight = self.hp.weight
        device = weight.device.type
        precision = torch.get_autocast_dtype(device) if torch.is_autocast_enabled(device) else None
        versions = tuple((id(p), p._version) for p in self.parameters())
        return id(self), weight.device, weight.dtype, precision, versions

    def _make_prefix(self, obs, phase, memory, total):
        fields = self._prefix_fields(obs, phase)
        return UpperPrefix(memory.layers, memory.present, phase, fields, self._source_key(obs, fields),
                           self._signature(), total)

    @torch.no_grad()
    def prepare_prefix(self, obs, phase):
        """Prepare once per distinct public state and frozen model, before branching."""
        if self.training:
            raise ValueError("prefix caching requires eval mode")
        state, _ = self._state(obs, phase)
        x = state.vectors
        layers = []
        for layer in self.layers:
            q, k, v = layer.project(x)
            layers.append((k.contiguous(), v.contiguous()))
            if self.value_token is None or len(layers) < len(self.layers):
                x = layer.attend(x, q, k, v, state.present[:, None, None, :])
        total = self._sum(x, state.present) if self.value_token is None else None
        return self._make_prefix(obs, phase, TokenMemory(layers, state.present), total)

    @torch.no_grad()
    def value_from_prefix(self, cache, obs, owners=None):
        """Map each branch to its root. Recompute rows whose static public fields changed."""
        if self.training or self._signature() != cache.signature:
            raise ValueError("prefix belongs to different weights, precision or model mode")
        if owners is None:
            owners = torch.arange(len(cache.present), device=cache.present.device)
        if owners.ndim != 1 or len(owners) != len(obs["gold"]):
            raise ValueError("one prefix owner is required per branch")
        # index_select rejects negative indices as well as out-of-bounds ones.
        changed = (self._source_key(obs, cache.fields) != cache.source.index_select(0, owners)).any(1)
        if changed.any():
            if changed.all():
                return self.value(obs, cache.phase)
            fresh = self.value({k: v[changed] for k, v in obs.items()}, cache.phase)
            kept = self._cached_resources(cache, {k: v[~changed] for k, v in obs.items()}, owners[~changed])
            out = fresh.new_empty(len(owners), 1)
            out[changed], out[~changed] = fresh, kept
            return out
        return self._cached_resources(cache, obs, owners)

    @torch.no_grad()
    def exit_values_in_blocks(self, cache, obs, owners, block_size):
        """Plan all exit widths in one transfer. Each original block keeps its own FP32 model shape."""
        if self.training or cache.phase != EXIT or self._signature() != cache.signature:
            raise ValueError("exit blocks require a matching, frozen combat prefix")
        if owners.ndim != 1 or len(owners) != len(obs["gold"]) or not len(owners) or block_size < 1:
            raise ValueError("expected a positive block size and one owner per exit")
        changed = (self._source_key(obs, cache.fields) != cache.source.index_select(0, owners)).any(1)
        ids = obs["relics"].long()
        fixed = self.exit_counters[ids]
        counters = torch.where(fixed >= 0, fixed, obs["relic_counters"])
        relics = ((ids != 0) & (counters != 0)).sum(1)
        width = 3 + relics + (obs["potions"] != 0).sum(1)
        invalid = ~obs["combat_exit_anchor"].bool().any(1)
        shape = torch.stack((relics, width, changed, invalid), 1)
        padding = (-len(owners)) % block_size
        if padding:
            shape = torch.nn.functional.pad(shape, (0, 0, 0, padding))
        blocks = shape.reshape(-1, block_size, 4).amax(1).tolist()
        values = []
        for block, (relic_width, resource_width, refresh, bad_anchor) in enumerate(blocks):
            if bad_anchor:
                raise ValueError("exit value requires a live pre-reward anchor in every row")
            rows = slice(block * block_size, (block + 1) * block_size)
            part = {key: value[rows] for key, value in obs.items()}
            if refresh:
                value = self.value_from_prefix(cache, part, owners[rows])
            else:
                value = self._cached_resources(cache, part, owners[rows], (relic_width, resource_width))
            values.append(value)
        return torch.cat(values)

    def _cached_resources(self, cache, obs, owners, exit_widths=None):
        resources, _ = self._resources(obs, cache.phase, exit_widths=exit_widths)
        if self.value_token is not None:
            return self._state_readouts((resources,), prefix=cache.rows(owners))[0]
        x = resources.vectors
        allowed = torch.cat((cache.present.index_select(0, owners), resources.present), 1)[:, None, None, :]
        for layer, (prefix_k, prefix_v) in zip(self.layers, cache.layers, strict=True):
            q, k, v = layer.project(x)
            k = torch.cat((prefix_k.index_select(0, owners), k), 2)
            v = torch.cat((prefix_v.index_select(0, owners), v), 2)
            x = layer.attend(x, q, k, v, allowed)
        return self._read(cache.total.index_select(0, owners) + self._sum(x, resources.present))
