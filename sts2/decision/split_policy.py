from __future__ import annotations
from math import prod
import torch
from torch import nn
from gymnasium import spaces
from sts2.game import action_space as A
from sts2.game import encode as encode
from sts2.game import vocab as V
from .model import _embedding_dim_for
from .model import MapDAGEncoder


UPPER_ACTION_ENTITIES = (
    ("USE_POTION", "potion"), ("PICK_CARD", "select"),
    ("REWARD_GOLD", "reward_gold"), ("REWARD_RELIC", "reward_relic"),
    ("REWARD_POTION", "reward_potion"), ("REWARD_CARD", "offer"), ("REWARD_KEY", "reward_key"),
    ("SHOP_CARD", "shop_card"), ("SHOP_RELIC", "shop_relic"), ("SHOP_POTION", "shop_potion"),
    ("BOSS_RELIC", "boss_relic"), ("NEOW", "neow"), ("EVENT_OPT", "event_option"),
)

def _space_width(observation_space: spaces.Dict, key: str) -> int:
    return int(prod(observation_space[key].shape))

def _vocab_size(observation_space: spaces.Dict, key: str) -> int:
    return int(observation_space[key].high.max()) + 1

def _active_prefix_width(ids: torch.Tensor) -> int:
    """Keep every populated positional slot while dropping trailing PAD."""
    active_columns = ids.long().ne(0).any(dim=0).nonzero(as_tuple=False)
    return int(active_columns[-1, 0].item()) + 1 if active_columns.numel() else 1

class SharedSemanticTokenizer(nn.Module):
    """Shared physical-entity token design used by both specialists."""

    def __init__(
        self,
        observation_space: spaces.Dict,
        d_model: int,
        *,
        card_language: bool,
        card_dim: int = 64,
        card_embedding: nn.Module | None = None,
    ) -> None:
        super().__init__()
        n_cards = _vocab_size(observation_space, "deck_ids")
        n_relics = _vocab_size(observation_space, "relics")
        n_potions = _vocab_size(observation_space, "potions")
        if card_dim < 1:
            raise ValueError("card_dim must be positive")
        relic_dim = 48
        potion_dim = _embedding_dim_for(n_potions)

        if card_embedding is not None:
            embedding_width = getattr(card_embedding, "embedding_dim", None)
            if embedding_width is None or int(embedding_width) != card_dim:
                raise ValueError(
                    "card_embedding width must match card_dim "
                    f"({card_dim}), got {embedding_width}"
                )
            if getattr(card_embedding, "num_embeddings", n_cards) != n_cards:
                raise ValueError(
                    "card_embedding must cover the environment card vocabulary "
                    f"({n_cards} rows)"
                )
            self.card = card_embedding
        else:
            raise ValueError('deck-latent requires a shared card embedding')
        # A frozen rule encoder is independent of the current observation and
        # never receives gradients in wholerun.  Materialize both card
        # versions once so every policy forward only performs a table lookup;
        # the trainable projection below is intentionally kept outside this
        # cache and is still evaluated each step.
        card_cache = None
        self.card_vector_cache_enabled = False
        card_parameters = tuple(self.card.parameters())
        if (
            hasattr(self.card, "versioned_forward")
            and card_parameters
            and all(not parameter.requires_grad for parameter in card_parameters)
        ):
            card_ids = torch.arange(n_cards, dtype=torch.long)
            versions = torch.tensor([0, 1], dtype=torch.long).view(1, 2)
            card_ids = card_ids.view(-1, 1).expand(-1, 2)
            with torch.no_grad():
                card_cache = self.card.versioned_forward(card_ids, versions.expand_as(card_ids))
            card_cache = card_cache.detach()
            self.card_vector_cache_enabled = True
        self.register_buffer(
            "card_vector_cache", card_cache, persistent=False
        )
        self.relic = nn.Embedding(n_relics, relic_dim, padding_idx=0)
        self.potion = nn.Embedding(n_potions, potion_dim, padding_idx=0)
        self.card_projection = nn.Linear(card_dim + 1, d_model)
        self.relic_projection = nn.Linear(relic_dim + 1, d_model)
        self.potion_projection = nn.Linear(potion_dim, d_model)

    def card_rule_vectors(
        self, ids: torch.Tensor, upgrades: torch.Tensor
    ) -> torch.Tensor:
        """Return frozen or live rule vectors for physical card instances."""

        ids = ids.long()
        versions = upgrades.long().gt(0).long().clamp(0, 1)
        if self.card_vector_cache is not None:
            return self.card_vector_cache[ids, versions]
        if hasattr(self.card, "versioned_forward"):
            return self.card.versioned_forward(ids, upgrades)
        return self.card(ids)

    def card_effect_vectors(
        self, ids: torch.Tensor, upgrades: torch.Tensor
    ) -> torch.Tensor:
        """Return vectors used by pile-level semantic summaries.

        ``CardLanguageEmbedding`` historically exposed effect-only vectors for
        piles, while the v7 frozen encoder's entire vector is its rule effect.
        The cache is valid for the latter and avoids re-running its Transformer.
        """

        ids = ids.long()
        versions = upgrades.long().gt(0).long().clamp(0, 1)
        if self.card_vector_cache is not None:
            return self.card_vector_cache[ids, versions]
        if hasattr(self.card, "version_effect_vectors"):
            return self.card.version_effect_vectors(ids, upgrades)
        return self.card_rule_vectors(ids, upgrades)

    def effective_card_weight(self) -> torch.Tensor:
        """Return base-version vectors for count-weighted pile summaries."""

        if self.card_vector_cache is not None:
            return self.card_vector_cache[:, 0]
        if hasattr(self.card, "effective_weight"):
            return self.card.effective_weight()
        return self.card_rule_vectors(
            torch.arange(self.card.num_embeddings, device=self.card.weight.device),
            torch.zeros(self.card.num_embeddings, device=self.card.weight.device),
        )

    def cards(self, ids: torch.Tensor, upgrades: torch.Tensor) -> torch.Tensor:
        upgrades = upgrades.float()
        embedding = self.card_rule_vectors(ids, upgrades)
        return self.card_projection(
            torch.cat([embedding, upgrades.unsqueeze(-1)], dim=-1)
        )

    def relics(self, ids: torch.Tensor, counters: torch.Tensor) -> torch.Tensor:
        return self.relic_projection(
            torch.cat(
                [self.relic(ids.long()), counters.float().unsqueeze(-1)], dim=-1
            )
        )

    def potions(self, ids: torch.Tensor) -> torch.Tensor:
        return self.potion_projection(self.potion(ids.long()))

class _SpecialistEncoder(nn.Module):
    def __init__(
        self,
        *,
        d_model: int,
        n_layers: int,
        n_heads: int,
        features_dim: int,
        roles: tuple[str, ...],
        dim_feedforward: int | None = None,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.role_index = {role: i for i, role in enumerate(roles)}
        self.role_embedding = nn.Embedding(len(roles), d_model)
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=dim_feedforward or 4 * d_model,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            layer, num_layers=n_layers, enable_nested_tensor=False
        )
        self.readout = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, features_dim),
            nn.GELU(),
        )

    def _role(self, token: torch.Tensor, role: str) -> torch.Tensor:
        # A role is a model constant: avoid a CPU→CUDA scalar copy per block.
        return token + self.role_embedding.weight[self.role_index[role]].view(1, 1, -1)

    def _run(
        self,
        batch_size: int,
        blocks: list[tuple[str, torch.Tensor, torch.Tensor]],
        *, map_features=None, packed_width=None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        device = self.cls.device
        tokens = [self._role(self.cls.expand(batch_size, -1, -1), "cls")]
        masks = [torch.zeros(batch_size, 1, dtype=torch.bool, device=device)]
        spans: dict[str, tuple[int, int]] = {}
        offset = 1
        for role, token, pad in blocks:
            token = self._role(token, role)
            tokens.append(token)
            masks.append(pad)
            spans[role] = (offset, offset + token.shape[1])
            offset += token.shape[1]
        source = torch.cat(tokens, dim=1)
        pad_mask = torch.cat(masks, dim=1)
        options = {} if packed_width is None else dict(packed_width=packed_width)
        out = self._transform_tokens(source, pad_mask, spans, map_features=map_features, **options)
        contextual = {role: out[:, start:end] for role, (start, end) in spans.items()}
        return out[:, 0], contextual

    def _transform_tokens(self, source, pad_mask, spans, *, map_features=None, packed_width=None):
        return self.transformer(source, src_key_padding_mask=pad_mask)

class OverworldScreenInputs:
    """Phase-specific public object features shared by upper policy architectures."""

    def _init_screen_inputs(self, observation_space, d_model):
        reward_key_enabled = "reward_keys" in observation_space.spaces
        self.card_price = nn.Linear(1, d_model, bias=False)
        self.relic_price = nn.Linear(1, d_model, bias=False)
        self.potion_price = nn.Linear(1, d_model, bias=False)
        self.reward_gold_projection = nn.Linear(1, d_model)
        self.reward_key_enabled = reward_key_enabled
        if self.reward_key_enabled:
            self.reward_key_projection = nn.Linear(2, d_model)
            self.reward_key_position = nn.Parameter(torch.zeros(1, d_model))

        room_dim = _embedding_dim_for(_vocab_size(observation_space, "map_node_rooms"))
        self.room_embedding = nn.Embedding(
            _vocab_size(observation_space, "map_node_rooms"), room_dim, padding_idx=0
        )
        self.map_projection = nn.Linear(room_dim + 1, d_model)
        self.map_dag = (
            MapDAGEncoder(
                room_dim, d_model, rows=encode.MAP_ROWS, cols=encode.MAP_COLS
            )
            if self.map_dag_enabled else None
        )

        self.neow_enabled = "neow_bonus_ids" in observation_space.spaces
        if self.neow_enabled:
            bonus_dim = _embedding_dim_for(
                _vocab_size(observation_space, "neow_bonus_ids")
            )
            drawback_dim = _embedding_dim_for(
                _vocab_size(observation_space, "neow_drawback_ids")
            )
            self.neow_bonus = nn.Embedding(
                _vocab_size(observation_space, "neow_bonus_ids"), bonus_dim,
                padding_idx=0,
            )
            self.neow_drawback = nn.Embedding(
                _vocab_size(observation_space, "neow_drawback_ids"), drawback_dim,
                padding_idx=0,
            )
            self.neow_projection = nn.Linear(bonus_dim + drawback_dim + 2, d_model)

        self.event_option_enabled = "event_option_ids" in observation_space.spaces
        if self.event_option_enabled:
            event_dim = _embedding_dim_for(_vocab_size(observation_space, "event_id"))
            option_dim = _embedding_dim_for(
                _vocab_size(observation_space, "event_option_ids")
            )
            self.event_for_option = nn.Embedding(
                _vocab_size(observation_space, "event_id"), event_dim, padding_idx=0
            )
            self.event_option_embedding = nn.Embedding(
                _vocab_size(observation_space, "event_option_ids"), option_dim,
                padding_idx=0,
            )
            self.event_option_projection = nn.Linear(
                event_dim + option_dim + 2, d_model
            )

        self.event_details_enabled = 'event_choice_kinds' in observation_space.spaces
        if self.event_details_enabled:
            self.event_kind_embedding = nn.Embedding(len(encode.EVENT_CHOICE_KINDS), d_model, padding_idx=0)
            self.event_detail_projection = nn.Linear(4, d_model)

        position_widths = {
            "deck": observation_space["deck_ids"].shape[0],
            "relic": observation_space["relics"].shape[0],
            "potion": observation_space["potions"].shape[0],
            "offer": observation_space["offer_card_ids"].shape[0],
            "reward_gold": observation_space["reward_gold"].shape[0],
            "reward_relic": observation_space["reward_relic_ids"].shape[0],
            "reward_potion": observation_space["reward_potion_ids"].shape[0],
            "select": observation_space["select_card_ids"].shape[0],
            "selected": observation_space["selected_card_ids"].shape[0],
            "map": observation_space["map_node_rooms"].shape[0],
            "shop_card": observation_space["shop_card_ids"].shape[0],
            "shop_relic": observation_space["shop_relic_ids"].shape[0],
            "shop_potion": observation_space["shop_potion_ids"].shape[0],
            "boss_relic": observation_space["boss_relic_ids"].shape[0],
        }
        if "map_full_rooms" in observation_space.spaces:
            position_widths["map_full"] = observation_space["map_full_rooms"].shape[0]
        if self.neow_enabled:
            position_widths["neow"] = observation_space["neow_bonus_ids"].shape[0]
        if self.event_option_enabled:
            position_widths["event_option"] = observation_space["event_option_ids"].shape[0]
        self.position = nn.ParameterDict({
            role: nn.Parameter(torch.zeros(width, d_model))
            for role, width in position_widths.items()
        })

    def _card_block(
        self, obs, shared, role, ids_key, upgrades_key, extra=None,
        trim_trailing_padding=False, active_width=None,
    ):
        ids = obs[ids_key]
        upgrades = obs[upgrades_key]
        position = self.position[role]
        if trim_trailing_padding:
            width = _active_prefix_width(ids) if active_width is None else active_width
            ids = ids[:, :width]
            upgrades = upgrades[:, :width]
            position = position[:width]
            if extra is not None:
                extra = extra[:, :width]
        token = shared.cards(ids, upgrades)
        if extra is not None:
            token = token + extra
        return role, token + position, ids.long() == 0

    def _relic_block(
        self, obs, shared, role, ids_key, counters=None, extra=None,
        trim_trailing_padding=False, active_width=None,
    ):
        ids = obs[ids_key]
        if counters is None:
            counters = torch.zeros_like(ids, dtype=torch.float32)
        position = self.position[role]
        if trim_trailing_padding:
            width = _active_prefix_width(ids) if active_width is None else active_width
            ids = ids[:, :width]
            counters = counters[:, :width]
            position = position[:width]
            if extra is not None:
                extra = extra[:, :width]
        token = shared.relics(ids, counters)
        if extra is not None:
            token = token + extra
        return role, token + position, ids.long() == 0

    def _potion_block(self, obs, shared, role, ids_key, extra=None):
        ids = obs[ids_key]
        token = shared.potions(ids)
        if extra is not None:
            token = token + extra
        return role, token + self.position[role], ids.long() == 0

    def _screen_blocks(self, obs, shared, phase_id):
        blocks = []
        if phase_id == V.PHASE_VOCAB_INDEX["combat_reward"]:
            blocks.extend([
                self._card_block(
                    obs, shared, "offer", "offer_card_ids", "offer_card_upgrades"
                ),
                (
                    "reward_gold",
                    self.reward_gold_projection(obs["reward_gold"].float().unsqueeze(-1))
                    + self.position["reward_gold"],
                    obs["reward_gold"] <= 0,
                ),
                self._relic_block(obs, shared, "reward_relic", "reward_relic_ids"),
                self._potion_block(obs, shared, "reward_potion", "reward_potion_ids"),
            ])
            if self.reward_key_enabled:
                reward_key = (
                    self.reward_key_projection(obs["reward_keys"].float()).unsqueeze(1)
                    + self.reward_key_position
                )
                blocks.append((
                    "reward_key",
                    reward_key,
                    obs["reward_keys"].float().sum(dim=-1, keepdim=True) == 0,
                ))
        elif phase_id == V.PHASE_VOCAB_INDEX["card_select"]:
            blocks.extend([
                self._card_block(
                    obs, shared, "select", "select_card_ids", "select_card_upgrades"
                ),
                self._card_block(
                    obs, shared, "selected", "selected_card_ids",
                    "selected_card_upgrades",
                ),
            ])
        elif phase_id == V.PHASE_VOCAB_INDEX["map"]:
            map_token = self.map_projection(torch.cat([
                self.room_embedding(obs["map_node_rooms"].long()),
                obs["map_node_x"].float().unsqueeze(-1),
            ], dim=-1)) + self.position["map"]
            blocks.append(("map", map_token, obs["map_node_rooms"].long() == 0))
        elif phase_id == V.PHASE_VOCAB_INDEX["shop"]:
            blocks.extend([
                self._card_block(
                    obs, shared, "shop_card", "shop_card_ids",
                    "shop_card_upgrades",
                    self.card_price(obs["shop_card_prices"].float().unsqueeze(-1)),
                ),
                self._relic_block(
                    obs, shared, "shop_relic", "shop_relic_ids", extra=
                    self.relic_price(obs["shop_relic_prices"].float().unsqueeze(-1)),
                ),
                self._potion_block(
                    obs, shared, "shop_potion", "shop_potion_ids",
                    self.potion_price(obs["shop_potion_prices"].float().unsqueeze(-1)),
                ),
            ])
        elif phase_id == V.PHASE_VOCAB_INDEX["boss_relic"]:
            blocks.append(
                self._relic_block(obs, shared, "boss_relic", "boss_relic_ids")
            )
        elif phase_id == V.PHASE_VOCAB_INDEX["event"]:
            if self.neow_enabled:
                neow = self.neow_projection(torch.cat([
                    self.neow_bonus(obs["neow_bonus_ids"].long()),
                    self.neow_drawback(obs["neow_drawback_ids"].long()),
                    obs["neow_features"].float(),
                ], dim=-1)) + self.position["neow"]
                blocks.append(("neow", neow, obs["neow_bonus_ids"].long() == 0))
            if self.event_option_enabled:
                event_option = self.event_option_projection(torch.cat([
                    self.event_for_option(obs["event_option_event_ids"].long()),
                    self.event_option_embedding(obs["event_option_ids"].long()),
                    obs["event_option_features"].float(),
                ], dim=-1)) + self.position["event_option"]
                if self.event_details_enabled:
                    event_option = event_option + self.event_kind_embedding(obs['event_choice_kinds'].long())
                    event_option = event_option + self.event_detail_projection(obs['event_choice_features'].float())
                    for key, token in (
                        ('event_choice_card_ids', shared.cards(obs['event_choice_card_ids'], obs['event_choice_card_upgrades'])),
                        ('event_choice_relic_ids', shared.relics(obs['event_choice_relic_ids'], torch.zeros_like(obs['event_choice_relic_ids'], dtype=torch.float32))),
                        ('event_choice_potion_ids', shared.potions(obs['event_choice_potion_ids']))):
                        event_option = event_option + token * (obs[key] != 0).unsqueeze(-1)
                blocks.append(
                    ("event_option", event_option, obs["event_option_ids"].long() == 0)
                )
        return blocks


class OverworldEncoder(OverworldScreenInputs, _SpecialistEncoder):
    """Consumes persistent run state and only the active overworld screen."""

    _ROLES = (
        "cls", "global", "deck", "relic", "potion", "offer", "reward_gold",
        "reward_relic", "reward_potion", "select", "selected", "map",
        "map_full", "shop_card", "shop_relic", "shop_potion", "boss_relic",
        "neow", "event_option",
    )

    def __init__(
        self,
        observation_space: spaces.Dict,
        *,
        d_model: int,
        n_layers: int,
        n_heads: int,
        features_dim: int,
        map_dag: bool,
    ) -> None:
        reward_key_enabled = "reward_keys" in observation_space.spaces
        super().__init__(
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            features_dim=features_dim,
            roles=self._ROLES + (("reward_key",) if reward_key_enabled else ()),
        )
        self.observation_space = observation_space
        self.map_dag_enabled = bool(
            map_dag and "map_full_rooms" in observation_space.spaces
        )
        global_category_keys = (
            "phase", "arg_step", "character", "select_context", "event_id",
            "next_boss",
        )
        self.global_categories = nn.ModuleDict()
        category_width = 0
        for key in global_category_keys:
            width = _embedding_dim_for(_vocab_size(observation_space, key))
            self.global_categories[key] = nn.Embedding(
                _vocab_size(observation_space, key), width, padding_idx=0
            )
            category_width += width
        self.global_category_keys = global_category_keys
        scalar_keys = [
            "run_hp", "ascension", "act", "floor", "gold", "pick_remaining",
            "can_pick_zero", "can_pick_any", "shop_remove_cost", "run_keys", "reward_stage",
        ]
        scalar_keys = [
            key for key in scalar_keys if key in observation_space.spaces
        ]
        if "deck_size" in observation_space.spaces:
            scalar_keys.append("deck_size")
        self.global_scalar_keys = tuple(scalar_keys)
        self.global_projection = nn.Linear(
            sum(_space_width(observation_space, key) for key in scalar_keys)
            + category_width,
            d_model,
        )

        self._init_screen_inputs(observation_space, d_model)

    def forward(
        self,
        obs: dict[str, torch.Tensor],
        shared: SharedSemanticTokenizer,
        phase_id: int,
        active_widths=None,
        map_encoding=None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        blocks = self._context_blocks(obs, shared, active_widths)
        blocks.extend(self._screen_blocks(obs, shared, phase_id))
        blocks.extend(self._map_blocks(obs, phase_id, map_encoding))
        packed_width = active_widths[2] if self.training and active_widths is not None and len(active_widths) == 3 else None
        return self._run(len(obs["phase"]), blocks, map_features=obs.get("map_full_features"),
                         packed_width=packed_width)

    def _context_blocks(self, obs, shared, active_widths):
        batch_size = obs["phase"].shape[0]
        global_parts = [
            obs[key].float().reshape(batch_size, -1)
            for key in self.global_scalar_keys
        ]
        global_parts.extend(
            self.global_categories[key](obs[key].long()).reshape(batch_size, -1)
            for key in self.global_category_keys
        )
        global_token = self.global_projection(torch.cat(global_parts, dim=1)).unsqueeze(1)
        device = global_token.device
        blocks: list[tuple[str, torch.Tensor, torch.Tensor]] = [
            (
                "global", global_token,
                torch.zeros(batch_size, 1, dtype=torch.bool, device=device),
            ),
            self._card_block(
                obs, shared, "deck", "deck_ids", "deck_upgrades",
                trim_trailing_padding=True,
                active_width=None if active_widths is None else active_widths[0],
            ),
            self._relic_block(
                obs, shared, "relic", "relics", obs["relic_counters"],
                trim_trailing_padding=True,
                active_width=None if active_widths is None else active_widths[1],
            ),
            self._potion_block(obs, shared, "potion", "potions"),
        ]

        return blocks

    def _map_blocks(self, obs, phase_id, map_encoding):
        blocks = []
        if "map_full_rooms" in obs and (phase_id == V.PHASE_VOCAB_INDEX["map"] or
                                       "upper_public_context" in self.observation_space.spaces):
            ids = obs["map_full_rooms"].long()
            if map_encoding is not None:
                full = map_encoding
            elif self.map_dag is not None:
                full = self.map_dag(
                    self.room_embedding(ids), obs["map_full_features"].float()
                )
            else:
                full = self.map_projection(torch.cat([
                    self.room_embedding(ids),
                    obs["map_full_features"][..., :1].float(),
                ], dim=-1))
            blocks.append(
                ("map_full", full + self.position["map_full"], ids == 0)
            )
        return blocks

class _SpecialistActorCritic(nn.Module):
    def __init__(
        self,
        encoder: _SpecialistEncoder,
        *,
        d_model: int,
        features_dim: int,
        vf_arch: tuple[int, ...],
        kind: str,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.kind = kind
        self.joint_actions = "combat_legal" in encoder.observation_space.spaces
        if self.joint_actions and kind == "combat":
            from .complete_combat import CompleteCombatHead
            self.complete_head = CompleteCombatHead(d_model)
        self.ptr_k = nn.Linear(d_model, d_model)
        self.ptr_q = nn.Linear(d_model, d_model, bias=False)
        self.ptr_v = nn.Linear(d_model, 1)
        self.fixed_head = nn.Linear(d_model, A.FIXED_HEAD_ACTIONS)
        layers: list[nn.Module] = []
        previous = features_dim
        for width in vf_arch:
            layers.extend([nn.Linear(previous, width), nn.GELU()])
            previous = width
        self.value_mlp = nn.Sequential(*layers)
        self.value_head = nn.Linear(previous, 1)
        self.ptr_v.weight.data.mul_(0.01)
        nn.init.zeros_(self.ptr_v.bias)
        self.fixed_head.weight.data.mul_(0.01)
        nn.init.zeros_(self.fixed_head.bias)

    def _score(self, token: torch.Tensor, global_token: torch.Tensor) -> torch.Tensor:
        hidden = torch.tanh(
            self.ptr_k(token) + self.ptr_q(global_token).unsqueeze(1)
        )
        return self.ptr_v(hidden).squeeze(-1)

    def _assign(self, logits, segment, blocks, role):
        if role not in blocks:
            return
        score = self._score(blocks[role], blocks["__global__"])
        base = A.seg_base(segment)
        active = blocks.get('__active_roles__', {}).get(role)
        if active is not None:
            score = torch.where(active[:, None], score, logits[:, base:base + score.shape[1]])
        logits[:, base:base + score.shape[1]] = score

    def _map_logits(self, logits, obs, blocks):
        global_token = blocks["__global__"]
        if "map_full" in blocks and self.encoder.map_dag_enabled:
            scores = self._score(blocks["map_full"], global_token)
            features = obs["map_full_features"]
            choices = features[..., 3] > 0.5
            x_coordinates = (features[..., 0] * encode.MAP_X_SCALE).round().long()
        elif "map" in blocks:
            scores = self._score(blocks["map"], global_token)
            choices = obs["map_node_rooms"].long() != 0
            x_coordinates = (obs["map_node_x"] * encode.MAP_X_SCALE).round().long()
        else:
            return
        map_scores = torch.full(
            (scores.shape[0], A.N_COLS), -1e9,
            dtype=scores.dtype, device=scores.device,
        )
        for x in range(A.N_COLS):
            selected = torch.where(
                choices & (x_coordinates == x),
                scores,
                torch.full_like(scores, -1e9),
            )
            map_scores[:, x] = selected.max(dim=1).values
        base = A.seg_base("MAP_NODE")
        logits[:, base:base + A.N_COLS] = map_scores

    def forward(
        self, obs, shared, phase_id=None, *, active_relic_width=None, evaluate_subsets=True,
        upper_active_widths=None, upper_map_encoding=None,
    ):
        if self.kind == "combat":
            global_token, blocks = self.encoder(
                obs, shared, active_relic_width=active_relic_width
            )
        else:
            global_token, blocks = self.encoder(obs, shared, phase_id,
                active_widths=upper_active_widths, map_encoding=upper_map_encoding)
        blocks["__global__"] = global_token
        logits = self.fixed_head(global_token).clone()
        if self.kind != "combat":
            from sts2.game import native_actions as C
            width = (
                C.policy_size(C.policy_contract(self.encoder.observation_space))
                if self.joint_actions else A.N_ACTIONS
            )
            logits = torch.nn.functional.pad(
                logits, (0, width - logits.shape[1]), value=-1e9
            )
        if self.kind == "combat":
            for segment, role in (
                ("PLAY_CARD", "hand"),
                ("PICK_TARGET", "monster"),
                ("USE_POTION", "potion"),
                ("PICK_CARD", "select" if self.encoder.public_choices else "hand"),
            ):
                self._assign(logits, segment, blocks, role)
        else:
            for segment, role in UPPER_ACTION_ENTITIES:
                self._assign(logits, segment, blocks, role)
            self._map_logits(logits, obs, blocks)
        values = self.values_from_token(global_token)
        if self.joint_actions:
            from sts2.game import native_actions as C
            if self.kind == "combat":
                sources = torch.cat((blocks['hand'], blocks['potion']), dim=1)
                targets = self.complete_head.targets(global_token, sources, blocks['monster'])
                logits = self.complete_head(logits, global_token, sources, blocks['monster'],
                                            obs['combat_legal'], evaluate_subsets=evaluate_subsets,
                                            target_logits=targets)
                # Legacy bridge pending views use exactly the root's target
                # factor. Pending slots never change the shared board encoder.
                pending_card = obs['pending_card_slot'].long().flatten() - 1
                pending_potion = obs['pending_potion_slot'].long().flatten() - 1
                selected = torch.where(pending_card >= 0, pending_card, 10 + pending_potion).clamp(0, 14)
                rows = torch.arange(logits.shape[0], device=logits.device)
                logits[:, A._TARGET:A._TARGET + 5] = targets[rows, selected, :5].float()
            else:
                # Overworld logits were already expanded before pointer writes.
                pass
        elif logits.shape[1] < A.N_ACTIONS:
            logits = torch.nn.functional.pad(
                logits, (0, A.N_ACTIONS - logits.shape[1]), value=-1e9
            )
        return logits, values

    def values_from_token(self, global_token):
        return self.value_head(self.value_mlp(self.encoder.readout(global_token)))
