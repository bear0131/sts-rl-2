"""A single whole-game token teacher and a policy-only student for combat playouts."""
from dataclasses import dataclass, replace
from functools import partial

import torch
from torch import nn

from sts2.game import action_space as A, native_actions as C
from .entity_action_playout import EntityBlock
from .complete_combat import pending_source_token
from .split_policy import _active_prefix_width
from .upper_tokens import (EXIT, WIDTH, TokenMemory, Tokens, UpperPrefix, UpperTokens,
                           _gather, _indices, action_logits, encode_groups)


@dataclass
class CombatDecision:
    board: Tokens
    resources: Tokens
    actions: Tokens
    ids: torch.Tensor
    legal: torch.Tensor

    def groups(self):
        return self.board, self.resources, self.actions


@dataclass
class _PreparedCombat:
    static: Tokens
    decision: CombatDecision


@dataclass
class TeacherRoot:
    logits: torch.Tensor
    value: torch.Tensor
    prefix: UpperPrefix
    decision: CombatDecision
    observation: dict | None = None


def _score_branches(teacher, obs, owners, cache, memory, convert_prefix, score, tokenizer=None):
    decision = teacher.combat_decision if tokenizer is None else tokenizer
    if owners.ndim != 1 or len(owners) != len(obs["phase"]):
        raise ValueError("each branch requires its prefix owner")
    changed = (teacher._source_key(obs, cache.fields) != cache.source.index_select(0, owners)).any(1)
    if not changed.any():
        return score(decision(obs), memory.rows(owners))
    rows, outputs = [], []
    for refresh in (False, True):
        index = (changed == refresh).nonzero().flatten()
        if len(index):
            part = {k: v.index_select(0, index) for k, v in obs.items()}
            mem = (convert_prefix(teacher.prepare_prefix(part, EXIT)) if refresh
                   else memory.rows(owners[index]))
            rows.append(index)
            outputs.append(score(decision(part), mem))
    return torch.cat(outputs)[torch.cat(rows).argsort()]


def _combat_references(split_targets=False):
    """Native policy column -> verb, source entity slot, target entity slot. Slot zero denotes none."""
    descriptors = [(0, 0, 0)]
    for kind, offset, slots in ((1, 1, A.HAND_SLOTS), (2, 1 + A.HAND_SLOTS, A.P_MAX)):
        for slot in range(slots):
            for target in range(A.MAX_MONSTERS + 1):
                descriptors.append((kind, offset + slot, 0 if target == A.MAX_MONSTERS else 1 + target))
    descriptors.extend((3, 1 + A.HAND_SLOTS + A.P_MAX + i, 0) for i in range(A.G_MAX))
    descriptors.extend((4, 1 + i, 0) for i in range(A.HAND_SLOTS))
    descriptors.append((5, 0, 0))
    assert len(descriptors) == C.AUTOREGRESSIVE_SIZE
    if split_targets:
        for target in range(A.MAX_MONSTERS):
            descriptors[1 + target] = (6, 0, 1 + target)
    return torch.tensor(descriptors)


class WholeGameTokenPolicy(UpperTokens):
    """Upper, live combat and pre-reward exits use the same four attention layers and scalar heads."""
    player_keys = ("player_buffs", "combat_counters", "post_enemy_turn_boundary", "combat_is_boss",
                   "pick_remaining", "can_pick_zero", "can_pick_any")
    monster_keys = ("monster_id", "monster_move", "monster_intent_cat")

    def __init__(self, space, *, split_targets=False, policy_hidden=None, shared_hand_slot=False,
                 value_token=False):
        super().__init__(space, value_token=value_token)
        self.split_targets = split_targets
        self.shared_hand_slot = shared_hand_slot
        if policy_hidden is not None:
            self.policy_head = nn.Sequential(nn.Linear(WIDTH, policy_hidden), nn.ReLU(), nn.Linear(policy_hidden, 1))
        if C.policy_contract(space) != C.AUTOREGRESSIVE_CONTRACT:
            raise ValueError("the combat tokenizer requires the autoregressive-v2 action layout")
        self.player = nn.Linear(3 + sum(space[k].shape[0] for k in self.player_keys), WIDTH)
        self.hand_features = nn.Linear(5, WIDTH)
        self.hand_slot = nn.Embedding(A.HAND_SLOTS, WIDTH)
        self.pending_potion = nn.Embedding(A.P_MAX + 1, WIDTH, padding_idx=0)
        self.enemy_ids = nn.ModuleDict({
            k: nn.Embedding(int(space[k].high.max()) + 1, 32, padding_idx=0) for k in self.monster_keys})
        self.enemy = nn.Linear(3 * 32 + space["monster_scalars"].shape[-1] + space["monster_buffs"].shape[-1], WIDTH)
        self.enemy_slot = nn.Embedding(A.MAX_MONSTERS, WIDTH)
        self.pile_zone = nn.Embedding(3, WIDTH)
        self.pile_counts = nn.Linear(3, WIDTH)
        self.combat_verb = nn.Embedding(7 if split_targets else 6, WIDTH)
        if split_targets:
            self.target_request = nn.Parameter(torch.randn(WIDTH) * .02)
        self.search_features = nn.Linear(2, WIDTH, bias=False)
        self.register_buffer("references", _combat_references(split_targets), persistent=False)

    @property
    def hand_positions(self):
        # Keep the legacy parameter and Adam layout. A broadcast gives row zero every hand gradient.
        weight = self.hand_slot.weight
        return weight[:1].expand_as(weight) if self.shared_hand_slot else weight

    def _piles(self, obs):
        # One public (pile, card identity) per token, with its count and upgrade data.
        counts = torch.stack([obs[k + "_counts"] for k in ("draw", "discard", "exhaust")], 1)
        flat = counts.flatten(1)
        index = _indices(flat > 0)
        ids = index % counts.shape[-1]
        quantities = torch.stack([x.gather(1, index) for x in
                                  (flat, obs["pile_upgraded_counts"].flatten(1),
                                   obs["pile_upgrade_sums"].flatten(1))], -1).float()
        token = self.entities.cards(ids, torch.zeros_like(ids)) + self.pile_zone(index // counts.shape[-1])
        return token + self.pile_counts(quantities), quantities[..., 0] > 0

    def pooled_piles(self, obs, card_table=None):
        """One token per nonempty zone, using the teacher's existing card and quantity embeddings."""
        counts = torch.stack([obs[key] for key in ("draw_counts", "discard_counts", "exhaust_counts")], 1).float()
        total = counts.sum(-1)
        present = total > 0
        if card_table is None:
            ids = torch.arange(counts.shape[-1], device=counts.device)
            card_table = self.entities.cards(ids, torch.zeros_like(ids))
        weights = counts / torch.where(present, total, 1.)[..., None]
        cards = weights @ card_table[:counts.shape[-1]]
        quantities = torch.stack((total, obs["pile_upgraded_counts"].sum(-1),
                                  obs["pile_upgrade_sums"].sum(-1)), -1).float()
        return cards + self.pile_zone.weight + self.pile_counts(quantities), present

    def combat_characters(self, obs):
        """Player and enemy vectors used by both combat token builders."""
        # HP belongs only to the resource stage. Block, energy and turn describe the live board.
        player = self.player(torch.cat([obs["player_scalars"][:, 2:5].float(),
                                        *(obs[k].float() for k in self.player_keys)], 1))
        for key in ("arg_step", "select_context", "select_zone"):
            player = player + self.categories[key](obs[key][:, 0].long())
        player = player + self.pending_potion(obs["pending_potion_slot"][:, 0].long())
        enemy = self.enemy(torch.cat([*(self.enemy_ids[k](obs[k].long()) for k in self.monster_keys),
                                      obs["monster_scalars"].float(), obs["monster_buffs"].float()], -1))
        return player, enemy + self.enemy_slot.weight

    def combat_decision(self, obs, *, pool_piles=False):
        return self._decisions(obs, pool_piles=pool_piles)[0]

    def _decisions(self, obs, *, pool_piles=False, distill_pooled=False):
        legal = obs["combat_legal"].bool()
        if legal.shape[1] != C.AUTOREGRESSIVE_SIZE or not legal.any(1).all() or (obs["phase"] != EXIT).any():
            raise ValueError("expected live combat observations with native legal actions")
        resources, potion = self._resources(obs, EXIT, live_combat=True)
        player, enemy = self.combat_characters(obs)
        hand_index = torch.arange(A.HAND_SLOTS, device=legal.device)
        pending = obs["pending_card_slot"] == (hand_index + 1)
        hand = self.entities.cards(obs["hand_ids"], obs["hand_upgrades"]) + self.hand_positions
        hand = hand + self.hand_features(torch.stack((obs["hand_costs"], obs["hand_damage"],
                                                     obs["hand_block"], obs["select_hand_mask"], pending), -1).float())
        picks = (obs["select_native_indices"] > 0) | (obs["select_card_ids"] != 0)
        width = _active_prefix_width(picks | legal[:, C.AUTOREGRESSIVE_PICK:C.AUTOREGRESSIVE_MULTI])
        select = self.entities.cards(obs["select_card_ids"][:, :width], obs["select_card_upgrades"][:, :width])
        select = select + self.select_cost(obs["select_card_costs"][:, :width, None].float()) + self.roles["select"]
        characters = [(player[:, None], torch.ones_like(legal[:, :1])), (hand, obs["hand_ids"] != 0),
                      (enemy, obs["monster_id"] != 0)]
        if self.split_targets:
            marker, active = pending_source_token(obs, hand, potion)
            characters.append((marker + self.target_request, active))
        choices = (select, picks[:, :width])
        piles = self.pooled_piles(obs) if pool_piles else self._piles(obs)
        board = Tokens.pack([*characters, piles, choices])
        ids = _indices(legal)
        verb, source, target = self.references[ids].unbind(-1)
        empty = torch.zeros_like(hand[:, :1])
        sources = torch.cat((empty, hand, potion, select), 1)
        targets = torch.cat((empty, enemy), 1)
        actions = self.combat_verb(verb) + _gather(sources, source.clamp_max(sources.shape[1] - 1)) + _gather(targets, target)
        decision = CombatDecision(board, resources, Tokens(actions, legal.gather(1, ids)), ids, legal)
        if distill_pooled:
            # Reuse the teacher's exact hand, enemies, selections, resources and action tokens.
            with torch.no_grad():
                student_board = Tokens.pack([*characters, self.pooled_piles(obs), choices])
            return decision, replace(decision, board=student_board)
        return decision, decision

    def prepare_rollout_combat(self, obs):
        """Build inputs that are independent of the outstanding search means and visits."""
        static, _ = self._state(obs, EXIT)
        decision, _ = self._decisions(obs)
        return _PreparedCombat(static, decision)

    def _combat(self, obs, capture=False, value_only=False, *, distill_pooled=False, prepared=None):
        if prepared is None:
            static, _ = self._state(obs, EXIT)
            decision, student_decision = self._decisions(obs, distill_pooled=capture and distill_pooled)
        else:
            assert not capture and not value_only
            static, decision = prepared.static, prepared.decision
        actions = None if value_only else self.condition_actions(decision, obs).actions
        value, encoded, memory, total = self._state_readouts(
            (static, decision.board, decision.resources), actions, capture=capture)
        if value_only:
            return None, value
        logits = action_logits(self.policy_head, encoded, decision.actions, decision.ids, decision.legal)
        if capture:
            return TeacherRoot(logits, value, self._make_prefix(obs, EXIT, memory, total), student_decision, obs)
        return logits, value

    def condition_actions(self, decision, obs):
        if "search_seen" not in obs:
            return decision
        seen = obs["search_seen"].gather(1, decision.ids).bool()
        q = obs["search_mean"].gather(1, decision.ids)
        features = torch.stack((torch.where(seen, q, 0.), seen.to(q.dtype)), -1)
        actions = Tokens(decision.actions.vectors + self.search_features(features.float()),
                         decision.actions.present)
        return replace(decision, actions=actions)

    @torch.no_grad()
    def combat_root(self, obs):
        """The same forward supplies the teacher label, value and exact per-token static K/V."""
        if self.training:
            raise ValueError("capturing search roots requires a frozen teacher in eval mode")
        return self._combat(obs, True)

    def _cached_policy(self, decision, prefix):
        encoded, _ = encode_groups(self.layers, decision.groups(), prefix=prefix)
        return action_logits(self.policy_head, encoded[-1], decision.actions, decision.ids, decision.legal)

    @torch.no_grad()
    def branch_logits(self, cache, obs, owners):
        if self.training or cache.phase != EXIT or self._signature() != cache.signature:
            raise ValueError("combat search requires the original frozen teacher")
        return _score_branches(self, obs, owners, cache, cache, lambda p: p, self._cached_policy)

    def _screen_output(self, part, screen, value_only):
        if screen == -1:
            legal = part["combat_legal"].bool()
            if (legal.sum(1) != 1).any():
                raise ValueError("a pre-reward exit must have one forced action")
            value = super().value(part, EXIT)
            scores = None if value_only else value.new_zeros(legal.shape).masked_fill(~legal, -torch.inf)
            return scores, value
        if screen == EXIT:
            return self._combat(part, value_only=value_only)
        if value_only:
            return None, super().value(part, screen)
        return super().forward(part, screen)

    def rollout_forward(self, obs, screens, inverse, ready=None):
        """The uploader has grouped the rows by screen, preserving order within each group."""
        logits, values = [], []
        start = 0
        for screen, count in screens:
            end = start + count
            if ready and isinstance(ready.get(screen), _PreparedCombat):
                part = {k: v[start:end] for k, v in obs.items()}
                scores, value = self._combat(part, prepared=ready[screen])
            elif ready and screen in ready:
                scores, value = ready[screen]
            else:
                part = {k: v[start:end] for k, v in obs.items()}
                scores, value = self._screen_output(part, screen, False)
            logits.append(scores)
            values.append(value)
            start = end
        return torch.cat(logits).index_select(0, inverse), torch.cat(values).index_select(0, inverse)

    def _evaluate(self, obs, value_only):
        phase = obs["phase"].flatten().long()
        anchor = obs["combat_exit_anchor"].bool().any(1)
        if (anchor & (phase != EXIT)).any():
            raise ValueError("pre-reward exits must be combat observations")
        groups = torch.where(anchor, -1, phase)
        rows, logits, values = [], [], []
        for screen in groups.unique().tolist():
            indices = (groups == screen).nonzero().flatten()
            part = {k: v.index_select(0, indices) for k, v in obs.items()}
            scores, value = self._screen_output(part, screen, value_only)
            rows.append(indices)
            if scores is not None:
                logits.append(scores)
            values.append(value)
        order = torch.cat(rows).argsort()
        return (None if value_only else torch.cat(logits)[order]), torch.cat(values)[order]

    def forward(self, obs):
        return self._evaluate(obs, False)

    def value(self, obs, phase=None):
        if phase is not None and (phase != EXIT or obs["combat_exit_anchor"].bool().any(1).all()):
            return super().value(obs, phase)
        return self._evaluate(obs, True)[1]

    def actor_critic(self, obs):
        return self(obs)


@dataclass
class PlayoutPrefix:
    memory: TokenMemory
    fields: tuple[str, ...]
    source: torch.Tensor
    teacher_signature: tuple
    student_signature: tuple


class TokenPlayoutStudent(nn.Module):
    """Each policy layer reads the original static tokens from a corresponding teacher layer."""
    teacher_layers = (1, 3)

    def __init__(self, *, depth=2, width=64, ffn_multiplier=2, pool_piles=False):
        super().__init__()
        if min(depth, width, ffn_multiplier) < 1 or width % 4:
            raise ValueError("student dimensions must be positive and width must be divisible by four heads")
        # Select the end of each equal-depth interval of the four-layer teacher.
        self.teacher_layers = tuple((4 * (i + 1) - 1) // depth for i in range(depth))
        self.pool_piles = pool_piles
        self.input = nn.Linear(WIDTH, width)
        self.layers = nn.ModuleList([EntityBlock(width, 4, ffn_multiplier=ffn_multiplier) for _ in self.teacher_layers])
        self.keys = nn.ModuleList([nn.Linear(WIDTH // 4, width // 4, bias=False) for _ in self.teacher_layers])
        self.values = nn.ModuleList([nn.Linear(WIDTH // 4, width // 4, bias=False) for _ in self.teacher_layers])
        self.head = nn.Linear(width, 1)

    def _project(self, prefix):
        layers = []
        for source, key, value in zip(self.teacher_layers, self.keys, self.values, strict=True):
            k, v = prefix.layers[source]
            layers.append((key(k.detach()), value(v.detach())))
        return TokenMemory(layers, prefix.present)

    def forward(self, decision, memory, *, action_queries_only=False):
        groups = [Tokens(self.input(g.vectors.detach()), g.present) for g in decision.groups()]
        encoded, _ = encode_groups(self.layers, groups, prefix=memory, last_group_only=action_queries_only)
        return action_logits(self.head, encoded[-1], decision.actions, decision.ids, decision.legal)

    def distillation_loss(self, root):
        divergence, _ = self.distillation_rows(root, root.logits)
        choice_count = (root.decision.legal.sum(1) > 1).sum()
        return divergence.sum() / choice_count.clamp_min(1)

    def distillation_rows(self, root, behavior_logits):
        logits = self(root.decision, self._project(root.prefix)).float()
        return self.policy_divergence(logits, root.decision.legal, behavior_logits)

    @staticmethod
    def policy_divergence(logits, legal, behavior_logits):
        teacher = behavior_logits.detach().float().masked_fill(~legal, -torch.inf).log_softmax(1)
        student = logits.log_softmax(1)
        diff = teacher.masked_fill(~legal, 0.) - student.masked_fill(~legal, 0.)
        usable = legal.sum(1) > 1
        per_row = (teacher.exp() * diff).sum(1)
        return per_row * usable, ((student.argmax(1) == teacher.argmax(1)) & usable)

    def _signature(self):
        weight = self.keys[0].weight
        dtype = torch.get_autocast_dtype(weight.device.type) if torch.is_autocast_enabled(weight.device.type) else None
        return (id(self), weight.device, weight.dtype, dtype, tuple((id(p), p._version) for p in self.parameters()))

    @torch.no_grad()
    def prepare_prefix(self, teacher_prefix):
        if self.training or teacher_prefix.phase != EXIT:
            raise ValueError("projecting persistent branch keys requires a combat prefix and eval mode")
        return PlayoutPrefix(self._project(teacher_prefix), teacher_prefix.fields, teacher_prefix.source,
                             teacher_prefix.signature, self._signature())

    @torch.no_grad()
    def branch_logits(self, teacher, cache, obs, owners, *, tokenizer=None, action_queries_only=False):
        """Branches with changed permanent cards, relic identities or map reacquire their own prefix."""
        if (teacher.training or self.training or teacher._signature() != cache.teacher_signature
                or self._signature() != cache.student_signature):
            raise ValueError("search prefix requires the original frozen teacher and student")
        if tokenizer is not None and tokenizer.teacher is not teacher:
            raise ValueError("branch tokenizer belongs to a different teacher")
        if tokenizer is None and self.pool_piles:
            tokenizer = partial(teacher.combat_decision, pool_piles=True)
        score = partial(self, action_queries_only=True) if action_queries_only else self
        return _score_branches(teacher, obs, owners, cache, cache.memory, self._project, score, tokenizer)


class EntityPlayoutStudent(TokenPlayoutStudent):
    """The native combat entities and pointer head, conditioned on the current teacher's static tokens."""
    combat_encoder = "entity-kv"
    pool_piles = False

    def __init__(self, space, depth=2, *, split_targets=False):
        from .deck_latent import TransformerCombatNetwork
        from .shared_wholerun import LearnedCardTable

        nn.Module.__init__(self)
        if depth not in (2, 3):
            raise ValueError("the entity student supports two or three blocks")
        cards = LearnedCardTable(int(space["hand_ids"].high.max()) + 1)
        self.combat = TransformerCombatNetwork(space, cards, WIDTH, split_targets=split_targets)
        del self.combat.context_projection
        self.combat.value_head.requires_grad_(False)
        self.teacher_layers = tuple((4 * (i + 1) - 1) // depth for i in range(depth))
        self.keys = nn.ModuleList(nn.Linear(WIDTH // 4, 16, bias=False) for _ in self.teacher_layers)
        self.values = nn.ModuleList(nn.Linear(WIDTH // 4, 16, bias=False) for _ in self.teacher_layers)
        if depth == 3:
            self.combat.blocks.append(EntityBlock(64, 4))

    def forward(self, observation, memory):
        context = observation["player_scalars"].new_zeros((len(observation["phase"]), 64))
        part = dict(observation, _combat_context=context, _playout_memory=memory)
        return self.combat(part)[0].float().masked_fill(~part["combat_legal"].bool(), -torch.inf)

    def distillation_rows(self, root, behavior_logits):
        logits = self(root.observation, self._project(root.prefix))
        return self.policy_divergence(logits, root.observation["combat_legal"].bool(), behavior_logits)

    @torch.no_grad()
    def branch_logits(self, teacher, cache, obs, owners):
        if (teacher.training or self.training or teacher._signature() != cache.teacher_signature
                or self._signature() != cache.student_signature):
            raise ValueError("search prefix requires the original frozen teacher and student")
        return _score_branches(teacher, obs, owners, cache, cache.memory, self._project, self, lambda part: part)
