"""Frozen BF16 inference tokenizer for the whole-game teacher's live combat observations."""
import torch
import triton
import triton.language as tl

from sts2.decision.token_distillation import CombatDecision
from sts2.decision.upper_tokens import EXIT, WIDTH, Tokens
from sts2.game import native_actions as C
from .inference import capture_policy_graph


@triton.jit
def _layout(HAND, ENEMY, DRAW, DISCARD, EXHAUST, PICK, HANDLE, RELIC, COUNTER, POTION,
            LEGAL, PHASE, ANCHOR, INDEX, COUNTS, V: tl.constexpr, R: tl.constexpr,
            S: tl.constexpr, A: tl.constexpr, COMBAT: tl.constexpr, G: tl.constexpr, BLOCK: tl.constexpr,
            POOL_PILES: tl.constexpr = False):
    row = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    pile_width = 3 if POOL_PILES else 3 * V
    board = 16 + pile_width + S
    resource = 3 + R + 5
    stride = board + resource + A
    if G == 0:
        size = board
        offset = 0
        keep = (i == 0) | (tl.load(HAND + row * 10 + i - 1, (i >= 1) & (i < 11), 0) != 0)
        keep |= tl.load(ENEMY + row * 5 + i - 11, (i >= 11) & (i < 16), 0) != 0
        for zone in tl.static_range(3):
            pile = DRAW if zone == 0 else (DISCARD if zone == 1 else EXHAUST)
            if POOL_PILES:
                j = tl.arange(0, triton.next_power_of_2(V))
                active = tl.max(tl.load(pile + row * V + j, j < V, 0), 0) > 0
                keep |= (i == 16 + zone) & active
            else:
                j = i - 16 - zone * V
                keep |= tl.load(pile + row * V + j, (j >= 0) & (j < V), 0) > 0
        j = i - 16 - pile_width
        slot = (j >= 0) & (j < S)
        pick = (tl.load(PICK + row * S + j, slot, 0) != 0) | (tl.load(HANDLE + row * S + j, slot, 0) > 0)
        keep |= pick
        legal_pick = tl.load(LEGAL + row * A + 91 + j, slot, 0) != 0
        tl.store(COUNTS + row * 5 + 3, tl.max(tl.where(pick | legal_pick, j + 1, 0), 0))
    elif G == 1:
        size = resource
        offset = board
        j = i - 3
        slot = (j >= 0) & (j < R)
        keep = (i < 3) | ((tl.load(RELIC + row * R + j, slot, 0) != 0)
                          & (tl.load(COUNTER + row * R + j, slot, 0) != 0))
        j = i - 3 - R
        keep |= tl.load(POTION + row * 5 + j, (j >= 0) & (j < 5), 0) != 0
    else:
        size = A
        offset = board + resource
        keep = tl.load(LEGAL + row * A + i, i < A, 0) != 0
    n = tl.sum(keep.to(tl.int32), 0)
    order = tl.cumsum(keep.to(tl.int32), 0)
    if G == 2:
        # Retain the original order of *both* partitions. Padding action IDs also go through scatter.
        pos = tl.where(keep, order - 1, n + i - order)
        tl.store(INDEX + row * stride + offset + pos, i, i < size)
        invalid = ((n == 0) | (tl.load(PHASE + row) != COMBAT)
                   | (tl.load(ANCHOR + row * 2) != 0) | (tl.load(ANCHOR + row * 2 + 1) != 0))
        tl.store(COUNTS + row * 5 + 4, invalid.to(tl.int32))
    else:
        tl.store(INDEX + row * stride + offset + order - 1, i, keep)
    tl.store(COUNTS + row * 5 + G, n)


@triton.jit
def _bf(x):
    return x.to(tl.bfloat16).to(tl.float32)


@triton.jit(do_not_specialize=["SW"])
def _sources(HAND_ID, HAND_UP, COST, DAMAGE, BLOCK, SELECTED, PENDING,
             PICK_ID, PICK_UP, PICK_COST, CARD, UPGRADE_W, HAND_W, HAND_POS, POTION, POTION_POS, POTION_ROLE,
             PICK_W, PICK_ROLE, OUT, S: tl.constexpr, SW, W: tl.constexpr,
             INTEGER_VERSION: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0)
    i = tl.program_id(1) * TILE + tl.arange(0, TILE)
    d = tl.arange(0, W)
    hand = (i >= 1) & (i < 11)
    potion = (i >= 11) & (i < 16)
    pick = (i >= 16) & (i < SW)
    h = row * 10 + i - 1
    p = row * S + i - 16
    card = tl.load(HAND_ID + h, hand, 0).to(tl.int32) + tl.load(PICK_ID + p, pick, 0).to(tl.int32)
    up = tl.load(HAND_UP + h, hand, 0).to(tl.float32) + tl.load(PICK_UP + p, pick, 0).to(tl.float32)
    version = (up >= 1) if INTEGER_VERSION else (up > 0)
    base = tl.load(CARD + (card * 2 + version.to(tl.int32))[:, None] * W + d[None, :], (hand | pick)[:, None], 0)
    card_vec = _bf(base + _bf(up)[:, None] * tl.load(UPGRADE_W + d)[None, :])
    hv = tl.load(HAND_W + d)[None, :]
    for k in tl.static_range(5):
        if k == 4:
            value = (tl.load(PENDING + row) == i).to(tl.float32)
        else:
            ptr = COST if k == 0 else (DAMAGE if k == 1 else (BLOCK if k == 2 else SELECTED))
            value = _bf(tl.load(ptr + h, hand, 0))
        hv = hv + value[:, None] * tl.load(HAND_W + (k + 1) * W + d)[None, :]
    hand_vec = card_vec + tl.load(HAND_POS + (i - 1)[:, None] * W + d[None, :], hand[:, None], 0) + _bf(hv)
    cost = _bf(tl.load(PICK_COST + p, pick, 0))
    pv = _bf(cost[:, None] * tl.load(PICK_W + W + d)[None, :] + tl.load(PICK_W + d)[None, :])
    pick_vec = _bf(card_vec + pv) + tl.load(PICK_ROLE + d)[None, :]
    po = tl.load(POTION + (row * 5 + i - 11)[:, None] * W + d[None, :], potion[:, None], 0).to(tl.float32)
    po += tl.load(POTION_POS + (i - 11)[:, None] * W + d[None, :], potion[:, None], 0)
    po += tl.load(POTION_ROLE + d)[None, :]
    vector = tl.where(hand[:, None], hand_vec, tl.where(pick[:, None], pick_vec, tl.where(potion[:, None], po, 0.)))
    tl.store(OUT + (row * SW + i)[:, None] * W + d[None, :], vector, (i < SW)[:, None])


@triton.jit(do_not_specialize=["SW", "N"])
def _emit(INDEX, COUNTS, SRC, PLAYER, ENEMY, BASE, DRAW, DISCARD, EXHAUST, PILE_UP, PILE_SUM,
          PILE_TABLE, PILE_W, RELIC, COUNTER, RELIC_TABLE, RELIC_W, RELIC_ROLE, RELIC_POS,
          REFS, VERB, OUT, MASK, IDS, V: tl.constexpr, R: tl.constexpr, S: tl.constexpr,
          A: tl.constexpr, SW, N, W: tl.constexpr, G: tl.constexpr, TILE: tl.constexpr,
          STARTS=None, PACKED: tl.constexpr = False, POOL_PILES: tl.constexpr = False):
    row = tl.program_id(0)
    i = tl.program_id(1) * TILE + tl.arange(0, TILE)
    d = tl.arange(0, W)
    pile_width = 3 if POOL_PILES else 3 * V
    board = 16 + pile_width + S
    resource = 3 + R + 5
    offset = 0 if G == 0 else (board if G == 1 else board + resource)
    live = (i < N) & (i < tl.load(COUNTS + row * 5 + G))
    slot = tl.load(INDEX + row * (board + resource + A) + offset + i, (i < N) if G == 2 else live, 0)
    if G == 0:
        hand = (slot >= 1) & (slot < 11)
        enemy = (slot >= 11) & (slot < 16)
        pile = (slot >= 16) & (slot < 16 + pile_width)
        pick = slot >= 16 + pile_width
        src = tl.minimum(tl.where(pick, slot - pile_width, slot), SW - 1)
        value = tl.load(SRC + (row * SW + src)[:, None] * W + d[None, :], (live & (hand | pick))[:, None], 0)
        value += tl.load(PLAYER + row * W + d[None, :], (live & (slot == 0))[:, None], 0)
        value += tl.load(ENEMY + (row * 5 + slot - 11)[:, None] * W + d[None, :], (live & enemy)[:, None], 0)
        j = slot - 16
        active = live & pile
        if POOL_PILES:
            table = tl.load(PILE_TABLE + (row * 3 + j)[:, None] * W + d[None, :], active[:, None], 0)
            value = tl.where(active[:, None], table, value)
        else:
            counts = tl.load(DRAW + row * V + j, active & (j < V), 0).to(tl.float32)
            counts += tl.load(DISCARD + row * V + j - V, active & (j >= V) & (j < 2 * V), 0).to(tl.float32)
            counts += tl.load(EXHAUST + row * V + j - 2 * V, active & (j >= 2 * V), 0).to(tl.float32)
            upgrades = tl.load(PILE_UP + row * 3 * V + j, active, 0)
            sums = tl.load(PILE_SUM + row * 3 * V + j, active, 0)
            delta = (tl.load(PILE_W + d)[None, :] + _bf(counts)[:, None] * tl.load(PILE_W + W + d)[None, :]
                     + _bf(upgrades)[:, None] * tl.load(PILE_W + 2 * W + d)[None, :]
                     + _bf(sums)[:, None] * tl.load(PILE_W + 3 * W + d)[None, :])
            table = tl.load(PILE_TABLE + j[:, None] * W + d[None, :], active[:, None], 0)
            value = tl.where(active[:, None], table + _bf(delta), value)
    elif G == 1:
        value = tl.load(BASE + (row * 3 + slot)[:, None] * W + d[None, :], (live & (slot < 3))[:, None], 0).to(tl.float32)
        rel = live & (slot >= 3) & (slot < 3 + R)
        j = slot - 3
        rid = tl.load(RELIC + row * R + j, rel, 0).to(tl.int32)
        ctr = _bf(tl.load(COUNTER + row * R + j, rel, 0))
        rv = tl.load(RELIC_TABLE + rid[:, None] * W + d[None, :], rel[:, None], 0)
        rv = _bf(rv + ctr[:, None] * tl.load(RELIC_W + d)[None, :]) + tl.load(RELIC_ROLE + d)[None, :]
        rv += tl.load(RELIC_POS + j[:, None] * W + d[None, :], rel[:, None], 0)
        po = live & (slot >= 3 + R)
        value = tl.where(rel[:, None], rv, value)
        value += tl.load(SRC + (row * SW + 11 + slot - 3 - R)[:, None] * W + d[None, :], po[:, None], 0)
    else:
        verb = tl.load(REFS + slot * 3, live, 0).to(tl.int32)
        source = tl.minimum(tl.load(REFS + slot * 3 + 1, live, 0).to(tl.int32), SW - 1)
        target = tl.load(REFS + slot * 3 + 2, live, 0).to(tl.int32)
        value = tl.load(VERB + verb[:, None] * W + d[None, :], live[:, None], 0)
        value += tl.load(SRC + (row * SW + source)[:, None] * W + d[None, :], (live & (source != 0))[:, None], 0)
        value += tl.load(ENEMY + (row * 5 + target - 1)[:, None] * W + d[None, :], (live & (target != 0))[:, None], 0)
        if not PACKED:
            tl.store(IDS + row * N + i, slot, i < N)
    if PACKED:
        base = tl.load(STARTS + row * 2)
        if G >= 1:
            base += tl.load(COUNTS + row * 5)
        if G == 2:
            base += tl.load(COUNTS + row * 5 + 1)
            act = tl.load(STARTS + row * 2 + 1) + i
            tl.store(IDS + act * 2, base + i, live)
            tl.store(IDS + act * 2 + 1, row * A + slot, live)
        tl.store(OUT + (base + i)[:, None] * W + d[None, :], value, live[:, None])
    else:
        tl.store(OUT + (row * N + i)[:, None] * W + d[None, :], value, (i < N)[:, None])
        tl.store(MASK + row * N + i, live, i < N)


class FrozenCombatTokenizer:
    """Rebuild every dynamic token per call; projected identity tables live for one weight version."""
    @torch.no_grad()
    def __init__(self, teacher, *, pool_piles=False):
        self.teacher = teacher
        self.pool_piles = pool_piles
        self.signature = teacher._signature()
        self.fields = (*teacher.player_keys, *teacher.monster_keys, "phase", "combat_exit_anchor", "combat_legal",
                       "player_scalars", "monster_scalars", "monster_buffs", "arg_step", "select_context", "select_zone",
                       "pending_potion_slot", "hand_ids", "hand_upgrades", "hand_costs", "hand_damage", "hand_block",
                       "select_hand_mask", "pending_card_slot", "select_card_ids", "select_card_upgrades",
                       "select_card_costs", "select_native_indices", "draw_counts", "discard_counts", "exhaust_counts",
                       "pile_upgraded_counts", "pile_upgrade_sums", "relics", "relic_counters", "potions", "run_keys", "gold")
        if teacher.training or self.signature[1].type != "cuda" or self.signature[3] != torch.bfloat16:
            raise ValueError("the frozen tokenizer requires CUDA BF16 autocast and an eval teacher")
        entities = teacher.entities
        device = teacher.hp.weight.device
        ids = torch.arange(entities.card.num_embeddings, device=device)
        versions = torch.arange(2, device=device).expand(len(ids), 2)
        cards = entities.card_rule_vectors(ids[:, None].expand_as(versions), versions)
        base_cards = entities.cards(ids, torch.zeros_like(ids))
        self.pile_cards = base_cards.contiguous()
        self.piles = (base_cards[None] + teacher.pile_zone.weight[:, None]).contiguous()
        self.hand_positions = teacher.hand_positions.contiguous()
        # Factor the identity dot product from the live last scalar before BF16 output rounding.
        def bf(tensor):
            return tensor.to(torch.bfloat16).float()

        def affine(layer):
            bias = layer.bias if layer.bias is not None else layer.weight.new_zeros(layer.out_features)
            return bf(torch.cat((bias[:, None], layer.weight), 1).T.contiguous())

        def identity(embedding, layer):
            return (bf(embedding) @ bf(layer.weight[:, :-1]).T + bf(layer.bias)).contiguous()

        with torch.autocast("cuda", enabled=False):
            self.cards = identity(cards, entities.card_projection)
            self.relics = identity(entities.relic.weight, entities.relic_projection)
            self.upgrade = bf(entities.card_projection.weight[:, -1]).contiguous()
            self.counter = bf(entities.relic_projection.weight[:, -1]).contiguous()
            self.hand = affine(teacher.hand_features)
            self.pick = affine(teacher.select_cost)
            self.pile_features = affine(teacher.pile_counts)

    def validate(self):
        if self.teacher.training or self.teacher._signature() != self.signature:
            raise ValueError("rebuild token tables after a teacher, precision or device change")

    def layout(self, obs):
        o = {k: obs[k].contiguous() for k in self.fields}
        legal = o["combat_legal"].bool()
        batch, actions = legal.shape
        if actions != C.AUTOREGRESSIVE_SIZE or not batch:
            raise ValueError("expected a nonempty batch with native combat actions")
        v, r, s = (o[k].shape[1] for k in ("draw_counts", "relics", "select_card_ids"))
        sizes = (16 + (3 if self.pool_piles else 3 * v) + s, 3 + r + 5, actions)
        indices = legal.new_empty((batch, sum(sizes)), dtype=torch.int32)
        counts = indices.new_empty((batch, 5))
        for group, size in enumerate(sizes):
            _layout[(batch,)](o["hand_ids"], o["monster_id"], o["draw_counts"], o["discard_counts"],
                              o["exhaust_counts"], o["select_card_ids"], o["select_native_indices"], o["relics"],
                              o["relic_counters"], o["potions"], legal, o["phase"], o["combat_exit_anchor"],
                              indices, counts, v, r, s, actions, EXIT, group, triton.next_power_of_2(size), self.pool_piles)
        return o, legal, indices, counts, counts.amax(0)

    def encode(self, o, legal, indices, counts, widths, *, packed=None):
        t = self.teacher
        batch, actions = legal.shape
        v, r, s = (o[k].shape[1] for k in ("draw_counts", "relics", "select_card_ids"))
        board, resource, action, pick = widths
        source_width = 16 + max(pick, 1)
        sources = t.hp.weight.new_empty((batch, source_width, WIDTH))
        _sources[(batch, triton.cdiv(source_width, 8))](
            o["hand_ids"], o["hand_upgrades"], o["hand_costs"], o["hand_damage"], o["hand_block"],
            o["select_hand_mask"], o["pending_card_slot"], o["select_card_ids"],
            o["select_card_upgrades"], o["select_card_costs"], self.cards, self.upgrade, self.hand,
            self.hand_positions, t.entities.potions(o["potions"]), t.position["potion"], t.roles["potion"],
            self.pick, t.roles["select"], sources, s, source_width,
            WIDTH, t.entities.card_vector_cache is not None, 8, enable_fp_fusion=False)
        player, enemy = t.combat_characters(o)
        cur, maximum = o["player_scalars"][:, :2].float().unbind(1)
        hp = torch.stack((cur, maximum, torch.where(maximum > 0, cur / maximum.clamp_min(1e-8), 0.)), 1)
        base = torch.stack((t.hp(hp), t.gold(o["gold"].float()),
                            t.keys_and_exit(torch.cat((o["run_keys"].float(), o["combat_exit_anchor"].float()), 1))), 1)
        pile_vectors = t.pooled_piles(o, self.pile_cards)[0].contiguous() if self.pool_piles else self.piles
        if packed is None:
            ids = indices.new_empty((batch, action), dtype=torch.long)
            starts = None
        else:
            starts, token_capacity, action_capacity = packed
            # The first student linear reads BF16 under autocast.
            out = sources.new_empty((token_capacity, WIDTH), dtype=torch.bfloat16)
            ids = indices.new_zeros((action_capacity, 2))
            present = None
        groups = []
        for group, width in enumerate((board, resource, action)):
            if packed is None:
                out = sources.new_empty((batch, width, WIDTH))
                present = legal.new_empty((batch, width))
            _emit[(batch, triton.cdiv(width, 8))](
                indices, counts, sources, player, enemy, base, o["draw_counts"], o["discard_counts"],
                o["exhaust_counts"], o["pile_upgraded_counts"], o["pile_upgrade_sums"], pile_vectors,
                self.pile_features, o["relics"], o["relic_counters"], self.relics, self.counter,
                t.counter_role, t.position["relic"], t.references, t.combat_verb.weight, out, present, ids,
                v, r, s, actions, source_width, width, WIDTH, group, 8, starts, packed is not None, self.pool_piles,
                enable_fp_fusion=False)
            if packed is None:
                groups.append(Tokens(out, present))
        if packed is not None:
            return out, ids
        return CombatDecision(*groups, ids, legal)

    @torch.no_grad()
    def __call__(self, obs):
        self.validate()
        o, legal, indices, counts, maxima = self.layout(obs)
        *widths, invalid = maxima.tolist()
        if invalid:
            raise ValueError("expected live combat observations with native legal actions")
        return self.encode(o, legal, indices, counts, widths)

    def bind(self, obs):
        """Bind a search frame's GPU buffers. Replayed outputs are borrowed until the next call."""
        return CapturedCombatTokenizer(self, obs)

    def bind_student(self, student, cache, obs, owners, *, head_tile=None, reserve_variable_shapes=False):
        """Score live branch buffers using flat tokens and the existing student's frozen weights."""
        from sts2.search.packed_student import PackedCombatStudent
        return PackedCombatStudent(self, student, cache, obs, owners, head_tile=head_tile,
                                   reserve_variable_shapes=reserve_variable_shapes)


class CapturedCombatTokenizer:
    def __init__(self, tokenizer, obs):
        self.tokenizer = tokenizer
        self.teacher = tokenizer.teacher
        self.graph = None
        self.bound = self.buffers(obs)
        self.stream = torch.cuda.current_stream(self.teacher.hp.weight.device)
        self.capture(obs)

    def buffers(self, obs):
        fields = (obs[k] for k in self.tokenizer.fields)
        return tuple((a.data_ptr(), a.shape, a.stride(), a.dtype, a.device) for a in fields)

    @torch.no_grad()
    def capture(self, obs, widths=None):
        self.tokenizer.validate()
        self.close()
        if widths is None:
            *widths, invalid = self.tokenizer.layout(obs)[-1].tolist()
            if invalid:
                raise ValueError("expected live combat observations with native legal actions")
        self.widths = widths

        def run():
            o, legal, indices, counts, maxima = self.tokenizer.layout(obs)
            return self.tokenizer.encode(o, legal, indices, counts, widths), maxima

        with torch.cuda.device(obs["combat_legal"].device), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            run()
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with capture_policy_graph(graph):
                self.outputs, self.maxima = run()
        self.graph = graph
        # Keep input storage alive even when callers provide a new batch.
        self.inputs = tuple(obs[k] for k in self.tokenizer.fields)

    @torch.no_grad()
    def __call__(self, obs):
        if (self.graph is None or torch.cuda.current_stream(self.teacher.hp.weight.device) != self.stream
                or self.buffers(obs) != self.bound):
            return self.tokenizer(obs)
        self.tokenizer.validate()
        self.graph.replay()
        *widths, invalid = self.maxima.tolist()
        if invalid:
            raise ValueError("expected live combat observations with native legal actions")
        if any(needed > capacity for needed, capacity in zip(widths, self.widths, strict=True)):
            self.capture(obs, [max(a, b) for a, b in zip(widths, self.widths, strict=True)])
            self.graph.replay()
        out = self.outputs
        if widths[:3] == self.widths[:3]:
            return out
        groups = [Tokens(g.vectors[:, :n], g.present[:, :n]) for g, n in zip(out.groups(), widths[:3], strict=True)]
        return CombatDecision(*groups, out.ids[:, :widths[2]], out.legal)

    def close(self):
        if self.graph is not None:
            self.graph.reset()
            self.graph = None
            self.outputs = self.maxima = self.inputs = None
