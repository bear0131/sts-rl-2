"""Frozen BF16 student inference on flat live tokens and root-owned static K/V."""
import torch
import triton
import triton.language as tl

from .inference import capture_policy_graph


@triton.jit
def _check_roots(FIELDS, SOURCE, OWNER, FLAGS, WIDTHS: tl.constexpr, TOTAL: tl.constexpr, ROOTS: tl.constexpr):
    row = tl.program_id(0)
    owner = tl.load(OWNER + row)
    invalid = (owner < 0) | (owner >= ROOTS)
    root = tl.where(invalid, 0, owner).to(tl.int32)
    changed = 0
    offset = 0
    for f in tl.static_range(len(WIDTHS)):
        width = WIDTHS[f]
        j = tl.arange(0, triton.next_power_of_2(WIDTHS[f]))
        x = tl.load(FIELDS[f] + row * width + j, j < width, 0).to(tl.float32)
        y = tl.load(SOURCE + root * TOTAL + offset + j, j < width, 0)
        changed |= tl.max((x != y).to(tl.int32), 0)
        offset += width
    tl.store(FLAGS + row * 2, changed)
    tl.store(FLAGS + row * 2 + 1, invalid.to(tl.int32))


@triton.jit
def _attend(QKV, COUNTS, STARTS, OWNER, PK, PV, PRESENT, OUT,
            P: tl.constexpr, K: tl.constexpr, LAST: tl.constexpr, M: tl.constexpr,
            HEADS: tl.constexpr, D: tl.constexpr, BLOCK_D: tl.constexpr,
            FULL_BOARD: tl.constexpr = False, DYNAMIC_PRESENT=None):
    row = tl.program_id(0)
    tile = tl.program_id(1) * M
    h = tl.program_id(2)
    board = tl.load(COUNTS + row * 5)
    resource = tl.load(COUNTS + row * 5 + 1)
    action = tl.load(COUNTS + row * 5 + 2)
    total = board + resource + action
    nq = action if LAST else total
    if tile < nq:
        start = tl.load(STARTS + row * 2)
        owner = tl.load(OWNER + row).to(tl.int32)
        qi = tile + tl.arange(0, M)
        pos = qi + board + resource if LAST else qi
        j = tl.arange(0, K)
        d = tl.arange(0, BLOCK_D)
        width = HEADS * D
        q = tl.load(QKV + (start + pos)[:, None] * (3 * width) + h * D + d[None, :],
                    (qi < nq)[:, None] & (d < D)[None, :], 0)
        root = (owner * HEADS + h) * P * D
        valid_root = (j < P) & (tl.load(PRESENT + owner * P + j, j < P, 0) != 0)
        t = j - P
        dynamic = (t >= 0) & (t < total)
        root_mask = valid_root[:, None] & (d < D)[None, :]
        dynamic_mask = dynamic[:, None] & (d < D)[None, :]
        cached = tl.load(PK + root + j[:, None] * D + d[None, :], root_mask, 0)
        dynamic_qkv = QKV + (start + t)[:, None] * (3 * width) + h * D + d[None, :]
        live = tl.load(dynamic_qkv + width, dynamic_mask, 0)
        key = tl.where(dynamic[:, None], live, cached)
        score = tl.dot(q, tl.trans(key)) * (D ** -0.5)
        limit = tl.where(pos < board, board, tl.where(pos < board + resource, board + resource, total))
        if FULL_BOARD:
            limit = tl.zeros((M,), tl.int32) + total
            dynamic = dynamic & (tl.load(DYNAMIC_PRESENT + start + t, dynamic, 0) != 0)
        allowed = valid_root[None, :] | (dynamic[None, :] & (t[None, :] < limit[:, None]))
        score = tl.where(allowed, score, -float("inf"))
        p = tl.exp(score - tl.max(score, 1)[:, None])
        cached_v = tl.load(PV + root + j[:, None] * D + d[None, :], root_mask, 0)
        live_v = tl.load(dynamic_qkv + 2 * width, dynamic_mask, 0)
        value = tl.where(dynamic[:, None], live_v, cached_v)
        result = tl.dot(p.to(tl.bfloat16), value) / tl.sum(p, 1)[:, None]
        dest = tl.load(STARTS + row * 2 + 1) if LAST else start
        tl.store(OUT + (dest + qi)[:, None] * width + h * D + d[None, :],
                 result, (qi < nq)[:, None] & (d < D)[None, :])


@triton.jit
def _scatter(SCORES, ACTIONS, SUMMARY, OUT, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = i < tl.load(SUMMARY + 7)
    dst = tl.load(ACTIONS + i * 2 + 1, live, 0)
    tl.store(OUT + dst, tl.load(SCORES + i, live, 0), live)


@triton.jit
def _residual_norm(X, DELTA, ACTIONS, SCALE, BIAS, RES, NORM, N, EPS: tl.constexpr,
                   ADD: tl.constexpr, GATHER: tl.constexpr, BLOCK: tl.constexpr,
                   WIDTH: tl.constexpr, BLOCK_D: tl.constexpr):
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    d = tl.arange(0, BLOCK_D)
    live = (rows < N)[:, None] & (d < WIDTH)[None, :]
    src = tl.load(ACTIONS + rows * 2, rows < N, 0) if GATHER else rows
    x = tl.load(X + src[:, None] * WIDTH + d[None, :], live, 0).to(tl.float32)
    pos = rows[:, None] * WIDTH + d[None, :]
    if ADD:
        delta = tl.load(DELTA + pos, live, 0).to(tl.float32)
        x = (x + delta).to(tl.bfloat16).to(tl.float32)
        tl.store(RES + pos, x, live)
    centered = tl.where(d[None, :] < WIDTH, x - tl.sum(x, 1)[:, None] / WIDTH, 0.)
    inv = tl.rsqrt(tl.sum(centered * centered, 1) / WIDTH + EPS)
    y = centered * inv[:, None] * tl.load(SCALE + d, d < WIDTH, 0)[None, :] + tl.load(BIAS + d, d < WIDTH, 0)[None, :]
    tl.store(NORM + pos, y, live)


def normalized(layer, x, delta=None, actions=None):
    norm = torch.empty_like(x if delta is None else delta)
    residual = x if delta is None else torch.empty_like(norm)
    _residual_norm[(triton.cdiv(len(norm), 16),)](
        x, delta, actions, layer.weight, layer.bias, residual, norm, len(norm), layer.eps,
        delta is not None, actions is not None, 16, x.shape[-1], triton.next_power_of_2(x.shape[-1]))
    return residual, norm


class PackedCombatStudent:
    """Score the current bound buffers. The returned score buffer is borrowed until the next call."""

    def __init__(self, tokenizer, student, cache, obs, owners, *, head_tile=None, reserve_variable_shapes=False):
        self.tokenizer = tokenizer
        self.teacher = tokenizer.teacher
        self.student = student
        self.cache = cache
        self.reserve_variable_shapes = reserve_variable_shapes
        head_dim = student.input.out_features // student.layers[0].heads
        self.head_tile = max(16, triton.next_power_of_2(head_dim)) if head_tile is None else head_tile
        if self.head_tile < max(16, head_dim) or self.head_tile & (self.head_tile - 1):
            raise ValueError("attention head tile must be a power of two covering every channel and at least 16")
        self.fields = tuple(dict.fromkeys((*tokenizer.fields, *cache.fields)))
        if (owners.ndim != 1 or not len(owners) or len(owners) != len(obs["phase"]) or owners.dtype != torch.long
                or owners.device != self.teacher.hp.weight.device):
            raise ValueError("each combat row requires one int64 prefix owner")
        self.owners = owners
        self.obs = {k: obs[k] for k in self.fields}
        self.bound = self.buffers(obs, owners)
        self.device = owners.device
        self.stream = torch.cuda.current_stream(self.device)
        self.validate()
        self.memory = [(k.contiguous(), v.contiguous()) for k, v in cache.memory.layers]
        self.present = cache.memory.present.contiguous()
        self.layout_graph = self.score_graph = None
        self.capacity = None
        self.last_capacity = None
        self.last_sizes = None
        self.ffn_weights = {layer: (layer.ff1.weight.detach().bfloat16().T, layer.ff1.bias.detach().bfloat16(),
                                    layer.ff2.weight.detach().bfloat16(), layer.ff2.bias.detach().bfloat16())
                            for layer in student.layers}
        with torch.cuda.device(self.device), torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            self.build_layout()
            torch.cuda.synchronize(self.device)
            self.layout_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.layout_graph):
                self.build_layout()
            self.layout_graph.replay()
            sizes = self.summary.tolist()
            self.check(sizes)
            if self.tile_fits(sizes):
                self.capture_score(sizes)

    def buffers(self, obs, owners):
        return tuple((x.data_ptr(), x.shape, x.stride(), x.dtype, x.device)
                     for x in (owners, *(obs[k] for k in self.fields)))

    def validate(self):
        if (self.teacher.training or self.student.training or self.student._signature() != self.cache.student_signature
                or self.teacher._signature() != self.tokenizer.signature
                or self.tokenizer.signature != self.cache.teacher_signature):
            raise ValueError("packed search requires the original frozen teacher and student")

    def build_layout(self):
        self.o, self.legal, self.indices, self.counts, maxima = self.tokenizer.layout(self.obs)
        total = self.counts[:, :3].sum(1, dtype=torch.int32)
        actions = self.counts[:, 2].contiguous()
        token_ends = total.cumsum(0, dtype=torch.int32)
        action_ends = actions.cumsum(0, dtype=torch.int32)
        self.starts = torch.stack((token_ends - total, action_ends - actions), 1)
        self.root_ids = self.owners.contiguous()
        fields = tuple(self.obs[k].contiguous() for k in self.cache.fields)
        widths = tuple(x[0].numel() for x in fields)
        flags = total.new_empty((len(self.owners), 2))
        _check_roots[(len(self.owners),)](fields, self.cache.source, self.root_ids, flags, widths,
                                         self.cache.source.shape[1], len(self.present))
        # Board/resource/action/pick widths, invalid combat flag, max row length,
        # flat token/action totals, changed-prefix flag, invalid-owner flag.
        self.summary = torch.cat((maxima, total.amax().view(1), token_ends[-1:], action_ends[-1:], flags.amax(0)))

    @staticmethod
    def check(sizes):
        if sizes[4]:
            raise ValueError("expected live combat observations with native legal actions")
        if sizes[9]:
            raise ValueError("prefix owner out of range")

    def feed_forward(self, layer, norm):
        weight, bias, out_weight, out_bias = self.ffn_weights[layer]
        with torch.autocast("cuda", enabled=False):
            hidden = torch._addmm_activation(bias, norm, weight, use_gelu=False)
            return torch.nn.functional.linear(hidden, out_weight, out_bias)

    def forward(self, capacity=None):
        board, resource, action, pick, max_tokens, tokens, actions = capacity or self.capacity
        x, ids = self.tokenizer.encode(self.o, self.legal, self.indices, self.counts,
                                       (board, resource, action, pick), packed=(self.starts, tokens, actions))
        x = self.student.input(x)
        prefix = self.present.shape[1]
        _, norm = normalized(self.student.layers[0].norm1, x)
        for i, layer in enumerate(self.student.layers):
            last = i == len(self.student.layers) - 1
            qkv = layer.qkv(norm)
            h = x.new_empty((actions if last else tokens, layer.width))
            q_width = action if last else max_tokens
            head_dim = layer.width // layer.heads
            _attend[(len(self.owners), triton.cdiv(q_width, 16), layer.heads)](
                qkv, self.counts, self.starts, self.root_ids, *self.memory[i], self.present, h,
                prefix, max(16, triton.next_power_of_2(prefix + max_tokens)), last, 16,
                layer.heads, head_dim, self.head_tile)
            x, norm = normalized(layer.norm2, x, layer.mix(h), ids if last else None)
            delta = self.feed_forward(layer, norm)
            if last:
                x = x + delta
            else:
                x, norm = normalized(self.student.layers[i + 1].norm1, x, delta)
        scores = self.student.head(x)
        out = scores.new_full(self.legal.shape, -torch.inf)
        _scatter[(triton.cdiv(actions, 128),)](scores, ids, self.summary, out, 128)
        return out

    @staticmethod
    def capacities(sizes):
        return (*sizes[:4], *sizes[5:8])

    def tile_fits(self, sizes):
        # Long rows retain all keys via the ordinary attention implementation.
        return self.present.shape[1] + sizes[5] <= 512

    def capture_score(self, sizes):
        needed = self.capacities(sizes)
        if self.reserve_variable_shapes:
            # Changing playouts can add a single token or action on almost every
            # frame. Give these two flat allocations room to grow between captures.
            needed = (*needed[:-2], *(triton.cdiv(n + n // 8, 512) * 512 for n in needed[-2:]))
        self.capacity = needed if self.capacity is None else tuple(map(max, zip(self.capacity, needed, strict=True)))
        self.capacity = (*self.capacity[:-2], *(triton.cdiv(n, 128) * 128 for n in self.capacity[-2:]))
        if self.score_graph is not None:
            self.score_graph.reset()
        self.score_graph, self.output = self.capture_capacity(self.capacity)

    def capture_capacity(self, capacity):
        with torch.cuda.device(self.device), torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            self.forward(capacity)
            torch.cuda.synchronize(self.device)
            graph = torch.cuda.CUDAGraph()
            with capture_policy_graph(graph):
                output = self.forward(capacity)
            return graph, output


    @torch.no_grad()
    def __call__(self, obs, owners):
        self.last_sizes = None
        self.validate()
        if (self.layout_graph is None or self.stream != torch.cuda.current_stream(self.device)
                or self.bound != self.buffers(obs, owners)):
            return self.ordinary(obs, owners)
        self.layout_graph.replay()
        sizes = self.summary.tolist()
        self.last_sizes = sizes
        self.check(sizes)
        if sizes[8] or not self.tile_fits(sizes):
            return self.ordinary(obs, owners)
        if self.capacity is None or any(n > cap for n, cap in zip(self.capacities(sizes), self.capacity, strict=True)):
            self.capture_score(sizes)
        self.last_capacity = self.capacity
        self.score_graph.replay()
        return self.output

    def ordinary(self, obs, owners):
        # This path materialises the root's K/V per branch, including for a
        # single changed permanent card in an otherwise full scoring frame.
        result = []
        for start in range(0, len(owners), 128):
            subset = slice(start, start + 128)
            part = {k: v[subset] for k, v in obs.items()}
            result.append(self.student.branch_logits(
                self.teacher, self.cache, part, owners[subset], tokenizer=self.tokenizer,
                action_queries_only=True,
            ))
        return result[0] if len(result) == 1 else torch.cat(result)

    def close(self):
        for graph in (self.score_graph, self.layout_graph):
            if graph is not None:
                graph.reset()
        self.score_graph = self.layout_graph = None
        self.last_capacity = self.ffn_weights = None
        self.output = self.o = self.legal = self.indices = self.counts = None
        self.starts = self.root_ids = self.summary = self.owners = self.obs = self.memory = self.present = None
