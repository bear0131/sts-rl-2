"""Send complete entity-policy roots in one host-to-device copy, then run their original native opening."""

import numpy as np
import torch
import triton
import triton.language as tl
from weakref import proxy


def float_words(array):
    return np.ascontiguousarray(array, dtype=np.float32).view(np.uint32)


def packet(rows, relic_width, misc_width, action_cap, budget_cap, dagger):
    """Header, root scalars, four run features, relics, counters, deck, buttons, worlds and snapshot."""
    values = list(rows.values())
    sizes = [(len(r["action_bits"]), len(r["worlds"]), len(r["snapshot"]["words"])) for r in values]
    a, w, s = map(max, zip(*sizes))
    data = 17 + 2 * relic_width + misc_width
    stride = (data + 2 * a + 5 * w + s + 7) // 8 * 8
    words = np.zeros(4 + len(rows) * stride, np.uint64)
    words[:4] = (stride, a, w, 0)
    block = words[4:].reshape(len(rows), stride)
    for j, ((owner, r), (na, nw, ns)) in enumerate(zip(rows.items(), sizes, strict=True)):
        obs = r["observation"]
        if not (
            0 < na <= action_cap
            and 0 < ns <= 8192
            and 0 < r["budget"] <= budget_cap
            and nw == (r["budget"] + na - 1) // na
            and r["worlds"].shape == (nw, 5)
            and r["temperature"] == 1.0
            and r["eligible"]
            and r["snapshot"]["portable"]
            and r["snapshot"]["outcome"] == 0
            and r["snapshot"]["input_state"] in (1, 2)
            and np.array_equal(r["order"], np.arange(na))
        ):
            raise ValueError("invalid native opening input")
        dest = block[j]
        dynamic = np.any(obs["deck_ids"] == dagger)
        dest[1:13] = [
            owner,
            0,
            r["nonce"],
            na,
            ns,
            nw,
            r["budget"],
            r["max_hp"],
            r["depth_limit"],
            r["boss"],
            r["prefix"],
            dynamic,
        ]
        dest[13:17] = float_words(np.concatenate((obs["run_keys"], obs["ascension"])))
        dest[17 : 17 + relic_width] = np.asarray(r["relics"], np.int32).view(np.uint32)
        dest[17 + relic_width : 17 + 2 * relic_width] = float_words(r["relic_counters"])
        dest[17 + 2 * relic_width : data] = float_words(obs["outer_deck_misc"])
        dest[data : data + na] = r["action_bits"]
        dest[data + a : data + a + na] = r["semantic"]
        dest[data + 2 * a : data + 2 * a + 5 * nw] = r["worlds"].reshape(-1)
        dest[data + 2 * a + 5 * w : data + 2 * a + 5 * w + ns] = r["snapshot"]["words"]
    return words, block, max(s, 5 * w, a, relic_width, misc_width, 68)


@triton.jit
def unpack(
    PACKET,
    IDS,
    LENGTHS,
    WORDS,
    NONCE,
    GEN,
    N_ACTION,
    BUDGET,
    BOSS,
    HP,
    DEPTH,
    TEMP,
    STOP,
    DONE,
    DYNAMIC,
    PREFIX,
    RELICS,
    COUNTERS,
    MISC,
    BITS,
    KEYS,
    WORLDS,
    ROOT_IDS,
    R: tl.constexpr,
    M: tl.constexpr,
    A: tl.constexpr,
    B: tl.constexpr,
    T: tl.constexpr,
):
    row = tl.program_id(0)
    block = tl.program_id(1)
    x = block * T + tl.arange(0, T)
    stride = tl.load(PACKET).to(tl.int32)
    max_a = tl.load(PACKET + 1).to(tl.int32)
    max_w = tl.load(PACKET + 2).to(tl.int32)
    p = PACKET + 4 + row * stride
    slot = tl.load(p).to(tl.int32)
    na = tl.load(p + 4).to(tl.int32)
    ns = tl.load(p + 5).to(tl.int32)
    nw = tl.load(p + 6).to(tl.int32)
    if block == 0:
        tl.store(IDS + row, slot)
        tl.store(LENGTHS + row, ns)
        tl.store(ROOT_IDS + slot, tl.load(p + 1).to(tl.int32))
        tl.store(GEN + slot, tl.load(p + 2))
        tl.store(NONCE + slot, tl.load(p + 3))
        tl.store(N_ACTION + slot, na)
        tl.store(BUDGET + slot, tl.load(p + 7).to(tl.int32))
        tl.store(HP + slot, tl.load(p + 8).to(tl.int32))
        tl.store(DEPTH + slot, tl.load(p + 9).to(tl.int32))
        tl.store(BOSS + slot, tl.load(p + 10).to(tl.int32))
        tl.store(PREFIX + slot, tl.load(p + 11).to(tl.int32))
        tl.store(DYNAMIC + slot, tl.load(p + 12).to(tl.int32))
        tl.store(DONE + slot, 0)
        tl.store(TEMP + slot, 1.0)
        tl.store(STOP + slot, 0)
    p += 17
    tl.store(RELICS + slot * R + x, tl.load(p + x, x < R, 0).to(tl.int32), x < R)
    counters = tl.load(p + R + x, x < R, 0).to(tl.uint32).to(tl.float32, bitcast=True)
    tl.store(COUNTERS + slot * R + x, counters, x < R)
    misc = tl.load(p + 2 * R + x, x < M, 0).to(tl.uint32).to(tl.float32, bitcast=True)
    tl.store(MISC + slot * M + x, misc, x < M)
    p += 2 * R + M
    tl.store(BITS + slot * A + x, tl.load(p + x, x < na, 0).to(tl.int32), x < na)
    tl.store(KEYS + slot * A + x, tl.load(p + max_a + x, x < na, 0), x < na)
    tl.store(WORLDS + slot * B * 5 + x, tl.load(p + 2 * max_a + x, x < nw * 5, 0), x < nw * 5)
    tl.store(WORDS + row * 8192 + x, tl.load(p + 2 * max_a + 5 * max_w + x, x < ns, 0), x < ns)


@triton.jit
def contexts(PACKET, ROOT, CHAIN, OWNERS, B: tl.constexpr, T: tl.constexpr):
    row = tl.program_id(0)
    lane = tl.program_id(1) * T + tl.arange(0, T)
    p = PACKET + 4 + row * tl.load(PACKET).to(tl.int32)
    slot = tl.load(p).to(tl.int32)
    field = lane % 68
    value = tl.load(p + 13 + field - 64, field >= 64, 0).to(tl.uint32).to(tl.float32, bitcast=True)
    tl.store(ROOT + slot * 68 + lane, value, lane < 68)
    tl.store(CHAIN + slot * B * 68 + lane, value, lane < B * 68)
    tl.store(OWNERS + slot * B + lane, tl.load(p + 1).to(tl.int32), lane < B)


class RootPacket:
    def __init__(self, pool):
        from sts2.game.encode import _card_id_idx

        self.pool = proxy(pool)
        self.dagger = _card_id_idx("Ritual Dagger")
        self.ids = pool.root_prefix.new_empty(pool.m)
        self.lengths = torch.empty_like(self.ids)
        self.words = pool.root_nonce.new_empty((pool.m, 8192))

    def submit(self, rows):
        p = self.pool
        assert p.flat.prefix_bank is not None and p.deck_consumer and p.flat.consumer != "token-playout"
        if any(
            (
                "mirror" in r
                or r.get("stop_turn")
                or r.get("search_teacher")
                or r["value_target"] != "pre-reward-anchor"
            )
            for r in rows.values()
        ):
            raise ValueError("this experiment expects the original portable, full-horizon CP568 roots")
        r, m = p.root_relics.shape[1], p.root_misc.shape[1]
        words, block, width = packet(rows, r, m, p.action_width, p.budget_cap, self.dagger)
        handles = p.ledger.claim(rows.keys())
        try:
            p.prepare_pages(handles, rows)
        except BaseException:
            for h in handles:
                p.ledger.release(h)
            raise
        for i, h in enumerate(handles):
            block[i, 0] = h.slot
            block[i, 2] = h.generation
            p.bank[h.slot] = rows[h.key]
            p.anchor_projections[h.slot] = None
            if block[i, 12]:
                p.dynamic_context_roots.add(h.slot)
        staged = torch.from_numpy(words.view(np.int64)).cuda(non_blocking=True)
        n = len(handles)
        bank = p.flat.prefix_bank
        ids = self.ids[:n]
        unpack[(n, triton.cdiv(width, 256))](
            staged,
            ids,
            self.lengths,
            self.words,
            p.root_nonce,
            p.root_generation,
            p.action_counts,
            p.budgets,
            p.root_boss,
            p.root_maximum,
            p.root_limits,
            p.temperatures,
            p.root_stop_turn,
            p.root_done,
            p.context_roots,
            p.root_prefix,
            p.root_relics,
            p.root_counters,
            p.root_misc,
            p.ordered_bits,
            p.ordered_semantic,
            p.paired_words,
            bank.root_ids,
            r,
            m,
            p.action_width,
            p.budget_cap,
            256,
        )
        contexts[(n, triton.cdiv(p.budget_cap * 68, 512))](
            staged, p.root_inputs, p.chain_inputs, bank.owners, p.budget_cap, 512
        )
        p.launch(
            "stream_clear", [p.arena, p.constructed, p.alive, ids], [n, p.budget_cap], grid=n * p.budget_cap
        )
        p.launch("stream_load", [p.roots, p.root_constructed, ids, self.words, self.lengths], [n], grid=n)
        if hasattr(p, "relic_cache"):
            p.frame_pipeline.modules.launch(
                "deck_cache_relics",
                [ids, p.flat.input_tables.bindings, p.root_relics, p.root_counters, p.relic_cache],
                [],
                n,
                threads=64,
            )
        p.launch(
            "stream_start",
            [
                p.roots,
                p.arena,
                ids,
                p.job_generation,
                p.root_generation,
                p.root_nonce,
                p.budgets,
                p.action_counts,
                p.ordered_bits,
                p.stats,
                p.constructed,
                p.alive,
                p.world_seeds,
                p.policy_seeds,
                p.initial_bits,
            ],
            [n, p.budget_cap, p.action_width],
            grid=n * p.budget_cap,
        )
        p.launch(
            "stream_begin",
            [
                p.arena,
                ids,
                p.budgets,
                p.initial_bits,
                p.stats,
                p.alive,
                p.outcomes,
                p.values,
                p.root_boss,
                p.root_maximum,
                p.root_limits,
                p.root_done,
                p.ordered_semantic,
                p.action_counts,
                p.root_executed,
            ],
            [n, p.budget_cap, p.action_width],
            grid=n * p.budget_cap,
        )
        return {h.key: h for h in handles}
