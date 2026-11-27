"""Compare complete packed policy inputs on live branches before applying any action."""

import argparse
from collections import Counter
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch
import triton
import triton.language as tl

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))


def action_fields(buttons, prefixes):
    """Expand scalar public buttons into the columns returned by the reference codec."""
    keys = np.full((len(buttons), 10), -1, dtype=np.int32)
    sources = np.full_like(keys, -1)
    targets = np.full(len(buttons), -1, dtype=np.int32)
    keys[:, 0] = buttons
    pending = ((prefixes >> 10) & 15) != 0
    play = ~pending & (buttons >= 1) & (buttons <= 90)
    group, target = np.divmod(buttons[play] - 1, 6)
    sources[play, 0] = np.where(group < 10, 1 + group, 16 + group - 10)
    targets[play] = np.where(target < 5, 11 + target, -1)
    pile = ~pending & (buttons >= 91) & (buttons < 187)
    hand = ~pending & (buttons >= 187) & (buttons < 197)
    sources[pile, 0] = 25 + buttons[pile] - 91
    sources[hand, 0] = 1 + buttons[hand] - 187
    sources[pending, 0] = 10 + buttons[pending]
    return keys, sources, targets


def rows(frame, size):
    p, w, m = frame.pool, frame.buffers, frame.model.buffers

    def cpu(t):
        return t.detach().cpu().numpy()

    meta = cpu(p.meta[:size])
    starts, lengths = cpu(m["starts"][:size]), cpu(m["lens"][:size])
    summary = cpu(w["summary"])
    if summary[2]:
        raise RuntimeError(f"Input comparison exceeded frame capacity: {summary}")
    na, nt, nq, nb, nc = map(int, summary[[0, 5, 6, 7, 8]])
    actions, owners = map(cpu, (p.bits[:na], w["owners"][:na]))
    direct = "decision_slots" in w
    keys = None
    if direct and "branch_buttons" in w:
        prefixes = cpu(p.selection_prefix[w["live"][:size].long()])
        keys, sources, targets = action_fields(cpu(w["branch_buttons"][:na]), prefixes[owners])
    elif direct:
        sources, targets = cpu(p.canonical_sources[:na]), cpu(p.canonical_targets[:na])
    else:
        sources, targets = cpu(p.source_rows[:na]), cpu(p.targets[:na])
    if keys is None:
        keys = cpu(p.keys[:na])
    selected, remaining = cpu(w["selected"][:size]), cpu(w["remaining"][:size])
    if direct and "branch_legal" in w:
        words = cpu(w["branch_legal"][w["live"][:size].long()]).view(np.uint32)
        ids = np.arange(198)
        legal = (words[:, ids // 32] >> (ids % 32)) & 1
    else:
        legal = cpu(w["legal"][:size])
    symbols, slots, present = (cpu(w[key][:nt]) for key in ("symbols", "slots", "present"))
    if direct and "branch_inputs" in w:
        # The encoded model loads 64 FP32 channels from these word offsets.
        memory = w["branch_inputs"].view(torch.float32).reshape(-1)
        offsets = w["symbols"][:nt]
        indices = offsets.clamp_min(0)[:, None] + torch.arange(64, device=memory.device)
        features = np.zeros((nt, 128), dtype=np.float32)
        encoded = memory[indices]
        if frame.modules.branch_frame_selections:
            encoded = torch.where(offsets[:, None] < 0, w["features"][:nt, :64], encoded)
        features[:, :64] = cpu(encoded)
        symbols = np.zeros_like(symbols)
    else:
        features = cpu(w["features"][:nt])
    query_map, queries = cpu(p.query_map[:size]), cpu(w["queries"][:nq])
    blocks1, blocks2 = cpu(w["blocks1"][:nb]), cpu(w["blocks2"][:nc])
    out = []
    for i, ((n, entities, start, mode), (t, q, b, c), (tn, qn, bn, cn)) in enumerate(
        zip(meta, starts, lengths)
    ):
        ix = slice(start, start + n)
        row = dict(
            sources=sources[ix],
            targets=targets[ix],
            bits=actions[ix],
            keys=keys[ix],
            owners=owners[ix],
            legal=legal[i],
            meta=np.asarray([n, entities, mode]),
            lengths=lengths[i],
        )
        if tn:
            ts = slice(t, t + tn)
            row.update(
                selected=selected[i],
                remaining=remaining[i],
                query_map=query_map[i],
                features=features[ts].view(np.uint32),
                symbols=symbols[ts],
                slots=slots[ts],
                present=present[ts],
                queries=queries[q : q + qn] - t,
                blocks1=blocks1[b : b + bn],
                blocks2=blocks2[c : c + cn],
            )
        out.append(row)
    return out


def check_token_plan(modules):
    # Cross word boundaries and use the last selection slot. The forced row is
    # included only for value-only inference. Allocation order across warps may vary.
    visible = [{0, 7, 32, 65, 120}, {0, 22}, {0, 33, 97}]
    requested = [{0, 7, 31, 65, 90}, {0}, {0, 60, 120}]
    buttons = [{0, 31, 197}, {13}, {26, 91}]
    device = torch.device("cuda")

    def tensor(values, dtype=torch.int32):
        return torch.as_tensor(values, dtype=dtype, device=device)

    def buffer(shape, dtype=torch.int32):
        return torch.full(shape, -1, dtype=dtype, device=device)

    def words(bits, width):
        return [sum(1 << (i % 32) for i in bits if i // 32 == w) for w in range(width)]

    masks = tensor([words(v, 4) + words(q, 4) for v, q in zip(visible, requested)],
                   torch.int64).int()
    rows = len(buttons)
    for value_only in (False, True):
        included = [value_only or len(b) > 1 for b in buttons]
        sizes = [len(v | q) if valid else 0 for v, q, valid in zip(visible, requested, included)]
        nt = sum(sizes)
        nq = sum(len(q) for q, valid in zip(requested, included) if valid)
        active = sum(included)
        offsets, n = [], 0
        for b in buttons:
            offsets.append(n)
            n += len(b)
        meta = tensor([[len(b), size, off, 0] for b, size, off in zip(buttons, sizes, offsets)])

        def plan(limits):
            legal = buffer((rows, 198))
            legal[:, :7] = tensor([words(b, 7) for b in buttons], torch.int64).int()
            allocator, totals = tensor([0] * 5), tensor([0] * 5)
            jobs = buffer((nt, 2))
            symbols, slots = buffer((nt,), torch.int64), buffer((nt,), torch.int64)
            present = torch.zeros(nt, dtype=torch.bool, device=device)
            queries = buffer((nq,), torch.int64)
            blocks = [buffer((active, 2)) for _ in range(2)]
            owners, scores = buffer((n,)), buffer((n,), torch.float32)
            starts, lengths = [buffer((rows, 4), torch.int64) for _ in range(2)]
            qmap = buffer((rows, 161))
            modules.launch("training_plan_inputs", [
                meta, allocator, legal, tensor([rows]), tensor([int(value_only)]), masks,
                jobs, symbols, slots, present, queries, *blocks, owners, starts,
                lengths, qmap, scores, totals], limits, 1, threads=128)
            return (allocator.tolist()[2], totals.tolist(), jobs.tolist(), starts.tolist(),
                    lengths.tolist(), queries.tolist(), qmap.tolist(), legal.tolist(),
                    owners.tolist(), present.tolist(), slots.tolist())

        limits = [nt, nq, active, active]
        flag, totals, jobs, starts, lengths, queries, qmap, legal, owners, present, slots = plan(limits)
        assert flag == 0 and totals == [*limits, active]
        for row, (v, q, b) in enumerate(zip(visible, requested, buttons)):
            assert {i for i, ok in enumerate(legal[row]) if ok} == b
            assert owners[offsets[row]:offsets[row] + len(b)] == [row] * len(b)
            if not included[row]:
                assert starts[row] == lengths[row] == [0] * 4
                continue
            ts, qs = starts[row][:2]
            ordered = sorted(v | q)
            assert lengths[row] == [len(ordered), len(q), 1, 1]
            assert jobs[ts:ts + len(ordered)] == [[row, j] for j in ordered]
            assert present[ts:ts + len(ordered)] == [j in v for j in ordered]
            assert slots[ts:ts + len(ordered)] == [min(33, j) for j in ordered]
            assert queries[qs:qs + len(q)] == [ts + ordered.index(j) for j in sorted(q)]
            assert qmap[row] == [sorted(q).index(j) if j in q else -1 for j in range(161)]
        for k in range(4):
            too_small = limits.copy()
            too_small[k] -= 1
            assert plan(too_small)[0] == (4 << k)


def compare(frame, size, value_only, stats):
    from sts2.search.frame_pipeline import FramePipeline

    p, w = frame.pool, frame.buffers
    p.value_mode.fill_(value_only)
    with patch.object(frame.model, "execute", lambda **kwargs: None):
        FramePipeline.execute(frame, row_limit=size)
        direct = rows(frame, size)
        slots = w.pop("decision_slots")
        try:
            FramePipeline.execute(frame, row_limit=size)
            oracle = rows(frame, size)
        finally:
            w["decision_slots"] = slots
    for i, (actual, expected) in enumerate(zip(direct, oracle, strict=True)):
        for field in expected:
            np.testing.assert_array_equal(
                actual[field],
                expected[field],
                err_msg=f"branch row {i}, value_only={value_only}, field={field}",
            )
        stats["decisions"] += 1
        stats["value_only"] += value_only
        stats["forced"] += len(actual["bits"]) == 1
        if "features" in actual:
            stats["float_channels"] += actual["features"].size
            stats["selection_rows"] += bool(
                actual["remaining"] or actual["selected"].any()
            )


@triton.jit
def _read_normal_turns(addresses, lanes, out, n: tl.constexpr, native_bytes: tl.constexpr):
    row = tl.arange(0, triton.next_power_of_2(n))
    lane = tl.load(lanes + row, row < n, 0)
    address = tl.load(addresses + lane, row < n, 0)
    fields = (address + native_bytes).to(tl.pointer_type(tl.int32))
    for col in tl.static_range(4):
        tl.store(out + row * 4 + col, tl.load(fields + col, row < n, 0), row < n)


def check_normal_turns(frame, size, stats, *, alternative_prefixes=False):
    """Read the published record and compare both public target conventions on its native state."""
    p, w = frame.pool, frame.buffers
    records = w["dispatch"].new_empty((size, 4))
    _read_normal_turns[(1,)](p.arena, w["live"], records, size, p.layout)
    prefixes = p.selection_prefix[w["live"][:size].long()].tolist()
    counts = p.meta[:size, 0].tolist()
    ready, targets = [], []
    for i, ((masks, enemies, visible, levels), prefix, count) in enumerate(zip(records.tolist(), prefixes, counts, strict=True)):
        if not levels:
            stats["full_codec"] += 1
            continue
        playable, targeted = masks & 32767, masks >> 16
        assert levels > 0 and visible & 1 and not (visible >> 25)
        assert not (targeted & ~playable) and not (enemies & ~31)
        pending = ((prefix >> 10) & 15) - 1
        if pending >= 0:
            assert targeted & (1 << pending)
            expected = enemies.bit_count()
            stats["pending_target"] += 1
        elif prefix & 32768:
            expected = 1 + playable.bit_count()
            stats["split_source"] += 1
        else:
            expected = 1 + (playable & ~targeted).bit_count() + targeted.bit_count() * enemies.bit_count()
            stats["joint"] += 1
        assert count == expected, (prefix, masks, count, expected)
        stats["ready"] += 1
        stats["published_choices"] += count
        stats["potion_sources"] += (playable >> 10).bit_count()
        ready.append(i)
        if targeted:
            # Include potions and high hand slots when available.
            targets.append((i, targeted.bit_length() - 1))
    if not alternative_prefixes or not ready:
        return
    live = w["live"][:size].clone()
    worlds = w["worlds"][:size].clone()
    saved = p.selection_prefix[live.long()].clone()
    # Refuse an undersized action buffer before writing a button. Then the
    # ordinary invocation below must succeed on exactly these same branches.
    n_ready = len(ready)
    rows_ready = live[ready]
    allocator = torch.zeros_like(p.allocator)
    meta = p.meta.new_full((n_ready, 4), -1)
    bits = p.bits.new_full((1,), 123456)
    buttons = w["branch_buttons"].new_full((1,), 654321)
    frame.modules.launch("branch_turn_decision", [
        p.arena, rows_ready, p.selection_prefix, p.flat.input_tables.bindings, bits, buttons,
        p.canonical_sources, p.canonical_targets, meta, allocator, w["raw"], w["cat"], w["legal"],
        w["selected"], w["remaining"], w["dispatch"].new_tensor([n_ready]), p.value_mode,
        w["decision_slots"],
    ], [0], triton.cdiv(n_ready, 32))
    expected = [counts[i] for i in ready]
    assert allocator.tolist() == [sum(expected), 0, 1, 0, max(expected)]
    assert meta[:, 0].tolist() == expected and not meta[:, 3].any().item()
    assert bits.item() == 123456 and buttons.item() == 654321
    stats["capacity_rejections"] += n_ready
    try:
        for selected, values in ((ready, [0] * len(ready)),
                                 ([i for i, _ in targets], [32768 | ((g + 1) << 10) for _, g in targets])):
            n = len(selected)
            if not n:
                continue
            w["live"][:n] = live[selected]
            w["worlds"][:n] = worlds[selected]
            p.selection_prefix[live[selected].long()] = saved.new_tensor(values)
            w["dispatch"].fill_(n)
            compare(frame, n, 0, stats)
            stats["alternative_joint" if values[0] == 0 else "alternative_pending"] += n
    finally:
        p.selection_prefix[live.long()] = saved
        w["dispatch"].fill_(size)
        w["live"][:size].copy_(live)
        w["worlds"][:size].copy_(worlds)


def main(checkpoint, steps):
    from benchmark_sampling_without_forward import run
    from sts2.search.step_pipeline import StepPipeline

    old = StepPipeline.ensure_step_graph
    stats = Counter()

    def check(frame):
        old(frame)
        p, w = frame.pool, frame.buffers
        if stats["batches"] >= 96 or not p.active_count:
            return
        if stats["batches"] == 0 and "training_plan_inputs" in frame.modules.functions:
            check_token_plan(frame.modules)
            stats["token_plan_cases"] = 10
        size = min(32, p.active_count, frame.F)
        indices = torch.linspace(
            0, p.active_count - 1, size, device=p.live.device
        ).long()
        old_count, old_mode = w["dispatch"].clone(), p.value_mode.clone()
        old_live, old_worlds = w["live"][:size].clone(), w["worlds"][:size].clone()
        try:
            w["dispatch"].fill_(size)
            w["live"][:size] = p.live[indices]
            w["worlds"][:size] = p.logical_ids[indices]
            compare(frame, size, 0, stats)
            if frame.uses_normal_turns():
                check_normal_turns(frame, size, stats, alternative_prefixes=stats["batches"] < 8)
            compare(frame, size, 1, stats)
            stats["batches"] += 1
        finally:
            w["dispatch"].copy_(old_count)
            p.value_mode.copy_(old_mode)
            w["live"][:size].copy_(old_live)
            w["worlds"][:size].copy_(old_worlds)

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    data = torch.load(checkpoint, map_location="cpu", weights_only=False)
    with patch.object(StepPipeline, "ensure_step_graph", check):
        run(data, steps, "normal", [], [], 4, False)
    if not stats["float_channels"] or not stats["forced"]:
        raise AssertionError(stats)
    print(dict(stats))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--steps", type=int, default=16)
    args = parser.parse_args()
    main(args.checkpoint, args.steps)
