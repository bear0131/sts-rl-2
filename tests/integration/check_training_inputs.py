"""Compare complete packed policy inputs on live branches before applying any action."""

import argparse
from collections import Counter
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from benchmark_sampling_without_forward import run
from sts2.search.frame_pipeline import FramePipeline
from sts2.search.step_pipeline import StepPipeline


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
    actions, keys, owners = map(cpu, (p.bits[:na], p.keys[:na], w["owners"][:na]))
    if "decision_slots" in w:
        sources, targets = cpu(p.canonical_sources[:na]), cpu(p.canonical_targets[:na])
    else:
        sources, targets = cpu(p.source_rows[:na]), cpu(p.targets[:na])
    legal, selected, remaining = map(
        cpu, (w["legal"][:size], w["selected"][:size], w["remaining"][:size])
    )
    features, symbols, slots, present = (
        cpu(w[key][:nt]) for key in ("features", "symbols", "slots", "present")
    )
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


def main(checkpoint, steps):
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
