"""Time a fixed CP568 CUDA rule batch while omitting selected native transitions.

The mask preserves lane addresses, launch geometry and all surviving actions.
Between timed substeps an untimed oracle supplies the omitted successors, so
each next substep starts on the original trajectory. Only rule time is reported.
"""
import argparse
import hashlib
import json
from pathlib import Path
import statistics

import numpy as np
import torch

if __package__:
    from .check_training_program_gpu import Module, corpus
else:
    from check_training_program_gpu import Module, corpus
from sts2.search.run_device import initialize

# The logical codec writes (sizeof, value) for each scalar. loopCount follows
# both debug flags, the seed, floor and encounter in the battle archive.
LOOP_COUNT_WORD = 2 * 5 + 1


def masks(active, quiet, seed):
    """Choose nested masks within each substep. Controls skip the same number of rows."""
    if active.shape != quiet.shape or np.any(quiet & ~active):
        raise ValueError("simple transitions must belong to the same active rows")
    rng = np.random.default_rng(seed)
    result = {"full": np.zeros_like(active)}
    for depth, (work, simple) in enumerate(zip(active, quiet, strict=True)):
        any_order = rng.permutation(np.flatnonzero(work))
        simple_order = rng.permutation(np.flatnonzero(simple))
        for label, fraction, order, available in (
            *[(f"simple{p}", p, simple_order, len(simple_order)) for p in (25, 50, 75, 100)],
            *[(f"matched{p}", p, any_order, len(simple_order)) for p in (25, 50, 75, 100)],
            *[(f"random{p}", p, any_order, len(any_order)) for p in (25, 50, 75, 90, 100)],
        ):
            selected = result.setdefault(label, np.zeros_like(active))
            selected[depth, order[:available * fraction // 100]] = True
    assert np.array_equal(result["simple100"], quiet)
    assert np.array_equal(result["random100"], active)
    return result


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def work_masks(records, active, seed):
    """Compare identical counts from the shortest, longest and random transitions at each depth."""
    iterations, types = records["iterations"], records["type"]
    if iterations.shape != active.shape or not np.array_equal(iterations > 0, active):
        raise ValueError("the recorded game loops must match the device's actual native transitions")
    rng = np.random.default_rng(seed)
    result = {"full":np.zeros_like(active)}
    for depth, work in enumerate(active):
        shuffled = rng.permutation(np.flatnonzero(work))
        ranked = shuffled[np.argsort(iterations[depth,shuffled], kind="stable")]
        for pct in (1, 10, 25, 50, 90):
            for label, order in (("short",ranked),("long",ranked[::-1]),("random",shuffled)):
                mask = result.setdefault(f"{label}{pct}",np.zeros_like(active))
                mask[depth,order[:len(order) * pct // 100]] = True
    for code,label in ((0,"card"),(1,"potion"),(4,"end_turn")):
        result[label] = active & (types == code)
    return result


def pair_orders(iterations, seed, tile=256):
    """Change the two active lanes in a block while preserving each tile's battles and holes."""
    if tile < 2 or tile % 2 or np.any(iterations < 0):
        raise ValueError("use nonnegative action lengths and aligned pairs per tile")
    depths, rows = iterations.shape
    original = np.tile(np.arange(rows), (depths, 1))
    layouts = {name: original.copy() for name in ("archived", "random", "similar", "mixed")}
    rng = np.random.default_rng(seed)
    for depth, cost in enumerate(iterations):
        for start in range(0, rows, tile):
            positions = np.arange(start, min(start + tile, rows) - 1, 2)
            positions = positions[(cost[positions] > 0) & (cost[positions + 1] > 0)]
            if len(positions) < 2:
                continue
            positions = rng.permutation(positions)
            dest = np.column_stack((positions, positions + 1))
            flip = rng.integers(0, 2, len(dest), dtype=bool)
            dest[flip] = dest[flip, ::-1]
            shuffled = rng.permutation(dest.flatten())
            ranked = shuffled[np.argsort(cost[shuffled], kind="stable")]
            layouts["random"][depth, dest] = shuffled.reshape(-1, 2)
            layouts["similar"][depth, dest] = ranked.reshape(-1, 2)
            layouts["mixed"][depth, dest] = np.column_stack((ranked[:len(dest)], ranked[::-1][:len(dest)]))
    return layouts


def measure_pairs(path, mod, threads, repeats, seed, header, before, src, gold, dst, state, costs):
    """Time one unchanged action per row with the same block occupancy and different partners."""
    if threads != 2:
        raise ValueError("the partner experiment uses the captured two-thread blocks")
    n = len(header)
    orders = pair_orders(costs["iterations"], seed)
    active_header = header.clone()
    observed = torch.empty_like(gold)
    prefix, chosen, status = (torch.empty_like(src) for _ in range(3))
    graphs = []
    for depth in range(4):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            mod.launch("corpus_begin", [state, active_header, prefix, chosen, status], [depth, n], grid=n, threads=threads)
            mod.launch("corpus_complete", [state, status], [n], grid=n, threads=threads)
        graphs.append(graph)

    inputs = {}
    cases = {}
    for name, layout in orders.items():
        workload = np.take_along_axis(costs["iterations"], layout, axis=1)
        pair_work = workload[:, :n // 2 * 2].reshape(4, -1, 2)
        two_live = (pair_work > 0).all(axis=2)
        cases[name] = dict(iterations=int(workload.sum()), active_by_depth=(workload > 0).sum(1).tolist(),
                           paired_transitions=int(two_live.sum() * 2),
                           paired_loop_gap=int(np.abs(pair_work[:,:,0] - pair_work[:,:,1])[two_live].sum()),
                           substep_ms=[])
        inputs[name] = []
        for order in layout:
            idx = torch.as_tensor(order, device=src.device)
            inputs[name].append((header[idx], src[idx], dst[idx]))

    rng = np.random.default_rng(seed + 1)
    for rep in range(repeats + 1):
        for name in rng.permutation(list(inputs)):
            elapsed = []
            for depth, (h, offsets, out_offsets) in enumerate(inputs[name]):
                active_header.copy_(h)
                mod.launch("corpus_restore", [state, h, before, offsets, prefix, status], [n], grid=n, threads=2)
                chosen.zero_()
                for graph in graphs[:depth]:
                    graph.replay()
                start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                start.record()
                graphs[depth].replay()
                end.record()
                for graph in graphs[depth + 1:]:
                    graph.replay()
                mod.launch("corpus_save", [state, h, observed, out_offsets, prefix, chosen], [n], grid=n, threads=2)
                if not torch.equal(observed, gold):
                    raise ValueError(f"changed successor when pairing rows at depth {depth} in {name}")
                elapsed.append(start.elapsed_time(end))
            if rep:
                cases[name]["substep_ms"].append(elapsed)
    for values in cases.values():
        values["median_ms"] = statistics.median(map(sum, values["substep_ms"]))
    print(path.name, {k: round(v["median_ms"], 4) for k,v in cases.items()}, flush=True)
    return dict(archive=path.name, sha256=sha(path), rows=n, threads=threads, tile_rows=256,
                branch_actions=int(header[:,3].long().sum()), successor_words=len(gold), cases=cases)


def measure_placement(path, mod, threads, repeats, seed):
    """Run the same survivors in interleaved or contiguous physical rows."""
    header, (source, src), (gold, dst) = corpus(path)
    n = len(header)
    width = src.new_empty(1)
    mod.launch("corpus_layout", [width], grid=1, threads=1)
    state = torch.empty(n * width.item(), dtype=torch.uint8, device=src.device)
    observed = torch.empty_like(gold)
    prefix, chosen, status = (torch.empty_like(src) for _ in range(3))
    run_header = header.clone()
    repair_header = header.clone()
    order = np.random.default_rng(seed).permutation(n)
    launch = {}
    cases = {}
    for pct in (0, 50, 90, 99):
        skip = np.zeros(n, dtype=bool)
        skip[order[:n * pct // 100]] = True
        for placement in (("original",) if not pct else ("original", "contiguous", "short_grid")):
            indices = np.arange(n) if placement == "original" else np.argsort(skip, kind="stable")
            idx = torch.as_tensor(indices, device=src.device)
            flags = torch.as_tensor(skip[indices], device=src.device)
            aligned = header.index_select(0, idx)
            k = int((~skip).sum()) if placement == "short_grid" else n
            cases[(pct,placement)] = (aligned,src[idx],dst[idx],flags,k)
            if k not in launch:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    for depth in range(4):
                        mod.launch("corpus_begin", [state,run_header,prefix,chosen,status], [depth,k], grid=k,threads=threads)
                        mod.launch("corpus_complete", [state,status], [k], grid=k,threads=threads)
                launch[k] = graph
    repair = torch.cuda.CUDAGraph()
    with torch.cuda.graph(repair):
        for depth in range(4):
            mod.launch("corpus_begin",[state,repair_header,prefix,chosen,status],[depth,n],grid=n,threads=threads)
            mod.launch("corpus_complete",[state,status],[n],grid=n,threads=threads)
    samples = {case:[] for case in cases}
    sequence = list(cases)
    rng = np.random.default_rng(seed+1)
    for rep in range(repeats+1):
        for i in rng.permutation(len(sequence)):
            case = sequence[i]
            h, offsets, out_offsets, flags, grid = cases[case]
            mod.launch("corpus_restore",[state,h,source,offsets,prefix,status],[n],grid=n,threads=2)
            chosen.zero_()
            run_header.copy_(h)
            run_header[:,3].masked_fill_(flags,0)
            repair_header.copy_(h)
            repair_header[:,3].masked_fill_(~flags,0)
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            launch[grid].replay()
            end.record()
            # Fill in missing rows only after timing all four substeps; every
            # surviving row advanced without a barrier to repair omitted work.
            repair.replay()
            mod.launch("corpus_save",[state,h,observed,out_offsets,prefix,chosen],[n],grid=n,threads=2)
            if not torch.equal(observed,gold):
                raise ValueError(f"permuted row lost its archived successor: {case}")
            if rep:
                samples[case].append(start.elapsed_time(end))
    results={}
    for (pct, layout), times in samples.items():
        h, offsets, out_offsets, flags, grid = cases[(pct,layout)]
        results[f"{pct}_{layout}"] = dict(ms=times,median_ms=statistics.median(times),launch_rows=grid,
            skipped_rows=int(flags.sum()),skipped_branch_actions=int(h[flags,3].long().sum()))
    print(path.name,{k:round(v["median_ms"],4) for k,v in results.items()},flush=True)
    return dict(archive=path.name,sha256=sha(path),rows=n,threads=threads,successor_words=len(gold),cases=results)


def loop_counter(state, rows, initial):
    """Locate the native int member using the logical archive's loopCount field."""
    words = state.view(torch.int32).view(rows, -1)
    # The two bools, seed, floor and encounter precede loopCount in the save.
    # Resolve the actual ABI against every restored row rather than assuming padding.
    matches = (words[:, :16] == initial[:, None]).all(dim=0).nonzero().flatten()
    if len(matches) != 1:
        raise ValueError("the native loop counter must have one matching field in the battle header")
    return words[:, matches.item()]


def measure(path, mod, threads, repeats, seed, cost_file=None, native_work=False, pairs=False):
    header, (before, src), (gold, dst) = corpus(path)
    n = len(header)
    width = src.new_empty(1)
    mod.launch("corpus_layout", [width], grid=1, threads=1)
    state = torch.empty(n * int(width.item()), dtype=torch.uint8, device=src.device)
    prefix, status, chosen = (torch.empty_like(src) for _ in range(3))
    observed = torch.empty_like(gold)
    selected_header = header.clone()
    repair_header = header.clone()

    def begin(h, depth):
        mod.launch("corpus_begin", [state, h, prefix, chosen, status], [depth, n], grid=n, threads=threads)

    def complete():
        mod.launch("corpus_complete", [state, status], [n], grid=n, threads=threads)

    def restore():
        mod.launch("corpus_restore", [state, header, before, src, prefix, status], [n], grid=n, threads=2)
        chosen.zero_()

    def verify():
        mod.launch("corpus_save", [state, header, observed, dst, prefix, chosen], [n], grid=n, threads=2)
        if not torch.equal(observed, gold):
            raise ValueError(f"survivors or untimed oracle changed the archived successor in {path.name}")

    # Admission is classified before the experiment. The plain kernel clears
    # status only for a fully settled, side-effect-checked single attack/block.
    active, quiet = [], []
    restore()
    ranked = native_work or cost_file is not None or pairs
    if ranked:
        counter = loop_counter(state, n, before[src.long() + LOOP_COUNT_WORD])
        recorded = np.zeros((4, n), dtype=[("iterations","<i4"),("type","u1")])
        recorded["type"] = 255
    for depth in range(4):
        if ranked:
            previous = counter.clone()
        begin(header, depth)
        entered = status.ne(0)
        mod.launch("corpus_plain", [state, status], [n], grid=n, threads=threads)
        quiet.append((entered & status.eq(0)).cpu().numpy())
        active.append(entered.cpu().numpy())
        complete()
        if ranked:
            recorded["iterations"][depth] = (counter - previous).cpu().numpy()
            present = header[:, 3] > depth
            recorded["type"][depth, present.cpu().numpy()] = ((chosen[present].long() >> 29) & 7).cpu().numpy()
    if ranked and not torch.equal(counter.long(), gold[dst.long() + LOOP_COUNT_WORD]):
        raise ValueError("the final native loop counter differs from the original saved successor")
    verify()
    active, quiet = np.stack(active), np.stack(quiet)
    details = {}
    if not ranked:
        by_variant = masks(active, quiet, seed)
    else:
        costs = recorded
        if cost_file is not None:
            dtype = [("iterations","<i4"),("source","<u2"),("type","u1"),("enemies","u1")]
            native = np.fromfile(cost_file, dtype=dtype).reshape(n,4).T
            for key in ("iterations", "type"):
                if not np.array_equal(native[key], recorded[key]):
                    raise ValueError(f"independent CPU replay disagrees on {key}")
        by_variant = work_masks(costs, active, seed)
        if not np.all(costs["iterations"][quiet] == 4):
            raise ValueError("a plain attack or block must consume four native iterations")
        if pairs:
            return measure_pairs(path, mod, threads, repeats, seed, header, before, src, gold, dst, state, costs)
        details = dict(counter_source="native device member checked against both logical archive boundaries",
            iterations_sha256=hashlib.sha256(costs["iterations"].tobytes()).hexdigest(),
            types_sha256=hashlib.sha256(costs["type"].tobytes()).hexdigest(),
            native_iterations=int(costs["iterations"].sum()),
            iteration_quantiles=np.percentile(costs["iterations"][active],[0,50,90,99,100]).tolist(),
            selected_work={label:dict(iterations=int(costs["iterations"][mask].sum()),
                action_types=np.bincount(costs["type"][mask],minlength=8).tolist())
                for label,mask in by_variant.items()})
    depths = header[:, 3].contiguous()
    graph = []
    repair = []
    for depth in range(4):
        for collection, h in ((graph, selected_header), (repair, repair_header)):
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                begin(h, depth)
                complete()
            collection.append(g)

    measures = {label: [] for label in by_variant}
    variants = list(by_variant)
    order_rng = np.random.default_rng(seed + 1)
    for rep in range(repeats + 1):
        for label in order_rng.permutation(variants):
            skip = torch.from_numpy(by_variant[label]).to(src.device)
            restore()
            events = []
            for depth in range(4):
                selected_header[:, 3].copy_(torch.where(skip[depth], 0, depths))
                repair_header[:, 3].copy_(torch.where(skip[depth], depths, 0))
                start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                start.record()
                graph[depth].replay()
                end.record()
                events.append((start, end))
                # The omitted transitions first execute here, after the end event.
                # Other rows have a zero horizon in this replay.
                repair[depth].replay()
            verify()
            if rep:
                measures[label].append([start.elapsed_time(end) for start, end in events])
        if rep in (1, repeats):
            brief = (("full","short10","long10","random10","end_turn") if ranked else
                     ("full","simple100","matched100","random50","random90","random100"))
            print(path.name, rep, {k:round(statistics.median(map(sum,measures[k])),4)
                  for k in brief}, flush=True)
    return dict(archive=path.name, sha256=sha(path), rows=n, capacity=int(header[0,1]),
        branch_actions=int(depths.long().sum()), native_by_depth=active.sum(1).tolist(),
        simple_by_depth=quiet.sum(1).tolist(), successor_words=len(gold), threads=threads,
        **details,cases={k:dict(skipped_by_depth=mask.sum(1).tolist(), substep_ms=measures[k],
                      median_ms=statistics.median(map(sum,measures[k]))) for k,mask in by_variant.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("frames", type=Path, nargs="+")
    parser.add_argument("--threads", type=int, choices=(2, 8), default=2)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--seed", type=int, default=568)
    parser.add_argument("--placement", action="store_true",
                        help="skip complete rows and compare original slots, contiguous slots and a shorter grid")
    parser.add_argument("--costs-dir",type=Path,help="match the longest, shortest and random rows by the native loop counter")
    parser.add_argument("--native-work",action="store_true",help="measure native action costs on this GPU from its own original frames")
    parser.add_argument("--pairs", action="store_true", help="execute every action and vary only its two-thread block partner")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("at least one measured pass is required")
    initialize()
    names=["corpus_layout", "corpus_restore", "corpus_begin", "corpus_complete", "corpus_plain", "corpus_save"]
    module=Module(args.binary,names)
    if args.placement and (args.costs_dir or args.native_work or args.pairs):
        parser.error("placement and iteration-ranked comparisons are separate experiments")
    method = measure_placement if args.placement else measure
    report=dict(device=torch.cuda.get_device_name(), torch=torch.__version__, cubin_sha256=sha(args.binary),
        method="same_survivors_different_placement" if args.placement else
               "matched_block_partners" if args.pairs else
               "omit_by_native_iterations" if args.costs_dir or args.native_work else "omit_native_actions",
        seed=args.seed, repeats=args.repeats, resources=module.resources, frames=[])
    try:
        for i, path in enumerate(args.frames):
            options = {}
            if args.native_work:
                options["native_work"] = True
            if args.pairs:
                options["pairs"] = True
            if args.costs_dir:
                options["cost_file"] = args.costs_dir/(path.name.removesuffix(".bin.gz")+".costs")
            report["frames"].append(method(path, module, args.threads, args.repeats, args.seed+i,**options))
            tmp=args.output.with_suffix(".tmp")
            tmp.write_text(json.dumps(report),encoding="utf8")
            tmp.replace(args.output)
            torch.cuda.empty_cache()
    finally:
        module.close()
