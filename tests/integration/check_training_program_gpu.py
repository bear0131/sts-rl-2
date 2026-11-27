"""Compare the isolated CUDA program on real GPU policy actions and full logical states."""
import argparse
import ctypes
import gzip
import json
from pathlib import Path
import struct
import sys
import time

import numpy as np
import torch
from sts2.search.device_buffers import ScoringPool
from sts2.search.run_device import check, initialize, lib, ptr


def peak_rss_kib():
    if sys.platform == "win32":
        try:
            import psutil
        except ImportError:
            return None
        return psutil.Process().memory_info().peak_wset // 1024
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def corpus(path, selected=None):
    headers, starts, ends = [], [], []
    rows = 0
    with gzip.open(path, "rb") as f:
        while raw := f.read(40):
            if selected is not None and rows >= len(selected):
                raise ValueError("card-group map ends before corpus")
            h = struct.unpack("<10I", raw)
            if not (1 <= h[3] <= 4 and 0 < h[8] <= 8192 and 0 < h[9] <= 8192):
                raise ValueError("invalid corpus header")
            for target, length in ((starts, h[8]), (ends, h[9])):
                data = f.read(length * 8)
                if len(data) != length * 8:
                    raise EOFError(path)
                if selected is None or selected[rows]:
                    target.append(np.frombuffer(data, dtype="<i8"))
            if selected is None or selected[rows]:
                headers.append(h)
            rows += 1
    if selected is not None and len(selected) != rows:
        raise ValueError("card-group map does not match corpus length")
    if not headers:
        raise ValueError("empty corpus")
    def pack(rows):
        offsets = np.cumsum([0] + [len(v) for v in rows[:-1]], dtype=np.int32)
        return torch.from_numpy(np.concatenate(rows)).cuda(), torch.from_numpy(offsets).cuda()
    return torch.tensor(headers, dtype=torch.int64).to(device="cuda", dtype=torch.int32), pack(starts), pack(ends)


class Module:
    launch = ScoringPool.launch

    def __init__(self, file, names):
        self.handle, self.funcs = ptr(), {}
        check(lib.cuModuleLoad(ctypes.byref(self.handle), str(file).encode()), str(file))
        self.resources = {}
        for name in names:
            function = ptr()
            check(lib.cuModuleGetFunction(ctypes.byref(function), self.handle, name.encode()), name)
            self.funcs[name] = function
            data = {}
            for label, attribute in (("registers", 4), ("local_bytes", 3)):
                value = ctypes.c_int()
                check(lib.cuFuncGetAttribute(ctypes.byref(value), attribute, function), label)
                data[label] = value.value
            self.resources[name] = data

    def close(self):
        check(lib.cuModuleUnload(self.handle), "unload corpus module")


def bench(binary, data, program, repeats, plain_threads=0, split_labels=None, phase_rounds=0, phase_tiles=False,
          player_sequence=False, independent_forks=False):
    h, (before, ix), (gold, ox) = data
    n = h.shape[0]
    names = ["corpus_layout", "corpus_restore", "corpus_begin", "corpus_complete", "corpus_save"]
    if independent_forks:
        names.append("corpus_clone")
    if program:
        names.append("corpus_advance")
    if plain_threads:
        names.extend(["corpus_plain", "corpus_remaining"])
    phase_names = ["corpus_stage_" + group for group in ("effects", "cards", "enemies", "turns")]
    if phase_tiles:
        names.append("corpus_phase_tile")
    if player_sequence:
        names.append("corpus_player_sequence")
    if phase_rounds:
        names.extend(["corpus_classify", *phase_names])
        lists = torch.empty((2, 4, n), device=h.device, dtype=torch.int32)
        lengths = torch.empty((2, 4), device=h.device, dtype=torch.int32)
    m = Module(binary, names)
    def run(name, arrays, ints=(), count=n, threads=2):
        m.launch(name, arrays, ints, grid=count, threads=threads)
    size = torch.empty(1, dtype=torch.int32, device="cuda")
    run("corpus_layout", [size], count=1, threads=1)
    size = size.item()
    states = torch.empty((n, size), dtype=torch.uint8, device="cuda")
    out = torch.empty_like(gold)
    status, prefix, chosen = (torch.empty(n, dtype=torch.int32, device="cuda") for _ in range(3))
    def restore():
        run("corpus_restore", [states, h, before, ix, prefix, status], [n])

    def verify():
        run("corpus_save", [states, h, out, ox, prefix, chosen], [n])
        if not torch.equal(out, gold):
            index = (out != gold).nonzero()[0].item()
            offsets, order = ox.sort()
            word = torch.tensor(index, device="cuda")
            row = order[torch.searchsorted(offsets, word, right=True) - 1].item()
            raise AssertionError(f"state mismatch at row {row}, word {index - ox[row].item()}")

    phase_counts = []
    def scheduled(counts):
        lengths[0].zero_()
        run("corpus_classify", [states, status, lists[0], lengths[0]], [n], threads=64)
        history = []
        for turn in range(phase_rounds):
            src, dst = turn % 2, (turn + 1) % 2
            if counts is not None:
                history.append(lengths[src].tolist())
            lengths[dst].zero_()
            for name in phase_names:
                run(name, [states, status, lists[src], lengths[src], lists[dst], lengths[dst]], [n], threads=8)
        if counts is not None:
            pending = lengths[dst].sum().item()
            if pending != status.sum().item():
                raise AssertionError("queued branch count differs from live states")
            phase_counts.append(history)

    def launches(stages=None, counts=None):
        for depth in range(4):
            def measure(name, work):
                if stages is None:
                    work()
                else:
                    start, stop = stages[name][depth]
                    start.record()
                    work()
                    stop.record()
            def launch(name, arrays, args, threads=2, items=n):
                measure(name, lambda: run(name, arrays, args, count=items, threads=threads))
            launch("corpus_begin", [states, h, prefix, chosen, status], [depth, n])
            if counts is not None:
                active = status.sum().item()
                if split_labels is not None:
                    before_plain = status.clone()
            if phase_rounds:
                measure("queued_phases", lambda: scheduled(counts))
            if program:
                launch("corpus_advance", [states, status], [n])
            if player_sequence:
                launch("corpus_player_sequence", [states, status], [n])
            if plain_threads:
                launch("corpus_plain", [states, status], [n], plain_threads)
            if phase_tiles:
                launch("corpus_phase_tile", [states, status], [n],
                       threads=128, items=((n + 63) // 64) * 128)
            if counts is not None:
                remaining = status.sum().item()
                counts.append([active, remaining])
                if phase_tiles and remaining:
                    raise AssertionError("phase tile returned a live branch")
                if split_labels is not None:
                    split_labels.append((before_plain + status).cpu().numpy())
            if not phase_tiles:
                launch("corpus_remaining" if plain_threads else "corpus_complete", [states, status], [n])

    if independent_forks:
        restore()
        parents = states
        states = torch.empty_like(parents)
        siblings = torch.empty_like(parents)
        run("corpus_clone", [states, parents], [n])
        run("corpus_clone", [siblings, parents], [n])
        launches()
        verify()

        # Only the first copy advanced. Saving the parent and its sibling
        # must still produce every original word, even after destroying that copy.
        initial = h.clone()
        initial[:, 5], initial[:, 9] = h[:, 4], h[:, 8]
        initial[:, 7] = 0
        original_prefix = h[:, 4].contiguous()
        original_action = torch.zeros_like(chosen)
        observed = torch.empty_like(before)
        for untouched in (parents, siblings):
            run("corpus_save", [untouched, initial, observed, ix, original_prefix, original_action], [n])
            if not torch.equal(observed, before):
                raise AssertionError("a native branch changed its parent or sibling")
        states = parents
        del siblings, observed, untouched
    counts = []
    restore()
    launches(counts=counts)
    verify()
    event = lambda: torch.cuda.Event(enable_timing=True)
    times = []
    start, stop = event(), event()
    for _ in range(repeats):
        restore()
        start.record()
        launches()
        stop.record()
        verify()
        times.append(start.elapsed_time(stop))

    # Production replays a CUDA Graph. Keep Python launch gaps out of this
    # comparison, including in the separate graph with per-kernel events.
    def graph_measure(per_stage):
        stages = None
        if per_stage:
            phases = ["corpus_begin"] + (["queued_phases"] if phase_rounds else [])
            if phase_tiles:
                phases.append("corpus_phase_tile")
            elif player_sequence:
                phases.extend(["corpus_player_sequence", "corpus_complete"])
            elif plain_threads:
                phases.extend(["corpus_plain", "corpus_remaining"])
            else:
                phases += (["corpus_advance"] if program else []) + ["corpus_complete"]
            stages = {name: [(torch.cuda.Event(enable_timing=True, external=True),
                              torch.cuda.Event(enable_timing=True, external=True)) for _ in range(4)]
                      for name in phases}
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            launches(stages=stages)
        totals, parts = [], []
        for i in range(repeats + 1):
            restore()
            start.record()
            graph.replay()
            stop.record()
            verify()
            if i:
                totals.append(start.elapsed_time(stop))
                if stages:
                    parts.append({name: [a.elapsed_time(b) for a, b in markers]
                                  for name, markers in stages.items()})
        return {"total_ms": totals, "kernel_ms": parts}

    baseline = graph_measure(False)
    detailed = graph_measure(True)
    result = dict(rows=n, words=out.numel(), layout=size, resources=m.resources,
                  active_and_remaining=counts, plain_threads=plain_threads, elapsed_ms=times, graph=baseline,
                  graph_with_events=detailed, device=torch.cuda.get_device_name(), torch=torch.__version__,
                  allocated=torch.cuda.memory_allocated(), reserved=torch.cuda.memory_reserved(),
                  peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved(),
                  device_free_total=list(torch.cuda.mem_get_info()),
                  cpu_process_seconds=time.process_time(), rss_peak_kib=peak_rss_kib())
    if phase_tiles:
        result["phase_tile_width"] = 64
    if player_sequence:
        result["player_sequence"] = True
    if independent_forks:
        result["forks"] = dict(parents=n, children=2*n, changed=n, unchanged_words=2*before.numel())
    if phase_rounds:
        result.update(phase_rounds=phase_rounds, phase_counts=phase_counts)
    m.close()
    return result


def compare_schedules(binary, data, repeats):
    # Discover which decision depth in each row is prefix-only (0), ordinary
    # (1), or requires general rules (2). Discovery is outside every timing.
    labels = []
    bench(binary, data, False, 1, plain_threads=2, split_labels=labels)
    stages = np.stack(labels, axis=1)
    h, (before, ix), (gold, ox) = data
    header = h.cpu().numpy()
    identity = np.arange(len(header))
    groups = np.split(identity, np.flatnonzero(np.any(header[1:, :2] != header[:-1, :2], axis=1)) + 1)
    ordered, interleaved = [], []
    for group in groups:
        # The first decision has priority; ties retain the original branch order.
        at = group[np.lexsort(tuple(stages[group, j] for j in range(3, -1, -1)))]
        ordered.extend(at)
        half = (len(at) + 1) // 2
        mixed = np.empty_like(at)
        mixed[::2], mixed[1::2] = at[:half], at[half:][::-1]
        interleaved.extend(mixed)
    permutations = dict(native=identity, grouped=np.asarray(ordered), interleaved=np.asarray(interleaved))
    results = {}
    for name, order in permutations.items():
        if not np.array_equal(header[order, :2], header[:, :2]) or not np.array_equal(np.sort(order), identity):
            raise AssertionError("scheduler probe changed frame membership")
        times = stages[order]
        pairs = len(times) // 2
        distinct = np.count_nonzero(times[:2*pairs:2] != times[1:2*pairs:2], axis=0)
        nonempty = np.count_nonzero((times[:2*pairs:2] > 0) | (times[1:2*pairs:2] > 0), axis=0)
        results[name] = dict(different_pairs=distinct.tolist(), active_pairs=nonempty.tolist(), reports=[])
    for name in ("native", "grouped", "interleaved", "interleaved", "grouped", "native"):
        perm = torch.as_tensor(permutations[name], device=h.device)
        measured = bench(binary, (h[perm], (before, ix[perm]), (gold, ox[perm])), False, repeats)
        results[name]["reports"].append(dict(graph=measured["graph"], kernel=measured["graph_with_events"]))
    return dict(rows=len(h), frames=len(groups), schedules=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--program", action="store_true")
    parser.add_argument("--independent-forks", action="store_true", help="advance one of two copies and verify both the sibling and the parent")
    parser.add_argument("--pair-sensitivity", action="store_true",
                        help="compare the same branches paired by identical or different rule paths")
    parser.add_argument("--plain-threads", type=int, choices=(2, 8, 32, 64),
                        help="launch ordinary decisions separately from the complete rule kernel")
    parser.add_argument("--repeats", type=int, default=7)
    phase_options = parser.add_mutually_exclusive_group()
    phase_options.add_argument("--player-sequence", action="store_true",
                               help="settle player actions to the next decision or a single hand-off")
    phase_options.add_argument("--phase-tiles", action="store_true",
                               help="run each tile of 64 branches to completion in one GPU block")
    phase_options.add_argument("--phase-rounds", type=int, choices=range(1, 17),
                        help="group branches by live rule phase before finishing any remaining tails")
    parser.add_argument("--card-groups", type=Path, help="frame map from check_training_program.py")
    parser.add_argument("--versus", type=Path, help="compare a previous complete engine in each group")
    a = parser.parse_args()
    if not 1 <= a.repeats <= 100:
        parser.error("--repeats must be 1..100")
    if bool(a.versus) != bool(a.card_groups) or (a.card_groups and a.program):
        parser.error("paired groups require --card-groups, --versus and complete rule binaries")
    if a.plain_threads and (a.program or a.card_groups):
        parser.error("a separate ordinary-decision launch requires the complete unfiltered corpus")
    if (a.phase_rounds or a.phase_tiles or a.player_sequence) and (a.program or a.card_groups or a.plain_threads or a.pair_sensitivity):
        parser.error("phase scheduling needs a complete unfiltered flat corpus binary")
    initialize()
    if a.pair_sensitivity:
        if a.card_groups or a.plain_threads or a.program:
            parser.error("pair-sensitivity needs an unfiltered plain-decision binary")
        print(json.dumps(compare_schedules(a.binary, corpus(a.corpus), a.repeats)), flush=True)
    elif a.card_groups:
        flags = np.fromfile(a.card_groups, np.uint8)
        if not len(flags) or np.any(flags > 3):
            raise ValueError("invalid card-group map")
        for group, label in enumerate(("no_card", "direct_cards", "ordered_cards", "mixed_cards")):
            selected = flags == group
            if not selected.any():
                continue
            data = corpus(a.corpus, selected)
            reports = {}
            for name, path in (("previous", a.versus), ("direct", a.binary)):
                reports[name] = bench(path, data, False, a.repeats)
            print(json.dumps({"group": label, **reports}), flush=True)
    else:
        result = bench(a.binary, corpus(a.corpus), a.program, a.repeats, a.plain_threads or 0,
                       phase_rounds=a.phase_rounds or 0, phase_tiles=a.phase_tiles, player_sequence=a.player_sequence,
                       independent_forks=a.independent_forks)
        print(json.dumps(result), flush=True)
