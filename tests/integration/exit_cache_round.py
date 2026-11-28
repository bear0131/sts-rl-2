"""Run the native exit queue with an archived sampler and its frozen teacher."""

import ctypes as ct
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch

import torch
import benchmark_sampling_without_forward as bench
from sts2.search.token_leaf import CachedTokenExits, ExitValues
from sts2.search.token_search import TokenSearch
from exit_cache_reference import finish_witness, outputs, witness


class Native:
    def __init__(self, path, owners, width, limit=1024, budget=128 << 20):
        self.lib = ct.CDLL(str(path))
        p, i = ct.c_void_p, ct.c_int
        self.lib.stsExitCreate.argtypes = [ct.POINTER(p), i, i, i, ct.c_uint64, p]
        self.lib.stsExitBegin.argtypes = [p, p, p, i, p]
        self.lib.stsExitReceiveOnStream.argtypes = [p, p, p, p, i, p]
        self.lib.stsExitSeal.argtypes = [p]
        self.lib.stsExitGather.argtypes = [p, p]
        self.lib.stsExitFinish.argtypes = [p, p]
        self.lib.stsExitAbandon.argtypes = self.lib.stsExitDestroy.argtypes = [p]
        self.handle = p()
        self.check(
            self.lib.stsExitCreate(
                ct.byref(self.handle),
                owners,
                limit,
                width,
                budget,
                torch.cuda.current_stream().cuda_stream,
            )
        )
        self.counts = torch.empty(3, device="cuda", dtype=torch.int32)
        self.packet_count = torch.empty((), device="cuda", dtype=torch.int32)
        self.width = width

    @staticmethod
    def check(err):
        if err:
            raise RuntimeError(f"native exit cache CUDA error {err}")

    def begin(self, scopes, values):
        self.scopes = scopes
        self.check(
            self.lib.stsExitBegin(
                self.handle,
                scopes.data_ptr(),
                values.data_ptr(),
                len(scopes),
                self.counts.data_ptr(),
            )
        )

    def receive(self, features, leaf_ids):
        self.packet_count.fill_(len(features))
        self.check(
            self.lib.stsExitReceiveOnStream(
                self.handle,
                features.data_ptr(),
                leaf_ids.data_ptr(),
                self.packet_count.data_ptr(),
                len(features),
                torch.cuda.current_stream().cuda_stream,
            )
        )

    def seal(self):
        self.check(self.lib.stsExitSeal(self.handle))
        distinct, misses, invalid = self.counts.tolist()
        assert not invalid, "exit owner or budget exceeded its declared range"
        features = torch.empty((misses, self.width), device="cuda", dtype=torch.float32)
        if misses:
            self.check(self.lib.stsExitGather(self.handle, features.data_ptr()))
        return distinct, features

    def finish(self, scores):
        self.check(self.lib.stsExitFinish(self.handle, scores.data_ptr()))

    def close(self):
        self.check(self.lib.stsExitDestroy(self.handle))


def edge_cases(path):
    # A 2-entry cache, a forced eviction of a hit, and more misses than capacity.
    native = Native(path, 2, 3, limit=8, budget=2 * (524 + 8))
    scopes = torch.tensor([12, 31], device="cuda", dtype=torch.long)

    def batch(rows, expected, scores, result, *, abandon=False):
        f = torch.tensor(rows, device="cuda", dtype=torch.float32).reshape(-1, 3)
        ids = torch.arange(len(f) - 1, -1, -1, device="cuda", dtype=torch.int64)
        values = torch.full((len(f),), -99.0, device="cuda")
        native.begin(scopes, values)
        # Hold the second owner back, then inspect hits of the first owner before
        # handing the cache any pointers for the second.
        packets = []
        for owner in (1, 0):
            mask = f[:, 0] == owner
            x, y = f[mask], ids[mask]
            packets.append((x, y))
            native.receive(x, y)
            if owner == 1 and rows and rows[0] == [1, 0.0, 3] and scores == [8]:
                assert values[y].tolist() == [7]
        _, missing = native.seal()
        assert torch.equal(missing.view(torch.int32), f[expected].view(torch.int32)), (
            missing,
            expected,
        )
        before = values[ids].tolist()
        assert all(v == -99 or v == r for v, r in zip(before, result, strict=True))
        if abandon:
            native.check(native.lib.stsExitAbandon(native.handle))
            return
        t = torch.tensor(scores, device="cuda", dtype=torch.float32)
        native.finish(t)
        assert values[ids].tolist() == result
        return before

    try:
        batch([], [], [], [])
        batch([[1, 0.0, 3], [0, -0.0, 3], [0, 0.0, 3]], [1, 0], [5, 7], [7, 5, 5])
        assert batch([[0, -0.0, 3], [1, 0.0, 3]], [], [], [5, 7]) == [5, 7]
        batch([[0, 0.0, 3]], [0], [21], [21], abandon=True)
        assert batch([[1, 0.0, 3], [0, 0.0, 3]], [1], [8], [7, 8]) == [7, -99]
        batch(
            [[0, -0.0, 3], [0, 5.0, 4], [0, 1.0, 5]],
            [0, 2, 1],
            [11, 12, 13],
            [11, 13, 12],
        )
        batch([[0, 5.0, 4], [0, -0.0, 3], [0, 1.0, 5]], [1], [14], [13, 14, 12])
    finally:
        native.close()


def run(cp, gold, mode, variant, chunks, labels, library, reference):
    state = None
    identity = None
    leaves = []
    stream = torch.cuda.Stream()
    packets = 0
    early_packets = 0
    hits = torch.zeros(2, dtype=torch.long, device="cuda")

    def add(exits, lanes, owners, observation):
        nonlocal state, identity, packets, early_packets
        ExitValues.add(exits, lanes, owners, observation)
        features = exits.features.pop()
        assert exits.rows.pop() is lanes
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            if state is None:
                state = Native(library, len(cp["games"]), features.shape[1])
                identity = exits.cache
            assert identity is exits.cache and state.width == features.shape[1]
            if not getattr(exits, "native_started", False):
                state.begin(
                    torch.as_tensor(exits.scopes, device=features.device),
                    exits.native_values,
                )
                exits.native_started = True
            assert lanes.dtype == torch.int64 and lanes.is_contiguous()
            state.receive(features, lanes)
            if variant == "audit":
                early = bool(exits.native_running)
                early_packets += early
                hits[int(early)].add_(exits.native_values[lanes].isfinite().sum())
            features.record_stream(stream)
            lanes.record_stream(stream)
            packets += 1

    original_complete = TokenSearch.complete_values

    def bind(search, handles):
        search.exits.native_values = search.values
        search.exits.native_running = search.pool.active_count
        return original_complete(search, handles)

    def receive(exits, values):
        if not getattr(exits, "native_started", False):
            return 0
        assert exits.native_values is values
        with torch.cuda.stream(stream):
            distinct, missing = state.seal()
        # Run the archived teacher on its original stream, preserving backend and
        # graph choices. Native outputs stay on device across both stream events.
        teacher_stream = torch.cuda.current_stream()
        teacher_stream.wait_stream(stream)
        scores = (
            ExitValues.score_features(exits, missing)
            if len(missing)
            else missing.new_empty(0)
        )
        stream.wait_stream(teacher_stream)
        with torch.cuda.stream(stream):
            state.finish(scores)
        scores.record_stream(stream)
        missing.record_stream(teacher_stream)
        teacher_stream.wait_stream(stream)
        return distinct

    try:
        with ExitStack() as stack:
            if variant == "audit":
                misses = stack.enter_context(witness())

                def checked(exits, values):
                    return finish_witness(receive, values, leaves, exits)

                stack.enter_context(patch.object(CachedTokenExits, "finish", checked))
            elif variant == "device":
                stack.enter_context(patch.object(CachedTokenExits, "finish", receive))
            if variant != "original":
                stack.enter_context(patch.object(CachedTokenExits, "add", add))
                stack.enter_context(patch.object(TokenSearch, "complete_values", bind))
            result = bench.run(cp, 768, mode, chunks, labels, 4, False)
        actual = outputs(result)
        assert actual == gold, [k for k in gold if gold[k] != actual[k]]
        if variant == "audit":
            for key, observed in [("misses", misses), ("leaves", leaves)]:
                expected = reference[key]
                assert observed == expected, (
                    key,
                    len(observed),
                    len(expected),
                    next(
                        (
                            (i, a, b)
                            for i, (a, b) in enumerate(zip(observed, expected))
                            if a != b
                        ),
                        None,
                    ),
                )
        assert variant == "original" or state
        return dict(
            variant=variant,
            mode=mode,
            seconds=result["sample_seconds"],
            wall=result["wall_seconds"],
            transfer=result["transfer_seconds"],
            packets=packets,
            early_packets=early_packets,
            hit_rows_after_drain_and_while_rules_active=hits.tolist()
            if variant == "audit"
            else None,
            output=actual,
        )
    finally:
        if state:
            state.close()


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    site = Path(__file__).resolve().parent
    cp = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
    rank = int(cp["rank"])
    gold = json.loads((site / f"gold-{rank}.json").read_bytes())
    library = site / "exit_cache.so"
    edge_cases(library)
    reference = (
        json.loads(Path(sys.argv[3]).read_bytes())
        if sys.argv[2] in ("audit", "combined")
        else None
    )
    if reference:
        assert reference["output"] == gold
    order = ["device", "original"] if rank else ["original", "device"]
    if sys.argv[2] == "audit":
        cases = [("audit", "normal")]
    elif cp["round"] == 568:
        cases = (
            [(v, "normal") for v in order]
            + [("original", "record")]
            + [(v, "replay") for v in order + order[::-1]]
        )
    else:
        cases = [(v, "normal") for v in order + order[::-1]]
    if sys.argv[2] == "combined":
        cases.insert(0, ("audit", "normal"))
    chunks, labels, reports = [], [], []
    for variant, mode in cases:
        reports.append(run(cp, gold, mode, variant, chunks, labels, library, reference))
        tmp = site / "result.tmp"
        props = torch.cuda.get_device_properties(0)
        tmp.write_text(
            json.dumps(
                dict(
                    rank=rank,
                    round=cp["round"],
                    runs=reports,
                    hardware=props.name,
                    sms=props.multi_processor_count,
                    torch=torch.__version__,
                    native_sha256=sha256(library.read_bytes()).hexdigest(),
                )
            )
        )
        tmp.replace(site / "result.json")
        print(variant, mode, reports[-1]["seconds"], flush=True)
