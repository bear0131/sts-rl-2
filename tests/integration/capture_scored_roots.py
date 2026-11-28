"""Capture original CP568 scored leaves and per-button oracle results for native replay."""
import hashlib
import inspect
import json
from pathlib import Path
import struct
import sys
from unittest.mock import patch

import numpy as np
import torch

import benchmark_sampling_without_forward as bench
from sts2.search import root_totals

def main():
    path = Path(__file__).resolve().parent
    cp = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    reference = json.loads((path / "gold.json").read_bytes())[int(cp["rank"])]
    original = root_totals.action_means
    roots = leaves = packets = 0
    tape = path / "roots.bin"
    with tape.open("wb") as stream:
        stream.write(b"STSLEAF1")
        def capture(values, offsets, buttons, budgets):
            nonlocal roots, leaves, packets
            owners, ids, visits, scores = original(values, offsets, buttons, budgets)
            caller = inspect.currentframe().f_back.f_locals
            slots = caller["slots"]
            step = caller["self"].steps - 1
            assert len(slots) == len(budgets) and step == packets
            flat = values.detach().cpu().numpy().astype("<f4", copy=False)
            for i, (slot, offset, order, budget) in enumerate(zip(slots, offsets, buttons, budgets, strict=True)):
                n = len(order)
                rows = owners == i
                np.testing.assert_array_equal(ids[rows], order[:budget])
                np.testing.assert_array_equal(visits[rows], (budget-1-np.arange(min(n,budget)))//n+1)
                assert 1 < n <= budget and np.isfinite(flat[offset:offset+budget]).all()
                stream.write(struct.pack("<4i", slot, step, budget, n))
                stream.write(np.asarray(order, dtype="<i4").tobytes())
                stream.write(scores[rows].astype("<f4", copy=False).tobytes())
                stream.write(flat[offset:offset+budget].tobytes())
                roots += 1
                leaves += int(budget)
            packets += 1
            return owners, ids, visits, scores
        with patch.object(root_totals, "action_means", capture):
            result = bench.run(cp, 768, "normal", [], [], 4, False)
    keys = ("hashes", "ends", "work", "real_actions", "optimizer_updates")
    observed = json.loads(json.dumps({k:result[k] for k in keys}))
    assert observed == {k:reference[k] for k in keys}
    assert packets == 768 and roots == observed["work"]["search_roots"] and leaves == observed["work"]["search_leaves"]
    with tape.open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
    (path/"result.json").write_text(json.dumps(dict(physical=int(cp["rank"]), tape_sha256=sha,
        packets=packets, roots=roots, leaves=leaves, output=observed, seconds_with_capture=result["sample_seconds"])))

if __name__ == "__main__":
    main()
