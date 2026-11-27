"""Copy native CPU successors to a GPU, expand their public fields, and return a native action per row."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import triton
import triton.language as tl


@triton.jit
def expand_rows(offsets, words, output, width: tl.constexpr, block: tl.constexpr):
    row = tl.program_id(0)
    start = tl.load(offsets + row)
    end = tl.load(offsets + row + 1)
    for chunk in range(tl.cdiv(end - start, 2 * block)):
        idx = start + 2 * (chunk * block + tl.arange(0, block))
        mask = idx < end
        column = tl.load(words + idx, mask=mask, other=0)
        value = tl.load(words + idx + 1, mask=mask, other=0)
        tl.store(output + row * width + column, value, mask=mask)


def run(directory):
    raw = np.fromfile(directory / "packet.bin", dtype=np.uint32)
    n, width, entries, first_action = map(int, raw[:4])
    offsets = raw[4:5+n]
    if (len(raw) != 5 + n + entries or len(offsets) != n + 1 or offsets[0] != 0
            or offsets[-1] != entries or (offsets[1:] < offsets[:-1]).any() or (offsets % 2).any()
            or (raw[5+n::2] >= width).any() or not 0 < first_action < width):
        raise ValueError("malformed packed native rows")
    gold = torch.from_numpy(np.fromfile(directory / "gold.bin", dtype=np.int32).reshape(n, width))
    host = torch.from_numpy(raw[4:].view(np.int32)).pin_memory()
    device = torch.empty_like(host, device="cuda")
    dense = torch.empty((n, width), dtype=torch.int32, device="cuda")
    actions = torch.empty(n, dtype=torch.int32, pin_memory=True)
    events = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
    times = []
    for trial in range(13):
        events[0].record()
        device.copy_(host, non_blocking=True)
        events[1].record()
        dense.zero_()
        expand_rows[(n,)](device, device[n+1:], dense, width, 128)
        events[2].record()
        actions.copy_(dense[:, first_action].contiguous(), non_blocking=True)
        events[3].record()
        events[-1].synchronize()
        if not torch.equal(actions, gold[:, first_action]) or not torch.equal(dense.cpu(), gold):
            raise AssertionError("GPU reconstruction or returned action differs from native rows")
        if trial:
            times.append([events[j].elapsed_time(events[j+1]) for j in range(3)])
    return dict(rows=n, width=width, bytes_to_gpu=host.numel()*4, bytes_from_gpu=n*4,
                transfer_decode_return_ms=times)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(run(parser.parse_args().directory)))
