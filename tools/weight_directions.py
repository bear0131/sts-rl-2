"""Measure the cosine between two actual PPO policy displacements on CPU."""
import argparse
import json
import math
from pathlib import Path

import torch


def parameter_names(state):
    aliases = {}
    first = {}
    for name, value in state.items():
        if not value.is_floating_point():
            continue
        storage = (value.untyped_storage().data_ptr(), value.storage_offset(), value.shape, value.stride())
        aliases[name] = first.setdefault(storage, name)
    return aliases


def compare(first, second, other_start, other_end, *, group_for=None):
    states = (first, second, other_start, other_end)
    names = parameter_names(first)
    for state in states[1:]:
        if parameter_names(state) != names:
            raise ValueError("checkpoint parameter names or tied weights differ")
    grams = {}
    counts = {}
    for name, owner in names.items():
        if name != owner:
            continue
        tensors = [state[name] for state in states]
        if any(t.shape != tensors[0].shape for t in tensors):
            raise ValueError(f"shape changed for {name}")
        group = group_for(name) if group_for else name.removeprefix("core.").split(".")[0]
        gram = grams.setdefault(group, torch.zeros(3, dtype=torch.float64))
        vectors = [t.flatten() for t in tensors]
        size = vectors[0].numel()
        counts[group] = counts.get(group, 0) + size
        for i in range(0, size, 65536):
            a, b, c, d = (v[i:i+65536].double() for v in vectors)
            x, y = b - a, d - c
            gram += torch.stack((torch.dot(x, x), torch.dot(y, y), torch.dot(x, y)))
    grams["all"] = sum(grams.values())
    counts["all"] = sum(counts.values())
    result = {}
    for group, gram in grams.items():
        xx, yy, xy = gram.tolist()
        length1, length2 = math.sqrt(xx), math.sqrt(yy)
        result[group] = dict(parameters=counts[group], first_l2=length1, second_l2=length2,
                             dot=xy, cosine=xy/(length1*length2) if length1 and length2 else None)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("middle", type=Path)
    parser.add_argument("last", type=Path)
    parser.add_argument("--second-start", type=Path, help="Start of the second displacement (default: middle)")
    args = parser.parse_args()
    paths = [args.first, args.middle, args.second_start or args.middle, args.last]
    torch.set_num_threads(1)
    states = {p: torch.load(p, mmap=True, map_location="cpu", weights_only=True) for p in set(paths)}
    print(json.dumps(compare(*(states[p] for p in paths)), allow_nan=False))
