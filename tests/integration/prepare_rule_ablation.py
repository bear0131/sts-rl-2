"""Select authentic rule transitions from the fixed CP568 four-step work trace."""
import argparse
import gzip
from pathlib import Path

import numpy as np


def select(path, out, count=4096, seed=568, turns_only=False):
    if count < 10:
        raise ValueError("the equal-size deciles require at least ten transitions")
    rng = np.random.default_rng(seed)
    opener = gzip.open if path.suffix == ".gz" else open
    keys, records = [], []
    offset = 0
    with opener(path, "rb") as source:
        while chunk := source.read(8 * 1024 * 1024):
            data = np.frombuffer(chunk, dtype="<u8")
            kinds = (data >> 29) & 7
            wanted = kinds == 4 if turns_only else (kinds != 5) & (kinds != 7)
            rows = np.flatnonzero((data >> 63 != 0) & wanted)
            keys.append((rows + offset).astype("<i4"))
            records.append(data[rows])
            offset += len(data)
    keys, records = np.concatenate(keys), np.concatenate(records)
    chosen = np.sort(rng.choice(len(keys), count, replace=False))
    actions = records[chosen].astype("<u4")
    if turns_only:
        with out.open("wb") as f:
            for field in (keys[chosen], actions, np.zeros(count, dtype="<u4")):
                field.tofile(f)
        return count
    kinds = actions >> 29
    loops = (records[chosen] >> 32) & ((1 << 22) - 1)
    rank = rng.permutation(count)
    ranked = rank[np.argsort(loops[rank], kind="stable")]
    n = count // 10
    cards = np.flatnonzero(kinds == 0)
    end = kinds == 4
    masks = np.zeros(count, dtype="<u4")
    for mode, where in enumerate((kinds == 0, end, kinds == 1, np.isin(kinds, (2, 3, 6)),
                                  ranked[-n:], ranked[:n], rank[:n], (kinds == 0) | end,
                                  np.arange(count), rng.choice(cards, end.sum(), replace=False)), 1):
        masks[where] |= 1 << mode
    with out.open("wb") as f:
        for field in (keys[chosen], actions, masks):
            field.tofile(f)
    return [int(((masks >> mode) & 1).sum()) for mode in range(11)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--turns-only", action="store_true", help="select only end-turn actions for phase timing")
    args = parser.parse_args()
    print(select(args.trace, args.output, turns_only=args.turns_only))
