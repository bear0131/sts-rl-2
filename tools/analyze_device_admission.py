"""Reconstruct actual GPU wave occupancy from root launch clocks and original leaf lifetimes."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np


def occupancy(original, window, mode):
    roots = {(r['step'], r['env']): r['hist'] for r in original}
    audit = window['audits'][mode]
    clocks = audit['start_wave']
    n = audit['waves']
    live = np.zeros(n, dtype=np.int64)
    last_end = {}
    slowest = None
    order = window['root_order']
    for (step, env), start in zip(order, clocks, strict=True):
        hist = roots[step, env]
        count = np.cumsum(hist[:0:-1], dtype=np.int64)[::-1]
        end = start + len(count)
        if start < 0 or start < last_end.get(env, 0) or end > n or min(hist) < 0:
            raise ValueError(f'invalid root time at step {step}, environment {env}')
        last_end[env] = end
        live[start:end] += count
        if slowest is None or end > slowest['end']:
            slowest = dict(step=step, env=env, start=start, duration=len(count), end=end)
    peak = int(live.max(initial=0))
    if ((len(live) and min(live) <= 0) or live.sum() != audit['branch_rows']
            or peak > window['row_limit'] or peak != audit['peak_live']):
        raise ValueError('reconstructed wave occupancy differs from the device')
    bins = np.searchsorted([32, 256, 2048, 8192, 16384, 32768], live)
    return dict(waves=n, rows=int(live.sum()), peak=peak, last_root=slowest,
                wave_counts=np.bincount(bins, minlength=7).tolist(),
                branch_rows=np.bincount(bins, weights=live, minlength=7).astype('int64').tolist())


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('lifetime_archive', type=Path)
    ap.add_argument('admission_archive', type=Path)
    args = ap.parse_args()
    with gzip.open(args.lifetime_archive, 'rt') as src:
        lifetime = {r['rank']: r['roots'] for r in json.load(src)}
    with gzip.open(args.admission_archive, 'rt') as src:
        for rank in json.load(src):
            for window in rank['windows']:
                for name in window.get('audits', {}):
                    print(json.dumps(dict(rank=rank['rank'], steps=window['steps'], mode=name,
                                          **occupancy(lifetime[rank['rank']], window, name))))
