"""Matched upper/combat policy swaps using the Stage 2 no-search evaluator.

An evaluation contains full games, not copied transitions. Only the environment
passes between policies. Combat receives its own static prefix, upper episodes
use their own full forward. A label's first letter is the upper policy.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from paired_hearts import STAGES, collect


class StagePair:
    """The subset of TeacherV2 used by evaluate_stage2_whole_game with w_max=0."""

    def __init__(self, upper, combat):
        if upper.cfg != combat.cfg or not combat.cfg.base_combat_obs:
            raise ValueError("Need matching base observation contracts")
        if upper.training or combat.training:
            raise ValueError("Supply both policies in eval mode")
        self.upper = upper
        self.combat = combat
        self.cfg = combat.cfg
        self.compact_map_prefix = getattr(combat, "compact_map_prefix", False)
        self.calls = Counter()

    def eval(self):
        if self.upper.training or self.combat.training:
            raise ValueError("Training mode changed")
        return self

    def forward_upper(self, *args, **kwargs):
        self.calls["upper"] += 1
        return self.upper.forward_upper(*args, **kwargs)

    def encode_prefix(self, *args, **kwargs):
        self.calls["prefix"] += 1
        return self.combat.encode_prefix(*args, **kwargs)

    def forward_combat_prior(self, *args, **kwargs):
        self.calls["combat"] += 1
        return self.combat.forward_combat_prior(*args, **kwargs)


CELLS = ("NN", "ON", "NO", "OO")


def crossed(groups, *, draws=10000, seed=1225):
    """Paired changes, O replacing N, averaged equally over both partners."""
    if set(groups) != set(CELLS):
        raise ValueError("Expected a complete two-by-two crossing")
    metadata, records = {}, {}
    for label in CELLS:
        metadata[label], records[label] = collect(groups[label])
    hashes = {x: metadata[x+x]["checkpoint"] for x in "NO"}
    if len(set(hashes.values())) != 2:
        raise ValueError("Need different reference and candidate policies")
    base = metadata["NN"]
    keys = sorted(records["NN"])
    for label, meta in metadata.items():
        up, combat = label
        if (meta["upper_checkpoint"] != hashes[up] or meta["checkpoint"] != hashes[combat]
                or meta["round"] != metadata[combat+combat]["round"]
                or meta["upper_round"] != metadata[up+up]["round"]
                or any(meta[k] != base[k] for k in ("engine", "native", "rules"))
                or sorted(records[label]) != keys):
            raise ValueError(f"Unmatched checkpoint, engine, rules or seeds at {label}")
    n = len(keys)
    rng = np.random.default_rng(seed)
    w = rng.multinomial(n, np.full(n, 1/n), size=draws)
    out = {}
    for stage in STAGES:
        nn, on, no, oo = scores = np.asarray([
            [int(records[label][k][stage]) for k in keys] for label in CELLS])
        upper = on-nn
        combat = no-nn
        interaction = oo-on-no+nn
        diff = {}
        effects = {"old_vs_new": oo-nn,
                   "upper_with_new": upper, "upper_with_old": oo-no,
                   "combat_with_new": combat, "combat_with_old": oo-on,
                   "upper_average": upper+interaction/2,
                   "combat_average": combat+interaction/2,
                   "interaction": interaction}
        for key, values in effects.items():
            item = diff[key] = dict(pp=float(100*values.mean()))
            if n >= 2 and np.any(values):
                item["ci95_pp"] = np.quantile(100*(w @ values)/n, [.025, .975]).tolist()
        hits = dict(zip(CELLS, map(int, scores.sum(axis=1))))
        out[stage] = dict(hits=hits, difference=diff)
    return dict(models=hashes, games=n, seed=seed, draws=draws, stages=out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for label in CELLS:
        parser.add_argument("--"+label.lower(), type=Path, nargs="+", required=True)
    args = parser.parse_args()
    groups = {k: [json.loads(p.read_bytes()) for p in getattr(args, k.lower())] for k in CELLS}
    print(json.dumps(crossed(groups), allow_nan=False))
