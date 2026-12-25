"""Aggregate CPU no-search episodes by exact seed, with conditional stage rates.

One group of shards belongs to one immutable checkpoint. The primary comparison
of gameplay is still full online games. Here both policies play the same set of
seeds independently, so the denominator for a conditional rate is arm specific.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

import numpy as np


STAGES = ("act1_clear", "act2_clear", "act3_clear", "act4_entry", "heart_win")


def _digest(x):
    if not (isinstance(x, str) and re.fullmatch("[0-9a-f]{64}", x)):
        raise ValueError("Expected SHA-256")
    return x


def collect(shards):
    """Check panel coverage and engine, model and episode contracts before combining."""
    rows = {}
    meta = None
    for part in shards:
        ev = part["eval"]
        rules = ev["rules"]
        if (part["device"] != "cpu" or part["readout"] != "raw" or part["precision"] != "fp32"
                or rules["character"] != "ironclad" or rules["ascension"] != 20
                or not rules["enable_act4"] or rules["heavenly_punishment"]
                or rules["run_rules_version"] != 2 or ev["truncations"] or ev["avg_nodes"] != 0):
            raise ValueError("Unexpected gameplay or precision settings")
        signature = dict(rules=rules, native=_digest(part["native_sha256"]),
                         engine=_digest(part["engine_sha256"]), checkpoint=_digest(part["checkpoint"]),
                         round=part["round"],
                         upper_checkpoint=_digest(part.get("upper_checkpoint", part["checkpoint"])),
                         upper_round=part.get("upper_round", part["round"]))
        if (("upper_checkpoint" in part) != ("upper_round" in part)
                or any(type(signature[k]) is not int or signature[k] < 1
                       for k in ("round", "upper_round"))
                or (signature["checkpoint"] == signature["upper_checkpoint"]
                    and signature["round"] != signature["upper_round"])):
            raise ValueError("Incomplete or inconsistent policy provenance")
        if meta is not None and meta != signature:
            raise ValueError("Mixed evaluation shards")
        meta = signature
        n = ev["games"]
        first = part["initial_seed"]
        eps = ev["episodes"]
        if (not isinstance(n, int) or n <= 0 or len(eps) != n
                or sorted(r["seed"] for r in eps) != list(range(first, first+n))
                or not rows.keys().isdisjoint(range(first, first+n))):
            raise ValueError("Empty, duplicated or missing evaluation seeds")
        for e in eps:
            stages = [e[k] for k in STAGES]
            if (e["start_act"] != 1 or e["truncated"] or e["steps"] <= 0
                    or any(x not in (0, 1) for x in stages)
                    or stages != sorted(stages, reverse=True)
                    or e["end_act"] not in (1, 2, 3, 4)
                    or e["act1_clear"] != int(e["end_act"] >= 2)
                    or e["act2_clear"] != int(e["end_act"] >= 3)
                    or e["act4_entry"] != int(e["end_act"] == 4)):
                raise ValueError("Impossible stage sequence or incomplete game")
            _digest(e["trace_sha256"])
            rows[e["seed"]] = e
        for k in STAGES:
            if k != "act4_entry" and ev[k+"s"] != sum(r[k] for r in eps):
                raise ValueError("Summary and outcomes disagree")
    if not rows:
        raise ValueError("Missing no-search games")
    return meta, rows


def _ratio(wins, n):
    return 100 * wins / n if n else None


def describe(shards):
    meta, rows = collect(shards)
    counts = [sum(e[k] for e in rows.values()) for k in STAGES]
    n = len(rows)
    den = [n] + counts[:-1]
    stages = {k: dict(hits=a, denominator=b, pct=_ratio(a, n), conditional_pct=_ratio(a, b))
              for k, a, b in zip(STAGES, counts, den)}
    floors = Counter(e["end_floor"] for e in rows.values() if e["act4_entry"] and not e["heart_win"])
    return dict(meta=meta, games=n, stages=stages, not_entered_after_act3=counts[2]-counts[3],
                act4_losses_by_floor={str(k): v for k, v in sorted(floors.items())},
                recorded_steps=sum(e["steps"] for e in rows.values()), search_leaves=0)


def compare(a, b, *, draws=10000, seed=1225):
    """Paired *unconditional* differences in reaching each milestone, B minus A."""
    x, left = collect(a)
    y, right = collect(b)
    if (left.keys() != right.keys()
            or all(x[k] == y[k] for k in ("checkpoint", "upper_checkpoint"))
            or any(x[k] != y[k] for k in ("engine", "native", "rules"))):
        raise ValueError("Unpaired or incompatible evaluation")
    ids = sorted(left)
    n = len(ids)
    weights = np.random.default_rng(seed).multinomial(n, np.full(n, 1/n), size=draws)
    result = {}
    for stage in STAGES:
        delta = np.array([int(right[k][stage])-int(left[k][stage]) for k in ids])
        item = dict(only_a=int((delta == -1).sum()), only_b=int((delta == 1).sum()),
                    delta_pp=float(delta.sum())*100/n)
        if n >= 2 and np.any(delta):
            item["ci95_pp"] = np.quantile(100*(weights @ delta)/n, [.025, .975]).tolist()
        result[stage] = item
    shared = [k for k in ids if left[k]["act4_entry"] and right[k]["act4_entry"]]
    return dict(a=describe(a), b=describe(b), difference=result,
                identical_traces=sum(left[i]["trace_sha256"] == right[i]["trace_sha256"] for i in ids),
                shared_entry=dict(games=len(shared), wins_a=sum(left[k]["heart_win"] for k in shared),
                                  wins_b=sum(right[k]["heart_win"] for k in shared)),
                draws=draws, seed=seed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", type=Path, nargs="+", required=True)
    parser.add_argument("--b", type=Path, nargs="+")
    opts = parser.parse_args()
    first = [json.loads(p.read_bytes()) for p in opts.a]
    report = (compare(first, [json.loads(p.read_bytes()) for p in opts.b])
              if opts.b else describe(first))
    print(json.dumps(report, allow_nan=False))
