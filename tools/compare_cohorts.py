"""Compare frozen whole-game policies on the same seeds using only natural outcomes."""

import argparse
import gzip
import json
import math
from pathlib import Path

import numpy as np


def load(files):
    def read(path):
        raw = path.read_bytes()
        return json.loads(gzip.decompress(raw) if path.suffix == ".gz" else raw)
    return load_blocks((path, read(path)) for path in files)


def load_blocks(blocks):
    """Validate both individual evaluations and blocks saved in a combined study archive."""
    outcomes = {}
    spec = None
    batches = set()
    for path, data in blocks:
        data = data.get("rollout", data)
        seeds = data["game_seeds"]
        first = data["first_completed"]
        batch = (data["rank"], data.get("seed"))
        if (
            batch in batches
            or data["games"] != len(seeds)
            or not seeds
            or data["updates"] != 0
            or data["unfinished"]
            or data["natural"] != len(seeds)
            or len(first) != len(seeds)
        ):
            raise ValueError(f"incomplete or repeated batch: {path}")
        batches.add(batch)
        current = {
            k: data[k]
            for k in (
                "model_digest",
                "tolerance",
                "search_budget",
                "action_selection",
                "value_mix",
            )
        }
        current["boss_tolerance"] = data.get("effective_boss_tolerance", data["tolerance"])
        current["upper_temperature"] = data.get("upper_temperature", 1.0)
        current["anchor_target"] = data.get("anchor_target", "strategic-return")
        current["combat_exit_evaluator"] = data.get("combat_exit_evaluator", "learned")
        if "acting_spec_sha256" in data:
            current["acting_spec_sha256"] = data["acting_spec_sha256"]
        if spec is not None and spec != current:
            raise ValueError(f"mixed evaluations: {path}")
        spec = current
        for i, seed in enumerate(seeds):
            e = first[str(i)]
            win = int(e["act"] > 3 or e["outcome"] == "PLAYER_VICTORY")
            if (
                e["seed"] != seed
                or seed in outcomes
                or e["truncated"]
                or e["win"] != win
            ):
                raise ValueError(f"bad seed or outcome in {path}: {seed}")
            outcomes[seed] = win
        if sum(first[str(i)]["win"] for i in range(len(seeds))) != data["wins"]:
            raise ValueError(f"inconsistent total in {path}")
    return outcomes, spec


def compare(a, b):
    if not a or a.keys() != b.keys():
        raise ValueError(
            "both cohorts must contain exactly the same nonempty set of game seeds"
        )
    games = len(a)
    delta = np.array([b[seed] - a[seed] for seed in sorted(a)])
    lost, gained = int((delta < 0).sum()), int((delta > 0).sum())
    n = lost + gained
    # Resampling whole seed-pairs is equivalent to resampling these three outcome classes.
    draws = np.random.default_rng(41117).multinomial(
        games, [lost / games, gained / games, (games - n) / games], 50000
    )
    intervals = np.quantile(100 * (draws[:, 1] - draws[:, 0]) / games, [0.025, 0.975])
    # Calculate a two-sided exact McNemar test from discordant pairs in log space.
    tail = sum(
        math.exp(
            math.lgamma(n + 1)
            - math.lgamma(k + 1)
            - math.lgamma(n - k + 1)
            - n * math.log(2)
        )
        for k in range(min(lost, gained) + 1)
    )
    return dict(
        games=games,
        before_wins=sum(a.values()),
        after_wins=sum(b.values()),
        gained=gained,
        lost=lost,
        delta_percentage_points=100 * (gained - lost) / games,
        paired_95pct_interval=intervals.tolist(),
        mcnemar_p=min(1, 2 * tail),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--before", type=Path, nargs="+", required=True)
    p.add_argument("--after", type=Path, nargs="+", required=True)
    args = p.parse_args()
    a, before = load(args.before)
    b, after = load(args.after)
    print(json.dumps(dict(before=before, after=after, result=compare(a, b)), indent=2))


if __name__ == "__main__":
    main()
