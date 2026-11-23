"""Score within-state action rankings against an independent search or natural combat outcomes."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np


def rank_actions(q, prior, outcome):
    q, prior, outcome = (np.asarray(v, dtype=np.float64) for v in (q, prior, outcome))
    if not (
        q.ndim == 1
        and len(q) > 1
        and q.shape == prior.shape == outcome.shape
        and np.isfinite([q, prior, outcome]).all()
    ):
        raise ValueError("expected aligned finite scores for all legal actions")
    left, right = np.triu_indices(len(q), 1)
    difference = outcome[left] - outcome[right]
    use = abs(difference) > 1e-10
    truth = np.sign(difference[use])
    qs = np.sign(q[left] - q[right])[use]
    ps = np.sign(prior[left] - prior[right])[use]
    oppose = qs * ps == -1
    best = q == q.max()
    preferred = prior.argmax()
    return dict(
        pairs=int(use.sum()),
        search_accuracy=float(((1 + qs * truth) / 2).mean()) if use.any() else None,
        prior_accuracy=float(((1 + ps * truth) / 2).mean()) if use.any() else None,
        opposing_pairs=int(oppose.sum()),
        opposing_search_accuracy=float((qs[oppose] == truth[oppose]).mean())
        if oppose.any()
        else None,
        top_conflict=not bool(best[preferred]),
        top_gain=float(outcome[best].mean() - outcome[preferred]),
    )


def estimate(values, clusters):
    """Equal weight per root. Resample environment slot across ranks sharing continuation uniforms."""
    if not len(values):
        return None
    values = np.asarray(values, dtype=np.float64)
    _, labels = np.unique(clusters, return_inverse=True)
    counts = np.bincount(labels)
    sums = np.bincount(labels, weights=values)
    draw = np.random.default_rng(179286).integers(
        len(counts), size=(10000, len(counts))
    )
    means = sums[draw].sum(1) / counts[draw].sum(1)
    return dict(
        roots=len(values),
        mean=float(values.mean()),
        ci95=np.quantile(means, [0.025, 0.975]).tolist(),
    )


def summarize(rows):
    def metric(key, selected):
        return estimate([r[key] for r in selected], [r["slot"] for r in selected])

    ranked = [r for r in rows if r["pairs"]]
    opposed = [r for r in ranked if r["opposing_pairs"]]
    top = [r for r in rows if r["top_conflict"]]
    diffs = np.array([r["top_gain"] for r in top])
    return dict(
        roots=len(rows),
        pairs=sum(r["pairs"] for r in rows),
        search=metric("search_accuracy", ranked),
        prior=metric("prior_accuracy", ranked),
        paired_difference=estimate(
            [r["search_accuracy"] - r["prior_accuracy"] for r in ranked],
            [r["slot"] for r in ranked],
        ),
        opposing_pairs=sum(r["opposing_pairs"] for r in opposed),
        opposing_search=metric("opposing_search_accuracy", opposed),
        conflicting_top=metric("top_gain", top),
        top_better=int((diffs > 1e-10).sum()),
        top_worse=int((diffs < -1e-10).sum()),
        top_tied=int((abs(diffs) <= 1e-10).sum()),
    )


def compare(directory):
    independent, regular, boss = [], [], []
    greedy_regular, greedy_boss = [], []
    counts = Counter()
    identities = set()
    for file in sorted(directory.glob("rank*-scores.json")):
        data = json.loads(file.read_bytes())
        rank = data["rank"]
        identities.add((data["weights"], data["run"], data["round"]))
        if file.name != f"rank{rank}-scores.json":
            raise ValueError("mismatched machine identity")
        combat = [
            json.loads(line)
            for line in (directory / f"rank{rank}-battles.jsonl")
            .read_text()
            .splitlines()
        ]
        battles = {r["slot"]: r for r in combat}
        if len(combat) != len(battles) or len(battles) != len(data["rows"]):
            raise ValueError("incomplete paired combat panel")
        for score in data["rows"]:
            slot = score["slot"]
            battle = battles.pop(slot)
            if battle["buttons"] != score["action_ids"] or len(battle["endings"]) != 3:
                raise ValueError("continuations must match the scored first actions")

            def evaluate(target):
                return dict(
                    slot=slot,
                    rank=rank,
                    **rank_actions(score["search_q"], score["prior"], target),
                )

            independent.append(evaluate(score["independent_q"]))
            outcomes = []
            for rep in battle["endings"]:
                if len(rep) != len(battle["buttons"]):
                    raise ValueError("missing first action")
                counts.update(item[0] for item in rep)
                if all(label in ("win", "loss", "escape") for label, _, _ in rep):
                    outcomes.append(
                        [
                            int(label == "win") if battle["boss"] else hp
                            for label, hp, _ in rep
                        ]
                    )
            if len(outcomes) == 3:
                (boss if battle["boss"] else regular).append(
                    evaluate(np.mean(outcomes[1:], axis=0))
                )
                (greedy_boss if battle["boss"] else greedy_regular).append(
                    evaluate(outcomes[0])
                )
    if len(identities) != 1:
        raise ValueError("expected exactly one frozen checkpoint")
    weights, run, number = identities.pop()
    return dict(
        run=run,
        round=number,
        weights=weights,
        endings=dict(counts),
        independent_search=summarize(independent),
        sampled_regular_hp=summarize(regular),
        sampled_boss_win=summarize(boss),
        greedy_regular_hp=summarize(greedy_regular),
        greedy_boss_win=summarize(greedy_boss),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    args = cli.parse_args()
    print(json.dumps(compare(args.directory), indent=2, allow_nan=False))
