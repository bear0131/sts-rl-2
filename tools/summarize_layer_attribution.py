"""Summarize native PPO row contributions and paired held-out environment outcomes."""

import argparse
import gzip
import json
import math
from pathlib import Path

import numpy as np


def directions(measures, group):
    roles = ("upper", "combat", "anchor")
    squared = {r: sum(m["gradient_squared_norm"][r][group] for m in measures) for r in (*roles, "joint")}
    adam_mass = sum(m["adam_projection"].get(group, {}).get("l2", 0.)**2 for m in measures)
    if not squared["joint"] or not adam_mass:
        return None
    cos = {}
    for key in measures[0]["gradient_dot"]:
        a, b = key.split("/")
        length = math.sqrt(squared[a] * squared[b])
        cos[key] = sum(m["gradient_dot"][key][group] for m in measures) / length if length else None
    contributions = {r: sum(m["gradient_dot_joint"][r][group] for m in measures) / squared["joint"] for r in roles}
    displacements = [m["adam_projection"][group] for m in measures if group in m["adam_projection"]]
    adam = {k: sum(d[k] * d["l2"]**2 for d in displacements) / adam_mass for k in (*roles, "history")}
    if not math.isclose(sum(contributions.values()), 1., abs_tol=1e-4) or not math.isclose(sum(adam.values()), 1., abs_tol=1e-6):
        raise ValueError("sample attribution did not reconstruct the joint direction")
    return dict(gradient_projection=contributions, gradient_cosine=cos, adam_projection=adam)


def holdout_metrics(reports, draws=20000):
    slots = [list(map(str, r["holdout_slots"])) for r in reports]
    rng = np.random.default_rng(20261120)
    weights = [rng.multinomial(len(s), np.full(len(s), 1/len(s)), size=draws) for s in slots]
    result = {}
    for metric in reports[0]["validation"]["before"]:
        measures = {}
        denominator = None
        sampled_denominator = None
        counts_before = []
        for stage in ("before", "1.0", "2.0", "0.5"):
            total = np.zeros(2)
            sampled = np.zeros((draws, 2))
            for i, (report, ids, sample_weights) in enumerate(zip(reports, slots, weights)):
                source = report["validation"][stage][metric]
                values = np.asarray([source.get(k, [0, 0.]) for k in ids], dtype=float)
                if stage == "before":
                    counts_before.append(values[:, 0].copy())
                elif not np.array_equal(counts_before[i], values[:, 0]):
                    raise ValueError("held-out samples differ between weight settings")
                total += values.sum(axis=0)
                sampled += sample_weights @ values
            if denominator is None:
                denominator, sampled_denominator = total[0], sampled[:, 0]
            if denominator <= 0 or np.any(sampled_denominator <= 0):
                raise ValueError(f"insufficient held-out environments for {metric}")
            measures[stage] = total[1] / denominator, sampled[:, 1] / sampled_denominator
        reference, boot = measures["1.0"]
        result[metric] = dict(rows=int(denominator), **{stage: float(v[0]) for stage,v in measures.items()})
        result[metric]["change_vs_equal"] = {stage: dict(
            change=float(measures[stage][0] - reference),
            paired_95pct=np.quantile(measures[stage][1]-boot, [.025, .975]).tolist())
            for stage in ("2.0", "0.5")}
    return result


def summarize(reports):
    ranks = sorted(reports, key=lambda r: r["rank"])
    if [r["rank"] for r in ranks] != list(range(len(ranks))) or not all(r["completed"] for r in ranks):
        raise ValueError("expected all completed ranks")
    first = ranks[0]
    for r in ranks[1:]:
        if any(r[k] != first[k] for k in ("source", "round", "global_batch", "fit_phase_counts", "steps")):
            raise ValueError("mixed policies or optimizer groups")
    steps = first["attribution"]
    names = steps[0]["gradient_squared_norm"]["joint"]
    return dict(source=first["source"], rollout_round=first["round"], global_batch=first["global_batch"],
                fit_phase_counts=first["fit_phase_counts"], optimizer_steps=first["steps"],
                heldout_environments=sum(len(r["holdout_slots"]) for r in ranks),
                measured_steps=[m["step"] for m in steps],
                max_gradient_reconstruction_relative_l2=max(m["reconstruction_relative_l2"] for m in steps),
                directions={name: directions(steps, name) for name in names},
                by_step=[dict(step=m["step"], **directions([m], "all")) for m in steps],
                heldout=holdout_metrics(ranks))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", type=Path)
    args = parser.parse_args()
    raw = json.loads(gzip.decompress(args.samples.read_bytes()))
    print(json.dumps({k: summarize(v) for k, v in raw["arms"].items()}, indent=2, allow_nan=False))
