"""How often does half upper weight improve a held-out environment or individual row?"""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np


METRICS = ("upper_policy_gain", "combat_value_mse", "combat_teacher_loss", "upper_value_mse", "anchor_value_mse")


def summary(groups, draws=20000):
    """Groups are checkpoint/rank strata. Each row is one complete held-out environment."""
    rng = np.random.default_rng(20261121)
    total = np.sum([g.sum(axis=0) for g in groups], axis=0)
    boot = np.zeros((draws, 3))
    for g in groups:
        if not len(g) or np.any(g[:, 0] < g[:, 1] + g[:, 2]):
            raise ValueError("invalid paired observations")
        weight = rng.multinomial(len(g), np.full(len(g), 1 / len(g)), size=draws)
        boot += weight @ g[:, :3]
    count, better, worse, above, below = map(int, total[:5])
    won, lost = total[5:]
    changed = better + worse
    return dict(count=count, better=better, worse=worse, tied=count-changed,
                better_fraction=better/count, better_fraction_given_change=better/changed if changed else None,
                better_fraction_interval=np.quantile(boot[:, 1] / boot[:, 0], [.025, .975]).tolist(),
                absolute_tolerance=1e-6, better_above_tolerance=above, worse_above_tolerance=below,
                within_tolerance=count-above-below, mean_improvement=(won-lost)/count,
                mean_size_when_better=won/better if better else None,
                mean_size_when_worse=lost/worse if worse else None)


def environment_groups(reports, metric, reference="1.0", candidate="0.5"):
    groups = []
    sign = 1 if metric.startswith("upper_policy_gain") else -1
    for report in reports:
        base, half = [report["validation"][factor][metric] for factor in (reference, candidate)]
        if base.keys() != half.keys():
            raise ValueError("different environments in the paired settings")
        effects = []
        for slot in sorted(base):
            n, a = base[slot]
            m, b = half[slot]
            if not n or n != m:
                raise ValueError("different held-out samples in an environment")
            gain = sign*(b-a)/n
            effects.append([1, gain > 0, gain < 0, gain > 1e-6, gain < -1e-6, max(gain, 0), max(-gain, 0)])
        groups.append(np.asarray(effects, dtype=float))
    return groups


def action_groups(reports, metric):
    groups = []
    sign = 1 if metric.startswith("upper_policy_gain") else -1
    for report in reports:
        slots = report["paired_rows_half_vs_equal"][metric]
        if metric in METRICS:
            base, half = [report["validation"][factor][metric] for factor in ("1.0", "0.5")]
            if base.keys() != slots.keys() or half.keys() != slots.keys():
                raise ValueError("row comparison omitted held-out environments")
            for slot, (n, *_, won, lost) in slots.items():
                if n != base[slot][0] or n != half[slot][0] or not np.isclose(
                        won-lost, sign*(half[slot][1]-base[slot][1]), rtol=1e-7, atol=1e-8):
                    raise ValueError("row improvements do not reconstruct the held-out loss change")
        groups.append(np.array([slots[k] for k in sorted(slots)], dtype=float))
    return groups


def coverage(arms, *, rows=False, draws=20000, reference="1.0", candidate="0.5"):
    if rows and (reference, candidate) != ("1.0", "0.5"):
        raise ValueError("row counts were measured for equal and half upper weight")
    result = {}
    for arm, by_round in arms.items():
        per_round = {}
        all_groups = {}
        metrics = (*METRICS, "upper_policy_gain_choice") if rows else METRICS
        for label, reports in sorted(by_round.items(), key=lambda pair: int(pair[0])):
            per_round[label] = {}
            for metric in metrics:
                groups = action_groups(reports, metric) if rows else environment_groups(reports, metric, reference, candidate)
                all_groups.setdefault(metric, []).extend(groups)
                per_round[label][metric] = summary(groups, draws)
        result[arm] = dict(rounds=per_round, pooled={k: summary(v, draws) for k, v in all_groups.items()})
    return result


def read(path):
    return json.loads(gzip.decompress(Path(path).read_bytes()))


def teacher_decomposition(reports):
    effects = {}
    for stage in ("1.0", "0.5"):
        total = np.zeros(4)
        for report in reports:
            base = report["validation"]["before"]["combat_teacher_loss"]
            candidate = report["validation"][stage]["combat_teacher_loss"]
            rows = report["combat_teacher_decomposition"][stage]
            if rows.keys() != base.keys() or rows.keys() != candidate.keys():
                raise ValueError("search decomposition missed a held-out environment")
            for slot, values in rows.items():
                n, drift, gain, change = values
                if n != base[slot][0] or not np.isclose(change, candidate[slot][1]-base[slot][1], atol=1e-8):
                    raise ValueError("search decomposition disagrees with the paired teacher observations")
                total += values
        n, drift, gain, change = total
        effects[stage] = dict(rows=int(n), kl_to_before=drift/n, gain_from_search_tilt=gain/n,
                              teacher_loss_change=change/n)
    eq, half = effects["1.0"], effects["0.5"]
    effects["equal_minus_half_loss"] = dict(
        teacher_improvement=eq["teacher_loss_change"]-half["teacher_loss_change"],
        from_less_policy_drift=eq["kl_to_before"]-half["kl_to_before"],
        from_better_search_tilt=half["gain_from_search_tilt"]-eq["gain_from_search_tilt"])
    return effects


def value_decomposition(reports):
    result = {}
    for stage in ("1.0", "0.5"):
        result[stage] = {}
        for role in ("upper", "combat", "anchor"):
            totals = np.zeros(3)
            for report in reports:
                n, movement, alignment = report["value_decomposition"][stage][role]
                metric = role + "_value_mse"
                before, after = [report["validation"][key][metric] for key in ("before", stage)]
                measured = sum(s for _, s in after.values())-sum(s for _, s in before.values())
                if n != sum(k for k, _ in after.values()) or not np.isclose(movement-alignment, measured, atol=n*1e-7):
                    raise ValueError("value residual terms do not reconstruct the held-out MSE change")
                totals += [n, movement, alignment]
            n, movement, alignment = totals
            result[stage][role] = dict(rows=int(n), squared_prediction_change=movement/n,
                                       twice_residual_alignment=alignment/n, mse_change=(movement-alignment)/n)
    return result


def fitted_and_heldout(reports):
    from tools.summarize_layer_attribution import holdout_metrics

    samples = {}
    for report in reports:
        if set(report["fitted_slots"]) & set(report["holdout_slots"]):
            raise ValueError("fit and holdout diagnostics overlap")
    for label, slots, field in (("fitted", "fitted_slots", "fitted_sample"), ("heldout", "holdout_slots", "validation")):
        paired = [dict(holdout_slots=r[slots], validation=r[field]) for r in reports]
        samples[label] = holdout_metrics(paired, stages=("before", "1.0", "0.5"), reference_stage="before")
    return samples


def update_mechanism(arms):
    result = {}
    for arm, rounds in arms.items():
        endpoints, teacher, value, fitted = {}, {}, {}, {}
        probes = []
        for label, pair in sorted(rounds.items(), key=lambda item: int(item[0])):
            lead = next(r for r in pair if r["rank"] == 0)
            steps = lead["steps"]
            records = lead["half_alignment"]
            if [r["step"] for r in records] != sorted({1, steps//2+1, steps}):
                raise ValueError("incomplete matched-state update comparisons")
            endpoints[label] = lead["net_half_vs_equal_displacement"]
            teacher[label] = teacher_decomposition(pair)
            if any("value_decomposition" in r for r in pair):
                value[label] = value_decomposition(pair)
            if any("fitted_sample" in r for r in pair):
                fitted[label] = fitted_and_heldout(pair)
            probes.extend(dict(round=int(label), **r) for r in records)
        changes = {}
        for group in ("all", "context", "combat"):
            changes[group] = {}
            for key in ("cosine_increment_to_combat_adam", "cosine_increment_to_negative_combat_gradient",
                        "cosine_full_to_combat_adam"):
                before = [r["equal"][group][key] for r in probes]
                after = [r["half"][group][key] for r in probes]
                if any(x is None for x in (*before, *after)):
                    raise ValueError("direction is undefined in a requested parameter group")
                diff = np.subtract(after, before)
                changes[group][key] = dict(steps=len(diff), increases=int((diff>0).sum()),
                                           mean_equal=float(np.mean(before)), mean_half=float(np.mean(after)),
                                           smallest_change=float(diff.min()), largest_change=float(diff.max()))
        result[arm] = dict(endpoints=endpoints, matched_state=changes, combat_teacher=teacher, value=value, fitted_vs_heldout=fitted)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dense_samples", type=Path)
    parser.add_argument("extra_row_samples", type=Path)
    args = parser.parse_args()
    dense = read(args.dense_samples)["replications"]
    extra = read(args.extra_row_samples)["replications"]
    rows = {arm: dict(records) for arm, records in extra.items()}
    for arm, rounds in dense.items():
        for label, reports in rounds.items():
            if all(r.get("paired_rows_half_vs_equal") for r in reports):
                if label in rows[arm]:
                    raise ValueError("duplicate row comparison at the same checkpoint")
                rows[arm][label] = reports
        if rows[arm].keys() != rounds.keys():
            raise ValueError("missing row comparison")
    print(json.dumps(dict(environments=coverage(dense), individual_rows=coverage(rows, rows=True),
                          half_vs_before_environments=coverage(dense, reference="before"),
                          equal_vs_before_environments=coverage(dense, reference="before", candidate="1.0"),
                          mechanism=update_mechanism(extra)),
                     allow_nan=False, indent=2))
