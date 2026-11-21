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


def holdout_metrics(reports, draws=20000, *, step=None, stages=("before", "1.0", "2.0", "0.5"), reference_stage="1.0"):
    if stages[0] != "before" or reference_stage not in stages:
        raise ValueError("expected a baseline and an observed reference stage")
    slots = [list(map(str, r["holdout_slots"])) for r in reports]
    rng = np.random.default_rng(20261120)
    weights = [rng.multinomial(len(s), np.full(len(s), 1/len(s)), size=draws) for s in slots]
    result = {}
    for metric in reports[0]["validation"]["before"]:
        measures = {}
        denominator = None
        sampled_denominator = None
        counts_before = []
        for stage in stages:
            total = np.zeros(2)
            sampled = np.zeros((draws, 2))
            for i, (report, ids, sample_weights) in enumerate(zip(reports, slots, weights)):
                validation = report["validation"] if step is None or stage == "before" else report["intermediate_validation"][str(step)]
                source = validation[stage][metric]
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
        reference, boot = measures[reference_stage]
        result[metric] = dict(rows=int(denominator), **{stage: float(v[0]) for stage,v in measures.items()})
        comparison = "change_vs_equal" if reference_stage == "1.0" else "change_vs_" + reference_stage
        result[metric][comparison] = {stage: dict(
            change=float(measures[stage][0] - reference),
            paired_95pct=np.quantile(measures[stage][1]-boot, [.025, .975]).tolist())
            for stage in stages if stage not in ("before", reference_stage)}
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


def full_step_statistics(measures):
    full = directions(measures, "all")
    shares = [m["adam_projection"]["all"] for m in measures]
    cosines = [directions([m], "all")["gradient_cosine"]["upper/combat"] for m in measures]
    thresholds = (.25, .5, .75)
    return dict(steps=len(shares), **full,
                upper_greater_than_combat_steps=sum(s["upper"] > s["combat"] for s in shares),
                history_majority_steps=sum(s["history"] > .5 for s in shares),
                negative_upper_combat_cosine_steps=sum(c is not None and c < 0 for c in cosines),
                adam_quartiles={role: np.quantile([s[role] for s in shares], thresholds).tolist()
                                for role in ("upper", "combat", "anchor", "history")})


def summarize_replications(replicates):
    results = {}
    for arm, by_round in replicates.items():
        rounds = {}
        all_steps = []
        for label, reports in sorted(by_round.items(), key=lambda item: int(item[0])):
            summary = summarize(reports)
            count = summary["optimizer_steps"]
            expected = list(range(1, count + 1))
            checks = sorted({s for s in (count // 3, 2 * count // 3) if 0 < s < count})
            if (summary["rollout_round"] != int(label) or summary["measured_steps"] != expected
                    or any(r["scheduled_steps"] != expected or set(r["intermediate_validation"]) != set(map(str, checks))
                           for r in reports)):
                raise ValueError(f"incomplete dense Adam measurements in {arm}, round {label}")
            lead = next(r for r in reports if r["rank"] == 0)
            steps = lead["attribution"]
            all_steps.extend(steps)
            old = {1, count//3 + 1, 2*count//3 + 1, count}
            rounds[label] = dict(
                full=full_step_statistics(steps),
                original_four_step_pattern=directions([m for m in steps if m["step"] in old], "all"),
                thirds=[directions(steps[start:end], "all") for start, end in zip([0, *checks], [*checks, count])],
                after_steps={**{str(s): holdout_metrics(reports, step=s) for s in checks}, str(count): summary["heldout"]},
                shared_context=summary["directions"]["context"],
                holdout_environments=summary["heldout_environments"], fit_phase_counts=summary["fit_phase_counts"],
                max_gradient_reconstruction_relative_l2=summary["max_gradient_reconstruction_relative_l2"])

        # An aggregate describes the specified checkpoints. Consecutive updates share Adam history.
        # Count signs by round; bootstrapping individual Adam steps would overstate precision.
        higher_is_better = {"upper_policy_gain": True, "combat_value_mse": False, "combat_teacher_loss": False,
                            "upper_value_mse": False, "anchor_value_mse": False}
        endpoints = [v["after_steps"][str(v["full"]["steps"])] for v in rounds.values()]
        comparisons = {}
        for factor in ("0.5", "2.0"):
            comparisons[factor] = {}
            for metric, higher in higher_is_better.items():
                differences = [v[metric]["change_vs_equal"][factor] for v in endpoints]
                direction = 1 if higher else -1
                comparisons[factor][metric] = dict(
                    mean_paired_change_equal_round_weight=float(np.mean([v["change"] for v in differences])),
                    favorable_rounds=sum(direction*v["change"] > 0 for v in differences),
                    favorable_within_round_intervals=sum(
                        min(direction*x for x in v["paired_95pct"]) > 0 for v in differences))
        results[arm] = dict(rounds=rounds, all_steps=full_step_statistics(all_steps),
                            endpoint_vs_equal=comparisons, studied_checkpoints=len(endpoints))
    return results


def replication_figure(raw, results, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    installed = {f.name for f in font_manager.fontManager.ttflist}
    for font in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei"):
        if font in installed:
            plt.rcParams["font.family"] = font
            break
    plt.rcParams["axes.unicode_minus"] = False
    arms = sorted(results, key=lambda arm: -int(arm.removeprefix("b")))
    fig, axes = plt.subplots(3, len(arms), squeeze=False, figsize=(5.5*len(arms), 8.5),
                             sharey="row", layout="constrained")
    colors = ("#00766B", "#A95608", "#5754A5")
    for column, arm in enumerate(arms):
        settings = raw["design"]["settings"][arm]
        axes[0, column].set_title(f"全局 batch {int(arm[1:]):,}   ·   学习率 {settings['learning_rate']:.3g}", pad=9)
        for i, (label, row) in enumerate(results[arm]["rounds"].items()):
            color = colors[i % len(colors)]
            reports = raw["replications"][arm][label]
            steps = next(r["attribution"] for r in reports if r["rank"] == 0)
            gap = [100*(s["adam_projection"]["all"]["upper"] - s["adam_projection"]["all"]["combat"]) for s in steps]
            axes[0, column].plot([s["step"] for s in steps], gap, ".-", color=color, alpha=.85,
                                 markersize=3, lw=.9, label=f"第 {label} 轮")
            for panel, metric, sign in ((1, "upper_policy_gain", 1), (2, "combat_value_mse", -1)):
                ax = axes[panel, column]
                xs, ys, low, high = [], [], [], []
                for step, values in row["after_steps"].items():
                    delta = values[metric]["change_vs_equal"]["0.5"]
                    mean = sign*delta["change"]
                    a, b = sorted(sign*x for x in delta["paired_95pct"])
                    xs.append(int(step)); ys.append(mean)
                    low.append(mean-a); high.append(b-mean)
                line = np.asarray(xs, dtype=float) + (i-1)*xs[-1]*.012
                ax.errorbar(line, ys, yerr=np.maximum(0., [low, high]), marker="o", ms=4,
                            lw=1.1, capsize=2, color=color)
                ax.set_xticks(xs)
        for ax in axes[:, column]:
            ax.axhline(0, color="#65717C", ls="--", lw=.8, zorder=0)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", alpha=.16)
        axes[2, column].set_xlabel("本轮已完成的 Adam 步数")
    axes[0, 0].set_ylabel("上层贡献减普通战斗贡献\n（百分点）")
    axes[1, 0].set_ylabel("上层减半带来的\n上层 PPO 目标改善")
    axes[2, 0].set_ylabel("上层减半带来的\n普通战斗价值 MSE 下降")
    axes[0, 0].legend(loc="best", frameon=False, fontsize=8, ncols=3)
    fig.savefig(path, dpi=165, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", type=Path)
    parser.add_argument("--figure", type=Path, help="Plot full Adam replications and paired held-out improvements")
    args = parser.parse_args()
    raw = json.loads(gzip.decompress(args.samples.read_bytes()))
    if "replications" in raw:
        result = summarize_replications(raw["replications"])
        if args.figure:
            replication_figure(raw, result, args.figure)
    else:
        if args.figure:
            parser.error("--figure requires a full-step replication archive")
        result = {k: summarize(v) for k, v in raw["arms"].items()}
    print(json.dumps(result, indent=2, allow_nan=False))
