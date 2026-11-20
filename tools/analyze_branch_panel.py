"""Compare frozen-anchor predictions using independent returns at matched game roots."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

import numpy as np


ARMS = ("natural", "forced", "search_chosen", "search_alternate")


def pack_shards(folder, design):
    """Pack four scout/leaf/forced/continuation result directories into an inspectable archive."""
    panel = dict(format="sts2.search-branch-distribution/1", policy=design["policy"], games=[], work={},
                 sample_order="Paired repeat IDs 0 through 3 in every live arm.")
    work = {name: Counter() for name in ("scout", "root_replay", "forced_to_exit", "continuations")}
    for i in range(4):
        root = folder / f"r{i}"
        scout_path, = root.glob("*/roots.json.gz")
        route_path, = root.glob("*/routes.json")
        index_path, = root.glob("*/index.json")
        work_path, = root.glob("*/work.json")
        scout = json.loads(gzip.decompress(scout_path.read_bytes()))
        routes, leaves, final = [json.loads(p.read_bytes()) for p in (route_path, index_path, work_path)]
        run = scout["rollout"]
        if any(p != design["policy"] for p in (run["model_digest"], routes["policy"], leaves["policy"], final["policy"])):
            raise ValueError("inconsistent policy across phases")
        work["scout"].update(dict(game_actions=run["environment_actions"], search_roots=run["search_roots"],
            search_leaves=run["search_leaves"], simulator_transitions=run["simulator_transitions"], optimizer_updates=run["updates"]))
        for key, metrics, actions in (("root_replay", leaves["work"], 0), ("forced_to_exit", routes["work"], routes["actions"]),
                                     ("continuations", final["work"], final["actions"])):
            work[key].update(dict(game_actions=actions, search_roots=metrics["roots"], search_leaves=metrics["simulations"],
                                  simulator_transitions=metrics["actual_transitions"], optimizer_updates=0))
        games = {r["seed"]: dict(r, shard=i) for r in scout["roots"]}
        covered = set()
        shard_actions = shard_searches = 0
        for path in sorted(work_path.parent.glob("wave-*.json")):
            wave = json.loads(path.read_bytes())
            samples = {}
            for item in wave["samples"]:
                key = item["seed"], item["arm"], item["repeat"]
                if key in samples:
                    raise ValueError("duplicate continuation")
                samples[key] = item
            for row in wave["roots"]:
                seed = row["seed"]
                if seed in covered:
                    raise ValueError("root appears in two continuation batches")
                covered.add(seed)
                game = games[seed]
                route = routes["routes"][str(row["slot"])]
                game.update(forced_route=route["suffix"], **{k: row[k] for k in ("arms", "control", "q", "reproduced")})
                for arm, detail in game["arms"].items():
                    if not detail["live"]:
                        continue
                    matched = [samples.pop((seed, arm, rep)) for rep in range(design["replicates_per_live_exit"])]
                    for dest, field in (("returns", "future_return"), ("wins", "win"), ("end_floors", "floor"),
                                        ("actions", "actions"), ("searches", "searches")):
                        detail[dest] = [r[field] for r in matched]
                    shard_actions += sum(detail["actions"])
                    shard_searches += sum(detail["searches"])
            if samples:
                raise ValueError("unassigned continuation")
        if (covered != {s for s, row in games.items() if "exclusion" not in row}
                or shard_actions != final["actions"] or shard_searches != final["work"]["roots"]):
            raise ValueError("incomplete result shard")
        sampled = [games[s] for s in covered]
        prefix = sum(r["root_step"] for r in sampled)
        work["root_replay"]["journal_replay_actions"] += prefix
        work["forced_to_exit"]["journal_replay_actions"] += prefix
        work["continuations"]["journal_replay_actions"] += prefix + sum(
            (r["exit_step"] - r["root_step"] if r["arms"]["natural"]["live"] else 0) +
            (len(r["forced_route"]) if r["arms"]["forced"]["live"] else 0) for r in sampled)
        work["continuations"]["transport_control_actions"] += 2 * sum(r["control"] is not None for r in sampled)
        panel["games"].extend(games.values())
    panel["work"] = {key: dict(c) for key, c in work.items()}
    return panel


def squared_mean(draws):
    """Unbiased squared conditional mean for independent repeats at one root."""
    draws = np.asarray(draws, dtype=np.float64)
    k = draws.shape[-1]
    if k < 2:
        raise ValueError("at least two independent repeats are required")
    return (draws.sum(axis=-1)**2 - (draws**2).sum(axis=-1)) / (k * (k-1))


def ev_columns(values, returns):
    """Additive moments for explained variance with within-root Monte Carlo variance removed."""
    target = returns.mean(axis=1)
    residual = values - target
    sampling_variance = returns.var(axis=1, ddof=1) / returns.shape[1]
    return np.column_stack((target, target**2, residual, residual**2, sampling_variance))


def explained_variance(means, n):
    target, target_sq, error, error_sq, noise = means.T
    corrected_var = (target_sq - target**2) * n / (n - 1) - noise
    corrected_error = (error_sq - error**2) * n / (n - 1) - noise
    return np.divide(corrected_var - corrected_error, corrected_var,
                     out=np.full_like(corrected_var, np.nan), where=corrected_var > 0)


def resampled_means(columns, shard, design):
    """Bootstrap independent games within each shard, retaining their arms and repeats."""
    rng = np.random.default_rng(design["bootstrap_seed"])
    shard = np.asarray(shard)
    strata = [np.flatnonzero(shard == s) for s in np.unique(shard)]
    values = [columns.mean(axis=0, keepdims=True)]
    remaining = design["bootstrap_draws"]
    while remaining:
        n = min(200, remaining)
        idx = np.concatenate([rng.choice(s, (n, len(s)), replace=True) for s in strata], axis=1)
        values.append(columns[idx].mean(axis=1))
        remaining -= n
    return np.concatenate(values)


def estimate(values):
    finite = values[1:][np.isfinite(values[1:])]
    ci = np.quantile(finite, [.025, .975]).tolist() if finite.size else [None, None]
    return dict(estimate=float(values[0]) if np.isfinite(values[0]) else None, ci95=ci)


def error_comparison(rows, original, alternative, design):
    both = [r for r in rows if all(r["arms"][a]["live"] for a in (original, alternative))]
    shard = [r["shard"] for r in both]
    values, draws = {}, {}
    for arm in (original, alternative):
        values[arm] = np.asarray([r["arms"][arm]["value"] for r in both])
        draws[arm] = np.asarray([r["arms"][arm]["returns"] for r in both])
    sections, by_arm = [], {}
    for arm in (original, alternative):
        v, g = values[arm], draws[arm]
        residual = v[:, None] - g
        metrics = np.column_stack((squared_mean(residual), residual.mean(axis=1), (residual**2).mean(axis=1),
                                   v, g.mean(axis=1), g.var(axis=1, ddof=1), ev_columns(v, g)))
        sections.append(metrics)
    means = resampled_means(np.column_stack(sections), shard, design)
    width = sections[0].shape[1]
    for offset, arm in enumerate((original, alternative)):
        block = means[:, width * offset:width * (offset + 1)]
        names = ["corrected_mse", "bias", "single_return_mse", "mean_prediction", "mean_return", "return_noise"]
        by_arm[arm] = {key: estimate(block[:, j]) for j, key in enumerate(names)}
        by_arm[arm]["corrected_ev"] = estimate(explained_variance(block[:, 6:], len(both)))
    prediction = values[alternative] - values[original]
    actual = draws[alternative] - draws[original]
    result = dict(roots=len(both), arms=by_arm,
                  alternative_minus_original_mse=estimate(means[:, width] - means[:, 0]),
                  alternative_minus_original_bias=estimate(means[:, width + 1] - means[:, 1]),
                  near_equal_predicted_roots=int((abs(prediction) <= 1e-6).sum()),
                  identical_exit_observations=sum(r["arms"][original]["digest"] == r["arms"][alternative]["digest"]
                                                  for r in both))
    result["within_root"] = advantage(prediction, actual, shard, design)
    strong = abs(prediction) >= .02
    if strong.sum() >= 2:
        result["within_root_abs_prediction_ge_002"] = advantage(prediction[strong], actual[strong],
                                                                 np.asarray(shard)[strong], design)
    return result


def advantage(predicted, draws, shard, design):
    observed = draws.mean(axis=1)
    gain = 2 * predicted * observed - predicted**2
    columns = np.column_stack((predicted, observed, abs(predicted), gain, predicted * observed, predicted**2,
                               np.sign(predicted) * observed, squared_mean(draws), squared_mean(draws-predicted[:, None])))
    means = resampled_means(columns, shard, design)
    result = dict(roots=len(predicted))
    for index, name in ((0, "mean_predicted_difference"), (1, "mean_observed_difference"),
                        (2, "mean_absolute_prediction"), (3, "mse_gain_over_equal"),
                        (6, "mean_observed_gain_following_higher_prediction"), (7, "equal_prediction_mse"),
                        (8, "predicted_difference_mse")):
        result[name] = estimate(means[:, index])
    result["calibration_slope_through_zero"] = estimate(np.divide(means[:, 4], means[:, 5],
        out=np.full(len(means), np.nan), where=means[:, 5] > 1e-14))
    return result


def four_way_errors(rows, design):
    shared = [r for r in rows if all(r["arms"][a]["live"] for a in ARMS)]
    columns = []
    for a in ARMS:
        residuals = np.array([r["arms"][a]["value"] - np.asarray(r["arms"][a]["returns"]) for r in shared])
        columns.append(squared_mean(residuals))
    means = resampled_means(np.column_stack(columns), [r["shard"] for r in shared], design)
    natural, forced, sim_chosen, sim_alternate = means.T
    return dict(roots=len(shared), corrected_mses={a: estimate(v) for a, v in zip(ARMS, means.T)},
                simulated_penalty_for_chosen=estimate(sim_chosen - natural),
                simulated_penalty_for_alternative=estimate(sim_alternate - forced),
                difference_in_differences=estimate((sim_alternate - forced) - (sim_chosen - natural)))


def floor_reference(rows):
    """Out-of-shard act and four-floor-bin means, on the primary matched roots."""
    paired = [r for r in rows if r["arms"]["natural"]["live"] and r["arms"]["search_alternate"]["live"]]
    shard = np.array([r["shard"] for r in paired])
    act = np.array([r["act"] for r in paired])
    floor_bin = np.array([r["floor"] // 4 for r in paired])
    result = {}
    for arm in ("natural", "search_alternate"):
        g = np.array([r["arms"][arm]["returns"] for r in paired])
        v = np.array([r["arms"][arm]["value"] for r in paired])
        baseline = np.empty(len(paired))
        for i in range(len(paired)):
            training_act = (shard != shard[i]) & (act == act[i])
            group = training_act & (floor_bin == floor_bin[i])
            baseline[i] = g[group if group.any() else training_act].mean()
        base_error = squared_mean(baseline[:, None] - g).mean()
        result[arm] = dict(corrected_mse=float(base_error),
                           mse_reduction_from_anchor=float(base_error - squared_mean(v[:, None] - g).mean()))
    return result


def summarize(panel, design):
    rows = [r for r in panel["games"] if "exclusion" not in r]
    if len({r["seed"] for r in panel["games"]}) != design["scout_game_count"]:
        raise ValueError("scout seeds repeated or missing")
    k = design["replicates_per_live_exit"]
    samples = 0
    ends = {}
    for arm in ARMS:
        ends[arm] = dict(Counter(r["arms"][arm]["outcome"] for r in rows))
        for r in rows:
            branch = r["arms"][arm]
            if len(branch.get("returns", [])) != k * int(branch["live"]):
                raise ValueError("missing or surplus continuations for a branch")
            samples += len(branch.get("returns", []))
    search_diffs = [abs(v["native_value"] - v["restored_value"]) for r in rows
                    for a, v in r["arms"].items() if a.startswith("search_") and v["live"]]
    controls = [r["control"] for r in rows if r["control"] is not None]
    contrasts = [("natural", "search_alternate"), ("natural", "forced"),
                 ("natural", "search_chosen"), ("search_chosen", "search_alternate"), ("forced", "search_alternate")]
    # Sensitivity to alternatives explicitly rejected by the deployed search-value filter.
    rejected = [r for r in rows if r["q"][r["legal"].index(r["alternate"])] <
                max(r["q"]) - design["action_value_tolerance"]]
    return dict(format="sts2.search-branch-distribution.summary/1", policy=design["policy"],
                games=len(panel["games"]), roots=len(rows), continuations=samples, outcomes=ends,
                reproduced_root_choices=sum(r["reproduced"] for r in rows),
                transport=dict(controls=len(controls), before_differences=dict(Counter(k for r in controls for k in r["before"])),
                               after_differences=dict(Counter(k for r in controls for k in r["after"])),
                               learned_gpu_scores=len(search_diffs), max_absolute_score_discrepancy=max(search_diffs),
                               p99_absolute_score_discrepancy=float(np.quantile(search_diffs, .99))),
                contrasts={a + "_to_" + b: error_comparison(rows, a, b, design) for a, b in contrasts},
                four_way=four_way_errors(rows, design),
                exploratory_outside_root_value_filter=error_comparison(rejected, "natural", "search_alternate", design),
                exploratory_floor_reference=floor_reference(rows),
                work=panel["work"])


def calibration_figure(panel, path, design):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    for family in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei"):
        if family in fonts:
            plt.rcParams["font.family"] = family
            break
    plt.rcParams["axes.unicode_minus"] = False
    rng = np.random.default_rng(design["bootstrap_seed"])
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.35), layout="constrained")
    rows = [r for r in panel["games"] if "exclusion" not in r]

    def curve(ax, x, y, bins, color, marker, label):
        points = []
        for ids in bins:
            if not len(ids):
                continue
            vals = y[ids]
            ci = np.quantile(rng.choice(vals, (3000, len(vals)), replace=True).mean(axis=1), [.025, .975])
            points.append((x[ids].mean(), vals.mean(), *ci))
        xbar, ybar, low, high = np.asarray(points).T
        ax.errorbar(xbar, ybar, yerr=[np.maximum(0, ybar-low), np.maximum(0, high-ybar)],
                    fmt=marker, color=color, label=label, capsize=3, markersize=5, linewidth=1.45)

    left, right = axes
    both = [r for r in rows if r["arms"]["natural"]["live"] and r["arms"]["search_alternate"]["live"]]
    for a, color, mark, label in (("natural", "#23766A", "o-", "实际走到的出口"),
                                  ("search_alternate", "#B15332", "s--", "搜索中未选动作的出口")):
        x = np.array([r["arms"][a]["value"] for r in both])
        y = np.array([np.mean(r["arms"][a]["returns"]) for r in both])
        curve(left, x, y, np.array_split(np.argsort(x), 8), color, mark, label)
    left.set(title=f"出口估值与整局回报（{len(both)} 个配对局面）", xlabel="锚点预测的剩余奖励", ylabel="续局实测的平均剩余奖励")
    left.legend(loc="upper left", fontsize=9, frameon=False)
    both = [r for r in rows if r["arms"]["search_chosen"]["live"] and r["arms"]["search_alternate"]["live"]]
    x = np.array([r["arms"]["search_alternate"]["value"]-r["arms"]["search_chosen"]["value"] for r in both])
    y = np.array([np.mean(np.subtract(r["arms"]["search_alternate"]["returns"], r["arms"]["search_chosen"]["returns"])) for r in both])
    group = np.digitize(x, [-.06, -.02, -.005, .005])
    curve(right, x, y, [np.flatnonzero(group == i) for i in range(5)], "#385985", "o", None)
    right.set(title=f"同一搜索世界内的动作差（{len(both)} 个局面）",
              xlabel="预测分差（未选动作减已选动作）", ylabel="实测剩余奖励差")
    right.axhline(0, color="#90959b", lw=.7)
    for ax in axes:
        if ax is left:
            low = min(ax.get_xlim()[0], ax.get_ylim()[0])
            high = max(ax.get_xlim()[1], ax.get_ylim()[1])
            ax.set_ylim(low, high)
        else:
            low, high = ax.get_xlim()
        ax.plot([low, high], [low, high], color="#899197", linestyle=":", linewidth=1.1, zorder=0)
        ax.set_xlim(low, high)
        ax.grid(axis="y", alpha=.16)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=165, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("panel", "design", "output"):
        p.add_argument(arg, type=Path)
    p.add_argument("--shards", type=Path, help="Pack native output shards into PANEL before analysis.")
    p.add_argument("--figure", type=Path, help="Write the observed absolute-value and within-root calibration curves.")
    args = p.parse_args()
    design = json.loads(args.design.read_bytes())
    if args.shards:
        panel = pack_shards(args.shards, design)
        args.panel.write_bytes(gzip.compress(json.dumps(panel, separators=(",", ":"), allow_nan=False).encode(), mtime=0))
    else:
        panel = json.loads(gzip.decompress(args.panel.read_bytes()))
    summary = summarize(panel, design)
    args.output.write_text(json.dumps(summary, allow_nan=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    if args.figure:
        calibration_figure(panel, args.figure, design)
