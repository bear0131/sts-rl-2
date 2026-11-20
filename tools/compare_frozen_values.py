"""Compare frozen value heads and upper action probabilities on identical whole-game trajectories."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

if __package__:
    from .analyze_branch_panel import estimate, resampled_means
else:
    from analyze_branch_panel import estimate, resampled_means


def join_scores(critic_blocks, donor_digest, critic_digests):
    """Join by game and phase, checking each scorer used the same state, return and legal actions."""
    if not critic_blocks or critic_blocks.keys() != critic_digests.keys():
        raise ValueError("incomplete critic panel")
    joined = {}
    expected_seeds = None
    selection_seed = None
    for name, blocks in critic_blocks.items():
        keys = set()
        for block in blocks:
            if (block["format"] != "sts2.frozen-trajectory-values/1" or block["donor"] != donor_digest
                    or block["critic"] != critic_digests[name]):
                raise ValueError("unexpected donor or critic")
            if selection_seed is None:
                selection_seed = block["selection_seed"]
            if block["selection_seed"] != selection_seed:
                raise ValueError("mixed state selection seeds")
            for item in block["observations"]:
                key = item["seed"], item["kind"]
                if key in keys:
                    raise ValueError("duplicate state from one game and phase")
                keys.add(key)
                state = {k: item[k] for k in ("kind", "step", "seed", "digest", "target", "legal")}
                row = joined.setdefault(key, dict(**state, predictions={}, probabilities={}))
                if any(row[k] != v for k, v in state.items()):
                    raise ValueError("different held-out state, return or legal actions")
                value = item["prediction"]
                if not np.isfinite(value) or not np.isfinite(row["target"]):
                    raise ValueError("nonfinite return or prediction")
                row["predictions"][name] = value
                if row["kind"] == "upper":
                    probs = item["probabilities"]
                    if (len(probs) != len(row["legal"]) or len(probs) < 2
                            or any(not np.isfinite(p) or p < 0 for p in probs)
                            or abs(sum(probs) - 1) > 2e-5):
                        raise ValueError("invalid legal action distribution")
                    row["probabilities"][name] = probs
        if expected_seeds is not None and keys != expected_seeds:
            raise ValueError("scorers did not cover the same games and phases")
        expected_seeds = keys
    return [joined[k] for k in sorted(joined)]


def summarize(rows, candidate, reference, draws=10000):
    result = {}
    for kind in ("upper", "combat", "anchor"):
        phase = [r for r in rows if r["kind"] == kind]
        if not phase:
            continue
        seeds = [r["seed"] for r in phase]
        if len(set(seeds)) != len(seeds):
            raise ValueError("expected at most one state per game and phase")
        target = np.array([r["target"] for r in phase])
        predictions = {name: np.array([r["predictions"][name] for r in phase])
                       for name in phase[0]["predictions"]}
        variance = float(target.var())
        stats = {}
        for name, values in predictions.items():
            error = values - target
            pred_var = float(values.var())
            covariance = float(np.mean((values - values.mean()) * (target - target.mean())))
            stats[name] = dict(mse=float(np.mean(error**2)), mean_error=float(error.mean()),
                               prediction_std=float(np.sqrt(pred_var)),
                               return_correlation=covariance / np.sqrt(variance * pred_var) if variance * pred_var > 0 else None,
                               calibration_slope=covariance / pred_var if pred_var > 0 else None,
                               residual_variance=float(error.var()),
                               explained_variance=float(1 - error.var() / variance) if variance > 0 else None)
        delta = (predictions[candidate] - target)**2 - (predictions[reference] - target)**2
        metrics = {"candidate_minus_reference_squared_error": delta}
        if kind == "upper":
            distributions = [(np.array(r["probabilities"][candidate]), np.array(r["probabilities"][reference]))
                             for r in phase]
            metrics["action_total_variation"] = [abs(a - b).sum() / 2 for a, b in distributions]
            metrics["same_most_probable_action"] = [a.argmax() == b.argmax() for a, b in distributions]
        bootstrap = resampled_means(np.column_stack(list(metrics.values())), np.zeros(len(phase), dtype=int),
                                    dict(bootstrap_seed=2035420177, bootstrap_draws=draws))
        result[kind] = dict(games=len(phase), mean_return=float(target.mean()), target_variance=variance,
                            values=stats, **{key: estimate(bootstrap[:, i]) for i, key in enumerate(metrics)})
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", type=Path)
    p.add_argument("candidate")
    p.add_argument("reference")
    args = p.parse_args()
    panel = json.loads(gzip.decompress(args.panel.read_bytes()))
    if panel["format"] != "sts2.frozen-critic-comparison/1":
        raise ValueError("unsupported frozen critic comparison")
    print(json.dumps({name: summarize(rows, args.candidate, args.reference)
                      for name, rows in panel["donors"].items()}, indent=2, allow_nan=False))
