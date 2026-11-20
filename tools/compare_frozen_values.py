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


def paired_tail_substitution(rows, critic, cutoff_kind, example_seed=None):
    """Replace a later realized tail with its frozen V on the same factual game."""
    games = {}
    for r in rows:
        kind = r["kind"]
        if kind not in ("upper", cutoff_kind):
            continue
        states = games.setdefault(r["seed"], {})
        if kind in states:
            raise ValueError("duplicate state of the same kind in a game")
        states[kind] = r
    pairs = []
    example = None
    for seed, states in sorted(games.items()):
        if "upper" not in states or cutoff_kind not in states:
            continue
        upper, cut = states["upper"], states[cutoff_kind]
        if upper["step"] >= cut["step"]:
            raise ValueError("the cutoff must follow the upper state in the same game")
        actual = upper["target"]
        prefix = actual - cut["target"]
        substituted = prefix + cut["predictions"][critic]
        prediction = upper["predictions"][critic]
        pairs.append((actual, substituted, prediction))
        if seed == example_seed:
            example = dict(seed=seed, upper_step=upper["step"], cutoff_step=cut["step"],
                           observed_prefix=prefix, observed_tail=cut["target"], estimated_tail=cut["predictions"][critic],
                           terminal_target=actual, substituted_target=substituted, upper_value=prediction)
    if not pairs:
        raise ValueError("no paired observations")
    actual, substituted, prediction = np.asarray(pairs, dtype=np.float64).T
    change = substituted - actual
    correlation = None
    if actual.std() and substituted.std():
        correlation = float(np.corrcoef(actual, substituted)[0, 1])
    result = dict(games=len(pairs), tail_bias=float(change.mean()),
                  mean_absolute_label_change=float(np.abs(change).mean()),
                  label_rmse=float(np.sqrt(np.mean(change**2))),
                  upper_vs_terminal_mse=float(np.mean((prediction-actual)**2)),
                  upper_vs_truncated_mse=float(np.mean((prediction-substituted)**2)),
                  estimated_and_full_label_correlation=correlation)
    if example is not None:
        result["example"] = example
    return result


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
    p.add_argument("candidate", nargs="?")
    p.add_argument("reference", nargs="?")
    p.add_argument("--tail-substitution", action="store_true",
                   help="Pair an upper decision with a later real cutoff and score both targets.")
    p.add_argument("--example-seed", type=int)
    args = p.parse_args()
    panel = json.loads(gzip.decompress(args.panel.read_bytes()))
    if panel["format"] != "sts2.frozen-critic-comparison/1":
        raise ValueError("unsupported frozen critic comparison")
    if args.tail_substitution:
        scores = {name: {kind: paired_tail_substitution(rows, name, kind, args.example_seed)
                         for kind in ("combat", "anchor")} for name, rows in panel["donors"].items()}
    else:
        if not args.candidate or not args.reference:
            p.error("specify a candidate and reference or select --tail-substitution")
        scores = {name: summarize(rows, args.candidate, args.reference) for name, rows in panel["donors"].items()}
    print(json.dumps(scores, indent=2, allow_nan=False))
