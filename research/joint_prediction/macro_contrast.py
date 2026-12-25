"""Report both outcomes of a common-start joint macro batch comparison.

Online episodes can diverge after the first update. Resample contiguous time
blocks independently in A and B. Prediction counts on the identical held-out
games are paired, including all unplayed actions from each game. Intervals do
not include the variance of a second pair of training runs.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from macro_window import MacroWindow
from window_accuracy import _validate


def _rates(rows, skip, rng, draws):
    arr = np.asarray([[r["ep_n"], r["ep_hw"]] for r in rows[skip:]])
    if arr.dtype.kind not in "iu" or np.any(arr < 0) or np.any(arr[:, 1] > arr[:, 0]):
        raise ValueError("Non-integer or impossible online counts")
    blocks = arr.reshape(-1, 16, 2).sum(axis=1)
    if not np.all(blocks[:, 0]):
        raise ValueError("Time block has no completed games")
    n, h = map(int, blocks.sum(axis=0))
    w = rng.multinomial(len(blocks), np.full(len(blocks), 1 / len(blocks)), size=draws)
    games, wins = (w @ blocks).T
    return dict(games=n, heart_wins=h, rate_pct=100*h/n), wins/games


def online(window, control, trial, *, draws=15000, seed=1225):
    """Report full verified ledgers and the preselected 16-round burn-in analysis."""
    totals = dict(a=window.summarize(control, trial=False),
                  b=window.summarize(trial, trial=True))
    result = dict(start=window.start, end=window.end, ledgers=totals, seed=seed, draws=draws)
    for label, skip in [("after_16", 16), ("all_rounds", 0)]:
        rng = np.random.default_rng(seed)
        a, rates_a = _rates(control, skip, rng, draws)
        b, rates_b = _rates(trial, skip, rng, draws)
        ci = np.quantile(100*(rates_b-rates_a), [.025, .975]).tolist()
        result[label] = dict(a=a, b=b, delta_pp=b["rate_pct"]-a["rate_pct"], ci95_pp=ci)
    return result


def panel(window, start, control, trial, *, draws=5000, seed=1225):
    """Compare a common starting checkpoint and two endpoints scored vs one reference."""
    anchors, a, b = (_validate(x) for x in (start, control, trial))
    if (any(x["model"] != "raw" or x["panels"] != start["panels"]
            or x["model_sha"][0] != start["model_sha"][0]
            for x in (start, control, trial))
            or any(x["rounds"] != [start["rounds"][0], window.end] for x in (control, trial))
            or start["rounds"][1] != window.start
            or len({x["model_sha"][1] for x in (start, control, trial)}) != 3
            or anchors.keys() != a.keys() or a.keys() != b.keys() or "changed" not in a):
        raise ValueError("Mismatched models or held-out evaluation")
    size = sum(x["games"] for x in start["panels"])
    w = np.random.default_rng(seed).multinomial(size, np.full(size, 1 / size), size=draws)
    result = {arm: {} for arm in ("ex", "cf", "combined")}
    for name, s in anchors.items():
        x, y = a[name], b[name]
        if not (np.array_equal(s[..., :2], x[..., :2]) and np.array_equal(s[..., :2], y[..., :2])):
            raise ValueError("Panel denominators or reference hits disagree")
        rows = np.stack([s[..., 0], s[..., 2], x[..., 2], y[..., 2]], axis=-1)
        for arm, table in zip(result, (rows[0], rows[1], rows.sum(0))):
            n, hs, ha, hb = map(int, table.sum(0))
            active = int(np.count_nonzero(table[:, 0]))
            cell = result[arm][name] = dict(n=n, games=active, hits=[hs, ha, hb])
            if n:
                cell.update(rates_pct=[100*h/n for h in (hs, ha, hb)],
                            gains_pp=[100*(h-hs)/n for h in (ha, hb)], delta_pp=100*(hb-ha)/n)
            if active >= 2:
                den, num = (w @ np.stack([table[:, 0], table[:, 3]-table[:, 2]], axis=1)).T
                ok = den > 0
                cell["valid_draws"] = int(ok.sum())
                if ok.any():
                    cell["ci95_pp"] = np.quantile(100*num[ok]/den[ok], [.025, .975]).tolist()
    return dict(start=window.start, end=window.end, panels=start["panels"], seed=seed,
                draws=draws, models=[x["model_sha"][1] for x in (start, control, trial)],
                metrics=result)


def compare(window, a_rows, b_rows, fork, a_panel, b_panel):
    play = online(window, a_rows, b_rows)
    pred = panel(window, fork, a_panel, b_panel)
    p = pred["metrics"]["combined"]["changed"]
    wr = play["after_16"]
    passed = (wr["delta_pp"] >= .5 and wr["ci95_pp"][0] > 0 and
              p["delta_pp"] >= .1 and "ci95_pp" in p and p["ci95_pp"][0] > 0)
    return dict(online=play, prediction=pred, primary_thresholds_passed=passed)


def _load(path):
    return json.loads(path.read_bytes())


def _rows(path, start, end):
    with path.open("rb") as f:
        return [r for line in f if line.strip() and start < (r := json.loads(line))["round"] <= end]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("ledger_a", "ledger_b", "panel_start", "panel_a", "panel_b"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    fork = _load(args.panel_start)
    r0 = fork["rounds"][1]
    anchor, = _rows(args.ledger_a, r0-1, r0)
    win = MacroWindow(r0, anchor["global_timesteps"], anchor["ema_updates"], anchor["joint_scale_retries"])
    report = compare(win, _rows(args.ledger_a, r0, win.end), _rows(args.ledger_b, r0, win.end),
                     fork, _load(args.panel_a), _load(args.panel_b))
    print(json.dumps(report, allow_nan=False))
