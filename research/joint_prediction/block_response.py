"""Read-only test of the response to one more point of dexterity under Frail.

Uses genuine executed and counterfactual states. The input interventions are
sensitivity tests, never new simulator transitions or training targets. The
integer rule is only a diagnostic reference for a single direct block grant.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from prediction_panel import digest, load, unpack_panel


def grant(base, dex):
    """BattleContext::calculateCardBlock for a single grant with Frail and no No Block."""
    return np.maximum(0, base + dex) * 3 // 4


def indices(ds, defend):
    obs, act = ds["obs"], ds["act_idx"]
    rows = np.arange(len(act))
    verb = obs["legal_verb"][rows, act]
    play = rows[np.isin(verb, (1, 2))]
    slot = obs["legal_src"][play, act[play]].astype(np.int64)
    if np.any((slot < 0) | (slot >= obs["n_hand"][play])):
        raise ValueError("Invalid legal hand action")
    player = obs["player_flt"][play]
    card = obs["hand_id"][play, slot]
    # Frail is active, not just applied. Exclude No Block in the metadata check.
    use = (card == defend) & (player[:, 30] > 0) & (player[:, 116] == 0)
    base = np.rint(obs["hand_flt"][play, slot, 7] * 50).astype(int)
    if not np.isin(base[use], (5, 8)).all():
        raise ValueError("Expected base 5 or 8 on Defend_R")
    return play[use], base[use]


def select(ds, idx):
    unique, inv = np.unique(ds["pref_idx"][idx], return_inverse=True)
    return dict(n_rows=len(idx), pref_idx=inv, act_idx=ds["act_idx"][idx],
                prefixes={k: v[unique] for k, v in ds["prefixes"].items()},
                obs={k: v[idx] for k, v in ds["obs"].items()})


def extract(path, arm, defend, names):
    ds = unpack_panel(path, arm)
    rows, base = indices(ds, defend)
    with np.load(path, allow_pickle=False) as z:
        if int(z["games"]) <= 0 or np.any((z[arm+"_game_id"] < 0) | (z[arm+"_game_id"] >= int(z["games"]))):
            raise ValueError("Game id outside the panel")
        x, y = z[arm+"_cur"][rows], z[arm+"_nxt"][rows]
        valid = z[arm+"_mask"][rows, names.index("p_block")].astype(bool)
        game = z[arm+"_game_id"][rows].astype(np.int64) + int(z["first_seed"])

    def field(key):
        return x[:, names.index(key)]

    p = ds["obs"]["player_flt"][rows]
    if not (np.allclose(p[:, 0]*50, field("p_block"), atol=.0001)
            and np.allclose(p[:, 1]*5, np.log1p(field("p_block")), atol=.0001)
            and np.array_equal(np.rint(p[:, 30]*10), field("p_frail"))
            and np.array_equal(np.rint(p[:, 111]*10), field("p_dex"))):
        raise ValueError("Public fields do not match panel layout")
    keep = field("p_no_block") == 0
    meta = dict(idx=rows, game=game, base=base, cur=field("p_block"), dex=field("p_dex"),
                valid=valid, target=y[:, names.index("p_block")],
                same_turn=(field("p_turn") == y[:, names.index("p_turn")]))
    return select(ds, rows[keep]), {k: v[keep] for k, v in meta.items()}


def edits(ds, predict):
    """Only player_flt columns 0,1 (both encodings of block), 30 or 111 vary."""
    o = ds["obs"]
    n = ds["n_rows"]
    if n == 0:
        return {k: np.empty(0) for k in ("ref", "block1", "frail1", "dex1", *range_names())}
    ref = predict(ds)
    test = o.copy()
    for name, lo, hi in (("player_flt", 225, 227), ("hand_flt", 14, 17),
                         ("enemy_flt", 62, 63), ("select_flt", 5, 7), ("legal_act_flt", 0, None)):
        test[name] = o[name].copy()
        test[name][..., lo:hi] += 7.77
    if not np.array_equal(ref, predict(dict(ds, obs=test))):
        raise ValueError("Changing preview fields moved the prediction")
    res = {"ref": ref}
    for key in ("block1", "frail1", "dex1", *range_names()):
        p = o["player_flt"].copy()
        if key == "block1":
            b = np.rint(p[:, 0]*50) + 1
            p[:, 0], p[:, 1] = b/50, np.log1p(b)/5
        elif key == "frail1":
            p[:, 30] = (np.rint(p[:, 30]*10) + 1) / 10
        elif key == "dex1":
            p[:, 111] = (np.rint(p[:, 111]*10) + 1) / 10
        else:
            p[:, 111] = int(key[1:]) / 10
        res[key] = predict(dict(ds, obs=dict(o, player_flt=p)))
    if any(a.shape != (n,) or not np.isfinite(a).all() for a in res.values()):
        raise ValueError("Invalid edited predictions")
    return res


def range_names():
    return [f"d{k}" for k in range(5)]


def phase(scores, base):
    """Every row sees all four positions in the same context.

    One increase of dexterity leaves the direct grant flat, the other three
    add one. Keep endpoint rounding distinct from rounding the response.
    """
    if scores.shape != (len(base), 5) or not np.isfinite(scores).all():
        raise ValueError("One finite prediction per dexterity level required")
    expected = np.diff(grant(base[:, None], np.arange(5)), axis=1)
    if not np.all((expected == 0).sum(1) == 1):
        raise ValueError("Each sweep must have precisely one flat step")
    delta = np.diff(scores, axis=1)
    ok = np.diff(np.rint(scores), axis=1) == expected
    flat = expected == 0

    def reduce(x, mask):
        return (x * mask).sum(1) / mask.sum(1)

    return dict(flat=reduce(delta, flat), rise=reduce(delta, ~flat),
                flat_rounded=reduce(ok, flat), rise_rounded=reduce(ok, ~flat),
                sequence=ok.all(1))


def summary(data):
    z = data
    base, dex = z["base"], z["dex"]
    pred = np.column_stack([z[k] for k in range_names()])
    measures = phase(pred, base)
    measures["contrast"] = measures["rise"] - measures["flat"]
    active = z["valid"] & z["same_turn"]
    natural = active & (z["target"] - z["cur"] == grant(base, dex))
    result = {}
    for name, take in (("all_inputs", np.ones(len(base), dtype=bool)),
                       ("same_turn", active), ("grant_matches", natural),
                       ("base5_dex0", natural & (base == 5) & (dex == 0)),
                       ("base8_dex0", natural & (base == 8) & (dex == 0))):
        if not take.any():
            result[name] = dict(n=0)
            continue
        game, inv = np.unique(z["game"][take], return_inverse=True)
        r = dict(n=int(take.sum()), games=len(game))
        r.update({k: float(v[take].mean()) for k, v in measures.items()})
        r["block_response"] = float((z["block1"]-z["ref"])[take].mean())
        r["extra_frail_abs_response"] = float(abs(z["frail1"]-z["ref"])[take].mean())
        r["dex_response"] = float((z["dex1"]-z["ref"])[take].mean())
        if name != "all_inputs":
            r["natural_exact"] = float((np.rint(z["ref"][take]) == z["target"][take]).mean())
            r["natural_bias"] = float((z["ref"][take]-z["target"][take]).mean())
        if len(game) > 1:
            w = np.random.default_rng(1225).multinomial(len(game), np.full(len(game), 1/len(game)), size=5000)
            draws = w @ np.bincount(inv, weights=measures["contrast"][take])
            r["contrast_ci95"] = np.percentile(draws / (w @ np.bincount(inv)), [2.5, 97.5]).tolist()
        result[name] = r
    return result


def read_raw(path):
    """Support trusted compact checkpoints and locally copied committed rank 0."""
    import torch
    state = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    if "args" not in state:
        folder = path.parent.parent
        proof = json.loads((folder / "rolling_integrity.json").read_bytes())
        manifest = (folder / "launch_manifest.json").read_bytes()
        if (path.parent.name != "rank0" or state["round"] != proof["round"]
                or digest(path) != next(r["sha256"] for r in proof["ranks"] if r["rank"] == 0)
                or hashlib.sha256(manifest).hexdigest() != proof["context"]["launch_manifest.json"]):
            raise ValueError("Rolling checkpoint mismatch")
        opts = json.loads(manifest)["argv"]
        enc, head = "res_swiglu_ms_fres", "fp32_swiglu_res"
        if not {"--pred-sub-mode=joint_pred91", "--sparse-final", f"--pred91-enc-mode={enc}",
                f"--pred91-head-mode={head}"}.issubset(opts):
            raise ValueError("Unsupported rolling model layout")
        state["args"] = dict(pred91_enc_mode=enc, pred91_head_mode=head, sparse_final=True)
    return state


def run(ck, panels, output, device, defend):
    from sts2.v2 import pred91_addon as pa
    m = load(read_raw(ck), "raw", device)
    names = list(pa.TARGET_NAMES_91)

    def predict(ds):
        return pa.predict_all_91_teacher(m, ds, None, device, use_bf16=False,
                                        batch_size=192)[:, names.index("p_block")]

    if len({p.name for p in panels}) != len(panels):
        raise ValueError("Panel names must be unique")
    report = dict(model_sha=digest(ck), panels={p.name: digest(p) for p in panels})
    intervals = []
    for path in panels:
        with np.load(path) as d:
            s = int(d["first_seed"])
            intervals.append((s, s+int(d["games"])))
    if any(b > c for (_, b), (c, _) in zip(sorted(intervals), sorted(intervals)[1:])):
        raise ValueError("Panels overlap")
    output.mkdir(exist_ok=False, parents=True)
    for arm in ("ex", "cf"):
        rows = []
        for path in panels:
            ds, meta = extract(path, arm, defend, names)
            rows.append(dict(**meta, **edits(ds, predict)))
            print(path.name, arm, ds["n_rows"], flush=True)
            del ds
        merged = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
        np.savez(output / f"{arm}.npz", **merged)
        report[arm] = summary(merged)
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    import torch
    from sts2.game.cards_vocab import CARD_VOCAB
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ckpt", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("panels", type=Path, nargs="+")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    run(args.ckpt, args.panels, args.output, torch.device(args.device), CARD_VOCAB.index("Defend_R"))
