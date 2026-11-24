"""Compare true and within-root shuffled search inputs on a frozen rollout boundary."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch


@torch.no_grad()
def compare(path, permutations=32):
    from sts2.checkpoint import observation_digest
    from sts2.learning.token_ppo import TokenAgent, TokenConfig, device_obs
    from sts2.learning.token_rollout import stacked
    from sts2.search.token_search import TokenSearch
    from sts2.session import Session
    from sts2.token_train import weight_vector

    torch.set_num_threads(1)
    state = torch.load(path, map_location="cpu", weights_only=False)
    sig, rank = state["signature"], state["rank"]
    precision = state.get("precision", {})
    rollout_bf16 = precision.get("rollout_teacher", "bfloat16") == "bfloat16"
    cfg = TokenConfig(**sig["config"])
    games = [
        Session(None, split_targets=True) if sig.get("split_targets") else Session(None)
        for _ in state["games"]
    ]
    try:
        observations = [
            g.restore(s) for g, s in zip(games, state["games"], strict=True)
        ]
        assert all(
            observation_digest(o) == s["visible_observation_sha256"]
            for o, s in zip(observations, state["games"], strict=True)
        )
        batch = stacked(observations)
        model = (
            TokenAgent.from_checkpoint(games[0].env.observation_space, state)
            .cuda()
            .eval()
        )
        digest = hashlib.sha256(weight_vector(model).numpy()).hexdigest()
        report = json.loads(path.with_name(f"round-{state['round']}.json").read_bytes())
        assert digest == report["weight_sha256"]
        native_rng = np.random.default_rng()
        native_rng.bit_generator.state = state["rng"][-2]
        engine = TokenSearch(model, cfg, native_rng)
        engine.bf16_prefix = precision.get("search_teacher", "bfloat16") == "bfloat16"
        try:
            q, visits, counts = engine(games, batch)
            held, held_visits, _ = engine(games, batch)
            assert np.array_equal(visits > 0, held_visits > 0)
        finally:
            engine.close()
    finally:
        for game in games:
            game.close()
    rng = np.random.default_rng([133780, rank])
    ids = np.flatnonzero(visits.any(1))
    rows = []
    for group in np.array_split(ids, max(1, (len(ids) + 15) // 16)):
        if not len(group):
            continue
        x = device_obs({k: v[group] for k, v in batch.items()}, "cuda")
        legal = visits[group] > 0
        assert np.array_equal(legal, batch["combat_legal"][group])

        def policy(scores=None):
            inp = (
                x
                if scores is None
                else dict(
                    x,
                    search_mean=torch.as_tensor(scores, device="cuda"),
                    search_seen=x["combat_legal"].bool(),
                )
            )
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=rollout_bf16):
                logits = model.teacher(inp)[0]
            return logits.double().softmax(1).cpu().numpy()

        actual = q[group]
        prior, full = policy(), policy(actual)
        choices = [np.flatnonzero(mask) for mask in legal]
        random_p = []
        for _ in range(permutations):
            shuffled = actual.copy()
            for i, buttons in enumerate(choices):
                shuffled[i, buttons] = rng.permutation(actual[i, buttons])
            random_p.append(policy(shuffled))
        random_p = np.stack(random_p)
        for i, slot in enumerate(group):
            buttons = choices[i]
            p, f, noise = (
                prior[i, buttons],
                full[i, buttons],
                random_p[:, i][:, buttons],
            )
            score, h = actual[i, buttons], held[slot, buttons]
            best = score == score.max()
            rows.append(
                dict(
                    slot=int(slot),
                    action_ids=buttons.tolist(),
                    search_q=score.tolist(),
                    independent_q=h.tolist(),
                    prior=p.tolist(),
                    actions=len(buttons),
                    visits=int(visits[slot].sum()),
                    range=float(np.ptp(score)),
                    prior_conflict=bool(not best[p.argmax()]),
                    prior_best=float(p[best].sum()),
                    real_best=float(f[best].sum()),
                    noise_best=float(noise[:, best].sum(1).mean()),
                    tv_prior=float(abs(f - p).sum() / 2),
                    tv_noise=float(abs(f - noise).sum(1).mean() / 2),
                    flip_prior=float(f.argmax() != p.argmax()),
                    flip_noise=float((noise.argmax(1) != f.argmax()).mean()),
                    gain_self=float((f - noise.mean(0)) @ score),
                    gain_held=float((f - noise.mean(0)) @ h),
                    possible_held=float(h.max() - p @ h),
                )
            )
    return dict(
        run=sig["run_id"],
        round=state["round"],
        rank=rank,
        weights=digest,
        permutations=permutations,
        search_leaves_per_pass=counts["search_leaves"],
        rows=rows,
    )


def summarize(parts):
    if (
        len({(p["weights"], p["round"], p["run"], p["permutations"]) for p in parts})
        != 1
    ):
        raise ValueError("expected one model and experimental design")
    rows = [r for part in parts for r in part["rows"]]
    rng = np.random.default_rng(78139)

    def metrics(sub):
        if not sub:
            return {"roots": 0}
        sampled = rng.integers(len(sub), size=(6000, len(sub)))
        result = {"roots": len(sub)}
        for key in (
            "prior_best",
            "real_best",
            "noise_best",
            "tv_prior",
            "tv_noise",
            "flip_prior",
            "flip_noise",
            "gain_self",
            "gain_held",
            "possible_held",
        ):
            x = np.array([r[key] for r in sub])
            result[key] = [
                float(x.mean()),
                *np.percentile(x[sampled].mean(1), [2.5, 97.5]).tolist(),
            ]
        return result

    return dict(
        run=parts[0]["run"],
        round=parts[0]["round"],
        weights=parts[0]["weights"],
        ranks=[p["rank"] for p in parts],
        shuffles=parts[0]["permutations"],
        leaves=sum(p["search_leaves_per_pass"] for p in parts) * 2,
        all=metrics(rows),
        nonflat=metrics([r for r in rows if r["range"] > 0]),
        conflict=metrics([r for r in rows if r["prior_conflict"]]),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    args.output.write_text(json.dumps(compare(args.checkpoint), allow_nan=False))
