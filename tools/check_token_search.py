"""Exercise the deployed search, behavior likelihood and both objectives on fresh live game roots."""

import argparse
from pathlib import Path
from time import perf_counter

import json
import numpy as np
import torch

from sts2.decision.upper_tokens import EXIT
from sts2.learning.token_ppo import TokenAgent, TokenConfig, device_obs
from sts2.learning.token_rollout import stacked
from sts2.search.token_search import TokenSearch
from sts2.session import Session


def check(checkpoint, seed, *, roots=4, from_checkpoint=False, repeats=1):
    if roots < 1 or repeats < 1:
        raise ValueError("roots and repeats must be positive")
    rng = np.random.default_rng(seed)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if from_checkpoint and roots > len(state["games"]):
        raise ValueError("requested more roots than saved environments")
    games = [Session(None) for _ in range(roots)]
    obs = []
    for i, game in enumerate(games):
        o = game.restore(state["games"][i]) if from_checkpoint else game.reset(seed + i)
        for _ in range(3000):
            legal = np.flatnonzero(o["combat_legal"])
            if (
                o["phase"][0] == EXIT
                and len(legal) > 1
                and not o["combat_exit_anchor"].any()
                and "Runic Dome" not in game.env.thick.gc.relic_ids()
            ):
                break
            o, _, term, trunc, _ = game.step(rng.choice(legal))
            if term or trunc:
                o = game.reset(None)
        else:
            raise RuntimeError("no independent multi-choice combat root found")
        obs.append(o)
    agent = TokenAgent(games[0].env.observation_space).cuda().eval()
    agent.load_state_dict(state["agent"])
    cfg = TokenConfig()
    search = TokenSearch(agent, cfg, rng)
    batch = stacked(obs)
    before = [g.env.export_training_state()["observation_sha256"] for g in games]
    times = []
    for _ in range(repeats):
        start = perf_counter()
        q, visits, counts = search(games, batch)
        torch.cuda.synchronize()
        times.append(perf_counter() - start)
    np.testing.assert_array_equal(
        visits.sum(1),
        np.where(batch["combat_is_boss"].any(1), cfg.boss_budget, cfg.normal_budget),
    )
    np.testing.assert_array_equal(visits > 0, batch["combat_legal"])
    assert before == [
        g.env.export_training_state()["observation_sha256"] for g in games
    ]

    def tensor(o):
        return device_obs(o, "cuda")

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        prior, pre = agent.teacher(tensor(batch))
        o = tensor(dict(batch, search_mean=q, search_seen=visits > 0))
        logits, post = agent.teacher(o)
        action = logits.float().softmax(1).multinomial(1)
        lp = logits.float().log_softmax(1).gather(1, action)
        repeated = agent.teacher(o)[0].float().log_softmax(1).gather(1, action)
        torch.testing.assert_close(lp, repeated, rtol=0.0, atol=0.0)
        torch.testing.assert_close(pre, post, rtol=0.0, atol=0.0)
        d = (logits.float() - prior.float())[o["combat_legal"].bool()]
    assert (
        counts["search_leaves"] == int(visits.sum())
        and counts["search_transitions"] > 0
    )
    if not torch.isfinite(d).all() or not d.abs().max() > 0:
        raise ValueError("conditioned actor does not respond to observed search")
    return dict(
        checkpoint_round=state["round"],
        seed=seed,
        boss_roots=int(batch["combat_is_boss"].any(1).sum()),
        search_seconds=times,
        counts=dict(counts),
        visits=visits.sum(1).tolist(),
        q_range=[float(q[visits > 0].min()), float(q[visits > 0].max())],
        max_logit_change=float(d.abs().max()),
        max_replay_error=float((lp - repeated).abs().max()),
        max_value_change=float((pre - post).abs().max()),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--seed", type=int, default=9221122)
    parser.add_argument("--roots", type=int, default=4)
    parser.add_argument("--from-checkpoint", action="store_true")
    parser.add_argument("--repeats", type=int, default=1)
    a = parser.parse_args()
    result = check(
        a.checkpoint,
        a.seed,
        roots=a.roots,
        from_checkpoint=a.from_checkpoint,
        repeats=a.repeats,
    )
    print(json.dumps(result, allow_nan=False), flush=True)
