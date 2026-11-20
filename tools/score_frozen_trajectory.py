"""Score multiple critics on the same held-out observations and realized terminal returns."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch


def select_states(model, row, selection_seed):
    from sts2.checkpoint import observation_digest
    from sts2.game import vocab
    from sts2.session import Session
    if __package__:
        from .paired_exit_returns import replay_step
    else:
        from paired_exit_returns import replay_step

    def sample(kind, step, obs, cumulative, legal=None):
        return ({k: v.copy() for k, v in obs.items()},
                dict(kind=kind, step=step, seed=row["seed"], digest=observation_digest(obs),
                     target=row["game_return"] - cumulative, legal=legal))

    game = Session(model)
    rng = np.random.default_rng([selection_seed, row["seed"]])
    states = {}
    choices_seen = 0
    cumulative = 0.
    try:
        obs = game.reset(row["seed"])
        end = row.get("exit_step", row["root_step"])
        for i in range(end + 1):
            if i == row["root_step"]:
                if observation_digest(obs) != row["root_digest"] or abs(cumulative - row["root_total"]) > 1e-9:
                    raise ValueError("replayed decision differs from the held-out game")
                states["combat"] = sample("combat", i, obs, cumulative)
            elif i < row["root_step"] and obs["phase"][0] != vocab.PHASE_VOCAB_INDEX["combat"]:
                legal = np.flatnonzero(game.env.action_masks()).tolist()
                if len(legal) > 1:
                    choices_seen += 1
                    if rng.integers(choices_seen) == 0:
                        states["upper"] = sample("upper", i, obs, cumulative, legal)
            if i == end:
                if "exit_step" in row:
                    if (not obs["combat_exit_anchor"].any() or observation_digest(obs) != row["exit_digest"]
                            or abs(cumulative - row["exit_total"]) > 1e-9):
                        raise ValueError("replayed anchor differs from its natural exit")
                    states["anchor"] = sample("anchor", i, obs, cumulative)
                break
            obs, reward = replay_step(game, row["journal"][i])
            cumulative += reward
        return list(states.values())
    finally:
        game.close()


def score(checkpoint, donor, selection_seed):
    from sts2.checkpoint import Generation
    from sts2.learning.collect import stack
    from sts2.policy import restore_policy
    from sts2.search.support import state_digest

    torch.set_num_threads(1)
    generation = Generation(checkpoint)
    layout = generation.rank(0)["model"]
    core, _ = restore_policy(generation, device="cpu", optimizer=False)
    wrapper = torch.nn.Module()
    wrapper.core = core
    wrapper.eval()
    rows = []
    pending = []

    def flush():
        tensors = {k: torch.as_tensor(v) for k, v in stack([o for o, _ in pending]).items()}
        logits, values = core.actor_critic(tensors)
        for i, (_, item) in enumerate(pending):
            item["prediction"] = float(values[i].item())
            if item["legal"] is not None:
                item["probabilities"] = logits[i, item["legal"]].softmax(dim=0).tolist()
            rows.append(item)
        pending.clear()

    with torch.inference_mode():
        for r in donor["roots"]:
            if "exclusion" in r:
                continue
            pending.extend(select_states(layout, r, selection_seed))
            if len(pending) >= 32:
                flush()
        if pending:
            flush()
    return dict(format="sts2.frozen-trajectory-values/1", critic=state_digest(wrapper.state_dict()),
                donor=donor["rollout"]["model_digest"], first_seed=donor["rollout"]["seed"],
                selection_seed=selection_seed, observations=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("checkpoint", "donor", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--selection-seed", default=2035420157, type=int)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = score(args.checkpoint, json.loads(gzip.decompress(args.donor.read_bytes())), args.selection_seed)
    tmp = args.output.with_suffix(".part")
    tmp.write_bytes(gzip.compress(json.dumps(result, allow_nan=False, separators=(",", ":")).encode(), mtime=0))
    tmp.replace(args.output)
