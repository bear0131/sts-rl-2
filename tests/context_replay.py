"""Check learner context reuse against dense keys using real 501 observations."""

import argparse
from pathlib import Path

import numpy as np
import torch

from sts2.checkpoint import load_rank
from sts2.learning.update import context_ids
from sts2.policy import restore_policy
from sts2.session import Session


def check(checkpoint):
    core, _ = restore_policy(checkpoint)
    core.train()
    shard = load_rank(checkpoint, 0)
    population = shard["model"]["_last_obs"]
    game = Session(shard["model"])
    masks = []
    try:
        for record in shard["environment"]["states"][:32]:
            game.restore(record)
            masks.append(game.env.action_masks())
    finally:
        game.close()
    legal = torch.as_tensor(np.stack(masks[:16] + masks[:16] + masks[16:32])).bool()
    obs = {k: np.stack([v[:16], v[:16], v[16:32]]) for k, v in population.items()}
    ids = context_ids(obs, core.context.keys).flatten()
    batch = {k: torch.as_tensor(v.reshape(48, *v.shape[2:])) for k, v in obs.items()}

    def run():
        core.zero_grad(set_to_none=True)
        out, value = core.actor_critic(batch)
        masked = out.masked_fill(~legal, -torch.inf)
        chosen = legal.to(torch.int64).argmax(1)
        (
            torch.nn.functional.cross_entropy(masked, chosen) + value.square().mean()
        ).backward()
        return [
            x.detach().clone()
            for x in (
                out,
                value,
                *(p.grad for p in core.parameters() if p.grad is not None),
            )
        ]

    dense = run()
    batch["_deck_context_index"] = torch.from_numpy(ids)
    packed = run()
    for a, b in zip(dense, packed, strict=True):
        torch.testing.assert_close(a, b, rtol=3e-5, atol=3e-6)
    print(
        f"{len(dense) - 2} parameter gradients, logits and values agree across 48 rows"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    torch.set_num_threads(2)
    check(p.parse_args().checkpoint)
