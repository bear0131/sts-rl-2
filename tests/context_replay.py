"""Check learner context reuse against dense keys using real 501 observations."""

import argparse
from pathlib import Path

import numpy as np
import torch

from sts2.checkpoint import load_rank
from sts2.learning.update import context_chunks, context_ids, context_widths
from sts2.policy import restore_policy
from sts2.session import Session


def check(checkpoint, device="cpu"):
    core, _ = restore_policy(checkpoint, device=device, optimizer=False)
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
    legal = torch.as_tensor(np.stack(masks[:16] + masks[:16] + masks[16:32]), device=device).bool()
    obs = {k: np.stack([v[:16], v[:16], v[16:32]]) for k, v in population.items()}
    ids = context_ids(obs, core.context.keys).flatten()
    batch = {k: torch.as_tensor(v.reshape(48, *v.shape[2:]), device=device) for k, v in obs.items()}

    def run(**kwargs):
        core.zero_grad(set_to_none=True)
        out, value = core.actor_critic(batch, **kwargs)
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
    batch["_deck_context_index"] = torch.from_numpy(ids).to(device)
    packed = run()
    _, plan = next(context_chunks(ids, context_widths(obs).reshape(48, 3), 48, device))
    del batch["_deck_context_index"]
    planned = run(context_plan=plan)
    for a, b, c in zip(dense, packed, planned, strict=True):
        torch.testing.assert_close(a, b, rtol=3e-5, atol=3e-6)
        torch.testing.assert_close(b, c, rtol=3e-5, atol=3e-6)
    print(
        f"{device}: {len(dense) - 2} parameter gradients, logits and values agree across 48 rows"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    torch.set_num_threads(2)
    args = p.parse_args()
    check(args.checkpoint, args.device)
