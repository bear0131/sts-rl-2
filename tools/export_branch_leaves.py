"""Replay sampled native searches and export the two preselected jobs before their arena leases expire."""
import argparse
import gzip
import json
import os
from pathlib import Path
import time

import numpy as np
import torch


def capture_leaves(pool, handles, directory):
    for handle in handles:
        root = pool.bank[handle.slot]
        slot, world, chosen, alternate = root["panel_positions"]
        width = len(root["action_bits"])
        if not np.array_equal(root["order"], np.arange(width)) or root["budget"] % width:
            raise ValueError("unpaired root plan")
        ids = handle.slot * pool.budget_cap + world * width + np.array([chosen, alternate])
        words, meta, _ = pool.snapshot(ids)
        indices = torch.as_tensor(ids, device="cuda", dtype=torch.long)
        values = pool.values[indices].cpu().numpy()
        outcomes = pool.outcomes[indices].cpu().numpy()
        if not np.all((meta[:, 0] > 0) & (meta[:, 0] <= words.shape[1])):
            raise ValueError("search leaf was released before export")
        if not np.array_equal(meta[:, 4] == 2, outcomes == 2):
            raise ValueError("raw battle death and search completion flag disagree")
        np.savez_compressed(directory / f"{slot}.npz", values=values, outcomes=outcomes,
                            battle_outcomes=meta[:, 4], pending_actions=meta[:, 1],
                            chosen=words[0, :meta[0, 0]], alternate=words[1, :meta[1, 0]])


if __name__ == "__mp_main__" and "STS_BRANCH_LEAVES" in os.environ:
    from sts2.search.frame_pipeline import FramePipeline
    score = FramePipeline.complete_values

    @torch.inference_mode()
    def score_and_export(self, handles, *args, **kwargs):
        result = score(self, handles, *args, **kwargs)
        capture_leaves(self.pool, handles, Path(os.environ["STS_BRANCH_LEAVES"]))
        return result

    FramePipeline.complete_values = score_and_export


def replay_root(model, row, session_type=None):
    from sts2.checkpoint import observation_digest
    from sts2.session import Session
    if __package__:
        from .paired_exit_returns import replay_step
    else:
        from paired_exit_returns import replay_step

    game = (session_type or Session)(model)
    obs = game.reset(row["seed"])
    for action in row["journal"][:row["root_step"]]:
        obs, _ = replay_step(game, action)
    if (observation_digest(obs) != row["root_digest"] or
            np.flatnonzero(game.env.action_masks()).tolist() != row["legal"]):
        raise ValueError(f"inexact game replay at seed {row['seed']}")
    return game, obs


def load_model(checkpoint, device):
    from sts2.checkpoint import Generation
    from sts2.policy import restore_policy
    from sts2.search.support import state_digest
    generation = Generation(checkpoint)
    model = generation.rank(0)["model"]
    core, _ = restore_policy(generation, device=device, optimizer=False)
    policy = torch.nn.Module()
    policy.core = core
    policy.eval()
    return model, policy, state_digest(policy.state_dict())


def export(args):
    from sts2.decision.deck_latent import RunContextEncoder
    from sts2.search.decision import root_request, search_filtered_choice
    from sts2.search.service import GpuService

    torch.set_num_threads(1)
    model, policy, digest = load_model(args.checkpoint, "cpu")
    roots = json.loads(gzip.decompress(args.roots.read_bytes()))
    if roots["rollout"]["model_digest"] != digest:
        raise ValueError("scout and search weights disagree")
    output = args.output
    output.mkdir(exist_ok=True)
    os.environ.update(STS_FULL480_ARTIFACT_DIR=str(args.kernels), STS_FULL480_RUN_DIR=str(output),
                      STS_BRANCH_LEAVES=str(output))
    queries, rows = [], []
    for row in roots["roots"]:
        if "exclusion" in row:
            continue
        game, obs = replay_root(model, row)
        try:
            if not queries:
                prototype = obs
            request = root_request(game.env, obs, int(row["nonce"]), 1024 if row["boss"] else 256, boss=row["boss"])
            request["observation"] = {k: obs[k] for k in (*RunContextEncoder.keys, "run_keys", "ascension")}
            pos = [row["legal"].index(row[k]) for k in ("chosen", "alternate")]
            if not request["eligible"] or request["budget"] != row["worlds"] * len(row["legal"]):
                raise ValueError("replayed search differs from selection plan")
            request["panel_positions"] = [row["slot"], row["world"], *pos]
            queries.append(request)
            rows.append(row)
        finally:
            game.close()
    results = []
    with torch.inference_mode():
        capacity = min(16, len(queries))
        service = GpuService(capacity, args.checkpoint, expected_digest=digest, frozen_policy=policy,
                             prototypes=prototype, budget_cap=1024, frame=capacity * 1024)
        try:
            for start in range(0, len(queries), capacity):
                group = dict(enumerate(queries[start:start + capacity]))
                service.arena.load({i: q["snapshot"] for i, q in group.items()})
                for i, q in group.items():
                    q["mirror"] = (i, *service.arena.versions[i])
                service.submit(group)
                replies = {}
                deadline = time.monotonic() + 150
                while len(replies) < len(group):
                    if time.monotonic() > deadline:
                        raise TimeoutError("search leaf export")
                    replies.update(service.receive(.04))
                for i, result in replies.items():
                    row = rows[start + i]
                    visits = result["visits"]
                    if not np.all(visits == row["worlds"]):
                        raise ValueError("replayed search changed paired world count")
                    selected, _ = search_filtered_choice(result["root_logits"], result["values"], visits,
                                                          int(row["nonce"]), value_tolerance=.005)
                    results.append(dict(slot=row["slot"], seed=row["seed"], reproduced=row["legal"][selected] == row["chosen"],
                                        q=np.asarray(result["values"]).tolist()))
                service.arena.drop(list(group))
        except BaseException:
            service.close(cancel="branch export failed")
            raise
        service.close()
    if not service.status["weights_unchanged"] or any(not (output / f"{r['slot']}.npz").is_file() for r in results):
        raise ValueError("incomplete frozen export")
    (output / "index.json").write_text(json.dumps(dict(policy=digest, roots=results, work=service.status["pool"]["counts"])))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("checkpoint", "kernels", "roots", "output"):
        p.add_argument(arg, type=Path)
    export(p.parse_args())
