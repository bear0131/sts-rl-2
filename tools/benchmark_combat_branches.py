"""Compare the deployed combat scorer and the prefix-free student on the same checkpoint rows."""
import argparse
import base64
import io
import json
from pathlib import Path
import pickle
import zipfile

import torch

from sts2.decision.deck_latent import DeckLatentCore
from sts2.decision.token_distillation import TokenPlayoutStudent, WholeGameTokenPolicy
from sts2.decision.upper_tokens import EXIT
from sts2.game import encode, native_actions as C
from tools.benchmark_upper_tokens import device_batch, take, timings


def native_layout(present, obs):
    """Materialize the production deck_inputs.cuh query selection for prepared PyTorch tokens."""
    legal = obs["combat_legal"].bool()
    aimed = legal[:, C.AUTOREGRESSIVE_PLAY:C.AUTOREGRESSIVE_PICK].reshape(-1, 15, 6)
    source = aimed.any(2)
    query = torch.zeros_like(present)
    query[:, 0] = True
    query[:, 1:11] = (source[:, :10] | obs["select_hand_mask"].bool()
                       | legal[:, C.AUTOREGRESSIVE_MULTI:C.AUTOREGRESSIVE_STOP])
    query[:, 11:16] = aimed.any(1)[:, :5]
    query[:, 16:21] = source[:, 10:]
    picks = legal[:, C.AUTOREGRESSIVE_PICK:C.AUTOREGRESSIVE_MULTI]
    width = min(picks.shape[1], present.shape[1] - 25)
    query[:, 25:25 + width] = picks[:, :width]
    if picks[:, width:].any():
        raise ValueError("a legal pick is outside the supplied tokens")
    return present | query, query


def prepared_native(core, obs, x, present):
    """Call the deployed graph with real pre-encoded rows. Only graph replay enters the timer."""
    from sts2.search.combo_model import DeckWeights, GraphScorer

    scorer = GraphScorer(DeckWeights(core))
    legal = obs["combat_legal"].int().contiguous()
    scorer.bind_deck(legal, obs["select_hand_mask"].float().contiguous(),
                     (obs["pick_remaining"] * encode.PICK_SCALE).round().int().flatten())
    kept, queried = native_layout(present, obs)
    nt, nq = kept.sum(1), queried.sum(1)
    lens = torch.stack((nt, nq, (nt + 15) // 16, (nq + 15) // 16), dim=1)
    starts = lens.cumsum(0) - lens
    packed_x = torch.nn.functional.pad(x[kept], (0, 64)).contiguous()
    queries = queried[kept].nonzero().flatten()
    mapping = torch.where(queried, queried.cumsum(1) - 1, -1).int()
    mapping = torch.nn.functional.pad(mapping, (0, 161 - mapping.shape[1]), value=-1)

    def blocks(counts):
        rows, tile = (torch.arange(counts.max(), device=x.device) < counts[:, None]).nonzero().T
        return torch.stack((rows, tile * 16), 1).int()

    rows, cols = legal.nonzero().T.contiguous()
    keys = legal.new_full((len(cols), 10), -1)
    keys[:, 0] = cols
    action_count = legal.sum(1)
    meta = torch.stack((action_count, nt, action_count.cumsum(0) - action_count,
                        torch.ones_like(nt)), 1).int()
    scores = x.new_empty(len(cols))
    # DeckWeights uses pre-encoded features and computes source/target slots directly from the keys.
    unused = legal.new_empty(1)
    scorer(scorer.flat, packed_x, unused, unused, present[kept], queries, starts, lens,
           blocks(lens[:, 2]), blocks(lens[:, 3]), legal, scores, keys, rows.int(), unused, unused,
           meta, mapping, scores, len(cols))
    return scorer, scores, rows, cols, nt, nq


@torch.no_grad()
def compare(checkpoint, size, repeats):
    device = torch.device("cuda")
    with zipfile.ZipFile(checkpoint) as archive:
        run = json.loads(archive.read("data"))
        weights = torch.load(io.BytesIO(archive.read("policy.pth")), weights_only=True, map_location="cpu")
    space = pickle.loads(base64.b64decode(run["observation_space"][":serialized:"]))
    obs = device_batch([pickle.loads(base64.b64decode(run["_last_obs"][":serialized:"]))], device)
    rows = ((obs["phase"][:, 0] == EXIT) & ~obs["combat_exit_anchor"].bool().any(1)
            & (obs["combat_legal"].sum(1) > 1)).nonzero().flatten()
    if not len(rows):
        raise ValueError("checkpoint has no nonforced combat roots")
    roots = take(obs, rows)
    owners = torch.arange(size, device=device) % len(rows)
    part = take(roots, owners)
    teacher = WholeGameTokenPolicy(space).to(device).eval()
    student = TokenPlayoutStudent().to(device).eval()
    conf = run["policy_kwargs"]
    current = DeckLatentCore(space, width=conf["d_model"], layers=conf["n_layers"], heads=conf["n_heads"],
                             combat_encoder=conf["deck_combat_encoder"]).eval()
    current.load_state_dict({k.removeprefix("core."): v for k, v in weights.items()}, strict=True)
    current.to(device)
    student.layers.load_state_dict(current.combat.blocks.state_dict(), strict=True)
    context = current.combat.context_projection(current.run_context(roots))
    old_obs = dict(part, _combat_context=context.index_select(0, owners))
    old_tokens, present, _, _ = current.combat.token_inputs(old_obs)
    scorer, scores, row, col, nt, nq = prepared_native(current, old_obs, old_tokens, present)
    try:
        expected = current.combat(old_obs)[0][row, col]
        torch.testing.assert_close(scores, expected, atol=3e-4, rtol=5e-5)
        logit_error = (expected - scores).abs().max().item()

        def trunk(layers, x):
            for layer in layers:
                x = layer(x, present)
            return x

        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            decision = teacher.combat_decision(part)
            common = old_tokens.bfloat16()
            torch.testing.assert_close(trunk(current.combat.blocks, common), trunk(student.layers, common),
                                       rtol=0, atol=0)
            methods = dict(
                native_prepacked_tf32x3=scorer.graph.replay,
                old_eager_from_observation=lambda: current.combat(old_obs),
                old_eager_same_trunk=lambda: trunk(current.combat.blocks, common),
                student_eager_same_trunk=lambda: trunk(student.layers, common),
                student_no_cache_from_observation=lambda: student(teacher.combat_decision(part), None),
                student_no_cache_ready_tokens=lambda: student(decision, None),
            )
            measured = timings(methods, device, repeats)
        return dict(roots=len(rows), rows=size, repeats=repeats, native_max_logit_error=logit_error,
                    old_eager_padded=present.shape[1], native_mean_tokens=nt.float().mean().item(),
                    native_mean_last_queries=nq.float().mean().item(),
                    student_group_padded=[g.present.shape[1] for g in decision.groups()],
                    student_mean_tokens=sum(g.present.sum(1).float().mean().item() for g in decision.groups()),
                    student_mean_actions=decision.actions.present.sum(1).float().mean().item(), milliseconds=measured)
    finally:
        scorer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--size", type=int, default=6144)
    parser.add_argument("--repeats", type=int, default=24)
    args = parser.parse_args()
    if min(args.size, args.repeats) < 1:
        parser.error("size and repeats must be positive")
    torch.manual_seed(20261122)
    torch.set_num_threads(4)
    print(json.dumps(compare(args.checkpoint, args.size, args.repeats), indent=2))
