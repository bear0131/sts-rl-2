"""Measure gradient and Adam-step agreement for disjoint frozen-policy upper decisions."""
import argparse
import gzip
import hashlib
from itertools import combinations
import json
from pathlib import Path

from gymnasium import spaces
import numpy as np
import torch

if __package__:
    from .weight_directions import compare
else:
    from weight_directions import compare


def group_for(name):
    if name.startswith(("overworld.ptr_", "overworld.fixed_head.")):
        return "upper_actor_head"
    if name.startswith(("overworld.value_mlp.", "overworld.value_head.")):
        return "upper_value_head"
    if name.startswith(("context.", "upper_tokenizer.", "overworld.encoder.")):
        return "encoders"
    return name.split(".")[0]


def partition_games(seeds, first_seed, split_seed, heldout):
    """Keep each game in one fold, optionally shuffling game identities before splitting."""
    if split_seed is None:
        block = (seeds - first_seed) // 256
        halves = [np.flatnonzero(block // 2 == i) for i in range(2)]
        quarters = [np.flatnonzero(block == i) for i in range(4)] if not heldout else []
    else:
        order = np.random.default_rng(split_seed).permutation(np.argsort(seeds))
        halves = np.array_split(order, 2)
        quarters = [part for half in halves for part in np.array_split(half, 2)] if not heldout else []
        # Preserve the native game order within a fold when comparing coefficients.
        halves = [ids[np.argsort(seeds[ids])] for ids in halves]
        quarters = [ids[np.argsort(seeds[ids])] for ids in quarters]
    groups = dict(zip(("half_a", "half_b"), halves))
    groups.update({f"quarter_{i}": ids for i, ids in enumerate(quarters)})
    groups["same_data_repeat"] = groups["half_a"]
    return groups


def measure(layout_path, weights_path, adam_path, files, panel_path, donor, device, actor_scale=1.,
            heldout=False, split_seed=None):
    from rl.algorithms.ppo import masked_categorical_statistics, ppo_loss_components
    from sts2.decision.deck_latent import DeckLatentCore
    torch.set_num_threads(2)
    torch.manual_seed(31415)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    meta = json.loads(gzip.decompress(layout_path.read_bytes()))
    space = spaces.Dict({k: spaces.Box(np.array(s["low"], dtype=s["dtype"]),
                                       np.array(s["high"], dtype=s["dtype"]), dtype=np.dtype(s["dtype"]))
                         for k, s in meta["spaces"].items()})
    c = meta["config"]
    core = DeckLatentCore(space, width=c["d_model"], layers=c["n_layers"], heads=c["n_heads"],
                          combat_encoder=c["deck_combat_encoder"]).to(device)
    core.eval()
    state = torch.load(weights_path, weights_only=True, mmap=True, map_location="cpu")
    state = {k.removeprefix("core."): v for k, v in state.items()}
    panel = json.loads(gzip.decompress(panel_path.read_bytes()))
    expected = {r["seed"]: r for r in panel["donors"][donor] if r["kind"] == "upper"}
    records, obs, starts = [], {}, []
    for path in files:
        with np.load(path, allow_pickle=False) as shard:
            data = json.loads(shard["_metadata"].tobytes())
            if data["donor"] != panel["critics"][donor]:
                raise ValueError("observations were not played by the scoring policy")
            starts.append(data["first_seed"])
            for r in data["rows"]:
                old = expected[r["seed"]]
                if any(old[k] != r[k] for k in ("digest", "step", "legal", "target")):
                    raise ValueError("observation differs from the validated trajectory panel")
                r["old_value"] = old["predictions"][donor]
                r["old_probs"] = old["probabilities"][donor]
                records.append(r)
            for k in shard.files:
                if k != "_metadata":
                    obs.setdefault(k, []).append(shard[k])
    seeds = np.array([r["seed"] for r in records])
    if len(set(seeds)) != len(seeds) or set(seeds) != expected.keys():
        raise ValueError("incomplete or duplicated game seeds")
    first_seed = min(starts)
    if sorted(starts) != list(range(first_seed, first_seed+1024, 128)):
        raise ValueError("expected the eight registered 128-game blocks")
    obs = {k: np.concatenate(v) for k, v in obs.items()}
    zero = {k: torch.zeros_like(state[k]) for k, _ in core.named_parameters()}
    groups = partition_games(seeds, first_seed, split_seed, heldout)
    directions, reports, validation = {}, {}, {}
    for label, ids in groups.items():
        core.load_state_dict(state)
        core._actor_context = None
        optimizer = torch.optim.Adam(core.parameters())
        adam = torch.load(adam_path, weights_only=True, mmap=True, map_location="cpu")
        optimizer.load_state_dict(adam)
        for p in core.parameters():
            if optimizer.state[p]["exp_avg"].shape != p.shape:
                raise ValueError("optimizer parameter order disagrees with the policy")
        optimizer.zero_grad(set_to_none=True)
        samples = [records[i] for i in ids]
        returns = np.array([r["target"] for r in samples], dtype=np.float64)
        old_values = np.array([r["old_value"] for r in samples], dtype=np.float64)
        adv = returns - old_values
        adv = (adv - adv.mean()) / (adv.std(ddof=1) + 1e-8)
        max_value_error, max_prob_error = 0., 0.
        for start in range(0, len(ids), 24):
            rows = samples[start:start+24]
            chunk = ids[start:start+len(rows)]
            x = {k: torch.as_tensor(v[chunk], device=device) for k, v in obs.items()}
            logits, values = core.actor_critic(x)
            mask = torch.zeros_like(logits, dtype=torch.bool)
            for i, r in enumerate(rows):
                mask[i, r["legal"]] = True
            actions = torch.tensor([r["action"] for r in rows], device=device)
            logp, entropy, _ = masked_categorical_statistics(logits, actions, mask)
            oldp = np.array([r["old_probs"][r["legal"].index(r["action"])] for r in rows])
            if not (oldp > 0).all():
                raise ValueError("recorded action had zero probability")
            values = values.flatten()
            h = torch.as_tensor(old_values[start:start+len(rows)], dtype=values.dtype, device=device)
            max_value_error = max(max_value_error, (values.detach()-h).abs().max().item())
            max_prob_error = max(max_prob_error, float(np.max(abs(logp.detach().exp().cpu().numpy()-oldp))))
            def real(a):
                return torch.as_tensor(a, dtype=values.dtype, device=device)
            loss = ppo_loss_components(hierarchical=False, normalize_advantage=False, observations=x,
                advantages=real(adv[start:start+len(rows)]), returns=real(returns[start:start+len(rows)]),
                old_values=h, old_log_prob=real(np.log(oldp)), values=values, log_prob=logp,
                entropy=entropy, clip_range=.2, clip_range_vf=None)
            ((actor_scale*loss.policy_loss + .5*loss.value_loss + .016*loss.entropy_loss) * len(rows)/len(ids)).backward()
        if max(max_value_error, max_prob_error) > 3e-5:
            raise ValueError(f"frozen forward does not match the collector: {max_value_error}, {max_prob_error}")
        gradients = {k: p.grad.detach().cpu().clone() if p.grad is not None else zero[k]
                     for k, p in core.named_parameters()}
        norm = torch.nn.utils.clip_grad_norm_(core.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        delta = {k: p.detach().cpu() - state[k] if p.grad is not None else zero[k]
                 for k, p in core.named_parameters()}
        directions[label] = gradients, delta
        reports[label] = dict(games=len(samples), first_seed=int(seeds[ids].min()), last_seed=int(seeds[ids].max()),
                              game_seeds_sha256=hashlib.sha256(np.sort(seeds[ids]).astype("<i8").tobytes()).hexdigest(),
                              raw_gradient_l2=float(norm), max_value_error=max_value_error,
                              max_action_probability_error=max_prob_error)
        if heldout and label != "same_data_repeat":
            test = np.setdiff1d(np.arange(len(seeds)), ids)
            validation[label] = []
            with torch.inference_mode():
                for start in range(0, len(test), 24):
                    chunk = test[start:start+24]
                    logits, values = core.actor_critic({k: torch.as_tensor(v[chunk], device=device)
                                                        for k, v in obs.items()})
                    for j, i in enumerate(chunk):
                        row = records[i]
                        old = np.array(row["old_probs"], dtype=np.float64)
                        new = logits[j, row["legal"]].double().softmax(0).cpu().numpy()
                        action = row["legal"].index(row["action"])
                        ratio = new[action] / old[action]
                        advantage = row["target"] - row["old_value"]
                        live = old > 0
                        validation[label].append(dict(seed=int(seeds[i]), target=row["target"],
                            old_value=row["old_value"], new_value=float(values[j].item()),
                            action_ratio=float(ratio), advantage=float(advantage),
                            policy_surrogate_gain=float((ratio-1)*advantage),
                            value_mse_change=float((values[j].item()-row["target"])**2-advantage**2),
                            total_variation=float(abs(old-new).sum()/2),
                            kl=float(np.sum(old[live]*(np.log(old[live])-np.log(new[live]))))))
        del optimizer, adam
    comparisons = {}
    pairs = [("half_a", "half_b"), ("half_a", "same_data_repeat"),
             *combinations([k for k in groups if k.startswith("quarter_")], 2)]
    for a, b in pairs:
        if b != "same_data_repeat" and np.intersect1d(groups[a], groups[b]).size:
            raise ValueError("independent probe partitions share games")
        comparisons[a+" vs "+b] = {kind: compare(zero, left, zero, right, group_for=group_for)
                                    for kind, left, right in zip(("gradient", "adam_step"),
                                                                 directions[a], directions[b])}
    result = dict(format="sts2.independent-upper-directions/1", donor=donor, actor_scale=actor_scale, split_seed=split_seed,
                  samples=reports, paired=comparisons)
    if heldout:
        result["validation"] = validation
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("layout", "weights", "adam", "panel", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--donor", required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--actor-scale", type=float, default=1.)
    p.add_argument("--split-seed", type=int, help="shuffle whole game seeds into balanced folds")
    p.add_argument("--heldout", action="store_true")
    p.add_argument("blocks", nargs="+", type=Path)
    args = p.parse_args()
    if args.actor_scale <= 0 or not np.isfinite(args.actor_scale):
        p.error("expected a positive finite actor scale")
    result = measure(args.layout, args.weights, args.adam, args.blocks, args.panel, args.donor, args.device,
                     args.actor_scale, args.heldout, args.split_seed)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8", newline="\n")
