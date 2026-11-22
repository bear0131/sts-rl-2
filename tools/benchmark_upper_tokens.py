"""Replay the archived plateau panel on one device. Timings include no game simulation or PPO."""
import argparse
import base64
from collections import Counter, defaultdict
import json
from pathlib import Path
import pickle
import statistics
import time
import zipfile

import numpy as np
import torch

from sts2.decision.deck_latent import DeckLatentCore
from sts2.decision.upper_tokens import EXIT, UpperTokens
from sts2.game import vocab


def load_panel(directory):
    observations, exits = [], []
    counts = Counter()
    for rank in range(4):
        with zipfile.ZipFile(directory / f"rank{rank}.zip") as archive:
            run = json.loads(archive.read("data"))
        observations.append(pickle.loads(base64.b64decode(run["_last_obs"][":serialized:"])))
        for key in ("policy_rows", "anchor_rows", "searched_roots", "chains", "forced_rows"):
            counts[key] += run["deck_search_last_stats"][key]
        for key in ("anchor_cache_requests", "anchor_cache_misses", "anchor_cache_batch_duplicates",
                    "anchor_cache_hits", "real_rows", "simulator_transitions"):
            counts[key] += run["_independent_rollout_diagnostic"][key]
        with np.load(directory / f"paired-inputs-r{rank}.npz", allow_pickle=False) as shard:
            for key in ("slot", "seed"):
                np.testing.assert_array_equal(shard[key][::2], shard[key][1::2])
            np.testing.assert_array_equal(shard["arm"], np.tile([0, 1], len(shard["arm"]) // 2))
            exits.append({k: shard[k] for k in shard.files
                          if k not in ("slot", "seed", "arm", "original_value", "digest")})
    space = pickle.loads(base64.b64decode(run["observation_space"][":serialized:"]))
    return space, run["policy_kwargs"], observations, exits, counts


def device_batch(shards, device):
    return {k: torch.as_tensor(np.concatenate([s[k] for s in shards]), device=device) for k in shards[0]}


def take(obs, rows):
    return {k: v[rows] for k, v in obs.items()}


def timings(methods, device, repeats):
    """Interleave order, include dispatch, gathers and synchronization in measured wall time."""
    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    measurements = defaultdict(list)
    items = list(methods.items())
    for iteration in range(4 + repeats):
        for key, fn in items[iteration % len(items):] + items[:iteration % len(items)]:
            sync()
            start = time.perf_counter()
            fn()
            sync()
            if iteration >= 4:
                measurements[key].append((time.perf_counter() - start) * 1000)
    return {k: round(statistics.median(v), 4) for k, v in measurements.items()}


@torch.no_grad()
def evaluate(new, old, obs, exits, device, repeats):
    phase = obs["phase"][:, 0].long()
    report = {}
    screens = {}
    for screen in phase.unique().tolist():
        if screen == EXIT:
            continue
        example = take(obs, phase == screen)
        mask = example["combat_legal"].bool()
        logits, value = new(example, screen)
        assert torch.equal(logits.isfinite(), mask)
        reference = new.value(example, screen)
        cached = new.value_from_prefix(new.prepare_prefix(example, screen), example)
        torch.testing.assert_close(cached, reference, atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(value, reference, atol=2e-5, rtol=2e-5)
        screens[vocab.PHASE_VOCAB[screen]] = len(mask)
    report["upper_screens"] = screens
    errors, resource_lengths, static_lengths = [], [], []
    refreshed = 0
    for start in range(0, len(exits["act"]), 64):
        leaves = take(exits, slice(start, start + 64))
        root = take(leaves, slice(None, None, 2))
        cache = new.prepare_prefix(root, EXIT)
        resources, _ = new._resources(leaves, EXIT)
        owners = torch.arange(len(root["act"]), device=device).repeat_interleave(2)
        refreshed += (new._source_key(leaves, cache.fields) != cache.source[owners]).any(1).sum().item()
        fresh = new.value(leaves, EXIT)
        cached = new.value_from_prefix(cache, leaves, owners)
        torch.testing.assert_close(cached, fresh, atol=2e-5, rtol=2e-5)
        errors.append((cached - fresh).abs().max().item())
        static_lengths.extend(cache.present.sum(1).tolist())
        resource_lengths.extend(resources.present.sum(1).tolist())
    report.update(exit_pairs=len(resource_lengths) // 2, branches_with_changed_prefix=refreshed,
                  max_cache_abs_error=max(errors),
                  static_tokens_median=float(np.median(static_lengths)),
                  resource_tokens_median=float(np.median(resource_lengths)))
    anchor_time = {}
    combat_time = {}
    for size in (32, 128, 256):
        leaves = take(exits, slice(0, size))
        root = take(leaves, slice(None, None, 2))
        cache = new.prepare_prefix(root, EXIT)
        owners = torch.arange(size // 2, device=device).repeat_interleave(2)
        context = old.anchor.context_projection(old.context(dict(leaves, phase=leaves["act"])))
        anchor_time[size] = timings({
            "old_cached_context": lambda: old.anchor_with_context(leaves, context),
            "new_full": lambda: new.value(leaves, EXIT),
            "new_cached": lambda: new.value_from_prefix(cache, leaves, owners),
            "new_prepare_roots": lambda: new.prepare_prefix(root, EXIT),
        }, device, repeats)
        indices = ((phase == EXIT) & ~obs["combat_exit_anchor"].bool().any(1)).nonzero().flatten()[:size]
        assert len(indices) == size
        combat = take(obs, indices)
        combat["_run_context"] = old.context(combat)
        x, mask, _, _ = old.combat.token_inputs(combat)
        wide = x.repeat(1, 1, 4)

        def trunk(layers, inputs):
            for layer in layers:
                inputs = layer(inputs, mask)
            return inputs

        combat_time[size] = dict(tokens=x.shape[1], **timings({
            "2x64": lambda: trunk(old.combat.blocks, x),
            "4x256": lambda: trunk(new.layers, wide),
        }, device, repeats))
    report.update(anchor_ms=anchor_time, combat_trunk_ms=combat_time)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="trusted rank archives and paired exit arrays")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--repeats", type=int, default=15)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    torch.manual_seed(20261122)
    torch.set_num_threads(4)
    device = torch.device(args.device)
    space, config, obs, exits, counts = load_panel(args.directory)
    new = UpperTokens(space).eval().to(device)
    old = DeckLatentCore(space, width=config["d_model"], layers=config["n_layers"], heads=config["n_heads"],
                         combat_encoder=config["deck_combat_encoder"]).eval()
    weights = torch.load(args.directory / "policy-635.pth", weights_only=True, map_location="cpu", mmap=True)
    old.load_state_dict({k.removeprefix("core."): v for k, v in weights.items()}, strict=True)
    old.to(device)
    result = evaluate(new, old, device_batch(obs, device), device_batch(exits, device), device, args.repeats)
    result.update(device=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                  torch=torch.__version__, precision="float32", repeats=args.repeats, round635=counts,
                  candidate_parameters=sum(p.numel() for p in new.parameters()))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
