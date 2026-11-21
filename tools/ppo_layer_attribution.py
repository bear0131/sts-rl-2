"""Measure which training rows drive native PPO on a disposable, in-memory rollout.

Use this entry in place of rl.training.distributed_sb3 with the native single-round
fork arguments. STS_LAYER_REPORT is the per-rank JSON path. STS_LAYER_SOURCE and
STS_LAYER_ROUND identify the fork, and STS_PPO_BENCH_RANK is its logical rank.
"""

from collections import defaultdict
from contextlib import ExitStack
from copy import deepcopy
from itertools import combinations
import hashlib
import io
import json
import math
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch


ROLES = ("upper", "combat", "anchor")


def weights_for_ratio(counts, ratio):
    """Change upper/combat relative weight, keeping anchor and total row mass fixed."""
    upper, combat = counts["upper"], counts["combat"]
    scale = (upper + combat) / (ratio * upper + combat)
    return dict(upper=ratio * scale, combat=scale, anchor=1.)


def holdout_size(environments, rollout_steps, local_batch):
    slot_unit = local_batch // math.gcd(local_batch, rollout_steps)
    if environments % slot_unit or environments < 2 * slot_unit:
        raise ValueError("a disjoint environment holdout requires at least two whole optimizer groups")
    units = max(1, round(environments / (8 * slot_unit)))
    return min(units * slot_unit, environments - slot_unit)


def shapley_projection(values):
    """Allocate a scalar projection of an Adam displacement to three sample classes."""
    result = {}
    for i, name in enumerate(ROLES):
        shares = []
        for mask in range(8):
            if mask & (1 << i):
                continue
            size = mask.bit_count()
            shares.append((values[mask | (1 << i)] - values[mask]) / (3 * math.comb(2, size)))
        result[name] = sum(shares)
    return result


def phase_ids(phase, anchor, combat_id):
    # Anchors are synthetic combat-exit rows. Their gradient has a separate denominator here.
    phase = phase.reshape(-1)
    is_anchor = anchor.reshape(len(phase), -1).bool().any(dim=1)
    return torch.where(is_anchor, 2, (phase == combat_id).long())


def parameter_ranges(model):
    ranges = []
    start = 0
    for name, parameter in model.policy.named_parameters():
        if not parameter.requires_grad:
            continue
        name = name.removeprefix("core.").split(".")[0]
        end = start + parameter.numel()
        if ranges and ranges[-1][0] == name:
            ranges[-1] = (name, ranges[-1][1], end)
        else:
            ranges.append((name, start, end))
        start = end
    return ranges


def dots(a, b, ranges):
    groups = defaultdict(float)
    for name, start, end in ranges:
        for k in range(start, end, 1 << 19):
            stop = min(k + (1 << 19), end)
            groups[name] += torch.dot(a[k:stop].double(), b[k:stop].double()).item()
    return dict(groups, all=sum(groups.values()))


def policy_vector(model):
    return torch.cat([p.detach().reshape(-1).cpu() for p in model.policy.parameters() if p.requires_grad])


def snapshot(model):
    saved = io.BytesIO()
    torch.save((model.policy.state_dict(), model.policy.optimizer.state_dict()), saved)
    return saved


def restore(model, saved):
    saved.seek(0)
    weights, adam = torch.load(saved, map_location="cpu", weights_only=False)
    model.policy.load_state_dict(weights)
    model.policy.optimizer.load_state_dict(adam)
    model.policy.optimizer.zero_grad(set_to_none=True)
    model.policy.core._actor_context = None


def measure_step(model, gradients, joint):
    from rl.algorithms.updates import optimizer_step
    from rl.training.distributed_sb3 import install_flat_gradients

    ranges = parameter_ranges(model)
    gram = {f"{a}/{b}": dots(gradients[a], gradients[b], ranges)
            for a, b in combinations(ROLES, 2)}
    norm = {role: dots(g, g, ranges) for role, g in dict(gradients, joint=joint).items()}
    projected = {role: dots(g, joint, ranges) for role, g in gradients.items()}
    residual = (sum(gradients.values()) - joint).norm().item() / max(joint.norm().item(), 1e-20)
    if residual > 3e-5:
        raise ValueError(f"rank-averaged class gradients disagree with the joint gradient by {residual}")
    start, saved = policy_vector(model), snapshot(model)

    def displacement(mask):
        restore(model, saved)
        selected = [gradients[name] for i, name in enumerate(ROLES) if mask & (1 << i)]
        g = joint if mask == 7 else sum(selected) if selected else torch.zeros_like(joint)
        install_flat_gradients(model, g)
        optimizer_step(model)
        return policy_vector(model) - start

    try:
        actual = displacement(7)
        actual_sq = dots(actual, actual, ranges)
        by_mask = {7: actual_sq}
        for mask in range(7):
            by_mask[mask] = dots(displacement(mask), actual, ranges)
        attribution = {}
        for group, total in actual_sq.items():
            if not total:
                continue
            values = {mask: v[group] / total for mask, v in by_mask.items()}
            shares = shapley_projection(values)
            if abs(sum(shares.values()) + values[0] - 1.) > 1e-7:
                raise ValueError("Adam projection does not sum to the observed update")
            attribution[group] = dict(l2=math.sqrt(total), history=values[0], **shares)
    finally:
        restore(model, saved)
        install_flat_gradients(model, joint)
    return dict(gradient_squared_norm=norm, gradient_dot=gram, gradient_dot_joint=projected,
                reconstruction_relative_l2=residual, adam_projection=attribution)


@torch.no_grad()
def heldout(model, indices, combat_id, clip_range):
    from rl.algorithms.ppo import masked_categorical_statistics, model_normalized_advantages
    from rl.algorithms.search_auxiliary import search_kl

    buf = model.rollout_buffer
    stats = defaultdict(lambda: np.zeros((buf.n_envs, 2), dtype=np.float64))
    for start in range(0, len(indices), 256):
        ids = indices[start:start + 256]
        slots = ids // buf.buffer_size
        batch = buf._get_samples(ids)
        obs = batch.observations
        with model.autocast_context():
            logits, values = model.policy.core.eager_actor_critic({k: v for k, v in obs.items() if not k.startswith("_search_")})
            logp, _, _, masked = masked_categorical_statistics(
                logits.float(), batch.actions.long().flatten(), batch.action_masks, return_logits=True)
        kind = phase_ids(obs["phase"], obs["combat_exit_anchor"], combat_id)
        squared = (values.flatten() - batch.returns).square()
        valid_actor = ~obs["_search_executed"].bool().flatten()
        log_ratio = torch.where(valid_actor, logp - batch.old_log_prob, 0.)
        ratio = log_ratio.exp()
        advantage = model_normalized_advantages(model, batch.advantages)
        gain = torch.minimum(ratio * advantage, ratio.clamp(1. - clip_range, 1. + clip_range) * advantage) - advantage

        def add(name, selected, values):
            rows = selected.cpu().numpy()
            np.add.at(stats[name][:, 0], slots[rows], 1)
            np.add.at(stats[name][:, 1], slots[rows], values.detach().cpu().double().numpy())

        for i, role in enumerate(ROLES):
            selected = kind == i
            add(role + "_value_mse", selected, squared[selected])
        actor = (kind == 0) & valid_actor
        add("upper_policy_gain", actor, gain[actor])
        add("upper_kl", actor, ((ratio - 1) - log_ratio)[actor])
        teacher = obs["_search_valid"].bool().flatten() & (kind == 1)
        if teacher.any():
            error = search_kl(masked[teacher], obs["_search_target"][teacher], batch.action_masks[teacher].bool(),
                              objective=model.deck_search_config.get("objective", "prior-advantage-kl-v1"))
            add("combat_teacher_loss", teacher, error)
    return {name: {str(i): [int(a[i, 0]), float(a[i, 1])] for i in np.flatnonzero(a[:, 0])}
            for name, a in stats.items()}


def measure(model, clip_range, clip_range_vf, *, ring, synchronize, average):
    from env.core import vocab
    from rl.algorithms import packed_ppo
    from rl.algorithms.ppo import prepare_advantage_normalization
    from rl.training.distributed_sb3 import pack_gradients, install_flat_gradients

    rank = int(os.environ["STS_PPO_BENCH_RANK"])
    output = Path(os.environ["STS_LAYER_REPORT"])
    buf = model.rollout_buffer
    combat_id = vocab.PHASE_VOCAB_INDEX["combat"]
    size = model.batch_size * model.gradient_accumulation_steps
    order_rng = np.random.RandomState()
    order_rng.set_state(np.random.get_state())
    order = order_rng.permutation(buf.buffer_size * buf.n_envs)
    selected = np.random.RandomState(20261120 + rank).choice(
        buf.n_envs, holdout_size(buf.n_envs, buf.buffer_size, size), replace=False)
    excluded = np.isin(order // buf.buffer_size, selected)
    train, test = order[~excluded], np.sort(order[excluded])
    assert buf.full and len(train) % size == 0 and ring.world_size > 0
    assert not model.hierarchical_combat_hp and not model.ppo_update_config["context_gradient_replay"]
    assert model.ppo_advantage_normalization == "rollout"
    phases = buf.observations["phase"][..., 0]
    anchors = buf.observations["combat_exit_anchor"].any(axis=-1)
    types = np.where(anchors, 2, phases == combat_id)
    fit = types[:, ~np.isin(np.arange(buf.n_envs), selected)]
    counts = {name: int((fit == i).sum()) for i, name in enumerate(ROLES)}
    counts = {k: int(round(v * ring.world_size)) for k, v in average(counts).items()}
    report = dict(rank=rank, global_batch=size * ring.world_size, fit_phase_counts=counts,
                  source=Path(os.environ["STS_LAYER_SOURCE"]).name, round=int(os.environ["STS_LAYER_ROUND"]),
                  holdout_slots=sorted(map(int, selected)), actions=int(len(order)), steps=len(train)//size,
                  targets_sha256=hashlib.sha256(np.ascontiguousarray(buf.returns)).hexdigest(),
                  return_stats={role:dict(count=int((types == i).sum()), target_sum=float(buf.returns[types == i].sum(dtype=np.float64)),
                                          pre_sse=float(np.square(buf.values[types == i].astype(np.float64)-buf.returns[types == i]).sum()))
                                for i, role in enumerate(ROLES)}, attribution=[], validation={})

    def publish():
        temp = output.with_suffix(".tmp")
        temp.write_text(json.dumps(report, allow_nan=False))
        temp.replace(output)

    with patch.object(buf, "advantages", buf.advantages[:, ~np.isin(np.arange(buf.n_envs), selected)]):
        prepare_advantage_normalization(model, world_size=ring.world_size, average=average)
    report["validation"]["before"] = heldout(model, test, combat_id, clip_range)
    publish()
    initial = snapshot(model)
    caps = deepcopy(getattr(model, "_ppo_microbatch_caps", {}))
    cpu_rng, gpu_rng = torch.get_rng_state(), torch.cuda.get_rng_state(model.device)
    base_chunks = packed_ppo.packed_chunks
    base_backward = packed_ppo.ppo_chunked_backward
    nsteps = len(train) // size
    monitored = {0, nsteps // 3, (2 * nsteps) // 3, nsteps - 1}

    for factor in (1., 2., .5):
        restore(model, initial)
        torch.set_rng_state(cpu_rng)
        torch.cuda.set_rng_state(gpu_rng, model.device)
        model._ppo_microbatch_caps = deepcopy(caps)
        model._ppo_microbatch_stats = dict(chunks=0, rows=0, oom_retries=0, min_rows=size, max_rows=0)
        model._ppo_update_metric_sums = None
        model._ppo_update_metric_count = 0
        weights = weights_for_ratio(counts, factor)
        step = 0
        previous_role = None
        cumulative = {}

        def batches(batch_size, *, prefetch=False):
            assert prefetch and batch_size == size
            buf.generator_ready = True
            yield from buf._prefetched_samples(train, size)

        def split(model, batch, config, *, planned=False):
            by_role = [[] for _ in ROLES]
            for chunk, adv, weight, group in base_chunks(model, batch, config, planned=planned):
                obs = chunk.observations
                kind = phase_ids(obs["phase"], obs["combat_exit_anchor"], combat_id)
                for i in kind.unique().tolist():
                    ids = (kind == i).nonzero().flatten()
                    if len(ids) == len(kind):
                        item, selected_adv = chunk, adv
                    else:
                        item, selected_adv = packed_ppo._select(chunk, ids), adv[ids]
                    by_role[i].append((item, selected_adv, weight * (len(ids)/len(kind)) * weights[ROLES[i]], group))
            for items in by_role:
                yield from items

        def backward(m, batch, *args, **kwargs):
            nonlocal previous_role
            if factor == 1 and step in monitored:
                obs = batch.observations
                current = int(phase_ids(obs["phase"][:1], obs["combat_exit_anchor"][:1], combat_id).item())
                if previous_role is not None and current != previous_role:
                    cumulative[previous_role] = pack_gradients(m)
                previous_role = current
            return base_backward(m, batch, *args, **kwargs)

        def sync(index):
            nonlocal step, previous_role
            assert step == index
            if factor == 1 and step in monitored:
                local = pack_gradients(model)
                cumulative[previous_role] = local
                gradients = {}
                before = torch.zeros_like(local)
                for i, role in enumerate(ROLES):
                    after = cumulative.get(i, before)
                    install_flat_gradients(model, after - before)
                    synchronize(index)
                    gradients[role] = pack_gradients(model)
                    before = after
                install_flat_gradients(model, local)
                result = synchronize(index)
                error = None
                if rank == 0:
                    try:
                        measurement = measure_step(model, gradients, pack_gradients(model))
                        report["attribution"].append(dict(step=step + 1, **measurement))
                        publish()
                    except Exception as exc:
                        error = exc
                if average({"shadow_error": float(error is not None)})["shadow_error"]:
                    raise RuntimeError(f"Adam attribution failed on the lead rank at step {step + 1}") from error
                cumulative.clear()
                previous_role = None
            else:
                result = synchronize(index)
            step += 1
            return result

        with ExitStack() as stack:
            stack.enter_context(patch.object(buf, "get", batches))
            stack.enter_context(patch.object(packed_ppo, "packed_chunks", split))
            stack.enter_context(patch.object(packed_ppo, "ppo_chunked_backward", backward))
            result = packed_ppo.packed_ppo_epoch(model, clip_range, clip_range_vf, synchronize=sync, average=average)
        assert step == nsteps == result["optimizer_steps"] and model._ppo_update_metric_count == len(train)
        report["validation"][str(factor)] = heldout(model, test, combat_id, clip_range)
        publish()
    report["completed"] = True
    publish()
    average({"attribution_complete": 1.})


if __name__ == "__main__":
    from rl.training import distributed_sb3 as trainer

    def finish_probe(*args, **kwargs):
        measure(*args, **kwargs)
        raise SystemExit(0)

    with patch.object(trainer, "distributed_packed_epoch", finish_probe):
        trainer.main()
