"""Measure which training rows drive native PPO on a disposable, in-memory rollout.

Use this entry in place of rl.training.distributed_sb3 with the native single-round
fork arguments. STS_LAYER_REPORT is the per-rank JSON path. STS_LAYER_SOURCE and
STS_LAYER_ROUND identify the fork, and STS_PPO_BENCH_RANK is its logical rank.
STS_LAYER_ALL_STEPS=1 measures every equal-weight Adam update and records held-out
outcomes after one third and two thirds of each of the three update paths.
STS_LAYER_ROW_AUDIT_ONLY=1 compares equal and half on individual rows, actual
parameter displacements and matched Adam states. Fitted and held-out slots are
disjoint. Combat teacher changes use a fixed search target and measure KL(new || target).
"""

from collections import defaultdict
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from itertools import combinations
import hashlib
import io
import json
import math
import os
from pathlib import Path
import tempfile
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


def measurement_steps(steps, dense):
    if steps < 1:
        raise ValueError("expected at least one optimizer step")
    if dense:
        return set(range(steps)), {s for s in (steps // 3, 2 * steps // 3) if 0 < s < steps}
    return {0, steps // 3, 2 * steps // 3, steps - 1}, set()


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


class PairedDisplacements:
    """Compare all trainable coordinates without keeping extra policy copies in GPU memory."""

    def __init__(self, policy, initial, equal):
        self.initial, self.equal = initial, equal
        for p in policy.parameters():
            if p.requires_grad:
                initial.write(memoryview(p.detach().reshape(-1).float().cpu().numpy()))

    def record(self, policy, factor):
        self.initial.seek(0)
        self.equal.seek(0)
        groups = defaultdict(lambda: np.zeros(3))
        for name, parameter in policy.named_parameters():
            if not parameter.requires_grad:
                continue
            current = parameter.detach().reshape(-1).float().cpu().numpy()
            start = np.fromfile(self.initial, dtype=np.float32, count=current.size)
            delta = current - start
            if factor == 1.:
                self.equal.write(memoryview(delta))
                continue
            equal_delta = np.fromfile(self.equal, dtype=np.float32, count=current.size)
            group = name.removeprefix("core.").split(".")[0]
            for i, (a, b) in enumerate(((equal_delta, equal_delta), (delta, delta), (equal_delta, delta))):
                groups[group][i] += np.einsum("i,i->", a, b, dtype=np.float64)
        if factor == 1.:
            self.equal.flush()
            return None
        groups["all"] = sum(groups.values())
        return {name: dict(equal_l2=math.sqrt(a), half_l2=math.sqrt(b),
                           half_over_equal=math.sqrt(b/a) if a else None,
                           cosine=c/math.sqrt(a*b) if a*b else None) for name, (a, b, c) in groups.items()}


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


@contextmanager
def shadow_displacements(model, joint):
    from rl.algorithms.updates import optimizer_step
    from rl.training.distributed_sb3 import install_flat_gradients

    start, saved = policy_vector(model), snapshot(model)

    def apply(gradient):
        restore(model, saved)
        install_flat_gradients(model, gradient)
        optimizer_step(model)
        return policy_vector(model) - start

    try:
        yield apply
    finally:
        restore(model, saved)
        install_flat_gradients(model, joint)


def measure_step(model, gradients, joint):
    ranges = parameter_ranges(model)
    gram = {f"{a}/{b}": dots(gradients[a], gradients[b], ranges)
            for a, b in combinations(ROLES, 2)}
    norm = {role: dots(g, g, ranges) for role, g in dict(gradients, joint=joint).items()}
    projected = {role: dots(g, joint, ranges) for role, g in gradients.items()}
    residual = (sum(gradients.values()) - joint).norm().item() / max(joint.norm().item(), 1e-20)
    if residual > 3e-5:
        raise ValueError(f"rank-averaged class gradients disagree with the joint gradient by {residual}")
    with shadow_displacements(model, joint) as apply:
        actual = apply(joint)
        actual_sq = dots(actual, actual, ranges)
        by_mask = {7: actual_sq}
        for mask in range(7):
            selected = [gradients[name] for i, name in enumerate(ROLES) if mask & (1 << i)]
            by_mask[mask] = dots(apply(sum(selected) if selected else torch.zeros_like(joint)), actual, ranges)
        attribution = {}
        for group, total in actual_sq.items():
            if not total:
                continue
            values = {mask: v[group] / total for mask, v in by_mask.items()}
            shares = shapley_projection(values)
            if abs(sum(shares.values()) + values[0] - 1.) > 1e-7:
                raise ValueError("Adam projection does not sum to the observed update")
            attribution[group] = dict(l2=math.sqrt(total), history=values[0], **shares)
    return dict(gradient_squared_norm=norm, gradient_dot=gram, gradient_dot_joint=projected,
                reconstruction_relative_l2=residual, adam_projection=attribution)


def measure_half_alignment(model, gradients, joint, counts):
    ranges = parameter_ranges(model)
    weights = weights_for_ratio(counts, .5)
    half_gradient = sum(weights[name]*gradients[name] for name in ROLES)
    with shadow_displacements(model, joint) as apply:
        history = apply(torch.zeros_like(joint))
        combat = apply(gradients["combat"])
        short = combat - history
        raw = -gradients["combat"]
        ref_sq = {key: dots(vec, vec, ranges) for key, vec in (("combat_adam", short), ("combat_gradient", raw))}
        combat_sq = dots(combat, combat, ranges)
        report = {}
        for label, gradient in (("equal", joint), ("half", half_gradient)):
            update = apply(gradient)
            change = update - history
            change_sq = dots(change, change, ranges)
            update_sq = dots(update, update, ranges)
            result = {name: dict(l2=math.sqrt(update_sq[name]), increment_l2=math.sqrt(change_sq[name]))
                      for name in change_sq}
            for key, a, b, aa, bb in (
                ("cosine_full_to_combat_adam", update, combat, update_sq, combat_sq),
                ("cosine_increment_to_combat_adam", change, short, change_sq, ref_sq["combat_adam"]),
                ("cosine_increment_to_negative_combat_gradient", change, raw, change_sq, ref_sq["combat_gradient"]),
            ):
                for name, product in dots(a, b, ranges).items():
                    scale = math.sqrt(aa[name]*bb[name])
                    result[name][key] = product/scale if scale else None
            report[label] = result
    return report


class PairedRowEffects:
    """Pair each held-out row with its equal-weight prediction before aggregating by slot."""

    def __init__(self, rows, horizon):
        self.rows = rows
        self.horizon = horizon
        self.equal = {}
        self.by_slot = {}

    def observe(self, factor, name, ids, values):
        if name == "upper_kl":
            return
        baseline = self.equal.setdefault(name, None)
        if factor == 1.:
            if baseline is None:
                baseline = self.equal[name] = np.full(self.rows, np.nan)
            baseline[ids] = values
            return
        if baseline is None or not np.isfinite(baseline[ids]).all() or not np.isfinite(values).all():
            raise ValueError(f"missing paired finite rows for {name}")
        gain = values - baseline[ids] if name.startswith("upper_policy_gain") else baseline[ids] - values
        slots = ids // self.horizon
        output = self.by_slot.setdefault(name, np.zeros((self.rows // self.horizon, 7)))
        for column, weight in enumerate((np.ones(len(ids)), gain > 0, gain < 0, gain > 1e-6,
                                         gain < -1e-6, np.maximum(gain, 0.), np.maximum(-gain, 0.))):
            np.add.at(output[:, column], slots, weight)

    def result(self):
        result = {}
        for name, slots in self.by_slot.items():
            if int(slots[:, 0].sum()) != int(np.isfinite(self.equal[name]).sum()):
                raise ValueError(f"incomplete equal/half comparison for {name}")
            result[name] = {str(i): [*map(int, slots[i, :5]), *map(float, slots[i, 5:])]
                            for i in np.flatnonzero(slots[:, 0])}
        return result


class CombatTeacherChange:
    """Split the change in KL to a fixed search target into drift and target gain."""

    def __init__(self, environments, horizon):
        self.environments = environments
        self.horizon = horizon
        self.before = {}
        self.stats = {}

    def observe(self, stage, ids, logits, targets, legal, losses):
        key = int(ids[0])
        logp = logits.float().masked_fill(~legal, -torch.inf).log_softmax(-1)[legal].cpu().numpy().astype(float)
        loss = losses.detach().cpu().double().numpy()
        if stage == "before":
            self.before[key] = (ids.copy(), logp, loss)
            return
        original_ids, old, old_loss = self.before[key]
        if not np.array_equal(original_ids, ids) or old.shape != logp.shape:
            raise ValueError("combat teacher comparison changed the paired actions")
        starts = np.r_[0, legal.sum(1).cpu().numpy().cumsum()[:-1]]
        p, q = np.exp(logp), np.exp(old)
        fixed = targets[legal].cpu().double().numpy()
        drift = np.add.reduceat(p*(logp-old), starts)
        gain = np.add.reduceat((p-q)*(fixed-old), starts)
        change = loss-old_loss
        if not np.allclose(drift-gain, change, atol=2e-6, rtol=1e-5):
            raise ValueError("old-policy KL and fixed search tilt do not reconstruct the teacher loss")
        summary = self.stats.setdefault(str(stage), np.zeros((self.environments, 4)))
        slots = ids // self.horizon
        for i, values in enumerate((np.ones(len(ids)), drift, gain, change)):
            np.add.at(summary[:, i], slots, values)

    def result(self):
        return {stage: {str(i): [int(rows[i, 0]), *map(float, rows[i, 1:])]
                        for i in np.flatnonzero(rows[:, 0])} for stage, rows in self.stats.items()}


class ValueChange:
    """Measure squared prediction movement and its alignment with the fixed value residual."""

    def __init__(self):
        self.before = {}
        self.stats = {}

    def observe(self, stage, ids, kinds, values, returns):
        key = int(ids[0])
        if stage == "before":
            self.before[key] = (ids.copy(), values.copy())
            return
        old_ids, old = self.before[key]
        if not np.array_equal(old_ids, ids):
            raise ValueError("value comparison changed the paired observations")
        movement = values-old
        alignment = 2*(returns-old)*movement
        phase = self.stats.setdefault(str(stage), {role: np.zeros(3) for role in ROLES})
        for i, role in enumerate(ROLES):
            use = kinds == i
            phase[role] += [np.count_nonzero(use), np.square(movement[use]).sum(), alignment[use].sum()]

    def result(self):
        return {stage: {name: [int(n), squared, alignment] for name, (n, squared, alignment) in roles.items()}
                for stage, roles in self.stats.items()}


@torch.no_grad()
def heldout(model, indices, combat_id, clip_range, *, row_effects=None, teacher_change=None, value_change=None, factor=None):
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
        if value_change is not None:
            value_change.observe(factor, ids, kind.cpu().numpy(), values.flatten().cpu().double().numpy(),
                                 batch.returns.flatten().cpu().double().numpy())
        valid_actor = ~obs["_search_executed"].bool().flatten()
        log_ratio = torch.where(valid_actor, logp - batch.old_log_prob, 0.)
        ratio = log_ratio.exp()
        advantage = model_normalized_advantages(model, batch.advantages)
        gain = torch.minimum(ratio * advantage, ratio.clamp(1. - clip_range, 1. + clip_range) * advantage) - advantage

        def add(name, selected, values):
            rows = selected.cpu().numpy()
            values = values.detach().cpu().double().numpy()
            np.add.at(stats[name][:, 0], slots[rows], 1)
            np.add.at(stats[name][:, 1], slots[rows], values)
            if row_effects is not None:
                row_effects.observe(factor, name, ids[rows], values)

        for i, role in enumerate(ROLES):
            selected = kind == i
            add(role + "_value_mse", selected, squared[selected])
        actor = (kind == 0) & valid_actor
        add("upper_policy_gain", actor, gain[actor])
        if row_effects is not None:
            choice = actor & (batch.action_masks.bool().sum(-1) > 1)
            choice_rows = choice.cpu().numpy()
            row_effects.observe(factor, "upper_policy_gain_choice", ids[choice_rows], gain[choice].cpu().double().numpy())
        add("upper_kl", actor, ((ratio - 1) - log_ratio)[actor])
        teacher = obs["_search_valid"].bool().flatten() & (kind == 1)
        if teacher.any():
            error = search_kl(masked[teacher], obs["_search_target"][teacher], batch.action_masks[teacher].bool(),
                              objective=model.deck_search_config.get("objective", "prior-advantage-kl-v1"))
            add("combat_teacher_loss", teacher, error)
            if teacher_change is not None:
                teacher_change.observe(factor, ids[teacher.cpu().numpy()], masked[teacher], obs["_search_target"][teacher],
                                       batch.action_masks[teacher].bool(), error)
    return {name: {str(i): [int(a[i, 0]), float(a[i, 1])] for i in np.flatnonzero(a[:, 0])}
            for name, a in stats.items()}


def measure(model, clip_range, clip_range_vf, *, ring, synchronize, average):
    with ExitStack() as resources:
        return _measure_epoch(model, clip_range, clip_range_vf, ring=ring, synchronize=synchronize,
                              average=average, resources=resources)


def _measure_epoch(model, clip_range, clip_range_vf, *, ring, synchronize, average, resources):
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
    holdout_seed = int(os.environ.get("STS_LAYER_HOLDOUT_SEED", "20261120"))
    selected = np.random.RandomState(holdout_seed + rank).choice(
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
                  optimizer_learning_rates=[float(group["lr"]) for group in model.policy.optimizer.param_groups],
                  source=Path(os.environ["STS_LAYER_SOURCE"]).name, round=int(os.environ["STS_LAYER_ROUND"]),
                  holdout_slots=sorted(map(int, selected)), holdout_seed=holdout_seed,
                  actions=int(len(order)), steps=len(train)//size,
                  targets_sha256=hashlib.sha256(np.ascontiguousarray(buf.returns)).hexdigest(),
                  return_stats={role:dict(count=int((types == i).sum()), target_sum=float(buf.returns[types == i].sum(dtype=np.float64)),
                                          pre_sse=float(np.square(buf.values[types == i].astype(np.float64)-buf.returns[types == i]).sum()))
                                for i, role in enumerate(ROLES)}, attribution=[], validation={})
    timings = getattr(model, "_nosl_is_az_rollout_timings", {})
    report["rollout_timings"] = {key: float(timings[key]) for key in
                                 ("collection_seconds", "simulator_transitions", "selection_prefix_decisions", "real_rows")
                                 if key in timings}
    if getattr(model, "deck_search_last_stats", None):
        from rl.search.full480 import full_seeded
        report["final_search_counts"] = {key: int(full_seeded.count[key]) for key in
                                         ("roots", "simulations", "steps", "atomic_steps", "terminal", "cuts")}

    def publish():
        temp = output.with_suffix(".tmp")
        temp.write_text(json.dumps(report, allow_nan=False))
        temp.replace(output)

    with patch.object(buf, "advantages", buf.advantages[:, ~np.isin(np.arange(buf.n_envs), selected)]):
        prepare_advantage_normalization(model, world_size=ring.world_size, average=average)
    row_only = os.environ.get("STS_LAYER_ROW_AUDIT_ONLY") == "1"
    teacher_change = CombatTeacherChange(buf.n_envs, buf.buffer_size) if (
        row_only and (model.deck_search_config or {}).get("objective") == "prior-advantage-kl-v1") else None
    if row_only:
        fit_slots = np.setdiff1d(np.arange(buf.n_envs), selected)
        sample_rng = np.random.default_rng(holdout_seed + rank + 1_000_003)
        observed = sample_rng.choice(fit_slots, min(len(selected), len(fit_slots)), replace=False)
        fit_probe = np.sort(train[np.isin(train // buf.buffer_size, observed)])
        report["fitted_slots"] = sorted(map(int, observed))
        report["fitted_sample"] = {"before": heldout(model, fit_probe, combat_id, clip_range)}
    value_change = ValueChange() if row_only else None
    report["validation"]["before"] = heldout(model, test, combat_id, clip_range, teacher_change=teacher_change,
                                             value_change=value_change, factor="before")
    publish()
    initial = snapshot(model)
    caps = deepcopy(getattr(model, "_ppo_microbatch_caps", {}))
    cpu_rng, gpu_rng = torch.get_rng_state(), torch.cuda.get_rng_state(model.device)
    base_chunks = packed_ppo.packed_chunks
    base_backward = packed_ppo.ppo_chunked_backward
    nsteps = len(train) // size
    dense = os.environ.get("STS_LAYER_ALL_STEPS") == "1"
    monitored, checkpoints = measurement_steps(nsteps, dense)
    if row_only:
        monitored, checkpoints = set(), set()
    align_steps = {0, nsteps // 2, nsteps - 1} if row_only else set()
    gradient_steps = monitored | align_steps
    row_effects = PairedRowEffects(len(order), buf.buffer_size) if row_only or dense else None
    movement = None
    if row_only and rank == 0:
        files = [resources.enter_context(tempfile.TemporaryFile(dir="/dev/shm")) for _ in range(2)]
        movement = PairedDisplacements(model.policy, *files)
    report["scheduled_steps"] = sorted(s + 1 for s in monitored)
    if row_only:
        report["half_alignment"] = []
    report["intermediate_validation"] = {str(s): {} for s in sorted(checkpoints)}

    for factor in ((1., .5) if row_only else (1., 2., .5)):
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
            for finished, batch in enumerate(buf._prefetched_samples(train, size), 1):
                yield batch
                if finished in checkpoints:
                    with torch.random.fork_rng(devices=[model.device]):
                        observed = heldout(model, test, combat_id, clip_range)
                    report["intermediate_validation"][str(finished)][str(factor)] = observed
                    publish()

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
            if factor == 1 and step in gradient_steps:
                obs = batch.observations
                current = int(phase_ids(obs["phase"][:1], obs["combat_exit_anchor"][:1], combat_id).item())
                if previous_role is not None and current != previous_role:
                    cumulative[previous_role] = pack_gradients(m)
                previous_role = current
            return base_backward(m, batch, *args, **kwargs)

        def sync(index):
            nonlocal step, previous_role
            assert step == index
            if factor == 1 and step in gradient_steps:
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
                        joint = pack_gradients(model)
                        if step in align_steps:
                            alignment = measure_half_alignment(model, gradients, joint, counts)
                            report["half_alignment"].append(dict(step=step + 1, **alignment))
                        else:
                            measurement = measure_step(model, gradients, joint)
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
        report["validation"][str(factor)] = heldout(model, test, combat_id, clip_range,
                                                   row_effects=row_effects if factor in (1., .5) else None,
                                                   teacher_change=teacher_change, value_change=value_change, factor=factor)
        if row_only:
            report["fitted_sample"][str(factor)] = heldout(model, fit_probe, combat_id, clip_range)
        if movement is not None:
            displacement = movement.record(model.policy, factor)
            if displacement is not None:
                report["net_half_vs_equal_displacement"] = displacement
        publish()
    if row_effects is not None:
        report["paired_rows_half_vs_equal"] = row_effects.result()
    if teacher_change is not None:
        report["combat_teacher_decomposition"] = teacher_change.result()
    if value_change is not None:
        report["value_decomposition"] = value_change.result()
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
