"""Replay a frozen distributed PPO rollout through packed and mixed execution.

Invoke in place of -m rl.training.distributed_sb3 in an isolated native training
plan. STS_PPO_BENCH_REPORT names the per-rank JSON report. The runner finishes
the isolated round with the packed arm and its own checkpoint directory.
Set STS_PPO_BENCH_TIMING_ONLY=1 to omit the additional held-out fit.
STS_PPO_HOLDOUT_BATCHES accepts comma-separated global batches for a paired
held-out comparison on one frozen rollout. Each fit uses the native packed path.
"""
from contextlib import ExitStack
from copy import deepcopy
import hashlib
import io
import json
import os
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import zipfile


def mixed_chunks(model, batch, config, *, planned=False):
    from rl.algorithms.ppo import model_normalized_advantages
    if model.ppo_advantage_normalization != 'rollout' or not model.normalize_advantage:
        raise ValueError('this comparison requires the original global rollout normalization')
    yield batch, model_normalized_advantages(model, batch.advantages), 1.0, 'mixed'


def distance(first, second):
    import torch
    if first.shape != second.shape:
        raise ValueError('vector lengths differ')
    a2 = b2 = error2 = dot = maximum = 0.
    for a, b in zip(first.split(1 << 20), second.split(1 << 20), strict=True):
        a, b = a.double(), b.double()
        diff = a - b
        a2 += torch.dot(a, a).item()
        b2 += torch.dot(b, b).item()
        error2 += torch.dot(diff, diff).item()
        dot += torch.dot(a, b).item()
        maximum = max(maximum, diff.abs().max().item())
    return dict(max_abs=maximum, relative_l2=(error2/max(a2, 1e-30))**.5,
                cosine=dot/max((a2*b2)**.5, 1e-30), first_l2=a2**.5, second_l2=b2**.5)


def observed_combat_exits(buffer, indices, combat_id):
    """Align each held-out combat action with its observed exit in the same game."""
    import numpy as np
    phase = buffer.observations['phase'][..., 0]
    anchor = buffer.observations['combat_exit_anchor'].any(axis=-1)
    next_exit = np.full(phase.shape[1], -1, dtype=np.int32)
    exit_steps = np.full(phase.shape, -1, dtype=np.int32)
    has_end = np.zeros(phase.shape[1], dtype=bool)
    reward_to_end = np.zeros(phase.shape[1], dtype=np.float64)
    observed_reward = np.full(phase.shape, np.nan, dtype=np.float64)
    for t in range(len(phase) - 1, -1, -1):
        if t + 1 < len(phase):
            done = buffer.episode_starts[t + 1].astype(bool)
            next_exit[done] = -1
            has_end |= done
            reward_to_end[done] = 0.
        reward_to_end += buffer.rewards[t]
        observed_reward[t, has_end] = reward_to_end[has_end]
        next_exit[phase[t] != combat_id] = -1
        next_exit[anchor[t]] = t
        active = (phase[t] == combat_id) & ~anchor[t]
        exit_steps[t, active] = next_exit[active]
    step, slot = indices % buffer.buffer_size, indices // buffer.buffer_size
    exit_t = exit_steps[step, slot]
    reached = exit_t >= 0
    env, end = slot[reached], exit_t[reached]
    local = np.asarray(buffer.returns[step[reached], env], dtype=np.float64)
    old_exit = np.asarray(buffer.values[end, env], dtype=np.float64)
    exit_return = np.asarray(buffer.returns[end, env], dtype=np.float64)
    positions = np.full(phase.size, -1, dtype=np.int32)
    positions[indices] = np.arange(len(indices))
    exit_rows = positions[end + env * buffer.buffer_size]
    if (exit_rows < 0).any():
        raise ValueError('hold out whole slots including the reached exits')
    # Gamma and room lambda are both one. Both labels include the same rewards
    # before the exit. Only the continuation at the exit changes.
    return dict(reached=reached, strategic=local - old_exit + exit_return,
                old_exit=old_exit, exit_rows=exit_rows, realized=observed_reward[step, slot],
                observed_exits=len(np.unique(exit_rows)))


def anchor_tracking(predicted, reference, local, exits, slots):
    """Cross-score two critics against two anchors on identical observed fights."""
    import numpy as np
    chosen, ix = exits['reached'], exits['exit_rows']
    prefix = local[chosen] - exits['old_exit']
    old_target, new_target = prefix + reference[ix], prefix + predicted[ix]
    old_value, new_value = reference[chosen], predicted[chosen]
    teacher, learner = new_target - old_target, new_value - old_value
    columns = dict(reference_value_reference_anchor=(old_value-old_target)**2,
                   current_value_reference_anchor=(new_value-old_target)**2,
                   reference_value_current_anchor=(old_value-new_target)**2,
                   current_value_current_anchor=(new_value-new_target)**2,
                   anchor_shift_sq=teacher**2, combat_shift_sq=learner**2, shift_dot=teacher*learner,
                   reference_target=old_target, reference_target_sq=old_target**2, reference_value=old_value,
                   current_target=new_target, current_target_sq=new_target**2, current_value=new_value)
    env = slots[chosen]
    totals = [np.bincount(env, weights=x, minlength=int(slots.max())+1) for x in columns.values()]
    counts = np.bincount(env, minlength=int(slots.max())+1)
    unique = np.unique(ix)
    return dict(columns=['n', *columns], by_slot={str(k): [int(counts[k]), *[float(v[k]) for v in totals]]
                for k in np.unique(slots)}, unique_exits=len(unique),
                unique_exit_shift_sse=float(np.square(predicted[unique]-reference[unique]).sum()))


def value_on_slots(model, indices, *, exits=None):
    import numpy as np
    import torch
    from env.core import vocab
    buffer = model.rollout_buffer
    predictions = []
    with torch.no_grad(), model.autocast_context():
        for start in range(0, len(indices), 256):
            batch = buffer._get_samples(indices[start:start+256])
            obs = {k: v for k, v in batch.observations.items() if not k.startswith('_search_')}
            _, values = model.policy.core.eager_actor_critic(obs)
            predictions.append(values.detach().flatten().cpu().numpy().astype(np.float64))
    predicted = np.concatenate(predictions)
    step, slot = indices % buffer.buffer_size, indices // buffer.buffer_size
    target = np.asarray(buffer.returns[step, slot], dtype=np.float64).reshape(-1)
    old = np.asarray(buffer.values[step, slot], dtype=np.float64).reshape(-1)
    phase = buffer.observations['phase'][step, slot].reshape(-1)
    anchor = buffer.observations['combat_exit_anchor'][step, slot].any(axis=-1)
    combat = phase == vocab.PHASE_VOCAB_INDEX['combat']
    result = {}
    groups = [('all', np.ones(len(indices), bool), target), ('combat', combat & ~anchor, target),
              ('anchor', anchor, target), ('upper', ~combat, target)]
    if exits is not None:
        chosen = exits['reached']
        assert np.all((combat & ~anchor)[chosen])
        strategic = target.copy()
        strategic[chosen] = exits['strategic']
        groups.extend([('observed_exit_local', chosen, target), ('observed_exit_strategic', chosen, strategic)])
        completed = chosen & np.isfinite(exits['realized'])
        groups.extend([('completed_local', completed, target), ('completed_realized', completed, exits['realized'])])
        result['exit_counts'] = dict(fights=exits['observed_exits'], actions=int(chosen.sum()),
            same_as_exit_value=int(np.isclose(target[chosen], exits['old_exit'], rtol=0, atol=1e-6).sum()),
            completed_strategic_reward_max_difference=float(np.max(np.abs(strategic[completed]-exits['realized'][completed]), initial=0.)))
        result['slot_moments'] = {}
        if 'reference_predictions' not in exits:
            exits['reference_predictions'] = predicted.copy()
        result['anchor_tracking'] = anchor_tracking(predicted, exits['reference_predictions'], target, exits, slot)
    for name, chosen, labels in groups:
        error = (predicted - labels)[chosen]
        result[name] = dict(n=int(chosen.sum()), sse=float(np.square(error).sum()),
                            stored_sse=float(np.square((old-labels)[chosen]).sum()),
                            prediction_difference_sse=float(np.square((predicted-old)[chosen]).sum()))
        if exits is not None:
            counts = np.bincount(slot[chosen], minlength=buffer.n_envs)
            squares = np.bincount(slot[chosen], weights=np.square(error), minlength=buffer.n_envs)
            result['slot_moments'][name] = {str(k): [int(counts[k]), float(squares[k])] for k in np.unique(slot)}
            result[name]['error_sum'] = float(error.sum())
    result['slot_mse'] = {str(k): float(np.square((predicted-target)[slot == k]).mean()) for k in np.unique(slot)}
    return result


def run(*, configure_only=False):
    import numpy as np
    import torch
    from rl.algorithms import packed_ppo
    from rl.training import distributed_sb3 as trainer

    production = trainer.distributed_packed_epoch
    path = Path(os.environ['STS_PPO_BENCH_REPORT'])
    if path.exists():
        raise FileExistsError(path)

    def publish(report):
        tmp = path.with_suffix('.tmp')
        tmp.write_text(json.dumps(report, allow_nan=False, indent=2))
        os.replace(tmp, path)

    def compare(model, clip_range, clip_range_vf, *, ring, synchronize, average):
        buffer, policy = model.rollout_buffer, model.policy
        native_size = model.batch_size * model.gradient_accumulation_steps
        count = buffer.n_envs * buffer.buffer_size
        assert buffer.full and count % native_size == 0
        assert model.ppo_update_config['prefetch_groups'] and model.ppo_update_config['execution'] == 'deck-latent-448'
        generator = np.random.RandomState()
        generator.set_state(np.random.get_state())
        order = generator.permutation(count)
        frozen = io.BytesIO()
        torch.save((policy.state_dict(), policy.optimizer.state_dict()), frozen)
        cpu_rng, gpu_rng = torch.get_rng_state(), torch.cuda.get_rng_state(model.device)
        caps = deepcopy(getattr(model, '_ppo_microbatch_caps', {}))
        normalization = deepcopy(model._ppo_advantage_stats)
        params = [p for p in policy.parameters() if p.requires_grad]

        def vector():
            return torch.cat([p.detach().reshape(-1).cpu() for p in params])

        initial = vector()
        nsteps = count // native_size
        rank = int(os.environ['STS_PPO_BENCH_RANK'])
        selected = np.random.RandomState(20261120+rank).choice(buffer.n_envs, buffer.n_envs//8, replace=False)
        held = np.isin(order // buffer.buffer_size, selected)
        train, test = order[~held], np.sort(order[held])
        assert len(train) % native_size == 0 and len(test) and not np.intersect1d(train, test).size
        t, e = order[:native_size] % buffer.buffer_size, order[:native_size] // buffer.buffer_size
        old_error = buffer.values[t,e].astype(np.float64) - buffer.returns[t,e].astype(np.float64)
        timing_only = os.environ.get('STS_PPO_BENCH_TIMING_ONLY') == '1'
        report = dict(world_size=ring.world_size, rank=rank, timing_only=timing_only,
                      rows=count, optimizer_batch_per_rank=native_size, optimizer_steps=nsteps,
                      order_sha256=hashlib.sha256(order.astype('<i8').tobytes()).hexdigest(),
                      targets_sha256=hashlib.sha256(np.ascontiguousarray(buffer.returns)).hexdigest(),
                      input_policy_sha256=hashlib.sha256(initial.numpy()).hexdigest(),
                      first_batch_stored_mse=float(np.square(old_error).mean()),
                      holdout_slots=sorted(map(int, selected)), passes=[])
        first, exits = {}, None
        paired_batches = os.environ.get('STS_PPO_HOLDOUT_BATCHES')
        if paired_batches:
            from env.core import vocab
            assert model.gamma == model.policy.room_lambda == 1 and model.policy.combat_value_target == 'pre-reward-anchor'
            exits = observed_combat_exits(buffer, test, vocab.PHASE_VOCAB_INDEX['combat'])
            passes = []
            for batch in map(int, paired_batches.split(',')):
                if batch <= 0 or batch % (ring.world_size * model.batch_size) or len(train)*ring.world_size % batch:
                    raise ValueError(f'global batch {batch} does not divide the training rows at the native microbatch size')
                local = batch // ring.world_size
                passes.append((len(train)//local, 'packed', True, local))
        else:
            passes = [(1, 'packed', False, native_size), (1, 'mixed', False, native_size), (nsteps, 'mixed', False, native_size)]
            if not timing_only:
                passes.append((len(train)//native_size, 'packed', True, native_size))
        passes.append((nsteps, 'packed', False, native_size))
        for limit, label, validation, size in passes:
            frozen.seek(0)
            weights, adam = torch.load(frozen, map_location='cpu', weights_only=False)
            policy.load_state_dict(weights)
            policy.optimizer.load_state_dict(adam)
            del weights, adam
            policy.optimizer.zero_grad(set_to_none=True)
            policy.core._actor_context = None
            model._ppo_microbatch_caps = deepcopy(caps)
            model._ppo_advantage_stats = deepcopy(normalization)
            model._ppo_microbatch_stats = dict(chunks=0, rows=0, oom_retries=0, min_rows=size, max_rows=0)
            model._ppo_update_metric_sums = None
            model._ppo_update_metric_count = 0
            torch.set_rng_state(cpu_rng)
            torch.cuda.set_rng_state(gpu_rng, model.device)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(model.device)
            chosen = train if validation else order[:limit*size]
            if validation:
                from rl.algorithms.ppo import prepare_advantage_normalization
                with patch.object(buffer, 'advantages', buffer.advantages[:, ~np.isin(np.arange(buffer.n_envs), selected)]):
                    prepare_advantage_normalization(model, world_size=ring.world_size, average=average)
                if 'holdout_before' not in report:
                    report['holdout_before'] = value_on_slots(model, test, exits=exits)
                    alternatives = [name for name in ('previous', 'peer') if paired_batches and
                                    path.with_name(f'holdout-{name}-policy.zip').is_file()]
                    for alternative in alternatives:
                        checkpoint = path.with_name(f'holdout-{alternative}-policy.zip')
                        with zipfile.ZipFile(checkpoint) as archive, archive.open('policy.pth') as member:
                            payload = member.read()
                        report[f'{alternative}_policy_member_sha256'] = hashlib.sha256(payload).hexdigest()
                        other_weights = torch.load(io.BytesIO(payload), map_location='cpu', weights_only=True)
                        policy.load_state_dict(other_weights)
                        del payload, other_weights
                        policy.core._actor_context = None
                        report[f'holdout_{alternative}'] = value_on_slots(model, test, exits=exits)
                    if alternatives:
                        frozen.seek(0)
                        weights, adam = torch.load(frozen, map_location='cpu', weights_only=False)
                        policy.load_state_dict(weights)
                        del weights, adam
                        policy.core._actor_context = None
                    if paired_batches:
                        publish(report)

            def batches(batch_size, *, prefetch=False):
                assert prefetch and batch_size == size
                buffer.generator_ready = True
                yield from buffer._prefetched_samples(chosen, size)

            capture = []
            step = packed_ppo.optimizer_step

            def capture_step(m):
                capture.append(trainer.pack_gradients(m))
                return step(m)

            with ExitStack() as context:
                context.enter_context(patch.object(model, 'gradient_accumulation_steps', size // model.batch_size))
                context.enter_context(patch.object(buffer, 'get', batches))
                if limit == 1:
                    context.enter_context(patch.object(packed_ppo, 'optimizer_step', capture_step))
                if label == 'mixed':
                    context.enter_context(patch.object(packed_ppo, 'packed_chunks', mixed_chunks))
                    context.enter_context(patch.object(policy.core, 'actor_critic', policy.core.eager_actor_critic))
                torch.cuda.synchronize()
                average(dict(benchmark_ready=1.))
                started = perf_counter()
                if label == 'packed':
                    result = production(model, clip_range, clip_range_vf, ring=ring,
                                        synchronize=synchronize, average=average)
                else:
                    result = packed_ppo.packed_ppo_epoch(model, clip_range, clip_range_vf,
                                                        synchronize=synchronize, average=average)
                torch.cuda.synchronize()
                seconds = perf_counter() - started
            assert result['optimizer_steps'] == limit and model._ppo_update_metric_count == limit*size
            delta = vector() - initial
            entry = dict(label=label, steps=limit, rows=limit*size, global_batch=size*ring.world_size, wall_seconds=seconds,
                         fit_excludes_holdout=validation,
                         backward_seconds=result['backward_sec'], sync_seconds=result['sync_sec'],
                         adam_seconds=result['optimizer_step_sec'], chunks=model._ppo_microbatch_stats['chunks'],
                         oom_retries=model._ppo_microbatch_stats['oom_retries'], overflow_retries=result['overflow_retries'],
                         peak_allocated_bytes=torch.cuda.max_memory_allocated(model.device),
                         loss_mean=float(np.mean(result['losses'])), metrics=np.mean(result['metrics'], axis=0).tolist())
            if validation:
                if paired_batches:
                    entry['holdout_after'] = value_on_slots(model, test, exits=exits)
                else:
                    report['holdout_after'] = value_on_slots(model, test)
            elif limit in first:
                other_label, other_delta, other_grad = first.pop(limit)
                entry['compared_to'] = other_label
                entry['update_difference'] = distance(other_delta, delta)
                if limit == 1:
                    entry['gradient_difference'] = distance(other_grad, capture[0])
            else:
                first[limit] = label, delta, capture[0] if capture else None
            report['passes'].append(entry)
            publish(report)
            print('FROZEN_PPO_PASS', label, limit, round(seconds, 3), flush=True)
        average(dict(benchmark_complete=1.))
        return result

    if configure_only:
        return compare
    with patch.object(trainer, 'distributed_packed_epoch', compare):
        trainer.main()


if __name__ == '__main__':
    run()
