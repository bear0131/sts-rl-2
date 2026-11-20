"""Replay a frozen distributed PPO rollout through packed and mixed execution.

Invoke in place of -m rl.training.distributed_sb3 in an isolated native training
plan. STS_PPO_BENCH_REPORT names the per-rank JSON report. The runner finishes
the isolated round with the packed arm and its own checkpoint directory.
Set STS_PPO_BENCH_TIMING_ONLY=1 to omit the additional held-out fit.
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


def value_on_slots(model, indices):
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
    error = predicted - target
    result = {}
    for name, chosen in (('all', np.ones(len(indices), bool)), ('combat', combat & ~anchor),
                         ('anchor', anchor), ('upper', ~combat)):
        result[name] = dict(n=int(chosen.sum()), sse=float(np.square(error[chosen]).sum()),
                            stored_sse=float(np.square((old-target)[chosen]).sum()),
                            prediction_difference_sse=float(np.square((predicted-old)[chosen]).sum()))
    result['slot_mse'] = {str(k): float(np.square(error[slot == k]).mean()) for k in np.unique(slot)}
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

    def compare(model, clip_range, clip_range_vf, *, ring, synchronize, average):
        buffer, policy = model.rollout_buffer, model.policy
        size = model.batch_size * model.gradient_accumulation_steps
        count = buffer.n_envs * buffer.buffer_size
        assert buffer.full and count % size == 0 and ring.world_size == 2 and size == 1024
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
        nsteps = count // size
        rank = int(os.environ['STS_PPO_BENCH_RANK'])
        selected = np.random.RandomState(20261120+rank).choice(buffer.n_envs, buffer.n_envs//8, replace=False)
        held = np.isin(order // buffer.buffer_size, selected)
        train, test = order[~held], np.sort(order[held])
        assert len(train) % size == 0 and len(test) and not np.intersect1d(train, test).size
        t, e = order[:size] % buffer.buffer_size, order[:size] // buffer.buffer_size
        old_error = buffer.values[t,e].astype(np.float64) - buffer.returns[t,e].astype(np.float64)
        timing_only = os.environ.get('STS_PPO_BENCH_TIMING_ONLY') == '1'
        report = dict(world_size=ring.world_size, rank=rank, timing_only=timing_only,
                      rows=count, optimizer_batch_per_rank=size, optimizer_steps=nsteps,
                      order_sha256=hashlib.sha256(order.astype('<i8').tobytes()).hexdigest(),
                      targets_sha256=hashlib.sha256(np.ascontiguousarray(buffer.returns)).hexdigest(),
                      input_policy_sha256=hashlib.sha256(initial.numpy()).hexdigest(),
                      first_batch_stored_mse=float(np.square(old_error).mean()),
                      holdout_slots=sorted(map(int, selected)), passes=[])
        first = {}
        passes = [(1, 'packed', False), (1, 'mixed', False), (nsteps, 'mixed', False)]
        if not timing_only:
            passes.append((len(train)//size, 'packed', True))
        passes.append((nsteps, 'packed', False))
        for limit, label, validation in passes:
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
                report['holdout_before'] = value_on_slots(model, test)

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
            entry = dict(label=label, steps=limit, rows=limit*size, wall_seconds=seconds,
                         fit_excludes_holdout=validation,
                         backward_seconds=result['backward_sec'], sync_seconds=result['sync_sec'],
                         adam_seconds=result['optimizer_step_sec'], chunks=model._ppo_microbatch_stats['chunks'],
                         oom_retries=model._ppo_microbatch_stats['oom_retries'], overflow_retries=result['overflow_retries'],
                         peak_allocated_bytes=torch.cuda.max_memory_allocated(model.device),
                         loss_mean=float(np.mean(result['losses'])), metrics=np.mean(result['metrics'], axis=0).tolist())
            if validation:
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
            tmp = path.with_suffix('.tmp')
            tmp.write_text(json.dumps(report, allow_nan=False, indent=2))
            os.replace(tmp, path)
            print('FROZEN_PPO_PASS', label, limit, round(seconds, 3), flush=True)
        average(dict(benchmark_complete=1.))
        return result

    if configure_only:
        return compare
    with patch.object(trainer, 'distributed_packed_epoch', compare):
        trainer.main()


if __name__ == '__main__':
    run()
