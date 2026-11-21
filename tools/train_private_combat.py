"""Run native full-game PPO with updates restricted to the private combat network.

Use the usual distributed trainer arguments. STS_COMBAT_AUDIT names a directory
on the training host. Each rank writes its weight hashes and natural game outcomes
there after every PPO epoch. The native sampler, search, loss and monitor stay active.
"""

import hashlib
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch


def combat_parameters(policy):
    def storage(tensor):
        return tensor.untyped_storage().data_ptr()

    def exclusive(name):
        # DeckLatentCore.anchor_with_context reads the combat relic summary as an input.
        return name.startswith("core.combat.") and not name.startswith((
            "core.combat.summaries.relic_identity.", "core.combat.summaries.relic_counter."))

    named = list(policy.named_parameters(remove_duplicate=False)) + list(policy.named_buffers(remove_duplicate=False))
    protected = {storage(t) for name, t in named if not exclusive(name) and t.numel()}
    private = {id(p) for name, p in policy.named_parameters(remove_duplicate=False)
               if exclusive(name) and p.numel() and storage(p) not in protected and p.requires_grad}
    locked = [p for p in policy.parameters() if id(p) not in private]
    if not private or not locked:
        raise ValueError("expected private combat parameters and a separate frozen policy")
    return [p for p in policy.parameters() if id(p) in private], locked


def fingerprints(policy, trainable):
    movable = {p.untyped_storage().data_ptr() for p in trainable}
    hashes = {"combat": hashlib.sha256(), "frozen": hashlib.sha256()}
    for name, tensor in sorted(policy.state_dict().items()):
        digest = hashes["combat" if tensor.untyped_storage().data_ptr() in movable else "frozen"]
        digest.update(f"{name}\0{tensor.dtype}\0{tuple(tensor.shape)}\0".encode())
        data = tensor.detach().reshape(-1).contiguous().cpu().view(torch.uint8).numpy()
        digest.update(memoryview(data))
    return {name: digest.hexdigest() for name, digest in hashes.items()}


def combat_optimizer_step(model, locked, native_step):
    # The native gradient ring installs numerical zeros for unused heads. Adam
    # would apply their historical momentum. Exclude them before clipping and Adam.
    for parameter in locked:
        parameter.grad = None
    return native_step(model)


@torch.no_grad()
def probe_predictions(model, indices, combat_id):
    """Compare fixed training observations before/after the native epoch without changing the rollout."""
    from rl.algorithms.search_auxiliary import search_kl

    core = model.policy.core
    mode = model.policy.training
    hashes = {key: hashlib.sha256() for key in ("upper", "anchor")}
    counts = dict(upper=0, anchor=0, combat=0, teacher=0)
    teacher_loss = combat_squared_error = 0.
    model.policy.set_training_mode(False)
    try:
        with patch.object(core, "_context_cache", None), patch.object(core, "_actor_context", None):
            for start in range(0, len(indices), 256):
                batch = model.rollout_buffer._get_samples(indices[start:start+256])
                obs = batch.observations
                with model.autocast_context():
                    logits, value = core.eager_actor_critic({k: v for k, v in obs.items() if not k.startswith("_search_")})
                value = value.flatten()
                anchor = obs["combat_exit_anchor"].bool().reshape(len(value), -1).any(1)
                upper = (obs["phase"].flatten() != combat_id) & ~anchor
                combat = ~upper & ~anchor
                # Only actors outside combat and the value at combat exits are supposed to be invariant.
                for role, use, outputs in (("upper", upper, (logits, value)), ("anchor", anchor, (value,))):
                    counts[role] += int(use.sum())
                    for output in outputs:
                        hashes[role].update(output[use].contiguous().float().cpu().numpy().tobytes())
                counts["combat"] += int(combat.sum())
                combat_squared_error += float((value[combat]-batch.returns[combat]).square().double().sum())
                teacher = combat & obs["_search_valid"].bool().flatten()
                if teacher.any():
                    scores = search_kl(logits[teacher], obs["_search_target"][teacher], batch.action_masks[teacher].bool(),
                                       objective=model.deck_search_config["objective"])
                    counts["teacher"] += len(scores)
                    teacher_loss += float(scores.double().sum())
    finally:
        model.policy.set_training_mode(mode)
    return dict(counts=counts, upper_fingerprint=hashes["upper"].hexdigest(),
                anchor_fingerprint=hashes["anchor"].hexdigest(), combat_search_kl_sum=teacher_loss,
                combat_value_squared_error=combat_squared_error)


def main():
    from env.core import vocab
    from rl.algorithms import full480, packed_ppo
    from rl.search.full480 import full_seeded
    from rl.training import distributed_sb3 as trainer

    directory = Path(os.environ["STS_COMBAT_AUDIT"])
    directory.mkdir(parents=True, exist_ok=True)
    original_epoch = trainer.distributed_packed_epoch
    native_step = packed_ppo.optimizer_step
    record_end = full480.record_end
    rewards = []
    excluded = 0

    def collect(session, indices, dones, infos):
        nonlocal excluded
        record_end(session, indices, dones, infos)
        for done, info in zip(dones, infos, strict=True):
            if done:
                if info.get("TimeLimit.truncated") or info.get("episode_cohort_censored"):
                    excluded += 1
                else:
                    rewards.append(float(info["episode"]["r"]))

    def epoch(model, *args, **kwargs):
        nonlocal excluded
        private, locked = combat_parameters(model.policy)
        before = fingerprints(model.policy, private)
        number = int(model.ppo_rollouts_completed) + 1
        rank = int(os.environ["STS_PPO_BENCH_RANK"])
        buf = model.rollout_buffer
        rng = np.random.default_rng(20261121 + 2*number + rank)
        n = buf.buffer_size*buf.n_envs
        indices = np.sort(rng.choice(n, min(n, 4096), replace=False))
        combat_id = vocab.PHASE_VOCAB_INDEX["combat"]
        probe_before = probe_predictions(model, indices, combat_id)
        steps = 0

        def step(current):
            nonlocal steps
            steps += 1
            return combat_optimizer_step(current, locked, native_step)

        with patch.object(packed_ppo, "optimizer_step", step):
            result = original_epoch(model, *args, **kwargs)
        after = fingerprints(model.policy, private)
        if not steps or steps != result["optimizer_steps"] or after["frozen"] != before["frozen"] or after["combat"] == before["combat"]:
            raise RuntimeError("private combat update failed the optimizer count or weight fingerprint check")
        if excluded or len(rewards) != len(full_seeded.terminals):
            raise ValueError("full-game natural outcome counts differ from the native collector")
        probe_after = probe_predictions(model, indices, combat_id)
        if any(probe_before[key] != probe_after[key] for key in ("counts", "upper_fingerprint", "anchor_fingerprint")):
            raise RuntimeError("upper policy or combat-exit value changed on identical observations")
        sample = model._nosl_is_az_rollout_timings
        counts = full_seeded.count
        report = dict(round=number, rank=rank, optimizer_steps=steps,
                      learning_rates=[float(g["lr"]) for g in model.policy.optimizer.param_groups],
                      private_parameters=sum(p.numel() for p in private), frozen_parameters=sum(p.numel() for p in locked),
                      before=before, after=after, fixed_training_sample=dict(before=probe_before, after=probe_after),
                      natural_games=len(rewards), reward_sum=sum(rewards),
                      wins=sum(int(v["win"]) for v in full_seeded.terminals.values()),
                      floor_sum=sum(float(v["floor"]) for v in full_seeded.terminals.values()),
                      sampled_rows=model.rollout_buffer.buffer_size*model.rollout_buffer.n_envs,
                      game_actions=int(sample["real_rows"]), selection_prefix_decisions=int(sample["selection_prefix_decisions"]),
                      sampling_seconds=float(sample["collection_seconds"]),
                      simulator_transitions=int(sample["simulator_transitions"]),
                      search_roots=int(counts["roots"]), search_leaves=int(counts["simulations"]),
                      search_transitions=int(counts["steps"]))
        file = directory / f"round-{number}-rank{rank}.json"
        tmp = file.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, allow_nan=False))
        tmp.replace(file)
        rewards.clear()
        excluded = 0
        return result

    with patch.object(full480, "record_end", collect), patch.object(trainer, "distributed_packed_epoch", epoch):
        trainer.main()


if __name__ == "__main__":
    main()
