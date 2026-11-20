"""Observe synchronized gradients and PPO displacements on a disposable one-round RNG fork."""

from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import random
from unittest.mock import patch

import numpy as np
import torch


def write_json(path, value):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(value, allow_nan=False))
    tmp.replace(path)


def main():
    from rl.algorithms import full480, packed_ppo
    from rl.training import distributed_sb3 as trainer
    folder = Path(os.environ["STS_DIRECTION_OUTPUT"])
    folder.mkdir(exist_ok=True, parents=True)
    rank = int(os.environ["STS_DIRECTION_RANK"])
    sampling_seed = int(os.environ["STS_DIRECTION_SAMPLING_SEED"])
    optimizer_seed = int(os.environ["STS_DIRECTION_SHUFFLE_SEED"]) + rank
    native_epoch = trainer.distributed_packed_epoch
    native_step = packed_ppo.optimizer_step
    native_streams = full480.GameRandomStreams
    streams = []

    class SamplingFork(native_streams):
        def __init__(self, seed, first, slots):
            super().__init__(sampling_seed, first + rank * slots, slots)
            streams.append(self)
            self.actions, self.nonces = 0, 0
            self.fork_state = self.state_dict()

        def load_state_dict(self, previous):
            if previous["version"] != self.version or len(previous["upper"]) != len(self.upper):
                raise ValueError("incompatible saved sampler")
            super().load_state_dict(self.fork_state)

        def action(self, index, probabilities):
            self.actions += 1
            return super().action(index, probabilities)

        def nonce(self, index):
            self.nonces += 1
            return super().nonce(index)

    def store(index, vectors):
        path = folder / f"round-{index}.pth"
        if path.exists():
            raise FileExistsError(path)
        tmp = path.with_suffix(".part")
        torch.save(vectors, tmp)
        tmp.replace(path)
        with path.open("rb") as data:
            digest = hashlib.file_digest(data, "sha256").hexdigest()
        write_json(path.with_suffix(".json"), dict(policy_sha256=digest, size=path.stat().st_size))

    def epoch(model, *args, **kwargs):
        if not streams or min(streams[-1].actions, streams[-1].nonces) == 0:
            raise ValueError("the actual collection did not use the forked policy and search RNG")
        np.random.seed(optimizer_seed)
        random.seed(optimizer_seed)
        torch.manual_seed(optimizer_seed)
        torch.cuda.manual_seed_all(optimizer_seed)
        buf = model.rollout_buffer
        rows = buf.buffer_size * buf.n_envs
        if buf.buffer_size != 768 or buf.n_envs != 256:
            raise ValueError("unexpected per-rank rollout")
        moment_steps = sorted({int(s["step"]) for s in model.policy.optimizer.state.values()})
        fingerprints = {k: hashlib.sha256(np.ascontiguousarray(getattr(buf, k)).view(np.uint8)).hexdigest()
                        for k in ("actions", "rewards", "returns", "values", "episode_starts")}
        report = dict(rank=rank, rows=rows, sampling_seed=sampling_seed, shuffle_seed=optimizer_seed,
                      sampler_instances=len(streams), sampler_actions=streams[-1].actions, search_nonces=streams[-1].nonces,
                      starting_adam_steps=moment_steps, rollout=fingerprints)
        params = dict(model.policy.named_parameters())
        before = {k: p.detach().cpu().clone() for k, p in params.items()} if rank == 0 else {}
        counter = 0

        def delta():
            return {k: p.detach().cpu() - before[k] for k, p in params.items()}

        def observe_step(model):
            nonlocal counter
            counter += 1
            if rank == 0 and counter == 1:
                store(0, {k: p.grad.detach().cpu() if p.grad is not None else torch.zeros_like(before[k])
                          for k, p in params.items()})
            result = native_step(model)
            if rank == 0 and counter == 1:
                store(1, delta())
            return result

        with patch.object(packed_ppo, "optimizer_step", observe_step):
            result = native_epoch(model, *args, **kwargs)
        if counter != 24 or moment_steps != [8016]:
            raise ValueError(f"unexpected number of Adam steps: {moment_steps} + {counter}")
        if rank == 0:
            store(2, delta())
        report.update(optimizer_steps=counter)
        write_json(folder / f"measure-rank{rank}.json", report)
        return result

    with ExitStack() as context:
        context.enter_context(patch.object(full480, "GameRandomStreams", SamplingFork))
        context.enter_context(patch.object(trainer, "distributed_packed_epoch", epoch))
        trainer.main()


if __name__ == "__main__":
    main()
