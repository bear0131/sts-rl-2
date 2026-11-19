from itertools import islice
import numpy as np


def joint_initial(owners, rows):
    import torch
    from .upper import UpperPolicyInference

    policy = owners[0].frozen_policy
    assert not policy.training and next(policy.parameters()).is_cuda
    keys = policy.core.context.keys
    dev = next(policy.parameters()).device
    assert torch.cuda.get_device_properties(dev).multi_processor_count == 170
    with (
        torch.inference_mode(),
        UpperPolicyInference(policy.core, dev, worker_snapshot=True) as upp,
    ):
        entries = iter(rows.values())
        while chunk := list(islice(entries, 256)):
            obs = {k: np.stack([r["observation"][k] for r in chunk]) for k in keys}
            latent = np.concatenate(upp.deck.context(obs), axis=1)
            for owner in owners:
                owner.send("initial_context", (obs, latent))

    # The parent finishes its only joint forward here. Its allocator cache cannot
    # be reused by either MPS worker during the rest of the rollout.
    with torch.cuda.device(dev):
        before = torch.cuda.memory_reserved(dev)
        torch.cuda.empty_cache()
        released = before - torch.cuda.memory_reserved(dev)
    print(f"C49_PARENT_CACHE_RELEASE {released}", flush=True)


def seed(upper, payload):
    (obs, z) = payload
    keys = sorted(obs)

    def getkey(d, i):
        return tuple((np.ascontiguousarray(d[k][i]).tobytes() for k in keys))

    index = {getkey(obs, i): i for i in range(len(z))}

    def values(missing):
        ix = [
            index[getkey(missing, i)] for i in range(len(next(iter(missing.values()))))
        ]
        return (z[ix], np.zeros(len(ix), dtype=np.float32))

    (imported, _) = upper.deck.cache.forward(obs, values)
    assert np.array_equal(imported, z)
