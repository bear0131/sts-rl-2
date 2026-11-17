import hashlib
from types import SimpleNamespace
import numpy as np
import torch
from sts2.game import action_space as A, vocab as V
from sts2.game import game_actions as G

REWARD_PHASE = V.PHASE_VOCAB_INDEX["combat_reward"]
KINDS = {
    "gold": ("reward_gold", A.seg_base("REWARD_GOLD"), A.REWARD_GOLD),
    "potion": ("reward_potion_ids", A.seg_base("REWARD_POTION"), A.REWARD_POTION),
    "relic": ("reward_relic_ids", A.seg_base("REWARD_RELIC"), A.REWARD_RELIC),
}
REST_PHASE = V.PHASE_VOCAB_INDEX["rest"]
OPTIONS = {
    name: A.seg_base("CAMPFIRE") + index for name, index in G.CAMPFIRE_OPTIONS.items()
}
OPTIONS["skip"] = A.seg_base("PROCEED")


def state_digest(value):
    digest = hashlib.sha256()

    def visit(item):
        if torch.is_tensor(item):
            visit(item.detach().cpu().numpy())
        elif isinstance(item, np.ndarray):
            digest.update(str((item.dtype, item.shape)).encode())
            digest.update(item.tobytes())
        elif isinstance(item, dict):
            for key in sorted(item, key=repr):
                visit(key)
                visit(item[key])
        elif isinstance(item, (list, tuple)):
            for child in item:
                visit(child)
        else:
            digest.update(repr(item).encode())

    visit(value)
    return digest.hexdigest()


def observation_as_tensor(obs, device):
    return {k: torch.as_tensor(v, device=device) for k, v in obs.items()}


def reward_probabilities(distribution, observations):
    """Read the already-sampled masked categorical; no extra forward or RNG."""
    indices = np.flatnonzero(
        np.asarray(observations["phase"]).reshape(-1) == REWARD_PHASE
    )
    if not len(indices):
        return indices, np.empty((0, len(KINDS)), dtype=np.float32)
    import torch

    probabilities = distribution.distribution.probs
    selected = probabilities.index_select(
        0, torch.as_tensor(indices, device=probabilities.device)
    )
    masses = torch.stack(
        [
            selected[:, start : start + width].sum(-1)
            for _, start, width in KINDS.values()
        ],
        dim=-1,
    )
    return indices, masses.detach().float().cpu().numpy()


def campfire_probabilities(distribution, observations):
    """Read the existing masked distribution, conditional on a main choice.

    Potion actions can also be legal at a campfire. Their probability mass
    must not enter the comparison with actual committed campfire choices.
    """
    indices = np.flatnonzero(
        np.asarray(observations["phase"]).reshape(-1) == REST_PHASE
    )
    if not len(indices):
        return indices, np.empty((0, len(OPTIONS)), dtype=np.float32)
    import torch

    probs = distribution.distribution.probs
    selected = probs.index_select(0, torch.as_tensor(indices, device=probs.device))
    selected = selected[:, list(OPTIONS.values())].detach().float()
    selected = selected / selected.sum(-1, keepdim=True).clamp_min(
        torch.finfo(torch.float32).tiny
    )
    return indices, selected.cpu().numpy()


reward_monitor = SimpleNamespace(policy_probabilities=reward_probabilities)
campfire_monitor = SimpleNamespace(policy_probabilities=campfire_probabilities)
