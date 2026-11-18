
from gymnasium import spaces
import numpy as np
import torch

from .checkpoint import Generation
from .decision.deck_latent import DeckLatentCore


def restore_policy(directory, rank=0, device="cpu", *, optimizer=True):
    generation = directory if isinstance(directory, Generation) else Generation(directory)
    state = generation.rank(rank)["model"]
    if state["policy_class"] != "deck-latent-combat-v1":
        raise ValueError("unsupported policy")
    bounds = state["observation_space"]["spaces"]
    space = spaces.Dict({key: spaces.Box(item["low"], item["high"], dtype=np.dtype(item["dtype"]))
                         for key, item in bounds.items()})
    config = state["policy_kwargs"]
    core = DeckLatentCore(space, width=config["d_model"], layers=config["n_layers"],
                          heads=config["n_heads"], combat_encoder=config["deck_combat_encoder"]).to(device)
    weights, adam = generation.parameters(optimizer=optimizer)
    core.load_state_dict({key.removeprefix("core."): value for key, value in weights.items()}, strict=True)
    return core, adam


@torch.inference_mode()
def predict(core, observation, masks):
    device = next(core.parameters()).device
    core.eval()
    logits, values = core.actor_critic({k: torch.as_tensor(v, device=device) for k, v in observation.items()})
    legal = torch.as_tensor(masks, dtype=torch.bool, device=device)
    if legal.shape != logits.shape or not legal.any(1).all():
        raise ValueError("expected one nonempty legal mask per observation")
    return logits.masked_fill(~legal, -torch.inf).argmax(1).cpu().numpy(), values.cpu().numpy()
