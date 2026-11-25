"""Build the paired search input for one visible combat decision."""

import numpy as np
import gpu_search_bridge

from .finite_plan import paired_worlds, PAIRED_TERMINAL
from sts2.game import native_actions as C


def root_request(env, observation, nonce, tier_budget, *, boss=False, depth=200,
                 button_order=None, include_inventory=True):
    """An explicit public button order uses the entire tier, including its partial last world."""
    actions = sorted(env._joint_policy_actions())
    if not actions or tier_budget < 1:
        raise ValueError("expected legal actions and a positive search budget")
    if button_order is None:
        budget = len(actions) * max(1, tier_budget // len(actions))
        bits = [native for _, native in actions]
    else:
        if sorted(button_order) != [button for button, _ in actions]:
            raise ValueError("native dispatch and public root legality differ")
        budget = tier_budget
        by_button = dict(actions)
        bits = [by_button[button] for button in button_order]
    plan = gpu_search_bridge.State(env.thick.bc).root_plan(
        nonce, budget, 1.0, depth, boss
    )
    keys = dict(zip(plan["action_bits"], plan["semantic"], strict=True))
    encoded = np.asarray(bits, np.uint32)
    if include_inventory:
        plan.update(gpu_search_bridge.inventory(env.thick.gc))
    prefix = sum(1 << i for i in (env._multi or ()))
    if getattr(env, "split_targets", False):
        prefix |= C.SPLIT_MODE
        if env._pending is not None:
            prefix |= (C.source_group(env._pending) + 1) << 10
    plan.update(
        contract=PAIRED_TERMINAL,
        worlds=paired_worlds(nonce, len(actions), budget),
        prefix=prefix,
        action_bits=encoded,
        semantic=np.asarray([keys.get(bits, 0) for bits in encoded], np.uint64),
        order=np.arange(len(actions)),
        observation=observation,
        relics=observation["relics"],
        relic_counters=observation["relic_counters"],
        value_target="pre-reward-anchor",
    )
    return plan


def search_filtered_choice(logits, values, visits, nonce, *, value_tolerance=0.05):
    """Q within the configured tolerance, then model score, seeded uniform ties.

    Inputs retain their public legal-action order. Return an index into that
    order and the actual tie probability, never the model sampling probability.
    """
    if not np.isfinite(value_tolerance) or value_tolerance < 0:
        raise ValueError("search value tolerance must be finite and nonnegative")
    logits, values, visits = map(np.asarray, (logits, values, visits))
    if (
        logits.ndim != 1
        or logits.shape != values.shape
        or values.shape != visits.shape
        or not np.isfinite(logits).all()
        or not np.isfinite(values).all()
        or not (visits > 0).any()
    ):
        raise ValueError(
            "search choice requires finite aligned scores and visited actions"
        )
    eligible = np.flatnonzero(
        (visits > 0) & (values >= values[visits > 0].max() - value_tolerance)
    )
    tied = eligible[logits[eligible] == logits[eligible].max()]
    if len(tied) == 1:
        return int(tied[0]), -0.0
    rng = np.random.default_rng(int(nonce) ^ 0x524F4F54544945)
    return int(rng.choice(tied)), -float(np.log(len(tied)))
