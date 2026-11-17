"""Build the paired search input for one visible combat decision."""

import numpy as np
import gpu_search_bridge

from .finite_plan import paired_worlds, PAIRED_TERMINAL


def root_request(env, observation, nonce, tier_budget, *, boss=False, depth=200):
    actions = sorted(env._joint_policy_actions())
    if not actions or tier_budget < 1:
        raise ValueError("expected legal actions and a positive search budget")
    budget = len(actions) * max(1, tier_budget // len(actions))
    plan = gpu_search_bridge.State(env.thick.bc).root_plan(
        nonce, budget, 1.0, depth, boss
    )
    keys = dict(zip(plan["action_bits"], plan["semantic"], strict=True))
    encoded = np.asarray([action for _, action in actions], np.uint32)
    plan.update(gpu_search_bridge.inventory(env.thick.gc))
    plan.update(
        contract=PAIRED_TERMINAL,
        worlds=paired_worlds(nonce, len(actions), budget),
        prefix=sum(1 << j for j in (env._multi or ())),
        action_bits=encoded,
        semantic=np.asarray([keys.get(bits, 0) for bits in encoded], np.uint64),
        order=np.arange(len(actions)),
        observation=observation,
        relics=observation["relics"],
        relic_counters=observation["relic_counters"],
        value_target="pre-reward-anchor",
    )
    return plan
