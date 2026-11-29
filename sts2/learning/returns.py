import numpy as np
from sts2.game import vocab


def completed_episode_reward_sum(rewards, starts, final_starts, episodes, running_returns, lengths):
    """Settle natural terminal rewards and carry unfinished games into the next checkpoint."""
    natural_slots = {}
    for event in episodes:
        if not event["truncated"]:
            natural_slots.setdefault(event["rollout_step"], []).append(event["slot"])
    total = 0.
    for t, step_rewards in enumerate(rewards):
        running_returns += step_rewards
        lengths += 1
        ended = starts[t + 1] if t + 1 < len(rewards) else final_starts
        slots = natural_slots.get(t)
        if slots:
            total += float(running_returns[slots].sum(dtype=np.float64))
        running_returns[ended] = 0
        lengths[ended] = 0
    return total


def room_gae(
    rewards,
    values,
    episode_starts,
    acts,
    floors,
    *,
    last_values,
    last_dones,
    last_acts,
    last_floors,
    room_lambda,
):
    """Gamma=1. Time-limit bootstrap is already included by the PPO collector.

    Act/floor jointly identify a native room visit. A new Act is one boundary,
    never a terminal or a second multiplicative decay. No future reward is used
    to choose lambda. Adjacent behavior values cancel exactly at lambda=1.
    """
    rewards, values = (np.asarray(x, dtype=np.float64) for x in (rewards, values))
    shape = rewards.shape
    if (
        len(shape) != 2
        or values.shape != shape
        or any(np.asarray(x).shape != shape for x in (episode_starts, acts, floors))
        or not np.isfinite(room_lambda)
        or not 0 <= room_lambda <= 1
    ):
        raise ValueError("invalid room-return arrays or lambda")
    if any(
        np.asarray(x).shape != (shape[1],)
        for x in (last_values, last_dones, last_acts, last_floors)
    ):
        raise ValueError("invalid room-return tail")
    advantages, lambdas = np.zeros(shape, np.float64), np.zeros(shape, np.float64)
    tail = np.zeros(shape[1], np.float64)
    for t in range(shape[0] - 1, -1, -1):
        if t == shape[0] - 1:
            next_v, done, next_act, next_floor = (
                last_values,
                last_dones,
                last_acts,
                last_floors,
            )
        else:
            next_v, done = values[t + 1], episode_starts[t + 1]
            next_act, next_floor = acts[t + 1], floors[t + 1]
        live = ~np.asarray(done, dtype=bool)
        same_room = (acts[t] == next_act) & (floors[t] == next_floor)
        lam = np.where(live, np.where(same_room, 1.0, room_lambda), 0.0)
        # where avoids contaminating terminals with an irrelevant next V.
        delta = rewards[t] + np.where(live, next_v, 0.0) - values[t]
        tail = delta + lam * tail
        advantages[t], lambdas[t] = tail, lam
    returns = advantages + values
    if not (np.isfinite(returns).all() and np.isfinite(advantages).all()):
        raise ValueError("nonfinite whole-run returns")
    return advantages, returns, lambdas


def dual_gae(rewards, values, episode_starts, phases, anchors, *, last_values, last_dones,
             last_phases, last_anchors, lam, outer_lam=None):
    """Gamma-one GAE on two clocks. Forced pre-reward observations tick neither clock."""
    rewards, values = (np.asarray(x, dtype=np.float64) for x in (rewards, values))
    shape = rewards.shape
    if (len(shape) != 2 or not 0 <= lam <= 1 or (outer_lam is not None and not 0 <= outer_lam <= 1) or
            any(np.shape(x) != shape for x in (values, episode_starts, phases, anchors)) or
            any(np.shape(x) != (shape[1],) for x in (last_values, last_dones, last_phases, last_anchors))):
        raise ValueError("invalid dual GAE inputs")
    combat = vocab.PHASE_VOCAB_INDEX["combat"]
    map_screen = vocab.PHASE_VOCAB_INDEX["map"]
    phases, anchors = np.asarray(phases), np.asarray(anchors, dtype=bool)
    next_phase, next_anchor = np.asarray(last_phases), np.asarray(last_anchors, dtype=bool)
    if np.any(anchors & (phases != combat)) or np.any(next_anchor & (next_phase != combat)):
        raise ValueError("exit anchor must retain its combat phase")
    next_value = np.asarray(last_values, dtype=np.float64)
    micro_tail = macro_tail = next_value
    done = np.asarray(last_dones, dtype=bool)
    targets = np.empty_like(values)
    for t in range(len(rewards) - 1, -1, -1):
        active = (phases[t] == combat) & ~anchors[t]
        next_combat = (next_phase == combat) & ~next_anchor
        # The previous fight can see its loot up to the map, or the next fight's entry V.
        cut = (next_phase == map_screen) | (next_combat & ~active)
        micro = rewards[t] + np.where(done, 0., np.where(cut, next_value, micro_tail))
        macro = rewards[t] + np.where(done, 0., macro_tail)
        targets[t] = np.where(active, micro, macro)
        micro_tail = np.where(anchors[t], micro, values[t] + lam * (micro - values[t]))
        # All intervening rewards accrue to the last upper action, regardless of fight length.
        upper = phases[t] != combat
        if outer_lam == 1:
            macro_tail = macro
        else:
            weight = lam if outer_lam is None else outer_lam
            macro_tail = np.where(upper, values[t] + weight * (macro - values[t]), macro)
        next_value, next_phase, next_anchor = values[t], phases[t], anchors[t]
        done = np.asarray(episode_starts[t], dtype=bool)
    if not np.isfinite(targets).all() or not np.isfinite(values).all():
        raise ValueError("nonfinite dual GAE returns")
    return targets - values, targets


def combat_anchor_returns(
    rewards,
    values,
    episode_starts,
    phases,
    anchors,
    whole_run_returns,
    *,
    last_values,
    last_dones,
    last_phases,
    last_anchors,
):
    """Cut only combat rows at the frozen pre-reward V, not upstream upper rows.

    Anchor and upper rows retain the supplied whole-game room-lambda returns.
    A collection cut inside an unfinished fight bootstraps its live old V;
    death uses the terminal reward. Neither case invents a successful exit.
    """
    rewards, values, targets = (
        np.asarray(x, dtype=np.float64) for x in (rewards, values, whole_run_returns)
    )
    shape = rewards.shape
    arrays = (values, episode_starts, phases, anchors, targets)
    if len(shape) != 2 or any(np.asarray(x).shape != shape for x in arrays):
        raise ValueError("invalid combat-anchor return arrays")
    if any(
        np.asarray(x).shape != (shape[1],)
        for x in (last_values, last_dones, last_phases, last_anchors)
    ):
        raise ValueError("invalid combat-anchor return tail")
    combat_id = vocab.PHASE_VOCAB_INDEX["combat"]
    anchors = np.asarray(anchors, dtype=bool)
    if np.any(anchors & (phases != combat_id)):
        raise ValueError("combat anchor must retain its combat observation phase")
    result = targets.copy()
    tail = np.asarray(last_values, dtype=np.float64)
    for t in range(shape[0] - 1, -1, -1):
        if t == shape[0] - 1:
            next_v, done, next_phase, next_anchor = (
                last_values,
                last_dones,
                last_phases,
                last_anchors,
            )
        else:
            next_v, done = values[t + 1], episode_starts[t + 1]
            next_phase, next_anchor = phases[t + 1], anchors[t + 1]
        live = ~np.asarray(done, dtype=bool)
        active = (phases[t] == combat_id) & ~anchors[t]
        if np.any(active & live & (np.asarray(next_phase) != combat_id)):
            raise ValueError("combat exited without the required pre-reward anchor")
        continuation = np.where(next_anchor, next_v, tail)
        combat_target = rewards[t] + np.where(live, continuation, 0.0)
        result[t] = np.where(active, combat_target, targets[t])
        tail = result[t]
    if not np.isfinite(result).all():
        raise ValueError("nonfinite combat-anchor returns")
    return result - values, result
