"""Record the exact masked behavior distribution and its rollout-time search inputs."""

from collections import Counter
import time

import numpy as np
import torch

from sts2.decision.upper_tokens import EXIT
from sts2.game import action_space as A, encode, game_actions as ga
from .returns import room_gae, combat_anchor_returns, dual_gae
from .token_ppo import device_obs
from .upper_exploration import select_upper_temperature


try:
    from sts_obs_pack import copy_rows
except ModuleNotFoundError as error:
    if error.name != "sts_obs_pack":
        raise
    copy_rows = None


def pack_step(observations, storage, t, stats):
    batch = {key: storage[key][t] for key in observations[0]}
    if copy_rows is not None and copy_rows(observations, batch):
        stats["native_observation_batches"] += 1
    else:
        for key, target in batch.items():
            np.stack([obs[key] for obs in observations], out=target)
        stats["fallback_observation_batches"] += 1
    return batch


def stacked(observations):
    return {k: np.stack([o[k] for o in observations]) for k in observations[0]}


def sample_buttons(log_probabilities, draws):
    probabilities = np.exp(log_probabilities.astype(np.float64))
    cumulative = probabilities.cumsum(1)
    actions = (cumulative <= (draws * cumulative[:, -1])[:, None]).sum(1)
    return actions, probabilities


_CAMP_BUTTONS = {A._CAMP + idx: name for name, idx in ga.CAMPFIRE_OPTIONS.items()}
_CAMP_BUTTONS[A._PROCEED] = "skip"
_REST = A._CAMP + ga.CAMPFIRE_OPTIONS["rest"]
_SMITH = A._CAMP + ga.CAMPFIRE_OPTIONS["smith"]


def record_campfire(stats, legal, probabilities, action):
    for button, kind in _CAMP_BUTTONS.items():
        if legal[button]:
            stats["camp_" + kind + "_n"] += 1
            stats["camp_" + kind + "_sum"] += probabilities[button]
            stats["camp_" + kind + "_chosen"] += int(action == button)
    if legal[_REST] and legal[_SMITH]:
        stats["camp_rest_smith_n"] += 1
        stats["camp_rest_smith_sum"] += probabilities[_SMITH] / probabilities.sum()
        stats["camp_rest_smith_chosen"] += int(action == _SMITH)


def advance_search_games(slots, buttons, games, observations, live_rows):
    """Own the real transition and publish its observation while other roots are in flight."""
    results = {}
    deferred = {}
    for slot, button in zip(slots, buttons, strict=True):
        transition = games[slot].step(int(button), previous_observation=observations[slot], batch_combat=True)
        results[slot] = transition
        if transition[0] is None:
            deferred[slot] = observations[slot]
    if deferred:
        live_rows.publish(list(deferred), games, deferred)
        for slot, observation in deferred.items():
            results[slot] = (observation, *results[slot][1:])
    return results


class TokenRollout:
    def __init__(self, sample, cfg, *, on_policy=True):
        self.on_policy = on_policy
        size = (cfg.horizon, cfg.slots)
        self.obs = {k: np.empty((*size, *v.shape), v.dtype) for k, v in sample.items()}
        shape = self.obs["combat_legal"].shape
        self.obs["search_mean"] = np.zeros(shape, np.float32)
        self.obs["search_seen"] = np.zeros(shape, bool)
        self.behavior = np.empty(shape, np.float32)
        self.values = np.empty(size, np.float32)
        self.actions = np.empty(size, np.int64)
        self.logp = np.empty(size, np.float32)
        if getattr(cfg, "upper_smooth_hot", False):
            self.upper_hot = np.empty(size, bool)
        self.rewards = np.empty(size, np.float32)
        self.starts = np.empty(size, bool)

    def finish(self, last, starts, last_values, anchored, *, room_lambda=1.0, outer_lambda=None, separate_advantages=False):
        def units(obs, key, factor):
            return np.rint(obs[key][..., 0] * factor).astype(int)

        if separate_advantages:
            adv, ret = dual_gae(
                self.rewards, self.values, self.starts, self.obs["phase"][..., 0],
                self.obs["combat_exit_anchor"].any(-1), last_values=last_values, last_dones=starts,
                last_phases=last["phase"][:, 0], last_anchors=last["combat_exit_anchor"].any(-1),
                lam=room_lambda, outer_lam=outer_lambda)
            self.advantages, self.returns = adv.astype(np.float32), ret.astype(np.float32)
            return
        adv, ret, _ = room_gae(
            self.rewards,
            self.values,
            self.starts,
            units(self.obs, "act", encode.ACT_SCALE),
            units(self.obs, "floor", encode.FLOOR_SCALE),
            last_values=last_values,
            last_dones=starts,
            last_acts=units(last, "act", encode.ACT_SCALE),
            last_floors=units(last, "floor", encode.FLOOR_SCALE),
            room_lambda=room_lambda,
        )
        if anchored:
            adv, ret = combat_anchor_returns(
                self.rewards,
                self.values,
                self.starts,
                self.obs["phase"][..., 0],
                self.obs["combat_exit_anchor"].any(-1),
                ret,
                last_values=last_values,
                last_dones=starts,
                last_phases=last["phase"][:, 0],
                last_anchors=last["combat_exit_anchor"].any(-1),
            )
        self.advantages, self.returns = adv.astype(np.float32), ret.astype(np.float32)


@torch.no_grad()
def anchor_sensitivity(teacher, obs, device):
    """Paired public counterfactuals on the same real exits; each keeps the static prefix."""
    o = device_obs(obs, device)
    cache = teacher.prepare_prefix(o, EXIT)
    baseline = teacher.value_from_prefix(cache, o).flatten().float()
    metrics = Counter()
    # Express perturbations in game units using the environment's public feature scales.
    hp = o["player_scalars"].clone()
    usable = hp[:, 0] + 1 / encode.HP_SCALE <= hp[:, 1] + 1e-6
    hp[:, 0] += 1 / encode.HP_SCALE

    def measure(name, part, valid):
        delta = (teacher.value_from_prefix(cache, part).flatten().float() - baseline)[
            valid
        ]
        metrics[name + "_delta"] += float(delta.sum())
        metrics[name + "_positive"] += int((delta > 0).sum())
        metrics[name + "_count"] += len(delta)

    measure("hp", dict(o, player_scalars=hp), usable)
    measure(
        "gold",
        dict(o, gold=o["gold"] + 10 / encode.GOLD_SCALE),
        torch.ones_like(usable),
    )
    potions = o["potions"].clone()
    valid = potions.ne(0)
    slot = valid.int().argmax(1)
    potions.scatter_(1, slot[:, None], 0)
    measure("remove_potion", dict(o, potions=potions), valid.any(1))
    counters = o["relic_counters"].clone()
    valid = (
        (teacher.exit_counters[o["relics"].long()] < 0)
        & (counters != 0)
        & (o["relics"] != 0)
    )
    slot = valid.int().argmax(1)
    counters.scatter_(1, slot[:, None], 0)
    measure("clear_counter", dict(o, relic_counters=counters), valid.any(1))
    return metrics


@torch.no_grad()
def collect_tokens(
    agent,
    games,
    observations,
    starts,
    balances,
    recent,
    cfg,
    number,
    rng,
    log,
    search=None,
    *,
    replay_actions=None,
    reuse_target_observation=False,
):
    agent.eval()
    teacher = agent.teacher
    device = next(teacher.parameters()).device
    if replay_actions is not None:
        replay_actions = np.asarray(replay_actions)
        if (replay_actions.shape != (cfg.horizon, cfg.slots)
                or replay_actions.dtype.kind not in "iu" or np.any(replay_actions < 0)
                or np.any(replay_actions >= observations[0]["combat_legal"].size)):
            raise ValueError("expected an integer game action per rollout step and slot")
    buf = TokenRollout(observations[0], cfg, on_policy=replay_actions is None)
    input_buffers = None
    # Explicit zeros distinguish a measured round without joint offers from an old report.
    stats = Counter(camp_rest_smith_n=0, camp_rest_smith_sum=0., camp_rest_smith_chosen=0)
    if cfg.upper_smooth_hot:
        stats.update(upper_multi=0, upper_hot_possible=0, upper_hot_expected=0., upper_hot=0, upper_hot_other=0,
                     camp_full_both=0, camp_full_smith_base=0., camp_full_smith_behavior=0., camp_full_smith_chosen=0)
    endings, exit_probes = [], []
    last_report = time.monotonic()
    from sts2.game.vocab import PHASE_VOCAB_INDEX

    live_rows = None
    if reuse_target_observation and all(getattr(game, "can_batch_combat", False) for game in games):
        from .live_combat_rows import LiveCombatRows
        live_rows = LiveCombatRows()
    search_owner = getattr(search, "__self__", None)
    overlap = (live_rows is not None and replay_actions is None and search is not None
               and search == getattr(search_owner, "sample_with_timings", None)
               and hasattr(search_owner, "sample_during"))

    grouped_upload = device.type == "cuda" and hasattr(teacher, "rollout_forward")
    upper_stream = torch.cuda.Stream(device=device) if overlap and grouped_upload else None
    if upper_stream is not None:
        early_host = torch.empty(buf.behavior.shape[1:], dtype=torch.float32, pin_memory=True)
        early_ready = torch.cuda.Event()
    prepare_combat = getattr(teacher, "prepare_rollout_combat", None)
    for t in range(cfg.horizon):
        # Pack directly into rollout storage. Search and teacher inference read
        # the same snapshot that PPO will later consume.
        batch = pack_step(observations, buf.obs, t, stats)
        if cfg.upper_smooth_hot:
            upper_multi = ((batch["phase"][:, 0] != EXIT) & ~batch["combat_exit_anchor"].any(1)
                           & (batch["combat_legal"].sum(1) > 1))
        if getattr(teacher, "split_targets", False):
            targets = (batch["pending_card_slot"] > 0) | (batch["pending_potion_slot"] > 0)
            target_legal = batch["combat_legal"][targets[:, 0]]
            stats["target_decisions"] += len(target_legal)
            stats["target_nonforced"] += int((target_legal.sum(1) > 1).sum())
        features = {"search_mean": buf.obs["search_mean"][t], "search_seen": buf.obs["search_seen"][t]}
        ready = {}
        if device.type == "cuda":
            if input_buffers is None:
                from sts2.search.inference import ObservationBuffers
                input_buffers = ObservationBuffers({**batch, **features}, cfg.slots, device)
            if grouped_upload:
                phase = batch["phase"][:, 0]
                anchor = batch["combat_exit_anchor"].any(1)
                if np.any(anchor & (phase != EXIT)):
                    raise ValueError("pre-reward exits must be combat observations")
                groups = np.where(anchor, -1, phase.astype(np.int64))
                order = np.argsort(groups, kind="stable")
                screens, sizes = np.unique(groups, return_counts=True)
                screens = list(zip(screens.tolist(), sizes.tolist()))
                inverse = torch.as_tensor(np.argsort(order), device=device)
                inputs = input_buffers.upload({**batch, **features}, order)
                if upper_stream is not None:
                    upper_stream.wait_stream(torch.cuda.current_stream(device))
        advanced = {}
        draws = np.fromiter((r.random() for r in rng), np.float64) if upper_stream is not None else None
        early_actions = {}
        published = []
        offer_successors = getattr(search_owner, "offer_successors", None)
        if search is not None:
            if overlap:
                def advance_independent():
                    upper_slots = None
                    if upper_stream is not None:
                        with torch.cuda.stream(upper_stream), torch.autocast(device.type, enabled=False):
                            start = 0
                            upper_scores = []
                            for screen, count in screens:
                                end = start + count
                                part = {k: v[start:end] for k, v in inputs.items()}
                                if screen == EXIT and prepare_combat is not None:
                                    ready[screen] = prepare_combat(part)
                                    stats["prepared_real_combat_rows"] += count
                                elif screen != EXIT:
                                    ready[screen] = teacher._screen_output(part, screen, False)
                                    upper_scores.append(ready[screen][0])
                                start = end
                            if upper_scores:
                                upper_slots = order[groups[order] != EXIT]
                                scores = torch.cat(upper_scores).float().log_softmax(1)
                                early_host[:len(upper_slots)].copy_(scores, non_blocking=True)
                                early_ready.record()
                    for slot in np.flatnonzero(batch["combat_legal"].sum(1) == 1):
                        button = int(batch["combat_legal"][slot].argmax())
                        advanced[slot] = games[slot].step(
                            button, previous_observation=observations[slot], batch_combat=True)
                    stats["overlapped_forced_steps"] += len(advanced)
                    if upper_slots is not None:
                        early_ready.synchronize()
                        early_lp, early_draws = early_host[:len(upper_slots)].numpy(), draws[upper_slots]
                        if cfg.upper_smooth_hot:
                            early_lp, early_draws, _, _ = select_upper_temperature(early_lp, early_draws, upper_multi[upper_slots])
                        choices, _ = sample_buttons(early_lp, early_draws)
                        for slot, button in zip(upper_slots, choices, strict=True):
                            if slot not in advanced:
                                early_actions[slot] = button
                                advanced[slot] = games[slot].step(
                                    button, previous_observation=observations[slot], batch_combat=True)
                        stats["overlapped_upper_choices"] += len(early_actions)
                    if offer_successors is not None and t + 1 < cfg.horizon:
                        offer_successors(games, advanced, observations, live_rows)
                if upper_stream is not None and getattr(search_owner, "release_completed_roots", False):
                    def advance_completed(slots, root_means, root_visits):
                        features["search_mean"][slots] = root_means
                        features["search_seen"][slots] = root_visits > 0
                        input_buffers.update_fields(features, order)
                        combat = np.flatnonzero(groups[order] == EXIT)
                        part = {k: v[combat[0]:combat[-1] + 1] for k, v in inputs.items()}
                        with torch.autocast(device.type, enabled=False):
                            logits, _ = teacher._combat(part, prepared=ready.get(EXIT))
                        # Keep both the combat group and the full rollout softmax at their original sizes.
                        full = logits.new_zeros((cfg.slots, logits.shape[1]))
                        full.index_copy_(0, torch.as_tensor(order[combat], device=device), logits)
                        lp = full.float().log_softmax(1)[torch.as_tensor(slots, device=device)].cpu().numpy()
                        buttons, _ = sample_buttons(lp, draws[slots])
                        if not batch["combat_legal"][slots, buttons].all() or any(i in advanced for i in slots):
                            raise RuntimeError("invalid completed-root action or duplicate real transition")
                        buf.behavior[t, slots] = lp
                        published.extend(slots)
                        early_actions.update(zip(slots, buttons, strict=True))
                        advanced.update(advance_search_games(slots, buttons, games, observations, live_rows))
                        stats["released_search_actions"] += len(slots)
                        if offer_successors is not None and t + 1 < cfg.horizon:
                            offer_successors(games, advanced, observations, live_rows)

                    def dispatch_completed(slots, root_means, root_visits):
                        with torch.cuda.stream(upper_stream):
                            advance_completed(slots, root_means, root_visits)

                    means, visits, counters = search_owner.sample_during(
                        games, batch, advance_independent, on_root_results=dispatch_completed)
                else:
                    means, visits, counters = search_owner.sample_during(games, batch, advance_independent)
                stats["overlapped_upper_screens"] += len(ready) - int(EXIT in ready)
            else:
                means, visits, counters = search(games, batch)
            features["search_mean"][:] = means
            features["search_seen"][:] = visits > 0
            stats.update(counters)
            if grouped_upload:
                input_buffers.update_fields(features, order)
        batch.update(features)
        if not grouped_upload:
            inputs = input_buffers.upload(batch) if device.type == "cuda" else device_obs(batch, device)
        with torch.autocast(device.type, enabled=False):
            if grouped_upload:
                if ready:
                    torch.cuda.current_stream(device).wait_stream(upper_stream)
                logits, values = teacher.rollout_forward(inputs, screens, inverse, ready)
            else:
                logits, values = teacher(inputs)
        lp = logits.float().log_softmax(1)
        # Use independent persistent per-game random streams, including across checkpoints.
        host = lp.cpu().numpy()
        if published and not np.array_equal(buf.behavior[t, published], host[published]):
            raise RuntimeError("an early combat policy distribution differs from the recorded one")
        if draws is None:
            draws = np.fromiter((r.random() for r in rng), np.float64)
        base_logp = host
        if cfg.upper_smooth_hot:
            host, draws, hot, trigger = select_upper_temperature(base_logp, draws, upper_multi)
            buf.upper_hot[t] = hot
            stats["upper_multi"] += int(upper_multi.sum())
            stats["upper_hot_possible"] += int(np.count_nonzero(trigger))
            stats["upper_hot_expected"] += float(trigger.sum())
            stats["upper_hot"] += int(hot.sum())
        actions, probs = sample_buttons(host, draws)
        if cfg.upper_smooth_hot and hot.any():
            stats["upper_hot_other"] += int(np.count_nonzero(base_logp[hot].argmax(1) != actions[hot]))
        if any(actions[slot] != button for slot, button in early_actions.items()):
            raise RuntimeError("early upper decision differs from the recorded behavior distribution")
        if replay_actions is not None:
            stats["proposal_agreement"] += int(np.count_nonzero(actions == replay_actions[t]))
            actions = replay_actions[t]
        if not batch["combat_legal"][np.arange(cfg.slots), actions].all():
            raise RuntimeError(f"illegal rollout action at step {t + 1}")
        buf.behavior[t] = host
        buf.logp[t] = host[np.arange(cfg.slots), actions]
        buf.values[t] = values.flatten().float().cpu().numpy()
        buf.starts[t] = starts
        buf.actions[t] = actions
        deferred = []
        for i, (game, action) in enumerate(zip(games, actions, strict=True)):
            before = observations[i]
            if before["combat_exit_anchor"].any() and len(exit_probes) < 128:
                exit_probes.append(before)
            if before["phase"][0] == PHASE_VOCAB_INDEX["rest"]:
                record_campfire(stats, before["combat_legal"], probs[i], action)
                if (cfg.upper_smooth_hot and before["combat_legal"][_REST] and before["combat_legal"][_SMITH]
                        and before["run_hp"][2] == 1.0):
                    base = np.exp(base_logp[i].astype(np.float64))
                    stats["camp_full_both"] += 1
                    stats["camp_full_smith_base"] += base[_SMITH] / base.sum()
                    stats["camp_full_smith_behavior"] += probs[i, _SMITH] / probs[i].sum()
                    stats["camp_full_smith_chosen"] += int(action == _SMITH)
            if reuse_target_observation:
                if i in advanced:
                    obs, reward, term, trunc, info = advanced[i]
                elif live_rows is None:
                    obs, reward, term, trunc, info = game.step(action, previous_observation=before)
                else:
                    obs, reward, term, trunc, info = game.step(action, previous_observation=before, batch_combat=True)
                stats["target_observations_reused"] += int(info.get("reused_target_observation", False))
            else:
                obs, reward, term, trunc, info = game.step(action)
            stats["transitions"] += int(info.get("simulator_transition") is not False)
            event = info.get("reward_flow", {})
            kind = event.get("kind")
            if kind in ("gold", "potion", "relic"):
                label = "reward_" + kind
                stats[label + "_resolved"] += int(event["resolved"])
                stats[label + "_taken"] += int(event["taken"])
                if event["decision"] and event["available"]:
                    first, width = {
                        "gold": (A._RGOLD, A.REWARD_GOLD),
                        "potion": (A._RPOTION, A.REWARD_POTION),
                        "relic": (A._RRELIC, A.REWARD_RELIC),
                    }[kind]
                    stats[label + "_prob"] += probs[i, first : first + width].sum()
                    stats[label + "_n"] += 1
            balances[i] += reward
            buf.rewards[t, i] = reward
            starts[i] = term or trunc
            if term or trunc:
                pos = game._position()
                if term and not trunc:
                    won = int(pos["outcome"] == "PLAYER_VICTORY" or pos["act"] > 3)
                    record = (won, pos["floor"], float(balances[i]), pos["act"], int(i))
                    endings.append(record)
                    recent.append(record)
                else:
                    stats["censored"] += 1
                    if not term and obs["combat_legal"].any():
                        single = device_obs(stacked([obs]), device)
                        buf.rewards[t, i] += float(teacher.value(single).item())
                balances[i] = 0.0
                obs = game.reset(None)
            if obs is None:
                deferred.append(i)
            else:
                observations[i] = obs
        if deferred:
            live_rows.publish(deferred, games, observations)
            stats["batched_combat_observations"] += len(deferred)
        if time.monotonic() - last_report > 20 or t + 1 == cfg.horizon:
            log(
                dict(
                    event="sampling",
                    round=number,
                    steps=t + 1,
                    rows=(t + 1) * cfg.slots,
                    games=len(endings),
                )
            )
            last_report = time.monotonic()
    last = stacked(observations)
    with torch.autocast(device.type, enabled=False):
        tail = teacher.value(device_obs(last, device)).flatten().float().cpu().numpy()
    if exit_probes:
        # Match native leaf scoring, including the archived packed-student backend.
        search_owner = getattr(search, "__self__", None)
        with torch.autocast(device.type, dtype=torch.bfloat16,
                            enabled=device.type == "cuda" and getattr(search_owner, "bf16_prefix", False)):
            stats.update(anchor_sensitivity(teacher, stacked(exit_probes), device))
            stats["anchor_probes_at_search_precision"] = len(exit_probes)
    buf.finish(last, starts, tail, cfg.uses_exit_return(number), room_lambda=cfg.room_lambda,
               outer_lambda=cfg.outer_lambda, separate_advantages=cfg.combat_return == "dual-gae")
    return buf, stats, endings
