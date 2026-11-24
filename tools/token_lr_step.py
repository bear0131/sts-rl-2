"""Measure a group learning-rate change on the last real Adam step in a token checkpoint."""

import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import torch


def teacher_group(name):
    module = name.split(".", 1)[0]
    return {"layers": "blocks", "policy_head": "policy", "value_head": "value"}.get(module, "inputs")


def adam_rewind(agent, saved, step):
    """Recover the vector toward the pre-step weights from the updated first and second moments."""
    group, = saved["param_groups"]
    if group.get("weight_decay", 0) or group.get("amsgrad") or group.get("maximize"):
        raise ValueError("expected the training run's unregularized Adam")
    beta1, beta2 = group["betas"]
    correction1 = 1 - beta1 ** step
    correction2 = (1 - beta2 ** step) ** 0.5
    directions = {}
    for (name, parameter), index in zip(agent.named_parameters(), group["params"], strict=True):
        if not name.startswith("teacher."):
            continue
        moments = saved["state"][index]
        if int(moments["step"]) != step or moments["exp_avg"].shape != parameter.shape:
            raise ValueError(f"cannot attribute the last step to {name}")
        denominator = moments["exp_avg_sq"].sqrt().div_(correction2).add_(group["eps"])
        directions[name.removeprefix("teacher.")] = moments["exp_avg"].div(denominator).mul_(group["lr"] / correction1)
    return directions


def round_rewind(agent, net_change):
    """The committed flat parameter delta uses the same order as agent.parameters()."""
    position = 0
    result = {}
    for name, p in agent.named_parameters():
        end = position + p.numel()
        if name.startswith("teacher."):
            result[name.removeprefix("teacher.")] = -net_change[position:end].reshape(p.shape)
        position = end
    if position != net_change.numel():
        raise ValueError("wrong round delta size")
    return result


ARMS = {
    "pre": dict.fromkeys(("value", "policy", "blocks", "inputs"), 0.0),
    "actual": {},
    "value_half": {"value": 0.5},
    "policy_half": {"policy": 0.5},
    "blocks_half": {"blocks": 0.5},
    "inputs_half": {"inputs": 0.5},
    "heads_half": {"value": 0.5, "policy": 0.5},
    "all_half": dict.fromkeys(("value", "policy", "blocks", "inputs"), 0.5),
}


@torch.no_grad()
def set_arm(teacher, originals, directions, scales):
    for name, parameter in teacher.named_parameters():
        parameter.copy_(originals[name])
        scale = scales.get(teacher_group(name), 1.0)
        if scale != 1:
            parameter.add_(directions[name], alpha=1 - scale)


def remaining_returns(source, following):
    result = {}
    for i, (old, new) in enumerate(zip(source["games"], following["games"], strict=True)):
        episode = new["last_completed_trajectory"]
        if not episode or str(old["base"]["backend_seed"]) != str(episode["seed"]):
            continue
        if not episode["terminated"] or episode["truncated"]:
            continue
        win, floor, reward, act, slot = following["recent_slots"][i]
        if (slot, floor, act) != (i, episode["floor"], episode["act"]):
            raise ValueError("terminal metadata and the reward belong to different episodes")
        result[i] = float(reward - source["balances"][i])
    return result


def fixed_search(agent, cfg, games, observations, random_state):
    from sts2.learning.token_rollout import stacked
    from sts2.search.token_search import TokenSearch

    rng = np.random.default_rng()
    rng.bit_generator.state = random_state
    work = Counter()
    batches = []
    cfg = replace(cfg, slots=4)
    engine = TokenSearch(agent.cuda().eval(), cfg, rng)
    try:
        for start in range(0, len(games), cfg.slots):
            group = stacked(observations[start:start + cfg.slots])
            means, visits, counts = engine(games[start:start + cfg.slots], group)
            work.update(counts)
            batches.append((means, visits > 0))
    finally:
        engine.close()
        agent.cpu()
    rows = stacked(observations)
    rows["search_mean"] = np.concatenate([x[0] for x in batches])
    rows["search_seen"] = np.concatenate([x[1] for x in batches])
    if work["search_leaves"] != cfg.normal_budget * (work["search_roots"] - work["search_boss_roots"]) + cfg.boss_budget * work["search_boss_roots"]:
        raise ValueError("unexpected search budget")
    return rows, {k: int(work[k]) for k in ("search_roots", "search_boss_roots", "search_leaves", "search_transitions")}


@torch.inference_mode()
def forward(teacher, rows, phase):
    from sts2.learning.token_ppo import device_obs, evaluate_screen

    probabilities = np.zeros(rows["combat_legal"].shape, np.float64)
    logits = np.zeros_like(probabilities)
    values = np.empty(len(phase), np.float64)
    for screen in np.unique(phase):
        idx = np.flatnonzero(phase == screen)
        for start in range(0, len(idx), 12):
            ids = idx[start:start + 12]
            obs = device_obs({k: v[ids] for k, v in rows.items()}, "cpu")
            scores, value, _ = evaluate_screen(teacher, obs, int(screen))
            probabilities[ids] = scores.double().softmax(1).numpy()
            logits[ids] = torch.where(torch.isfinite(scores), scores, 0).double().numpy()
            values[ids] = value.flatten().numpy()
    return values, probabilities, logits


def logit_shifts(logits, base, p, legal):
    delta = logits - base
    choices = legal.sum(axis=1)
    mask = choices > 1
    uniform = legal[mask] / choices[mask, None]
    result = {}
    for key, weight in (("legal", uniform), ("policy", p[mask])):
        shift = delta[mask]
        common = (weight * shift).sum(1)
        centered = shift - common[:, None]
        result[key] = [float(common @ common), float((weight * centered ** 2).sum())]
    return result


def measure(directory, number):
    from sts2.learning.token_ppo import TokenAgent, TokenConfig, screens
    from sts2.session import Session
    from sts2.token_train import weight_vector
    import hashlib

    with (directory / f"checkpoint-{number}.pt").open("rb") as first, (directory / f"checkpoint-{number + 1}.pt").open("rb") as second:
        source = torch.load(first, map_location="cpu", weights_only=False)
        following = torch.load(second, map_location="cpu", weights_only=False)
    report = json.loads((directory / f"round-{number}.json").read_bytes())
    cfg = TokenConfig(**source["signature"]["config"])
    assert (source["round"], following["round"], source["rank"], source["signature"]) == (number, number + 1, following["rank"], following["signature"])
    assert number >= cfg.anchor_round and cfg.epochs == 1
    assert cfg.lr == report["learning_rate"] == source["adam"]["param_groups"][0]["lr"]
    # Only this run's uninterrupted optimizer history is eligible for reconstructing the last step.
    step = number * report["adam_steps"]
    assert int(source["signature"]["world"]) * cfg.slots * cfg.horizon == cfg.batch * report["adam_steps"]
    labels = remaining_returns(source, following)
    del following
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(.044)
    if torch.cuda.get_device_properties(0).multi_processor_count > 8:
        raise RuntimeError("expected the small diagnostic MPS partition")
    games = [Session(None, split_targets=True) for _ in source["games"]]
    try:
        observations = [g.restore(record) for g, record in zip(games, source["games"], strict=True)]
        agent = TokenAgent.from_checkpoint(games[0].env.observation_space, source).eval()
        digest = hashlib.sha256(weight_vector(agent).numpy()).hexdigest()
        assert digest == report["weight_sha256"]
        rows, work = fixed_search(agent, cfg, games, observations, source["rng"][-2])
    finally:
        for game in games:
            game.close()
    phase = screens(rows).ravel()
    directions = adam_rewind(agent, source["adam"], step)
    originals = {name: p.detach().clone() for name, p in agent.teacher.named_parameters()}
    norms = {}
    for name, delta in directions.items():
        group = norms.setdefault(teacher_group(name), dict(weight2=0., delta2=0., count=0))
        group["count"] += delta.numel()
        group["weight2"] += float(originals[name].double().square().sum())
        group["delta2"] += float(delta.double().square().sum())

    pre_v = pre_p = actual_v = actual_p = actual_scores = None
    arms = {}
    for arm, scales in ARMS.items():
        set_arm(agent.teacher, originals, directions, scales)
        v, p, scores = forward(agent.teacher, rows, phase)
        if arm == "pre":
            pre_v, pre_p = v, p
            continue
        if arm == "actual":
            actual_v, actual_p, actual_scores = v, p, scores
        arms[arm] = dict(v=v.tolist(), dv=(v - pre_v).tolist(),
                         tv=(.5 * np.abs(p - pre_p).sum(1)).tolist(),
                         vs_actual_v=(v - actual_v).tolist(),
                         vs_actual_tv=(.5 * np.abs(p - actual_p).sum(1)).tolist(),
                         logit_shift=logit_shifts(scores, actual_scores, actual_p, rows["combat_legal"]))
    swaps = {}
    previous = round_rewind(agent, source["delta"])
    for group in ("value", "policy", "blocks", "inputs", "all"):
        scales = ARMS["pre"] if group == "all" else {group: 0.0}
        set_arm(agent.teacher, originals, previous, scales)
        v, p, scores = forward(agent.teacher, rows, phase)
        swaps[group] = dict(dv=(v - actual_v).tolist(), tv=(.5 * np.abs(p - actual_p).sum(1)).tolist(),
                            logit_shift=logit_shifts(scores, actual_scores, actual_p, rows["combat_legal"]))
    return dict(round=number, step=step, rank=source["rank"], hash=digest, batch=cfg.batch, lr=cfg.lr,
                phase=phase.tolist(), choices=rows["combat_legal"].sum(1).tolist(), targets=labels,
                searched=rows["search_seen"].any(1).tolist(), pre=pre_v.tolist(), arms=arms, norms=norms, swaps=swaps,
                work=work, peak_gpu_mib=round(torch.cuda.max_memory_reserved() / 2 ** 20))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rank_directory", type=Path)
    parser.add_argument("round", type=int)
    args = parser.parse_args()
    print(json.dumps(measure(args.rank_directory, args.round), separators=(",", ":"), allow_nan=False))
