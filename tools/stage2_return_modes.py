"""Compare a frozen Stage 2 critic with natural, policy-sampled continuations from exact replay states."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import sts_v2_native as C
from sts2.v2.config import ModelConfig
from sts2.v2.model import TeacherV2
from sts2.v2.wmt_stage2 import TeacherPrefixBank, _map_max_len_np, _to_device_dict


def restore(roots):
    histories = [np.asarray(r["actions"], np.int32) for r in roots]
    data = dict(
        format="sts2-v2-env-replay-v1",
        num_envs=len(roots),
        ascension=20,
        character="ironclad",
        episode_seeds=np.asarray([r["seed"] for r in roots], np.uint64),
        next_seeds=np.asarray([r["next_seed"] for r in roots], np.uint64),
        heavenly_punishment_start_actions=np.asarray(
            [r["punishment"] for r in roots], np.int32
        ),
        action_offsets=np.cumsum([0, *map(len, histories)], dtype=np.int32),
        action_history=np.concatenate(histories),
    )
    config = C.RewardConfig()
    config.enable_act4 = config.force_last_chance_keys = config.heavenly_punishment = (
        True
    )
    env = C.VecStsEnv(
        len(roots),
        ascension=20,
        base_seed=1,
        character="ironclad",
        num_threads=1,
        reward_config=config,
    )
    env.enable_inventory()
    env.load_replay_state(data)
    return env


def observations(env, slot, phase):
    idx = np.array([slot], np.int32)
    if phase == C.PHASE_UPPER:
        return [env.encode_upper_batch(idx)]
    encode = (
        env.encode_combat_batch if phase == C.PHASE_COMBAT else env.encode_exit_batch
    )
    return [env.encode_static_prefixes(idx), encode(idx)]


def fingerprint(parts):
    digest = hashlib.sha256()
    for obs in parts:
        for k, x in sorted(obs.items()):
            a = np.ascontiguousarray(x)
            digest.update(
                k.encode() + a.dtype.str.encode() + str(a.shape).encode() + a.tobytes()
            )
    return digest.hexdigest()


def root_key(root):
    return f"{root['checkpoint']}-{root['rank']}-{root['slot']}-{len(root['actions'])}"


def metadata(roots):
    env = restore(roots)
    ph, _, _, acts, floor = env.get_phases_and_versions()
    actual = {row["slot"]: row for row in env.inventory_rows() if not row["terminal"]}
    result = {}
    for i, r in enumerate(roots):
        a = actual[i]
        assert (
            int(a["seed"]),
            a["actions"],
            a["floor"],
            a["hp"],
            a["max_hp"],
            int(ph[i]),
            int(acts[i]),
        ) == (
            r["seed"],
            len(r["actions"]),
            r["floor"],
            r["hp"],
            r["max_hp"],
            r["phase"],
            4,
        )
        result[root_key(r)] = fingerprint(observations(env, i, ph[i]))
    return result


def read_model(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    assert ck["obs_version"] == C.OBS_VERSION
    m = TeacherV2(ModelConfig(**ck["mcfg"]))
    m.load_state_dict(ck["teacher"])
    return m.to(device).eval().requires_grad_(False), ck["round"]


@torch.inference_mode()
def predict(model, root, device):
    env = restore([root])
    phase = root["phase"]
    obs = observations(env, 0, phase)
    if phase == C.PHASE_UPPER:
        logits = model.forward_upper(
            _to_device_dict(obs[0], device), map_max_len=_map_max_len_np(obs[0])
        )["value_logits"]
    else:
        pref = model.encode_prefix(
            _to_device_dict(obs[0], device), map_max_len=_map_max_len_np(obs[0])
        )
        x = _to_device_dict(obs[1], device)
        if phase == C.PHASE_COMBAT:
            logits = model.forward_combat_prior(pref, x)["value_logits"]
        else:
            _, logits = model.forward_exit(pref, x, return_logits=True)
    head = model.value_head
    edges = (
        (head.symlog_scale * head.g_edges.sign() * head.g_edges.abs().expm1())
        .cpu()
        .tolist()
    )
    return dict(
        probs=logits[0].float().softmax(0).cpu().tolist(),
        centers=head.centers.cpu().tolist(),
        edges=edges,
        mean=float(head.expectation_and_std(logits)[0].item()),
        digest=fingerprint(obs),
    )


@torch.inference_mode()
def play(model, roots, trial_ids, seed, device):
    env = restore(roots)
    bank = TeacherPrefixBank(len(roots), device)
    n = len(roots)
    rngs = [
        np.random.default_rng(
            np.random.SeedSequence([seed, r["seed"], len(r["actions"]), i])
        )
        for r, i in zip(roots, trial_ids)
    ]
    active = np.ones(n, bool)
    rets = np.zeros(n, np.float64)
    steps = np.zeros(n, np.int32)
    action_log = [[] for _ in roots]
    for _ in range(4001):
        if not active.any():
            break
        phases, versions, *_ = env.get_phases_and_versions()
        actions = np.full(n, -1, np.int32)
        actions[active & (phases == C.PHASE_EXIT_ANCHOR)] = 0
        for phase in (C.PHASE_UPPER, C.PHASE_COMBAT):
            ids = np.flatnonzero(active & (phases == phase)).astype(np.int32)
            if not len(ids):
                continue
            if phase == C.PHASE_UPPER:
                obs = env.encode_upper_batch(ids)
                logits = model.forward_upper(
                    _to_device_dict(obs, device), map_max_len=_map_max_len_np(obs)
                )["logits"]
            else:
                bank.sync_slots(env, model, ids, versions, False, store_cpu=False)
                obs = env.encode_combat_batch(ids)
                logits = model.forward_combat_prior(
                    bank.gather_teacher(ids), _to_device_dict(obs, device)
                )["prior_logits"]
            probs = logits.float().softmax(-1).cpu().numpy()
            for j, slot in enumerate(ids):
                k = int(obs["n_legal"][j])
                assert k > 0
                cdf = probs[j, :k].astype(np.float64).cumsum()
                choice = int(
                    np.searchsorted(cdf, rngs[slot].random() * cdf[-1], side="right")
                )
                actions[slot] = obs["legal_action_id"][j, choice]
        assert (actions[active] >= 0).all()
        for i in np.flatnonzero(active):
            action_log[i].append(int(actions[i]))
        rw, done, trunc, *_ = env.step_all(actions, False)
        rets += rw.astype(np.float64) * active
        steps += active
        active &= ~((done != 0) | (trunc != 0))
    assert not active.any()
    final = {r["slot"]: r for r in env.inventory_rows() if r["terminal"]}
    assert len(final) == n
    records = env.drain_completed()
    assert len(records) == n and sum(r["heart_win"] for r in records) == sum(
        x["result"] == "won" for x in final.values()
    )
    assert not any(r["truncated"] for r in records)
    return [
        dict(
            trial=int(trial_ids[i]),
            return_to_go=float(rets[i]),
            steps=int(steps[i]),
            outcome=final[i]["result"],
            floor=final[i]["floor"],
            actions=action_log[i],
        )
        for i in range(n)
    ]


def main(args):
    data = json.loads(args.states.read_bytes())
    roots = data["roots"]
    if args.mode == "fingerprint":
        return metadata(roots)
    if args.keys:
        roots = [r for r in roots if root_key(r) in args.keys]
        assert len(roots) == len(set(args.keys))
    truth = (
        json.loads(args.fingerprints.read_bytes())
        if args.fingerprints
        else {key: v["prediction"]["digest"] for key, v in data["results"].items()}
    )
    assert metadata(roots) == {root_key(r): truth[root_key(r)] for r in roots}
    model, n = read_model(args.checkpoint, args.device)
    assert n == data["model"]
    results = {}
    for root in roots:
        key = root_key(root)
        pred = predict(model, root, args.device)
        assert pred["digest"] == truth[key]
        samples = []
        for start in range(0, args.trials, args.batch):
            ids = list(range(start, min(start + args.batch, args.trials)))
            samples.extend(play(model, [root] * len(ids), ids, args.seed, args.device))
        results[key] = dict(
            root={k: v for k, v in root.items() if k != "actions"},
            action_count=len(root["actions"]),
            prediction=pred,
            samples=samples,
        )
        print(
            key,
            sum(s["outcome"] == "won" for s in samples),
            len(samples),
            file=sys.stderr,
            flush=True,
        )
        if args.output:
            args.output.write_text(
                json.dumps(dict(model=n, seed=args.seed, results=results)),
                encoding="utf8",
            )
    return dict(model=n, seed=args.seed, results=results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("states", type=Path)
    p.add_argument("--mode", choices=["fingerprint", "sample"], default="sample")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--fingerprints", type=Path)
    p.add_argument("--keys", nargs="+")
    p.add_argument("--trials", type=int, default=12)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--seed", type=int, default=130114)
    p.add_argument("--output", type=Path)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    torch.set_num_threads(2)
    a.device = torch.device(a.device)
    result = main(a)
    if a.output:
        a.output.write_text(json.dumps(result, separators=(",", ":")), encoding="utf8")
    else:
        print(json.dumps(result, separators=(",", ":")))
