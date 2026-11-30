"""Update a token policy from a completed C++/CUDA rollout and its saved next boundary."""

import argparse
from collections import deque
from dataclasses import fields
import hashlib
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace

from gymnasium import spaces
import numpy as np
import torch

from sts2.game import encode
from sts2.game.deck_context import extend_space
from sts2.game.reward_flow import STAGES
from sts2.learning.cluster import Cluster
from sts2.learning.returns import dual_gae
from sts2.learning.token_ppo import TokenAgent, TokenConfig, device_obs, token_optimizers, update_tokens
from sts2.search.precision import full_precision
from sts2.token_train import (
    gather,
    restore_optimizer,
    switch_student_matrices,
    transformer_matrices,
    value_moments,
    weight_vector,
)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def observation_space():
    space = encode.obs_space(
        global_map_view=True, upper_public_context=True, neow_observation=True, event_option_observation=True
    )
    space.spaces.update(
        combat_legal=spaces.Box(0, 1, (198,), bool),
        combat_exit_anchor=spaces.Box(0, 1, (2,), np.float32),
        reward_stage=spaces.Box(0, 1, (len(STAGES),), np.float32),
    )
    extend_space(space)
    return space


def records(directory, schema, key, shape, columns):
    name = "observation" if key == "observations" else "target"
    names, formats, offsets = [], [], []
    if set(schema[key]) != set(columns):
        raise ValueError(f"unexpected {name} fields: {sorted(set(schema[key]) ^ set(columns))}")
    for field, (dtype, offset, dimensions) in schema[key].items():
        expected_type, expected_dims = columns[field]
        if np.dtype(dtype) != expected_type or tuple(dimensions) != expected_dims:
            raise ValueError(f"invalid native {field} type or shape")
        names.append(field)
        formats.append((dtype, tuple(dimensions)) if dimensions else dtype)
        offsets.append(offset)
    row = np.dtype(dict(names=names, formats=formats, offsets=offsets, itemsize=schema[name + "_bytes"]))
    path = directory / (key + ".bin")
    if path.stat().st_size != int(np.prod(shape)) * row.itemsize:
        raise ValueError(f"truncated {name} file")
    return np.memmap(path, mode="c", dtype=row, shape=shape)


def training_batch(path, schema, agent, cfg, device, *, outer_lam=1.0):
    if getattr(cfg, "upper_smooth_hot", False):
        raise ValueError("native rollout records do not contain the selected upper temperature")
    horizon, slots = cfg.horizon, cfg.slots
    space = observation_space()
    columns = {k: (v.dtype, v.shape) for k, v in space.spaces.items()}
    columns.update(search_mean=(np.float32, (198,)), search_seen=(np.bool_, (198,)))
    observations = records(path, schema, "observations", (horizon + 1, slots), columns)
    targets = records(
        path,
        schema,
        "targets",
        (horizon, slots),
        dict(
            actions=(np.int64, ()),
            behavior=(np.float32, (198,)),
            rewards=(np.float32, ()),
            values=(np.float32, ()),
            logp=(np.float32, ()),
            starts=(np.bool_, ()),
            ending=(np.uint8, ()),
            end_act=(np.int16, ()),
            end_floor=(np.int16, ()),
            **({"environment_reward": (np.float64, ())} if schema["format"] == "sts-native-rollout-v2" else {}),
        ),
    )
    done = np.fromfile(path / "tail-starts.bin", dtype=np.bool_)
    if done.shape != (slots,):
        raise ValueError("missing native tail episode starts")
    # Convert time-major records while the same group of rows is in the page cache.
    # The optimizer subsequently consumes contiguous columns across shuffled samples.
    obs = {k: np.empty((horizon, slots, *dims), dtype=kind) for k, (kind, dims) in columns.items()}
    block = max(1, 512 // slots)
    for begin in range(0, horizon, block):
        section = slice(begin, min(begin + block, horizon))
        for key, column in obs.items():
            column[section] = observations[key][section]
    buf = SimpleNamespace(
        on_policy=True, obs=obs, **{k: np.ascontiguousarray(targets[k]) for k in targets.dtype.names}
    )
    # Match collect_tokens' final value call: even a row that reset can determine the
    # shape of its screen group and hence the other rows' floating-point results.
    with torch.inference_mode(), full_precision(device):
        end = {k: np.ascontiguousarray(observations[k][-1]) for k in columns}
        tail = agent.teacher.value(device_obs(end, device)).flatten().float().cpu().numpy()
    phase = obs["phase"][..., 0]
    anchor = obs["combat_exit_anchor"].any(-1)
    advantages, returns = dual_gae(
        buf.rewards,
        buf.values,
        buf.starts,
        phase,
        anchor,
        last_values=tail,
        last_dones=done,
        last_phases=observations["phase"][-1, :, 0],
        last_anchors=observations["combat_exit_anchor"][-1].any(-1),
        lam=cfg.room_lambda,
        outer_lam=outer_lam,
    )
    buf.advantages = advantages.astype(np.float32)
    buf.returns = returns.astype(np.float32)
    return buf, done


def episode_results(buf, done, initial_balances):
    balances = np.array(initial_balances, np.float64, copy=True)
    endings = []
    # Version one archived only the PPO float32 column.
    environment = getattr(buf, "environment_reward", buf.rewards)
    for t in range(len(environment)):
        balances += environment[t]
        ended = buf.ending[t] != 0
        if not np.array_equal(ended, done if t + 1 == len(environment) else buf.starts[t + 1]):
            raise ValueError("episode boundary and terminal record disagree")
        for slot in np.flatnonzero((buf.ending[t] == 1) | (buf.ending[t] == 2)):
            if buf.end_act[t, slot]:
                act, floor = int(buf.end_act[t, slot]), int(buf.end_floor[t, slot])
            else:
                act = round(float(buf.obs["act"][t, slot, 0]) * 4)
                floor = round(float(buf.obs["floor"][t, slot, 0]) * 56)
            endings.append((int(buf.ending[t, slot] == 1), floor, float(balances[slot]), act, int(slot)))
        balances[ended] = 0.0
    return balances, endings


def update(directory, checkpoint, output, exchange=None, iteration_start_ns=None):
    started = time.monotonic()
    schema = json.loads((directory / "schema.json").read_bytes())
    if schema["format"] not in ("sts-native-rollout-v1", "sts-native-rollout-v2") or digest(checkpoint) != schema["checkpoint_sha256"]:
        raise ValueError("rollout was produced by a different checkpoint")
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    rank = exchange.rank if exchange else 0
    world = exchange.world_size if exchange else 1
    signature = state["signature"]
    if (rank, state["rank"], signature["world"], state["round"]) != (
        schema["rank"],
        rank,
        world,
        schema["weight_round"],
    ):
        raise ValueError("checkpoint generation, rank, or training group differs")
    cfg = TokenConfig(
        **{k: v for k, v in signature["config"].items() if k in {f.name for f in fields(TokenConfig)}}
    )
    if (
        cfg.combat_return != "dual-gae"
        or schema["horizon"] != cfg.horizon
        or schema["slots"] != list(range(cfg.slots))
    ):
        raise ValueError("optimizer requires a full dual-GAE rank window")
    number = state["round"] + 1
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    device = torch.device("cuda")
    agent = TokenAgent.from_checkpoint(observation_space(), state).to(device)
    adam, muon = token_optimizers(agent, cfg, signature.get("muon_lr"))
    restore_optimizer(agent, adam, state, muon)
    student = signature.get("student_muon")
    if student and student["from_round"] == number:
        switch_student_matrices(
            adam,
            muon,
            transformer_matrices(agent.student.combat.blocks),
            student["lr"],
            inherit_moments=number > 0,
        )
    lr = cfg.learning_rate(number)
    for group in adam.param_groups:
        group["lr"] = lr
    if muon is not None:
        muon.param_groups[0]["lr"] = signature["muon_lr"] * lr / cfg.lr
        if len(muon.param_groups) == 2:
            muon.param_groups[1]["lr"] = student["lr"] * lr / cfg.lr
    agent.eval()
    buf, done = training_batch(directory, schema, agent, cfg, device,
                               outer_lam=cfg.outer_lambda if cfg.outer_lambda is not None else 1.0)
    collection = json.loads((directory / "collection.json").read_bytes())
    if collection["real_actions"] != cfg.horizon * cfg.slots or collection["optimizer_updates"]:
        raise ValueError("native collection receipt differs from the rank window")
    balances, endings = episode_results(buf, done, state.get("balances", np.zeros(cfg.slots)))
    recent = deque(state.get("recent", ()), maxlen=400 // world)
    latest = dict(state.get("recent_slots", {}))
    collection["censored"] = int(np.count_nonzero(buf.ending == 3))
    collection["search_boss_roots"] = int(
        np.count_nonzero(buf.obs["combat_is_boss"][..., 0] * buf.obs["search_seen"].any(-1))
    )
    moments = value_moments(buf)
    for record in endings:
        latest[record[-1]] = record
        recent.append(record)
    rng = np.random.default_rng()
    rng.bit_generator.state = state["rng"][-1]
    schedule = signature.get("student_update")
    before = weight_vector(agent)
    agent.train()
    losses, steps, sync = update_tokens(
        agent,
        adam,
        buf,
        cfg,
        exchange,
        rng,
        muon=muon,
        student_update=schedule if schedule and schedule["from_round"] <= number else None,
    )
    after = weight_vector(agent)
    checksum = hashlib.sha256(after.numpy()).hexdigest()
    if len(set(gather(exchange, checksum))) != 1:
        raise RuntimeError("optimizer ranks produced different weights")
    delta = after - before
    previous = state.get("delta")
    cosine = (
        float(torch.nn.functional.cosine_similarity(delta, previous, dim=0)) if previous is not None else None
    )
    update_sec = time.monotonic() - started
    save_started = time.monotonic()
    # This checkpoint resumes only with its native game boundary.
    saved = dict(
        signature=signature,
        precision=state["precision"],
        rank=rank,
        round=number,
        agent=agent.state_dict(),
        adam=adam.state_dict(),
        starts=done,
        native_boundary_sha256=digest(directory / "next-state.stsbat"),
        delta=delta,
        rng=[rng.bit_generator.state],
        balances=balances,
        completed=state.get("completed", 0) + len(endings),
        recent=list(recent),
        recent_slots=latest,
    )
    if "search_allocation" in collection:
        saved["native_search_allocation"] = collection["search_allocation"]
    if muon is not None:
        saved["muon"] = muon.state_dict()
    with tempfile.NamedTemporaryFile(dir=output.parent, prefix=output.name + ".", delete=False) as tmp:
        stage = Path(tmp.name)
    try:
        torch.save(saved, stage)
        stage.replace(output)
    finally:
        stage.unlink(missing_ok=True)
    rollout_sec = collection.pop("rollout_sec")
    checkpoint_sec = time.monotonic() - save_started
    wall = (
        (time.time_ns() - iteration_start_ns) / 1e9
        if iteration_start_ns is not None
        else rollout_sec + update_sec + checkpoint_sec
    )
    return dict(
        round=number,
        rank=rank,
        world=world,
        run_id=signature["run_id"],
        rows=cfg.slots * cfg.horizon,
        optimizer_updates=steps,
        adam_steps=steps,
        train=dict(losses),
        sync_sec=sync,
        weight_sha256=checksum,
        rollout_sec=rollout_sec,
        update_sec=update_sec,
        checkpoint_sec=checkpoint_sec,
        iteration_wall_sec=wall,
        stats=collection,
        moments=moments,
        cosine=cosine,
        update_l2=float(delta.norm()),
        learning_rate=lr,
        combat_return=cfg.combat_return,
        normal_budget=cfg.normal_budget,
        boss_budget=cfg.boss_budget,
        student_update=schedule if schedule and number >= schedule["from_round"] else None,
        ppo_loss_weights=dict(value=cfg.value_weight, entropy=cfg.entropy),
        recent=list(recent),
        completed=saved["completed"],
        latest_slots=list(latest.values()),
        endings=dict(
            count=len(endings),
            wins=sum(x[0] for x in endings),
            reward=sum(x[2] for x in endings),
            floor=sum(x[1] for x in endings),
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("rollout", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--cluster", type=Path)
    p.add_argument("--run-id")
    p.add_argument("--iteration-start-ns", type=int)
    p.add_argument("--resume-round", type=int)
    p.add_argument("--published", action="store_true")
    args = p.parse_args()
    if (
        args.output.exists() and args.resume_round is None
    ) or args.checkpoint.resolve() == args.output.resolve():
        p.error("use a new output checkpoint")
    if args.published and args.resume_round is None:
        p.error("--published requires --resume-round")
    if args.cluster and not args.run_id:
        p.error("--cluster requires --run-id")
    exchange = Cluster(args.cluster, args.run_id) if args.cluster else None
    try:
        if args.resume_round is not None:
            schema = json.loads((args.rollout / "schema.json").read_bytes())
            rank = exchange.rank if exchange else 0
            number = args.resume_round
            if (schema["rank"], schema["weight_round"] + 1) != (rank, number):
                raise ValueError("incorrect pending rank or round")
            path = args.output.parent / f"round-{number}.json"
            complete = args.output.is_file() and path.is_file()
            prior = json.loads(path.read_bytes()) if complete else {}
            checksum = (
                prior.get("weight_sha256")
                if (prior.get("rank"), prior.get("round")) == (rank, number)
                else None
            )
            receipts = gather(exchange, (number, checksum, args.published))
            if any(r[0] != number for r in receipts):
                raise RuntimeError("ranks are resuming different rounds")
            if all(r[1] for r in receipts):
                if len({r[1] for r in receipts}) != 1:
                    raise RuntimeError("saved rank weights differ")
                print(json.dumps(dict(round=number, rank=rank, resumed=True)))
                return
            if any(r[2] for r in receipts):
                raise RuntimeError("a peer lost checkpoint data for a published round")
        report = update(args.rollout, args.checkpoint, args.output, exchange, args.iteration_start_ns)
        encoded = json.dumps(report, allow_nan=False)
        path = args.output.parent / f"round-{report['round']}.json"
        with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf8", delete=False) as tmp:
            tmp.write(encoded)
        Path(tmp.name).replace(path)
        if gather(exchange, report["round"]) != [report["round"]] * report["world"]:
            raise RuntimeError("ranks published different rounds")
        print(encoded)
    finally:
        if exchange:
            exchange.close()


if __name__ == "__main__":
    main()
