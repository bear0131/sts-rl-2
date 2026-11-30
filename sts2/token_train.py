"""Train a fresh whole-game token policy, or resume its last common four-rank round."""

import argparse
from collections import deque
from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path
import re
import time

import numpy as np
import torch

from .game.encode import ASCENSION_SCALE
from .learning.cluster import Cluster
from .learning.token_ppo import (EXIT, POOLED_PILE_LAYOUT, TokenAgent, TokenConfig, screens,
                                 switch_student_matrices, token_optimizers, transformer_matrices, update_tokens)
from .learning.token_rollout import collect_tokens


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def weight_vector(net):
    return torch.nn.utils.parameters_to_vector(list(net.parameters())).detach().cpu()


def checkpoint_signature(signature):
    # Original schema 1 checkpoints used constant LR and fixed lambda and epsilon.
    config = {"room_lambda": 1.0, "adam_eps": 1e-5, "initial_lr": None,
              "combat_return": "anchor", "value_clip": None, "outer_lambda": None, "upper_smooth_hot": False,
              **signature["config"]}
    # The first early-LR launch finished its taper immediately before its original switch.
    config.setdefault("initial_lr_end_round", max(1, config["anchor_round"] - 1)
                      if config["initial_lr"] is not None else 64)
    return {"ascension": 0, **signature, "config": config}


def can_resume(saved, requested, saved_round, *, resume_from_lr=None):
    saved = checkpoint_signature(saved)
    requested = checkpoint_signature(requested)
    student_muon = requested.get("student_muon")
    if student_muon and "student_muon" not in saved and student_muon["from_round"] == saved_round + 1:
        saved["student_muon"] = student_muon
    student_update = requested.get("student_update")
    if student_update and "student_update" not in saved and student_update["from_round"] == saved_round + 1:
        saved["student_update"] = student_update
    # Microbatches accumulate into the same optimizer group before clipping and stepping.
    if "microbatch" in requested["config"]:
        saved["config"]["microbatch"] = requested["config"]["microbatch"]
    if resume_from_lr is not None and saved["config"]["lr"] == resume_from_lr:
        saved["config"]["lr"] = requested["config"]["lr"]
    if requested.get("shared_hand_slot") and not saved.get("shared_hand_slot"):
        saved["shared_hand_slot"] = True
    parent = requested.get("fork_from")
    if parent and (saved.get("run_id"), saved_round) == (parent["run_id"], parent["round"]):
        saved["ascension"] = requested["ascension"]
        for field in ("combat_return", "normal_budget", "boss_budget", "batch", "entropy", "value_clip",
                      "outer_lambda", "upper_smooth_hot"):
            saved["config"][field] = requested["config"][field]
        return dict(saved, run_id=requested["run_id"], fork_from=parent) == requested
    previous = saved["config"]["anchor_round"]
    requested_round = requested["config"]["anchor_round"]
    if saved_round < previous < requested_round:
        saved["config"]["anchor_round"] = requested_round
    if saved_round < min(previous, requested_round):
        # These budgets have not yet been used to generate any rollout or target.
        for field in ("normal_budget", "boss_budget"):
            saved["config"][field] = requested["config"][field]
    return saved == requested


def restore_optimizer(agent, adam, checkpoint, muon=None):
    student_muon = checkpoint["signature"].get("student_muon")
    if student_muon and checkpoint["round"] >= student_muon["from_round"]:
        switch_student_matrices(adam, muon, transformer_matrices(agent.student.combat.blocks),
                                student_muon["lr"], inherit_moments=False)
    adam.load_state_dict(checkpoint["adam"])
    if muon is not None:
        muon.load_state_dict(checkpoint["muon"])
    if agent.teacher.shared_hand_slot and not checkpoint["signature"].get("shared_hand_slot"):
        weight = agent.teacher.hand_slot.weight
        for moment in adam.state.get(weight, {}).values():
            if isinstance(moment, torch.Tensor) and moment.shape == weight.shape:
                moment[1:].zero_()


def gather(exchange, item):
    if exchange is None:
        return [item]
    payloads = exchange.gather(json.dumps(item).encode())
    return [json.loads(payloads[i]) for i in range(exchange.world_size)]


def recovery_round(out, exchange, base_round=0):
    checkpoints = {int(p.stem.split("-")[1]) for p in out.glob("checkpoint-*.pt")}
    reports = {int(p.stem.split("-")[1]) for p in out.glob("round-*.json")}
    local = dict(
        committed=sorted(checkpoints & reports),
        latest=max(checkpoints | reports, default=0),
    )
    ranks = gather(exchange, local)
    common = set.intersection(*(set(rank["committed"]) for rank in ranks))
    if common and max(common) > base_round:
        return max(common)
    if max(rank["latest"] for rank in ranks) > base_round + 1:
        raise RuntimeError("no common generation to resume")
    # A partially saved first update can be replayed from the same initial state.
    return base_round


def fork_source(value):
    match = re.fullmatch(r"([a-zA-Z0-9_-]{1,60}):([1-9][0-9]*)", value)
    if not match:
        raise argparse.ArgumentTypeError("use RUN:ROUND for the parent checkpoint")
    return {"run_id": match[1], "round": int(match[2])}


def value_moments(buf):
    phase = screens(buf.obs)
    data = {}
    for name, mask in (
        ("all", np.ones_like(phase, bool)),
        ("combat", phase == EXIT),
        ("upper", (phase >= 0) & (phase != EXIT)),
        ("anchor", phase == -1),
    ):
        y = buf.returns[mask].astype(np.float64)
        err = y - buf.values[mask]
        data[name] = [
            len(y),
            float(y.sum()),
            float(y @ y),
            float(err.sum()),
            float(err @ err),
        ]
    return data


def run(output, name, cfg, *, exchange=None, rounds=None, device="cuda", ascension=0, pool_student_piles=False,
        entity_student_depth=None, split_targets=False, policy_hidden=None, shared_hand_slot=False,
        resume_from_lr=None, fork_from=None, observe_loss_round=None, value_token=False, muon_lr=None,
        reuse_target_observation=False, batch_completed_roots=False, search_step_batch=4,
        student_muon_lr=None, student_muon_from_round=1, student_batch=None, student_epochs=1,
        student_update_from_round=1, trace_full_hp_smith=False):
    from .session import Session
    from .search.run_device import optimizer_stack

    rank, world = (exchange.rank, exchange.world_size) if exchange else (0, 1)
    if trace_full_hp_smith and not cfg.upper_smooth_hot:
        raise ValueError("full-HP smith tracing requires upper smooth hot exploration")
    if student_batch is None:
        if student_epochs != 1 or student_update_from_round != 1:
            raise ValueError("independent student updates require --student-batch")
    elif min(student_batch, student_epochs, student_update_from_round) < 1:
        raise ValueError("student batch size, epochs and start round must be positive")
    if student_muon_lr is not None:
        if (muon_lr is None or entity_student_depth is None or not np.isfinite(student_muon_lr)
                or student_muon_lr <= 0 or student_muon_from_round < 1):
            raise ValueError("student Muon requires an entity student, teacher Muon, positive LR and start round")
    elif student_muon_from_round != 1:
        raise ValueError("student Muon start round requires a student Muon learning rate")
    if ascension not in range(21):
        raise ValueError("ascension must be between 0 and 20")
    out = output / name / f"rank{rank}"
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(cfg.seed)
    games = [Session(None, ascension=ascension, split_targets=split_targets) for _ in range(cfg.slots)]
    agent = TokenAgent(games[0].env.observation_space, pool_student_piles=pool_student_piles,
                       entity_student_depth=entity_student_depth, split_targets=split_targets,
                       policy_hidden=policy_hidden, shared_hand_slot=shared_hand_slot, value_token=value_token).to(device)
    adam, muon = token_optimizers(agent, cfg, muon_lr)
    precision = dict(rollout_teacher="float32", ppo="float32",
                     muon_direction="float32" if muon is not None else None,
                     search_teacher="float32" if entity_student_depth is not None else "bfloat16")
    seed = np.random.SeedSequence([cfg.seed, rank])
    streams = seed.spawn(cfg.slots * 2 + 2)
    action_rng = [np.random.default_rng(s) for s in streams[: cfg.slots]]
    search_rng = np.random.default_rng(streams[-2])
    update_rng = np.random.default_rng(streams[-1])
    signature = dict(schema=1, run_id=name, world=world, config=asdict(cfg))
    if ascension:
        signature["ascension"] = ascension
    if student_batch is not None:
        signature["student_update"] = dict(batch=student_batch, epochs=student_epochs, from_round=student_update_from_round)
    search_runtime = "training_battle_pool"
    if pool_student_piles:
        signature["student_pile_layout"] = POOLED_PILE_LAYOUT
    if entity_student_depth is not None:
        signature["entity_student_depth"] = entity_student_depth
    if split_targets:
        signature["split_targets"] = True
    if policy_hidden is not None:
        signature["policy_hidden"] = policy_hidden
    if shared_hand_slot:
        signature["shared_hand_slot"] = True
    if value_token:
        signature["value_token"] = True
    if muon_lr is not None:
        signature["muon_lr"] = muon_lr
    if student_muon_lr is not None:
        signature["student_muon"] = dict(lr=student_muon_lr, from_round=student_muon_from_round)
    if fork_from:
        if fork_from["run_id"] == name:
            raise ValueError("a fork needs a different run ID from its parent")
        signature["fork_from"] = fork_from
    number = recovery_round(out, exchange, fork_from["round"] if fork_from else 0)
    if resume_from_lr is not None and not number:
        raise ValueError("a learning rate handoff requires a common checkpoint")
    starts = np.ones(cfg.slots, bool)
    balances = np.zeros(cfg.slots, np.float64)
    recent = deque(maxlen=400 // world)
    recent_slots = {}
    completed = 0
    previous_delta = None

    def log(data):
        print(json.dumps(data, allow_nan=False), flush=True)
        write_json(
            out / "status.json",
            dict(
                data,
                run_id=name,
                rank=rank,
                pid=os.getpid(),
                time=time.time(),
                saved_round=number,
            ),
        )

    parent_report = None
    game_seeds = streams[cfg.slots : 2 * cfg.slots]
    if number:
        source = out
        if fork_from and number == fork_from["round"]:
            source = output / fork_from["run_id"] / out.name
            parent_report = json.loads((source / f"round-{number}.json").read_bytes())
            if (parent_report["run_id"], parent_report["round"], parent_report["rank"], parent_report["world"]) != (
                fork_from["run_id"], number, rank, world
            ):
                raise ValueError("parent round report does not match the requested checkpoint")
        state = torch.load(
            source / f"checkpoint-{number}.pt", weights_only=False, map_location="cpu"
        )
        if ((state["round"], state["rank"]) != (number, rank)
                or (parent_report is not None and state["signature"]["run_id"] != fork_from["run_id"])
                or not can_resume(state["signature"], signature, number, resume_from_lr=resume_from_lr)):
            raise ValueError("checkpoint identity or optimizer configuration differs")
        agent.load_state_dict(state["agent"])
        restore_optimizer(agent, adam, state, muon)
        if parent_report is not None and state["signature"].get("ascension", 0) != ascension:
            # A different difficulty starts new episodes and a new history of outcomes.
            game_seeds = np.random.SeedSequence([cfg.seed, rank, number, ascension]).spawn(cfg.slots)
        else:
            game_seeds = None
            obs = [g.restore(s) for g, s in zip(games, state["games"], strict=True)]
            starts, balances, completed = state["starts"], state["balances"], state["completed"]
            recent.extend(state["recent"])
            recent_slots = state["recent_slots"]
        previous_delta = state["delta"]
        for generator, saved_rng in zip(
            [*action_rng, search_rng, update_rng], state["rng"], strict=True
        ):
            generator.bit_generator.state = saved_rng
        del state
    if game_seeds is not None:
        obs = [
            g.reset(int(s.generate_state(1, dtype=np.uint64)[0]) % (2**63 - 1))
            for g, s in zip(games, game_seeds, strict=True)
        ]
    start_weights = weight_vector(agent)
    start_hash = hashlib.sha256(start_weights.numpy()).hexdigest()
    if parent_report is not None and start_hash != parent_report["weight_sha256"]:
        raise RuntimeError("parent checkpoint weights differ from the committed round report")
    if len(set(gather(exchange, start_hash))) != 1:
        raise RuntimeError("ranks started with different model parameters")
    log(
        dict(
            event="start",
            from_round=number,
            weights=start_hash,
            teacher_parameters=sum(p.numel() for p in agent.teacher.parameters()),
            student_parameters=sum(p.numel() for p in agent.student.parameters()),
            search_runtime=search_runtime,
            reuse_target_observation=reuse_target_observation,
            precision=precision,
            **signature,
        )
    )
    for_rounds = 0
    while rounds is None or for_rounds < rounds:
        n = number + 1
        if student_muon_lr is not None and n == student_muon_from_round:
            switch_student_matrices(adam, muon, transformer_matrices(agent.student.combat.blocks),
                                    student_muon_lr, inherit_moments=number > 0)
        learning_rate = cfg.learning_rate(n)
        for group in adam.param_groups:
            group["lr"] = learning_rate
        if muon is not None:
            muon.param_groups[0]["lr"] = muon_lr * (learning_rate / cfg.lr)
            if len(muon.param_groups) == 2:
                muon.param_groups[1]["lr"] = student_muon_lr * (learning_rate / cfg.lr)
        start = time.monotonic()
        if torch.device(device).type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        search = None
        if n >= cfg.anchor_round:
            from .search.token_search import TokenSearch
            search = TokenSearch(agent, cfg, search_rng, batch_completed_roots=batch_completed_roots,
                                 step_batch=search_step_batch)
        buf, stats, endings = collect_tokens(
            agent, games, obs, starts, balances, recent, cfg, n, action_rng, log,
            search=search.sample_with_timings if search is not None else None,
            reuse_target_observation=reuse_target_observation,
        )
        if search is not None:
            search.close()
        if not np.all(buf.obs["ascension"] == np.float32(ascension / ASCENSION_SCALE)):
            raise RuntimeError("rollout observations do not match the configured ascension")
        moments = value_moments(buf)
        collection = time.monotonic() - start
        rollout_peak = update_peak = None
        if torch.device(device).type == "cuda":
            rollout_peak = torch.cuda.max_memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
        log(
            dict(
                event="update",
                round=n,
                rows=cfg.slots * cfg.horizon,
                collection_seconds=collection,
            )
        )
        train_start = time.monotonic()
        agent.train()
        loss_gradients = {} if n == observe_loss_round else None
        campfire_trace = {} if trace_full_hp_smith else None
        with optimizer_stack(device) as released_stack_bytes:
            schedule = signature.get("student_update") if n >= student_update_from_round else None
            losses, steps, sync = update_tokens(agent, adam, buf, cfg, exchange, update_rng,
                                                loss_gradients=loss_gradients, muon=muon, student_update=schedule,
                                                campfire_trace=campfire_trace)
        if torch.device(device).type == "cuda":
            update_peak = torch.cuda.max_memory_allocated(device)
        del buf, search
        weights = weight_vector(agent)
        digest = hashlib.sha256(weights.numpy()).hexdigest()
        if len(set(gather(exchange, digest))) != 1:
            raise RuntimeError("ranks disagree after the optimizer update")
        delta = weights - start_weights
        cosine = (
            float(torch.nn.functional.cosine_similarity(delta, previous_delta, dim=0))
            if previous_delta is not None
            else None
        )
        start_weights, previous_delta = weights, delta
        update_sec = time.monotonic() - train_start
        save_start = time.monotonic()
        completed += len(endings)
        for result in endings:
            recent_slots[result[-1]] = result
        log(dict(event="checkpoint", round=n, updates=steps))
        state = dict(
            signature=signature,
            precision=precision,
            rank=rank,
            round=n,
            agent=agent.state_dict(),
            adam=adam.state_dict(),
            starts=starts,
            balances=balances,
            completed=completed,
            recent=list(recent),
            recent_slots=recent_slots,
            delta=delta,
            games=[g.snapshot(o) for g, o in zip(games, obs, strict=True)],
            rng=[g.bit_generator.state for g in [*action_rng, search_rng, update_rng]],
        )
        if muon is not None:
            state["muon"] = muon.state_dict()
        tmp = out / "checkpoint.tmp"
        torch.save(state, tmp)
        os.replace(tmp, out / f"checkpoint-{n}.pt")
        del state
        report = dict(
            run_id=name,
            rank=rank,
            round=n,
            world=world,
            weight_sha256=digest,
            ascension=ascension,
            search_runtime=search_runtime,
            learning_rate=learning_rate,
            ppo_loss_weights={"value": cfg.value_weight, "entropy": cfg.entropy},
            value_clip=cfg.value_clip,
            combat_lambda=cfg.room_lambda,
            outer_lambda=cfg.outer_lambda if cfg.outer_lambda is not None else cfg.room_lambda,
            upper_smooth_hot=cfg.upper_smooth_hot,
            muon_learning_rate=muon.param_groups[0]["lr"] if muon is not None else None,
            normal_budget=cfg.normal_budget,
            boss_budget=cfg.boss_budget,
            rows=cfg.slots * cfg.horizon,
            adam_steps=steps,
            microbatch=cfg.microbatch,
            reuse_target_observation=reuse_target_observation,
            batch_completed_roots=batch_completed_roots,
            search_step_batch=search_step_batch,
            optimizer_stack_released_bytes=released_stack_bytes,
            combat_return=cfg.combat_return if cfg.combat_return != "anchor" or cfg.uses_exit_return(n) else "room-gae",
            completed=completed,
            stats=dict(stats),
            train=dict(losses),
            moments=moments,
            cosine=cosine,
            update_l2=float(delta.norm()),
            recent=list(recent),
            latest_slots=list(recent_slots.values()),
            endings=dict(
                count=len(endings),
                wins=sum(x[0] for x in endings),
                reward=sum(x[2] for x in endings),
                floor=sum(x[1] for x in endings),
            ),
            rollout_sec=collection,
            update_sec=update_sec,
            precision=precision,
            rollout_peak_allocated_bytes=rollout_peak,
            update_peak_allocated_bytes=update_peak,
            sync_sec=sync,
            checkpoint_sec=time.monotonic() - save_start,
            iteration_wall_sec=time.monotonic() - start,
        )
        if shared_hand_slot:
            report["shared_hand_slot"] = True
        if schedule:
            report["student_update"] = schedule
        if muon is not None and len(muon.param_groups) == 2:
            group = muon.param_groups[1]
            report.update(student_muon_learning_rate=group["lr"], student_muon_matrices=len(group["params"]))
        if loss_gradients:
            report["loss_gradients"] = loss_gradients
        if campfire_trace is not None:
            report["full_hp_smith_trace"] = campfire_trace
        write_json(out / f"round-{n}.json", report)
        if gather(exchange, n) != [n] * world:
            raise RuntimeError("ranks committed different rounds")
        number = n
        log(
            dict(
                event="completed",
                round=n,
                games=len(endings),
                adam_steps=steps,
                configured_search=n >= cfg.anchor_round,
                weight_sha256=digest,
            )
        )
        # Retire only our own older recovery files, after every rank has committed two successors.
        for p in out.glob("checkpoint-*.pt"):
            saved_number = int(p.stem.split("-")[1])
            if saved_number < n - 1 and not (split_targets and saved_number == cfg.anchor_round - 1):
                p.unlink()
        for_rounds += 1
        if (output / name / "stop-after-round").exists():
            break


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--run-id", required=True)
    cli.add_argument("--ascension", type=int, choices=range(21), default=0,
                     help="game difficulty; a change on a named fork starts fresh games")
    cli.add_argument("--cluster", type=Path)
    cli.add_argument("--rounds", type=int)
    cli.add_argument("--observe-loss-round", type=int,
                     help="record teacher loss gradients on the final real Adam batch of this round")
    cli.add_argument("--slots", type=int, default=128)
    cli.add_argument("--horizon", type=int, default=768)
    cli.add_argument("--batch", type=int, default=49152)
    cli.add_argument("--epochs", type=int, default=TokenConfig.epochs, help="update passes over each rollout")
    cli.add_argument("--student-batch", type=int, help="global multi-action combat decisions per separate student update")
    cli.add_argument("--student-epochs", type=int, default=1, help="complete student passes over the rollout")
    cli.add_argument("--student-update-from-round", type=int, default=1, help="first round with separate student updates")
    cli.add_argument("--microbatch", type=int, default=TokenConfig.microbatch,
                     help="maximum rows per forward/backward within one optimizer group on each rank")
    cli.add_argument("--reuse-target-observation", action="store_true",
                     help="reuse unchanged combat inputs between choosing a source and choosing its target")
    cli.add_argument("--lr", type=float, default=TokenConfig.lr, help="base Adam learning rate")
    cli.add_argument("--entropy", type=float, default=TokenConfig.entropy, help="PPO entropy bonus coefficient")
    cli.add_argument("--value-clip", type=float, help="PPO value change radius around the rollout prediction, in return units")
    cli.add_argument("--resume-from-lr", type=float, help="allow a checkpoint with this base LR to continue at --lr")
    cli.add_argument("--anchor-round", type=int, default=65)
    cli.add_argument("--normal-budget", type=int, default=TokenConfig.normal_budget,
                     help="search leaves per eligible ordinary or elite combat root")
    cli.add_argument("--boss-budget", type=int, default=TokenConfig.boss_budget,
                     help="search leaves per eligible boss combat root")
    cli.add_argument("--combat-return", choices=("anchor", "room-gae", "dual-gae"), default=TokenConfig.combat_return,
                     help="value/advantage targets; dual-gae uses separate combat and noncombat clocks from round one")
    cli.add_argument("--fork-from", type=fork_source, metavar="RUN:ROUND",
                     help="restore the named parent's complete checkpoint when starting this run")
    cli.add_argument("--room-lambda", type=float, default=TokenConfig.room_lambda)
    cli.add_argument("--outer-lambda", type=float, help="upper clock lambda for dual GAE (defaults to --room-lambda)")
    cli.add_argument("--upper-smooth-hot", action="store_true",
                     help="sample at T=30 on up to 5%% of upper choices as T=1 confidence rises from 99%% to 100%%")
    cli.add_argument("--trace-full-hp-smith", action="store_true",
                     help="measure full-HP smith advantages and one-step actor contribution on optimizer replicas")
    cli.add_argument("--adam-eps", type=float, default=TokenConfig.adam_eps)
    cli.add_argument("--initial-lr", type=float,
                     help="early learning rate, held for half the taper period then reduced linearly")
    cli.add_argument("--initial-lr-end-round", type=int, default=TokenConfig.initial_lr_end_round,
                     help="first round at the base learning rate, independent of the search switch")
    cli.add_argument("--pool-student-piles", action="store_true")
    cli.add_argument("--batch-completed-roots", action="store_true", help="collect finished roots together when no root is waiting for a slot")
    cli.add_argument("--search-step-batch", type=int, choices=range(1, 9), default=4, help="native simulation ticks between host checks")
    cli.add_argument("--entity-student-depth", type=int, choices=(2, 3))
    cli.add_argument("--split-targets", action="store_true")
    cli.add_argument("--policy-hidden", type=int, help="hidden width of the two-layer teacher policy readout")
    cli.add_argument("--value-token", action="store_true", help="read the critic's learned token at all decision and search exits")
    cli.add_argument("--muon-lr", type=float, help="use Muon for the teacher Transformer projections at this base rate")
    cli.add_argument("--student-muon-lr", type=float, help="use FP32 Muon for the search student's block matrices")
    cli.add_argument("--student-muon-from-round", type=int, default=1, help="first update round for student Muon")
    cli.add_argument("--shared-hand-slot", action="store_true",
                     help="use the first hand position vector for every card, including on checkpoint resume")
    args = cli.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,60}", args.run_id):
        cli.error("invalid run ID")
    config = replace(
        TokenConfig(),
        slots=args.slots,
        horizon=args.horizon,
        batch=args.batch,
        microbatch=args.microbatch,
        epochs=args.epochs,
        lr=args.lr,
        entropy=args.entropy,
        value_clip=args.value_clip,
        anchor_round=args.anchor_round,
        normal_budget=args.normal_budget,
        boss_budget=args.boss_budget,
        combat_return=args.combat_return,
        room_lambda=args.room_lambda,
        outer_lambda=args.outer_lambda,
        upper_smooth_hot=args.upper_smooth_hot,
        adam_eps=args.adam_eps,
        initial_lr=args.initial_lr,
        initial_lr_end_round=args.initial_lr_end_round,
    )
    cluster = Cluster(args.cluster, args.run_id) if args.cluster else None
    try:
        run(args.output, args.run_id, config, exchange=cluster, rounds=args.rounds, ascension=args.ascension,
            pool_student_piles=args.pool_student_piles, entity_student_depth=args.entity_student_depth,
            split_targets=args.split_targets, policy_hidden=args.policy_hidden, shared_hand_slot=args.shared_hand_slot,
            resume_from_lr=args.resume_from_lr, fork_from=args.fork_from, observe_loss_round=args.observe_loss_round,
            value_token=args.value_token, muon_lr=args.muon_lr, reuse_target_observation=args.reuse_target_observation,
            student_muon_lr=args.student_muon_lr, student_muon_from_round=args.student_muon_from_round,
            student_batch=args.student_batch, student_epochs=args.student_epochs, student_update_from_round=args.student_update_from_round,
            batch_completed_roots=args.batch_completed_roots, search_step_batch=args.search_step_batch,
            trace_full_hp_smith=args.trace_full_hp_smith)
    finally:
        if cluster:
            cluster.close()
