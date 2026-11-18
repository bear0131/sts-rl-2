"""Continue fixed-horizon whole-run PPO from a verified generation."""

import argparse
import hashlib
from importlib.util import find_spec
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch

from .checkpoint import Generation, observation_digest, sha256
from .decision.temperature import training_temperature
from .learning.collect import collect, stack
from .learning.save import publish, retire_oldest
from .learning.update import update
from .policy import restore_policy
from .search.randoms import GameRandomStreams
from .session import Session


def runtime_identity(kernels):
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for folder in ("sts2", "tools"):
        for path in sorted((root / folder).rglob("*.py")):
            digest.update(str(path.relative_to(root)).encode() + b"\0")
            digest.update(bytes.fromhex(sha256(path)))
    result = dict(
        python_source=digest.hexdigest(),
        kernels=sha256(kernels / "build.json"),
        native={
            name: sha256(find_spec(name).origin)
            for name in ("slaythespire", "gpu_search_bridge")
        },
    )
    plans = os.environ.get("STS_FULL480_MPS_PLANS")
    if plans:
        result["calibration"] = sha256(Path(plans) / "calibration.json")
    return result


def log(event):
    print(json.dumps(event, ensure_ascii=False), flush=True)


@torch.inference_mode()
def tail_values(core, obs):
    device = next(core.parameters()).device
    result = []
    for part in range(0, len(obs["phase"]), 32):
        batch = {
            k: torch.as_tensor(v[part : part + 32], device=device)
            for k, v in obs.items()
        }
        result.append(core.actor_critic(batch)[1].flatten().cpu().numpy())
    return np.concatenate(result)


def full_search_config(saved, action_value_tolerance=None):
    """Use the validated full budget, inheriting the acting rule on ordinary resume."""
    # The original converted 501 did not serialize its 0.005 acting tolerance.
    if action_value_tolerance is None:
        action_value_tolerance = saved.get("action_value_tolerance", 0.005)
    if not np.isfinite(action_value_tolerance) or action_value_tolerance < 0:
        raise ValueError("action value tolerance must be finite and nonnegative")
    return dict(
        saved,
        normal_budget=256,
        boss_budget=1024,
        action_value_tolerance=action_value_tolerance,
        fraction=1.0,
        cuda_wave_capacity=32768,
        objective="prior-advantage-kl-v1",
    )


def configure_learning_rate(model, adam, requested):
    if requested is not None:
        if not np.isfinite(requested) or requested <= 0:
            raise ValueError("learning rate must be finite and positive")
        model["learning_rate"] = requested
        model["lr_schedule"] = {"$type": "constant_schedule", "value": requested}
        for group in adam.param_groups:
            group["lr"] = requested
            if "initial_lr" in group:
                group["initial_lr"] = requested
    return [float(group["lr"]) for group in adam.param_groups]


def train(
    source,
    output,
    kernels,
    *,
    rounds,
    horizon,
    slots,
    group,
    microbatch,
    seconds,
    keep_last=0,
    action_value_tolerance=None,
    learning_rate=None,
    upper_temperature=None,
    exchange=None,
):
    os.environ["STS_FULL480_ARTIFACT_DIR"] = str(kernels.resolve())
    os.environ["STS_FULL480_RUN_DIR"] = str(output.resolve() / "search")
    from .search.service import GpuService
    from .search.split_service import SplitService
    from .search.support import state_digest

    rank = 0 if exchange is None else exchange.rank
    world = 1 if exchange is None else exchange.world_size
    source = source.resolve()
    generation = Generation(source)
    meta = generation.meta
    if (
        not 1 <= slots <= meta["slots_per_rank"]
        or not 1 <= microbatch <= group
        or slots * horizon % group
    ):
        raise ValueError("unsupported slot count or incomplete optimizer group")
    if world == 4 and (slots, horizon, group) != (128, 768, 12288):
        raise ValueError("the four-rank run requires the qualified production geometry")
    output.mkdir(parents=True, exist_ok=True)
    if (output / f"round-{meta['round'] + 1}").exists():
        raise FileExistsError(output)
    deadline = time.monotonic() + seconds
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    state = generation.rank(rank)
    model = state["model"]
    model["training_upper_temperature"] = training_temperature(model, upper_temperature)
    model["deck_search_config"] = full_search_config(
        model["deck_search_config"], action_value_tolerance
    )
    core, adam_state = restore_policy(generation, rank, "cuda")
    adam = torch.optim.Adam(core.parameters())
    adam.load_state_dict(adam_state)
    del adam_state
    state["training_config"] = dict(
        slots=slots,
        horizon=horizon,
        optimizer_group=group,
        adam_learning_rates=configure_learning_rate(model, adam, learning_rate),
        training_upper_temperature=model["training_upper_temperature"],
        microbatch=microbatch,
        world_size=world,
        search_config=dict(model["deck_search_config"]),
        implementation=runtime_identity(kernels),
        seed=model["seed"],
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        device=torch.cuda.get_device_name(),
    )
    log(
        dict(
            event="start",
            rank=rank,
            source_sha256=sha256(source / "manifest.json"),
            **state["training_config"],
        )
    )
    policy = torch.nn.Module()
    policy.core = core
    games = []
    obs = []
    old = state["environment"]
    starts = model["_last_episode_starts"][:slots].copy()
    sums = old["episode_returns"][:slots].copy()
    lengths = old["episode_lengths"][:slots].copy()
    for record in old["states"][:slots]:
        game = Session(model)
        games.append(game)
        obs.append(game.restore(record))
    randoms = GameRandomStreams(model["seed"], 0, slots)
    saved = model["_independent_rollout_rng"]
    randoms.load_state_dict(
        dict(
            version=saved["version"],
            upper=saved["upper"][:slots],
            search=saved["search"][:slots],
        )
    )
    learner = state["learner"]
    np.random.set_state(learner["numpy_rng"])
    random.setstate(learner["python_rng"])
    torch.set_rng_state(learner["torch_rng"])
    torch.cuda.set_rng_state_all(learner["cuda_rng"])
    created = []
    step = meta["global_step"]
    try:
        for rnd in range(meta["round"] + 1, meta["round"] + rounds + 1):
            started = time.monotonic()
            policy.eval()
            # Collection freezes all weights. Keep Adam moments in host memory for both search owners.
            for values in adam.state.values():
                for key in ("exp_avg", "exp_avg_sq"):
                    if key in values:
                        values[key] = values[key].cpu()
            torch.cuda.empty_cache()
            kind = (
                SplitService
                if os.environ.get("STS_FULL480_MPS_PLANS") and slots == 128
                else GpuService
            )
            service = kind(
                slots,
                source,
                expected_digest=state_digest(policy.state_dict()),
                frozen_policy=policy,
                prototypes=obs[0],
                budget_cap=1024,
                frame=min(slots * 1024, 32768),
                tile=16384,
            )
            try:
                batch, episodes = collect(
                    service,
                    games,
                    obs,
                    starts,
                    randoms,
                    horizon,
                    config=model["deck_search_config"],
                    upper_temperature=model["training_upper_temperature"],
                    report=log,
                    deadline=deadline,
                    bootstrap=lambda ob: float(tail_values(core, stack([ob]))[0]),
                )
            except BaseException:
                service.close(cancel="collection failed")
                raise
            else:
                service.close()
            search = service.status["pool"]["counts"]
            search_rows = int(batch.searched.sum())
            if search.get("roots", 0) != search_rows:
                raise RuntimeError("rollout and search workers disagree on completed roots")
            # An empty rollout of search roots has no native counter entries.
            search_leaves = search["simulations"] if search_rows else 0
            simulator_transitions = search["actual_transitions"] if search_rows else 0
            collected = time.monotonic()
            last = stack(obs)
            batch.finish(
                last,
                starts,
                tail_values(core, last),
                model["policy_kwargs"]["room_lambda"],
            )
            for values in adam.state.values():
                for key in ("exp_avg", "exp_avg_sq"):
                    if key in values:
                        values[key] = values[key].to(next(core.parameters()).device)
            losses = update(
                core,
                adam,
                batch,
                model,
                group=group,
                microbatch=microbatch,
                exchange=exchange,
            )
            torch.cuda.synchronize()
            updated = time.monotonic()
            step += slots * horizon * world
            for t in range(horizon):
                sums += batch.env_rewards[t]
                lengths += 1
                ended = batch.starts[t + 1] if t + 1 < horizon else starts
                sums[ended] = 0
                lengths[ended] = 0
            old.update(
                episode_count=old["episode_count"] + len(episodes),
                episode_returns=sums,
                episode_lengths=lengths,
                states=[g.snapshot(ob) for g, ob in zip(games, obs, strict=True)],
                last_observation_sha256=observation_digest(last),
            )
            model.update(
                _last_obs=last,
                _last_episode_starts=starts.copy(),
                _independent_rollout_rng=randoms.state_dict(),
                ppo_rollouts_completed=rnd,
                num_timesteps=step,
                n_envs=slots,
                n_steps=horizon,
            )
            learner.update(
                last_episode_starts=starts.copy(),
                global_step=step,
                numpy_rng=np.random.get_state(),
                python_rng=random.getstate(),
                torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state_all(),
                episode_num=learner["episode_num"] + len(episodes),
            )
            destination = output / f"round-{rnd}"
            publish(
                source,
                destination,
                core,
                adam,
                state,
                rank=rank,
                world=world,
                slots=slots,
                round_number=rnd,
                step=step,
                exchange=exchange,
            )
            if keep_last:
                created.append(destination)
                if len(created) > keep_last:
                    if exchange:
                        exchange.scalars(dict(published=1.0))
                    retire_oldest(created)
            report = dict(
                round=rnd,
                global_step=step,
                rows=slots * horizon * world,
                adam_steps=len(losses),
                search_rows=search_rows,
                search_leaves=search_leaves,
                simulator_transitions=simulator_transitions,
                episodes=len(episodes),
                natural_games=sum(not e["truncated"] for e in episodes),
                natural_wins=sum(not e["truncated"] and e["won"] for e in episodes),
                truncated_games=sum(e["truncated"] for e in episodes),
                losses=losses,
                collection_seconds=collected - started,
                update_seconds=updated - collected,
                save_seconds=time.monotonic() - updated,
                peak_torch_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_torch_reserved_bytes=torch.cuda.max_memory_reserved(),
                round_seconds=time.monotonic() - started,
            )
            log(report)
            source = destination
    finally:
        for game in games:
            game.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("kernels", type=Path)
    for name, default in [
        ("rounds", 2),
        ("horizon", 768),
        ("slots", 128),
        ("group", 12288),
        ("seconds", 2400),
    ]:
        p.add_argument("--" + name, type=int, default=default)
    p.add_argument("--microbatch", type=int, help="physical PPO rows (512 on four ranks, 256 locally)")
    p.add_argument(
        "--cluster", type=Path, help="this rank's private SSH ring configuration"
    )
    p.add_argument(
        "--keep-last",
        type=int,
        default=0,
        help="retain this many generations created in this invocation; zero keeps all",
    )
    p.add_argument("--learning-rate", type=float, help="use and save this constant Adam learning rate")
    p.add_argument("--upper-temperature", type=float, help="sample and train all noncombat actions at this temperature; inherits the checkpoint value")
    p.add_argument("--action-value-tolerance", type=float, help="maximum search Q gap eligible for policy ranking; inherits the checkpoint value")
    p.add_argument("--run-id", help="unique ID shared by the four ranks")
    args = p.parse_args()
    if args.microbatch is None:
        args.microbatch = 512 if args.cluster else 256
    if args.keep_last < 0:
        p.error("--keep-last must be nonnegative")
    if any(
        x < 1
        for x in (
            args.rounds,
            args.horizon,
            args.slots,
            args.group,
            args.microbatch,
            args.seconds,
        )
    ):
        p.error("budgets must be positive")
    options = vars(args).copy()
    path = options.pop("cluster")
    token = options.pop("run_id")
    if path:
        if not token:
            p.error("--cluster needs --run-id")
        from .learning.cluster import Cluster

        mesh = Cluster(path, token)
        try:
            train(**options, exchange=mesh)
        finally:
            mesh.close()
    else:
        train(**options)
