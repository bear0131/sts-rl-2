"""CLI training entry for sts2.v2 (Ironclad A20+Heart, single-GPU or 4-node SSH ring)."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import logging
from pathlib import Path
import time
import numpy as np
import torch

import sts_v2_native as C
from sts2.learning.cluster import Cluster
from .config import ModelConfig, RewardSettings, SearchConfig, TrainConfig
from .model import AgentV2
from .ppo import LocalExchange, build_optimizers, update_agent, weights_sha256
from .probes import run_resource_value_probes
from .rollout import RoomPrefixBank, collect_rollout


def _make_vec_env(
    num_envs: int,
    *,
    ascension: int,
    base_seed: int,
    num_threads: int,
    reward_config,
    character: str,
):
    try:
        return C.VecStsEnv(
            num_envs,
            ascension=ascension,
            base_seed=base_seed,
            num_threads=num_threads,
            reward_config=reward_config,
            character=character,
        )
    except TypeError as exc:
        msg = str(exc)
        if "character" not in msg and "incompatible constructor arguments" not in msg:
            raise
        if character != "ironclad":
            raise RuntimeError(
                f"Loaded sts_v2_native extension does not support character={character!r}; rebuild v22 native extension."
            ) from exc
        return C.VecStsEnv(
            num_envs,
            ascension=ascension,
            base_seed=base_seed,
            num_threads=num_threads,
            reward_config=reward_config,
        )


def _make_reward_cfg(r: RewardSettings) -> C.RewardConfig:
    rc = C.RewardConfig()
    rc.floor_reward = r.floor_reward
    rc.act1_bonus = r.act1_bonus
    rc.act2_bonus = r.act2_bonus
    rc.act3_bonus = r.act3_bonus
    rc.key_bonus = r.key_bonus
    rc.act4_entry_bonus = r.act4_entry_bonus
    rc.heart_bonus = r.heart_bonus
    rc.enable_act4 = r.enable_act4
    rc.force_last_chance_keys = r.force_last_chance_keys
    if hasattr(rc, "heavenly_punishment"):
        rc.heavenly_punishment = r.heavenly_punishment
    rc.max_episode_steps = r.max_episode_steps
    return rc


def _make_mcts_cfg(s: SearchConfig) -> C.MctsConfig:
    mc = C.MctsConfig()
    mc.c_puct = s.c_puct
    mc.fpu_reduction = s.fpu_reduction
    mc.root_fpu_reduction = s.root_fpu_reduction
    mc.max_forced_chain = s.max_forced_chain
    mc.max_tree_depth = s.max_tree_depth
    mc.vl_batch = s.vl_batch
    mc.vl_penalty = s.vl_penalty
    mc.robust_q_norm = s.robust_q_norm
    mc.root_prior_mix = s.root_prior_mix
    return mc


def _summarize_episodes(eps: list[dict]) -> dict[str, float | int]:
    n = len(eps)
    if n == 0:
        return {
            "count": 0,
            "heart_wins": 0,
            "heart_win_rate": 0.0,
            "act1_clears": 0,
            "act2_clears": 0,
            "act3_clears": 0,
            "act3_clear_rate": 0.0,
            "act4_entries": 0,
            "avg_floor": 0.0,
            "avg_act": 0.0,
            "avg_keys": 0.0,
            "avg_reward": 0.0,
            "avg_steps": 0.0,
            "truncated": 0,
        }
    hw = sum(e["heart_win"] for e in eps)
    a3 = sum(e["act3_clear"] for e in eps)
    a4 = sum(e["act4_entry"] for e in eps)
    tr = sum(e["truncated"] for e in eps)
    return {
        "count": n,
        "heart_wins": hw,
        "heart_win_rate": hw / n,
        "act1_clears": sum(e["end_act"] >= 2 for e in eps),
        "act2_clears": sum(e["end_act"] >= 3 for e in eps),
        "act3_clears": a3,
        "act3_clear_rate": a3 / n,
        "act4_entries": a4,
        "avg_floor": sum(e["end_floor"] for e in eps) / n,
        "avg_act": sum(e["end_act"] for e in eps) / n,
        "avg_keys": sum(e["keys"] for e in eps) / n,
        "avg_reward": sum(e["total_reward"] for e in eps) / n,
        "avg_steps": sum(e["steps"] for e in eps) / n,
        "truncated": tr,
    }


def _publish_inventory(env, folder, name, rank, number, weight):
    directory = folder / "inventories"
    directory.mkdir(exist_ok=True)
    path = directory / f"round-{number}.json"
    tmp = path.with_suffix(".tmp")
    try:
        captured_at = time.time()
        rows = env.inventory_rows()
        extra_notable = env.drain_notable_inventories() if hasattr(env, "drain_notable_inventories") else []
        data = dict(schema_version=1, run_id=name, rank=rank, round=number, ascension=env.ascension,
                    slots=env.num_envs, weight_sha256=weight, captured_at=captured_at, rows=rows)
        tmp.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False), encoding="utf8")
        tmp.replace(path)
        (directory / f"round-{number-3}.json").unlink(missing_ok=True)
        notable = list(extra_notable) + [
            r for r in rows
            if r.get("result") == "won" or (bool(r.get("terminal")) and int(r.get("act", 0)) >= 4)
        ]
        if notable:
            archive = directory / "act4_archive.jsonl"
            seen: set[tuple[str, object]] = set()
            if archive.is_file():
                for line in archive.read_text(encoding="utf8").splitlines():
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    seen.add((str(rec.get("seed", "")), rec.get("finished_at")))
            fresh: list[str] = []
            for r in notable:
                key = (str(r.get("seed", "")), r.get("finished_at"))
                if key in seen:
                    continue
                seen.add(key)
                rec = dict(
                    schema_version=1, run_id=name, rank=rank, round=number,
                    ascension=env.ascension, weight_sha256=weight, captured_at=captured_at, **r,
                )
                fresh.append(json.dumps(rec, separators=(",", ":"), allow_nan=False))
            if fresh:
                with archive.open("a", encoding="utf8") as fh:
                    fh.write("\n".join(fresh) + "\n")
    finally:
        tmp.unlink(missing_ok=True)


def _save_checkpoint(
    run_dir: Path,
    rank: int,
    round_idx: int,
    agent: AgentV2,
    adam: torch.optim.Optimizer,
    muon: torch.optim.Optimizer,
    cfg: TrainConfig,
    rng_rollout: np.random.Generator,
    rng_update: np.random.Generator,
    keep_last: int,
    env_replay: dict[str, Any] | None = None,
) -> Path:
    rdir = run_dir / f"rank{rank}"
    rdir.mkdir(parents=True, exist_ok=True)
    tmp_path = rdir / f"checkpoint-{round_idx}.pt.tmp"
    final_path = rdir / f"checkpoint-{round_idx}.pt"
    payload = {
        "format": "sts2-v2-checkpoint-v1",
        "obs_version": C.OBS_VERSION,
        "round": round_idx,
        "rank": rank,
        "config": asdict(cfg),
        "weight_sha256": weights_sha256(agent),
        "agent": agent.state_dict(),
        "adam": adam.state_dict(),
        "muon": muon.state_dict(),
        "rng_rollout": rng_rollout.bit_generator.state,
        "rng_update": rng_update.bit_generator.state,
    }
    if env_replay is not None:
        payload["env_replay"] = env_replay
    torch.save(payload, tmp_path)
    tmp_path.replace(final_path)

    # Prune old checkpoints beyond keep_last (never touch pinned checkpoints)
    if keep_last > 0:
        ckpts = sorted(
            rdir.glob("checkpoint-*.pt"),
            key=lambda p: int(p.stem.split("-")[1]),
        )
        for old in ckpts[:-keep_last]:
            try:
                old.unlink()
            except OSError:
                pass
    return final_path


def _load_adam_state_preserving_existing(
    adam: torch.optim.AdamW,
    old_sd: dict[str, Any],
    device: torch.device,
) -> int:
    """Copy AdamW momentum/variance buffers for all pre-existing params when new trailing
    FloatHighwayAdapter params are appended to each param group (strict shape check!).
    """
    old_groups = old_sd.get("param_groups", [])
    old_state = old_sd.get("state", {})
    if len(old_groups) != len(adam.param_groups):
        raise RuntimeError(f"AdamW group count mismatch: {len(old_groups)} vs {len(adam.param_groups)}")
    copied = 0
    for new_g, old_g in zip(adam.param_groups, old_groups):
        old_ids = old_g["params"]
        new_params = new_g["params"]
        if len(old_ids) > len(new_params):
            raise RuntimeError(f"AdamW group shrank: old={len(old_ids)} > new={len(new_params)}")
        for new_p, old_idx in zip(new_params[: len(old_ids)], old_ids):
            st = old_state.get(old_idx)
            if not st:
                continue
            exp_avg = st.get("exp_avg")
            if exp_avg is None or tuple(exp_avg.shape) != tuple(new_p.shape):
                raise RuntimeError(
                    f"AdamW param shape mismatch at idx={old_idx}: "
                    f"old={None if exp_avg is None else tuple(exp_avg.shape)} vs new={tuple(new_p.shape)}"
                )
            adam.state[new_p] = {
                k: (v.to(device=device) if torch.is_tensor(v) else v)
                for k, v in st.items()
            }
            copied += 1
    return copied


def _find_latest_checkpoint(run_dir: Path, rank: int) -> Path | None:
    rdir = run_dir / f"rank{rank}"
    if not rdir.exists():
        return None
    ckpts = sorted(
        rdir.glob("checkpoint-*.pt"),
        key=lambda p: int(p.stem.split("-")[1]),
    )
    return ckpts[-1] if ckpts else None


def _sync_initial_weights(agent: AgentV2, exchange) -> None:
    """Broadcast identical rank-0 initialization across all cluster ranks via ring average."""
    if exchange.world_size <= 1:
        return
    # Multiply rank 0 weights by world_size and zero others so ring.average gives exact rank 0 weights!
    with torch.no_grad():
        params = list(agent.parameters())
        vec = torch.cat([p.detach().reshape(-1) for p in params])
        if exchange.rank == 0:
            vec = vec * float(exchange.world_size)
        else:
            vec = torch.zeros_like(vec)
        avg, _ = exchange.ring.average(vec.cpu().contiguous())
        avg = avg.to(device=vec.device, dtype=vec.dtype)
        off = 0
        for p in params:
            sz = p.numel()
            p.copy_(avg[off : off + sz].reshape_as(p))
            off += sz


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Ironclad A20+Heart AI (sts2.v2)")
    p.add_argument("output", type=Path, help="Output root directory")
    p.add_argument("--run-id", required=True, help="Unique run identifier")
    p.add_argument("--cluster", type=Path, default=None, help="SSH ring cluster.json for multi-GPU")
    p.add_argument("--rounds", type=int, default=100, help="Number of training rounds to execute")
    p.add_argument("--resume", type=Path, default=None, help="Checkpoint file to load weights/opt from")
    p.add_argument("--weights-only", action="store_true", help="Load only model weights from --resume")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    # Environment & rollout
    p.add_argument("--character", choices=["ironclad", "silent", "defect", "watcher"], default="ironclad")
    p.add_argument("--ascension", type=int, default=20)
    p.add_argument("--num-envs", type=int, default=128)
    p.add_argument("--horizon", type=int, default=512)
    p.add_argument("--num-threads", type=int, default=16)
    p.add_argument("--seed", type=int, default=20261201)
    p.add_argument("--no-act4", action="store_true", help="Disable Act 4 (Act 3 win only)")
    p.add_argument("--no-force-keys", action="store_true", help="Disable Act 3 last-chance key forcing")
    p.add_argument("--heavenly-punishment", action="store_true",
                   help="Enable heavenly-punishment-v1 anti-stall rule in training (20 unblockable HP loss at turn>=20 or >100 cards/turn)")
    p.add_argument("--key-bonus", type=float, default=0.02)
    p.add_argument("--act4-entry-bonus", type=float, default=0.0)

    # Model sizing
    p.add_argument("--d-model", type=int, default=384)
    p.add_argument("--n-layers", type=int, default=6)
    p.add_argument("--n-heads", type=int, default=6)
    p.add_argument("--ffn-dim", type=int, default=1024)
    p.add_argument("--student-d", type=int, default=128)
    p.add_argument("--student-layers", type=int, default=2)
    p.add_argument("--student-heads", type=int, default=4)
    p.add_argument("--student-ffn", type=int, default=256)
    p.add_argument("--no-map-dag", action="store_true")
    p.add_argument("--use-flt-adapters", action="store_true")
    p.add_argument("--flt-adapter-scope", choices=["all", "deck", "upper_deck"], default="all")
    p.add_argument("--upper-slot-invariant", action="store_true")
    p.add_argument("--bind-map-action-dag", action="store_true")
    p.add_argument("--bind-card-select-task", action="store_true")
    p.add_argument("--clean-arch-init", action="store_true")
    p.add_argument("--student-nonlinear-entity-heads", action="store_true")

    # Search
    p.add_argument("--search-start-round", type=int, default=15)
    p.add_argument("--adaptive-start-round", type=int, default=80)
    p.add_argument("--normal-worlds", type=int, default=4)
    p.add_argument("--normal-sims", type=int, default=16)
    p.add_argument("--elite-worlds", type=int, default=4)
    p.add_argument("--elite-sims", type=int, default=24)
    p.add_argument("--boss-worlds", type=int, default=8)
    p.add_argument("--boss-sims", type=int, default=20)
    p.add_argument("--vl-batch", type=int, default=4)
    p.add_argument("--vl-penalty", type=float, default=0.15)
    p.add_argument("--robust-q-norm", action="store_true")
    p.add_argument("--root-prior-mix", type=float, default=0.0)
    p.add_argument("--use-teacher-exit", action="store_true")
    p.add_argument("--no-search-prob", type=float, default=0.20)
    p.add_argument("--quick-search-prob", type=float, default=0.20)
    p.add_argument("--adaptive-compute-cost", type=float, default=8e-6)
    p.add_argument("--deterministic-rollout-budget", action="store_true")
    p.add_argument("--adaptive-t1", type=float, default=0.35)
    p.add_argument("--adaptive-t2", type=float, default=0.43)
    p.add_argument("--true-tier-voi-probe", action="store_true")
    p.add_argument("--mcts-overlap", action="store_true")
    p.add_argument("--allow-env-reset", action="store_true", help="Allow resetting in-flight envs when resuming without matching env_replay")
    p.add_argument("--upper-lookahead-prob", type=float, default=0.0)
    p.add_argument("--upper-lookahead-mode", choices=["mirror", "boltzmann"], default="mirror")
    p.add_argument("--upper-lookahead-tau", type=float, default=0.003)
    p.add_argument("--upper-lookahead-clip", type=float, default=2.0)
    p.add_argument("--upper-lookahead-distill-weight", type=float, default=0.25)

    # PPO & optimization
    p.add_argument("--global-batch", type=int, default=32768)
    p.add_argument("--microbatch", type=int, default=512)
    p.add_argument("--ppo-epochs", type=int, default=1)
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--muon-lr", type=float, default=1.0e-3)
    p.add_argument("--warmup-rounds", type=int, default=4)
    p.add_argument("--decay-rounds", type=int, default=400)
    p.add_argument("--entropy-start", type=float, default=0.012)
    p.add_argument("--entropy-end", type=float, default=0.002)
    p.add_argument("--log-floor-eps", type=float, default=0.02)
    p.add_argument("--log-floor-weight", type=float, default=0.002)
    p.add_argument("--value-weight", type=float, default=1.0)
    p.add_argument("--upper-policy-weight", type=float, default=1.5)
    p.add_argument("--prior-distill-weight", type=float, default=0.25)
    p.add_argument("--student-value-teacher-mix", type=float, default=0.5)
    p.add_argument("--student-value-mean-weight", type=float, default=0.0)
    p.add_argument("--student-exit-independent-norm", action="store_true")
    p.add_argument("--student-exit-value-weight", type=float, default=0.5)
    p.add_argument("--combat-lambda", type=float, default=0.95)
    p.add_argument("--outer-lambda", type=float, default=0.95)
    p.add_argument("--outer-value-lambda", type=float, default=None)
    p.add_argument("--skip-trivial-upper-lambda", action="store_true")
    p.add_argument("--no-bf16", action="store_true")
    p.add_argument("--compile-rollout", "--compile-student", dest="compile_student", action="store_true",
                   help="Compile SearchNetV2 & TeacherV2 inference paths for faster rollout (zero state_dict change)")
    p.add_argument("--compile-train", action="store_true",
                   help="Compile MapDAGEncoderV2 & TeacherV2/SearchNetV2 training block loops (zero state_dict change)")
    p.add_argument("--group-by-prefix", action="store_true",
                   help="Assign intact combat rooms (by prefix_ref) randomly across PPO optimizer groups (~4-6x fewer encode_prefix calls)")
    p.add_argument("--keep-last", type=int, default=4)
    p.add_argument("--milestone-every", type=int, default=50)
    p.add_argument("--probe-every", type=int, default=5)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    run_dir = args.output / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    exchange = Cluster(args.cluster, args.run_id) if args.cluster else LocalExchange()
    rank = exchange.rank
    world = exchange.world_size

    cfg = TrainConfig(
        character=args.character,
        ascension=args.ascension,
        num_envs=args.num_envs,
        horizon=args.horizon,
        num_threads=args.num_threads,
        base_seed=args.seed,
        combat_lambda=args.combat_lambda,
        outer_lambda=args.outer_lambda,
        outer_value_lambda=args.outer_value_lambda,
        skip_trivial_upper_lambda=args.skip_trivial_upper_lambda,
        ppo_epochs=args.ppo_epochs,
        global_batch_size=args.global_batch,
        microbatch_size=args.microbatch,
        value_weight=args.value_weight,
        upper_policy_weight=args.upper_policy_weight,
        upper_lookahead_distill_weight=args.upper_lookahead_distill_weight,
        prior_distill_weight=args.prior_distill_weight,
        student_value_teacher_mix=args.student_value_teacher_mix,
        student_value_mean_weight=args.student_value_mean_weight,
        student_exit_independent_norm=args.student_exit_independent_norm,
        student_exit_value_weight=args.student_exit_value_weight,
        entropy_start=args.entropy_start,
        entropy_end=args.entropy_end,
        log_floor_eps=args.log_floor_eps,
        log_floor_weight=args.log_floor_weight,
        lr=args.lr,
        muon_lr=args.muon_lr,
        warmup_rounds=args.warmup_rounds,
        decay_rounds=args.decay_rounds,
        use_bf16=not args.no_bf16,
        compile_student=args.compile_student,
        compile_train=args.compile_train,
        group_by_prefix=args.group_by_prefix,
        keep_last=args.keep_last,
        milestone_every=args.milestone_every,
        probe_every_rounds=args.probe_every,
        model=ModelConfig(
            d_model=args.d_model,
            n_layers=args.n_layers,
            n_heads=args.n_heads,
            ffn_dim=args.ffn_dim,
            use_map_dag=not args.no_map_dag,
            use_flt_adapters=args.use_flt_adapters,
            flt_adapter_scope=args.flt_adapter_scope,
            upper_slot_invariant=args.upper_slot_invariant,
            bind_map_action_dag=args.bind_map_action_dag,
            bind_card_select_task=args.bind_card_select_task,
            clean_arch_init=args.clean_arch_init,
            student_nonlinear_entity_heads=args.student_nonlinear_entity_heads,
            student_d=args.student_d,
            student_layers=args.student_layers,
            student_heads=args.student_heads,
            student_ffn=args.student_ffn,
            player_flt_dim=C.PLAYER_FLT_DIM,
            select_task_vocab=C.SELECT_TASK_VOCAB,
        ),
        search=SearchConfig(
            search_start_round=args.search_start_round,
            adaptive_start_round=args.adaptive_start_round,
            normal_worlds=args.normal_worlds,
            normal_sims=args.normal_sims,
            elite_worlds=args.elite_worlds,
            elite_sims=args.elite_sims,
            boss_worlds=args.boss_worlds,
            boss_sims=args.boss_sims,
            vl_batch=args.vl_batch,
            vl_penalty=args.vl_penalty,
            robust_q_norm=args.robust_q_norm,
            root_prior_mix=args.root_prior_mix,
            use_teacher_exit_value=args.use_teacher_exit,
            no_search_prob=args.no_search_prob,
            quick_search_prob=args.quick_search_prob,
            adaptive_compute_cost=args.adaptive_compute_cost,
            deterministic_rollout_budget=args.deterministic_rollout_budget,
            adaptive_t1=args.adaptive_t1,
            adaptive_t2=args.adaptive_t2,
            true_tier_voi_probe=args.true_tier_voi_probe,
            mcts_overlap=args.mcts_overlap,
            upper_lookahead_prob=args.upper_lookahead_prob,
            upper_lookahead_mode=args.upper_lookahead_mode,
            upper_lookahead_tau=args.upper_lookahead_tau,
            upper_lookahead_clip=args.upper_lookahead_clip,
        ),
        reward=RewardSettings(
            key_bonus=args.key_bonus,
            act4_entry_bonus=args.act4_entry_bonus,
            enable_act4=not args.no_act4,
            force_last_chance_keys=not args.no_force_keys,
            heavenly_punishment=args.heavenly_punishment,
        ),
    )

    try:
        torch.manual_seed(cfg.base_seed)
        ckpt_path = args.resume or _find_latest_checkpoint(run_dir, rank)
        ckpt: dict[str, Any] | None = None
        if ckpt_path is not None and ckpt_path.exists():
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            sd_ckpt = ckpt.get("agent", {})
            if "teacher.select_task_emb.weight" in sd_ckpt:
                cfg.model.select_task_vocab = int(sd_ckpt["teacher.select_task_emb.weight"].shape[0])
            if "teacher.player_proj.flt_proj.weight" in sd_ckpt:
                cfg.model.player_flt_dim = int(sd_ckpt["teacher.player_proj.flt_proj.weight"].shape[1]) - 3
            elif "teacher.player_proj.weight" in sd_ckpt:
                cfg.model.player_flt_dim = int(sd_ckpt["teacher.player_proj.weight"].shape[1]) - 35
            ckpt_has_nonlinear = bool(
                ckpt.get("config", {}).get("model", {}).get("student_nonlinear_entity_heads", False)
            ) or any(
                k.startswith(("student.rcounter_act.", "student.pile_entry_act.", "student.pot_act_mlp."))
                for k in sd_ckpt
            )
            if ckpt_has_nonlinear:
                cfg.model.student_nonlinear_entity_heads = True
            elif cfg.model.student_nonlinear_entity_heads:
                raise ValueError(
                    "Checkpoint was trained with student_nonlinear_entity_heads=False; "
                    "cannot hot-attach --student-nonlinear-entity-heads on resume."
                )

        agent = AgentV2(cfg.model).to(device)
        adam, muon = build_optimizers(agent, cfg)

        rng_rollout = np.random.default_rng(cfg.base_seed + rank * 104729 + 17)
        rng_update = np.random.default_rng(cfg.base_seed + rank * 104729 + 99)
        start_round = 0
        loaded_env_replay: dict[str, Any] | None = None

        if ckpt is not None:
            incompat = agent.load_state_dict(ckpt["agent"], strict=False)
            if incompat.unexpected_keys:
                raise RuntimeError(f"Unexpected checkpoint keys: {incompat.unexpected_keys}")
            added_adapters = bool(incompat.missing_keys)
            if added_adapters and not all(("_flt_adapter" in k or "map_act_" in k or "card_sel_task_" in k) for k in incompat.missing_keys):
                raise RuntimeError(f"Missing non-adapter checkpoint keys: {incompat.missing_keys}")
            if not args.weights_only:
                if added_adapters:
                    # Muon params are strictly unchanged; copy 100% of existing AdamW states too!
                    muon.load_state_dict(ckpt["muon"])
                    n_adam_kept = _load_adam_state_preserving_existing(adam, ckpt["adam"], device)
                    print(
                        f"[rank{rank}] warm-attached {len(incompat.missing_keys)} zero-init FloatHighwayAdapter tensors "
                        f"(preserved 100% Muon + {n_adam_kept} existing AdamW states!)",
                        flush=True,
                    )
                else:
                    adam.load_state_dict(ckpt["adam"])
                    muon.load_state_dict(ckpt["muon"])
                if "rng_rollout" in ckpt:
                    rng_rollout.bit_generator.state = ckpt["rng_rollout"]
                if "rng_update" in ckpt:
                    rng_update.bit_generator.state = ckpt["rng_update"]
                if "env_replay" in ckpt:
                    loaded_env_replay = ckpt["env_replay"]
                start_round = int(ckpt["round"])
            print(f"[rank{rank}] loaded {ckpt_path} (start_round={start_round}, weights_only={args.weights_only}, added_adapters={added_adapters})", flush=True)
        else:
            _sync_initial_weights(agent, exchange)

        t_params = sum(p.numel() for p in agent.teacher.parameters())
        s_params = sum(p.numel() for p in agent.student.parameters())
        print(
            f"[rank{rank}/{world}] run={args.run_id} char={cfg.character} A{cfg.ascension} act4={cfg.reward.enable_act4} "
            f"hp_rule={cfg.reward.heavenly_punishment} obs_v={C.OBS_VERSION}(pf={cfg.model.player_flt_dim}) "
            f"teacher={t_params/1e6:.2f}M student={s_params/1e6:.2f}M wsha={weights_sha256(agent)[:12]} "
            f"grad_codec={getattr(exchange, 'grad_codec', 'local')}",
            flush=True,
        )

        if cfg.compile_student and device.type == "cuda":
            agent.student.enable_compiled_inference()
            agent.teacher.enable_compiled_inference()
            print(f"[rank{rank}] enabled zero-recompile torch.compile(dynamic=True) on SearchNetV2 & TeacherV2 inference", flush=True)
        if cfg.compile_train and device.type == "cuda":
            agent.teacher.enable_compiled_training()
            agent.student.enable_compiled_training()
            print(f"[rank{rank}] enabled modular torch.compile(dynamic=True) on MapDAG + TeacherV2/SearchNetV2 training blocks", flush=True)

        env = _make_vec_env(
            cfg.num_envs,
            ascension=cfg.ascension,
            base_seed=cfg.base_seed + rank * 1000000007 + start_round * 131071,
            num_threads=cfg.num_threads,
            reward_config=_make_reward_cfg(cfg.reward),
            character=cfg.character,
        )
        if ckpt is not None and not args.weights_only:
            can_restore = (
                loaded_env_replay is not None
                and hasattr(env, "load_replay_state")
                and int(loaded_env_replay.get("num_envs", -1)) == cfg.num_envs
                and int(loaded_env_replay.get("ascension", -1)) == cfg.ascension
            )
            if can_restore:
                env.load_replay_state(loaded_env_replay)
                mean_hist = float(len(loaded_env_replay["action_history"])) / max(1, cfg.num_envs)
                print(
                    f"[rank{rank}] restored {cfg.num_envs} in-flight env states from checkpoint (mean_actions={mean_hist:.1f})",
                    flush=True,
                )
            elif not args.allow_env_reset:
                got_n = None if loaded_env_replay is None else loaded_env_replay.get("num_envs")
                got_a = None if loaded_env_replay is None else loaded_env_replay.get("ascension")
                raise RuntimeError(
                    f"Refusing silent env reset on resume (ckpt={ckpt_path}): "
                    f"has_replay={loaded_env_replay is not None}, has_loader={hasattr(env, 'load_replay_state')}, "
                    f"replay=(num_envs={got_n}, ascension={got_a}) vs cfg=(num_envs={cfg.num_envs}, ascension={cfg.ascension}). "
                    f"Pass --allow-env-reset or --weights-only to override intentionally."
                )
        inventories = (run_dir / "monitor-inventories.enabled").is_file()
        if inventories and not hasattr(env, "enable_inventory"):
            logging.error("Inventory capture requires the matching sts_v2_native release")
            inventories = False
        if inventories:
            env.enable_inventory()
        mcts = C.BatchedMctsEngine(_make_mcts_cfg(cfg.search))
        prefix_bank = RoomPrefixBank(cfg.num_envs, device)
        scratch_env = None
        cs_env = None
        if cfg.search.upper_lookahead_prob > 0.0:
            sc_cap = max(32, int(cfg.search.upper_lookahead_scratch))
            scratch_env = _make_vec_env(
                sc_cap,
                ascension=cfg.ascension,
                base_seed=cfg.base_seed + 900001 + rank * 7919,
                num_threads=min(16, cfg.num_threads),
                reward_config=_make_reward_cfg(cfg.reward),
                character=cfg.character,
            )
            cs_env = _make_vec_env(
                sc_cap,
                ascension=cfg.ascension,
                base_seed=cfg.base_seed + 950001 + rank * 7919,
                num_threads=min(16, cfg.num_threads),
                reward_config=_make_reward_cfg(cfg.reward),
                character=cfg.character,
            )

        rdir = run_dir / f"rank{rank}"
        rdir.mkdir(parents=True, exist_ok=True)

        for step_r in range(1, args.rounds + 1):
            round_idx = start_round + step_r
            t_wall0 = time.perf_counter()

            batch = collect_rollout(
                env, mcts, agent, prefix_bank, cfg, round_idx, rng_rollout, device,
                scratch_env=scratch_env, cs_env=cs_env,
                mcts_overlap=cfg.search.mcts_overlap,
            )
            prefix_bank.release_gpu_cache()
            upd = update_agent(agent, adam, muon, batch, cfg, round_idx, exchange, rng_update, device)

            wsha = weights_sha256(agent)
            if device.type == "cuda":
                peak_vram_gb = float(torch.cuda.max_memory_allocated(device) / 1e9)
                torch.cuda.reset_peak_memory_stats(device)
            else:
                peak_vram_gb = 0.0

            probes = {}
            if rank == 0 and cfg.probe_every_rounds > 0 and (round_idx % cfg.probe_every_rounds == 0 or step_r == 1):
                probes = run_resource_value_probes(agent, device, use_bf16=cfg.use_bf16, n_seeds=32, character=cfg.character)

            env_replay = env.get_replay_state() if hasattr(env, "get_replay_state") else None
            _save_checkpoint(
                run_dir, rank, round_idx, agent, adam, muon, cfg,
                rng_rollout, rng_update, cfg.keep_last, env_replay=env_replay,
            )
            if rank == 0 and cfg.milestone_every > 0 and (round_idx % cfg.milestone_every == 0):
                mpath = rdir / f"milestone-{round_idx}.pt"
                mtmp = rdir / f"milestone-{round_idx}.pt.tmp"
                torch.save(
                    {
                        "format": "sts2-v2-checkpoint-v1",
                        "obs_version": C.OBS_VERSION,
                        "round": round_idx,
                        "rank": rank,
                        "config": asdict(cfg),
                        "weight_sha256": wsha,
                        "agent": agent.state_dict(),
                    },
                    mtmp,
                )
                mtmp.replace(mpath)

            anchors = int(np.count_nonzero(batch.phases == C.PHASE_EXIT_ANCHOR))
            batch.stats.update(game_actions=int(batch.phases.size) - anchors, exit_anchors=anchors)
            ep_sum = _summarize_episodes(batch.completed_episodes)
            wall_sec = time.perf_counter() - t_wall0
            global_steps_per_sec = float(cfg.num_envs * cfg.horizon * world) / max(1e-6, wall_sec)

            # Aggregate cluster-level episode metrics cleanly via exchange.scalars
            agg = exchange.scalars({
                "ep_count": float(ep_sum["count"]),
                "heart_wins": float(ep_sum["heart_wins"]),
                "act3_clears": float(ep_sum["act3_clears"]),
                "act4_entries": float(ep_sum["act4_entries"]),
                "floor_sum": float(ep_sum["avg_floor"] * ep_sum["count"]),
                "keys_sum": float(ep_sum["avg_keys"] * ep_sum["count"]),
                "rew_sum": float(ep_sum["avg_reward"] * ep_sum["count"]),
                "camp_both_opp": float(batch.behavior_counters["camp_both_opp"]),
                "camp_both_smith": float(batch.behavior_counters["camp_both_smith"]),
                "camp_fullhp_opp": float(batch.behavior_counters["camp_fullhp_opp"]),
                "camp_fullhp_smith": float(batch.behavior_counters["camp_fullhp_smith"]),
                "gold_opp": float(batch.behavior_counters["gold_opp"]),
                "gold_taken": float(batch.behavior_counters["gold_taken"]),
                "relic_opp": float(batch.behavior_counters["relic_opp"]),
                "relic_taken": float(batch.behavior_counters["relic_taken"]),
                "potion_opp": float(batch.behavior_counters["potion_opp"]),
                "potion_taken": float(batch.behavior_counters["potion_taken"]),
                "card_opp": float(batch.behavior_counters["card_opp"]),
                "card_skipped": float(batch.behavior_counters["card_skipped"]),
            })
            # exchange.scalars returns mean across ranks -> multiply by world for sums
            tot_ep = max(1.0, agg["ep_count"] * world)
            g_hw = agg["heart_wins"] * world
            g_a3 = agg["act3_clears"] * world
            g_a4 = agg["act4_entries"] * world
            g_fl = (agg["floor_sum"] * world) / tot_ep
            g_ky = (agg["keys_sum"] * world) / tot_ep
            g_rw = (agg["rew_sum"] * world) / tot_ep

            report = {
                "run_id": args.run_id,
                "round": round_idx,
                "rank": rank,
                "world": world,
                "ascension": cfg.ascension,
                "reward_settings": asdict(cfg.reward),
                "obs_version": C.OBS_VERSION,
                "weight_sha256": wsha,
                "wall_sec": wall_sec,
                "global_steps_per_sec": global_steps_per_sec,
                "peak_vram_gb": peak_vram_gb,
                "rollout": batch.stats,
                "train": upd,
                "episodes_local": ep_sum,
                "episodes_global": {
                    "count": int(round(agg["ep_count"] * world)),
                    "heart_wins": int(round(g_hw)),
                    "heart_win_rate": g_hw / tot_ep,
                    "act3_clears": int(round(g_a3)),
                    "act3_clear_rate": g_a3 / tot_ep,
                    "act4_entries": int(round(g_a4)),
                    "avg_floor": g_fl,
                    "avg_keys": g_ky,
                    "avg_reward": g_rw,
                },
                "behavior_local": batch.behavior_counters,
                "behavior_global_rates": {
                    "camp_smith_rate": agg["camp_both_smith"] / max(1e-6, agg["camp_both_opp"]),
                    "camp_fullhp_smith_rate": agg["camp_fullhp_smith"] / max(1e-6, agg["camp_fullhp_opp"]),
                    "gold_rate": agg["gold_taken"] / max(1e-6, agg["gold_opp"]),
                    "relic_rate": agg["relic_taken"] / max(1e-6, agg["relic_opp"]),
                    "potion_rate": agg["potion_taken"] / max(1e-6, agg["potion_opp"]),
                    "card_skip_rate": agg["card_skipped"] / max(1e-6, agg["card_opp"]),
                },
                "probes": probes,
            }
            (rdir / f"round-{round_idx}.json").write_text(json.dumps(report, indent=2))
            if inventories:
                try:
                    _publish_inventory(env, rdir, args.run_id, rank, round_idx, wsha)
                except OSError:
                    logging.exception("Could not publish the training inventories for round %s", round_idx)

            if rank == 0:
                br = report["behavior_global_rates"]
                print(
                    f"[R{round_idx:04d}] wall={wall_sec:.1f}s (col={batch.stats['rollout_sec']:.1f}s "
                    f"mcts={batch.stats['mcts_sec']:.1f}s upd={upd['update_sec']:.1f}s) "
                    f"sps={global_steps_per_sec:.0f} | "
                    f"ep={int(round(agg['ep_count']*world))} heart={int(round(g_hw))} ({g_hw/tot_ep*100:.2f}%) "
                    f"act3={int(round(g_a3))} ({g_a3/tot_ep*100:.2f}%) fl={g_fl:.1f} ky={g_ky:.2f} rew={g_rw:.3f} | "
                    f"ev={upd['ev_all']:.3f}/{upd['ev_exit']:.3f} vb={upd['val_bias']:+.3f} "
                    f"stu_v={upd['student_value_mae_vs_teacher']:.4f}/{upd['student_exit_vmae_vs_teacher']:.4f} | "
                    f"smith={br['camp_smith_rate']*100:.1f}% fullhp_smith={br['camp_fullhp_smith_rate']*100:.1f}% "
                    f"gold={br['gold_rate']*100:.1f}% pot={br['potion_rate']*100:.1f}% | sha={wsha[:8]}",
                    flush=True,
                )
    finally:
        exchange.close()


if __name__ == "__main__":
    main()
