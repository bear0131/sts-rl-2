#!/usr/bin/env python3
"""Read-only, CPU-only Stage 2 resume gate. Exit 0=pass, 1=blocked, 2=input error."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from copy import deepcopy
from pathlib import Path

from .resume_contract import Trainer

MISSING = {"absent": True}
STAGES = ("act1_scale", "act2_scale", "act3_scale")
EMAS = ("a2_ema", "a3_ema", "hw_ema")
OPTS = ("opt_adam", "opt_muon", "opt_critic_adam", "opt_critic_muon")
FAMILIES = {"adam", "muon", "critic_adam", "critic_muon", "entropy", "log_floor", "reward"}
ENV = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "PYTORCH_CUDA_ALLOC_CONF",
       "PYTHONPATH", "LD_PRELOAD")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(path):
    return json.loads(Path(path).read_text())


def finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def close(a, b):
    return math.isclose(a, b, rel_tol=1e-8, abs_tol=1e-12)


def equal(a, b):
    return json.dumps(a, sort_keys=True, allow_nan=False) == json.dumps(b, sort_keys=True, allow_nan=False)


def history_row(path, r):
    if Path(path).suffix == ".jsonl":
        with Path(path).open() as f:
            rows = [v for line in f if line.strip() and (v := json.loads(line)).get("round") == r]
    else:
        rows = [v for v in read(path)["rounds"] if v["round"] == r]
    require(len(rows) == 1, f"Expected one actual rounds row at R{r}, found {len(rows)}")
    return rows[0]


def resolved_parent(doc, trainer, r):
    require(doc["first_round"] <= r <= doc["last_round"], "Parent config does not cover checkpoint round")
    if "source_sha256" in doc:
        require(doc["source_sha256"] == trainer.sha256, "Parent source digest mismatch")
    require(("argv" in doc) != ("args" in doc), "Supply either parent argv or full resolved args")
    if "argv" in doc:
        args = trainer.parse(doc["argv"])
        if "args_resolved_at_check" in doc:
            require(equal(args, doc["args_resolved_at_check"]), "Archived CLI no longer resolves to recorded args")
        return args
    args = doc["args"]
    defaults = trainer.parse(["--out-dir", "."])
    require(set(args) == set(defaults), f"Parent args schema mismatch: {sorted(set(defaults) ^ set(args))}")
    tokens = []
    for action in trainer.parser._actions:
        if action.dest == "help":
            continue
        value = args[action.dest]
        if isinstance(action, argparse._StoreTrueAction):
            if value is True:
                tokens.append(action.option_strings[0])
        elif value is not None:
            tokens.append(f"{action.option_strings[0]}={value}")
    require(equal(trainer.parse(tokens), args), "Malformed full parent args (types, choices, or null)")
    return args


def compact(ck, *, require_env_replay: bool = True):
    require(isinstance(ck.get("teacher"), dict) and len(ck["teacher"]) > 0, "Missing or empty teacher state_dict")
    if ck.get("critic") is not None:
        require(isinstance(ck["critic"], dict) and len(ck["critic"]) > 0, "Malformed critic state_dict")
    if require_env_replay:
        require(ck.get("env_replay") is not None, "Missing env_replay payload (pass --allow-env-reset only if intended)")
    result = {k: ck[k] for k in ("round", "world_size", "reward_annealer", "mcfg", "critic_mcfg", "obs_version")}
    result["critic_present"] = ck["critic"] is not None
    result["adv_norm_version"] = str(ck.get("adv_norm_version") or "l2_batch_v0")
    result["critic_target_version"] = str(ck.get("critic_target_version") or "scalar_gae_v0")
    ema = ck.get("adv_scale_ema")
    result["adv_scale_ema_valid"] = (
        isinstance(ema, dict)
        and finite(ema.get("decay")) and 0.0 <= float(ema["decay"]) < 1.0
        and finite(ema.get("eps")) and float(ema["eps"]) > 0.0
        and isinstance(ema.get("raw"), dict)
        and isinstance(ema.get("steps"), dict)
        and set(ema["raw"].keys()) == set(ema["steps"].keys())
        and all(
            type(k) is str and k in ("upper", "combat")
            and finite(ema["raw"][k]) and float(ema["raw"][k]) > 0.0
            and type(ema["steps"][k]) is int and ema["steps"][k] > 0
            for k in ema["raw"]
        )
        and (
            ema.get("pending_migration") is None
            or (
                isinstance(ema.get("pending_migration"), list)
                and all(type(k) is str and k in ("upper", "combat") and k in ema["raw"] for k in ema["pending_migration"])
            )
        )
    )
    for name in OPTS:
        opt = ck[name]
        result[name] = None if opt is None else [
            {k: g[k] for k in ("lr", "lr_mult", "weight_decay") if k in g} for g in opt["param_groups"]]
    return result


def resolve_round(root, requested, world):
    if requested > 0:
        return requested
    manifest = root / "latest_committed.json"
    if manifest.is_file():
        man = read(manifest)
        require(man["world_size"] == world, "Manifest world size mismatch")
        return man["round"]
    require(world == 1, "Missing multi-rank commit manifest")
    candidates = (int(p.stem.split("_r")[-1]) for p in (root / "rank0").glob("stage2_r*.pt"))
    latest = max(candidates, default=0)
    require(latest > 0, "No resumable rank0 checkpoint")
    return latest


def checkpoints(args, world, metadata, trusted_pickle=False):
    root = Path(args["resume_dir"])
    require(args["resume_dir"] and not args["init_from_ckpt"] and not args["eval_only_ckpt"],
            "Expected a training resume command with --resume-dir")
    r = args["resume_round"]
    if metadata:
        doc = read(metadata)
        require(doc["resume_dir"] == args["resume_dir"], "Metadata belongs to a different resume directory")
        require(r > 0, "Offline metadata requires a pinned --resume-round")
        shards = doc["ranks"]
        evidence = doc["evidence"]
        require(evidence in ("synthetic", "exported"), "Label metadata as synthetic or exported")
    else:
        import torch
        r = resolve_round(root, r, world)
        shards = {}
        for rank in range(world):
            file = root / f"rank{rank}" / f"stage2_r{r:03d}.pt"
            # A legacy pickle requires an explicit opt-in for a trusted local artifact.
            ck = torch.load(file, map_location="cpu", weights_only=not trusted_pickle, mmap=True)
            shards[str(rank)] = compact(ck, require_env_replay=not args.get("allow_env_reset", False))
            del ck
        evidence = "rank checkpoints"
    require(world >= 1 and set(shards) == {str(i) for i in range(world)}, "Missing or extra checkpoint ranks")
    ck = shards["0"]
    require(type(r) is int and r > 0 and ck["round"] == r and ck["world_size"] == world,
            "Checkpoint round/world size mismatch")
    require(type(ck["obs_version"]) is int, "Missing checkpoint obs_version")
    for rank, shard in shards.items():
        require(equal(shard, ck), f"rank{rank} schedule/config metadata differs from rank0")
    return ck, evidence


def group_layout(ck, old, new):
    critic = ck["critic_present"]
    require(isinstance(critic, bool) and bool(ck["critic_mcfg"]) == critic and bool(ck["mcfg"]),
            "Missing checkpoint model configuration")
    for args in (old, new):
        require(not args["allow_opt_reset"], "Optimizer reset makes restored groups indeterminate")
        for k in OPTS:
            active = ("critic" not in k or critic) and ("muon" not in k or not args["no_muon"])
            groups = ck[k]
            if not active:
                require(groups is None, f"Unexpected saved optimizer {k}")
                continue
            require(isinstance(groups, list) and groups, f"Missing groups: {k}")
            for g in groups:
                require(all(finite(g[field]) and g[field] >= 0 for field in ("lr", "weight_decay")),
                        f"Invalid {k} group LR/WD")
            if k.endswith("adam"):
                mult = args["value_lr_mult"] if not critic else 1.
                split = abs(mult - 1.) > 1e-6 and k == "opt_adam"
                require(len(groups) == (4 if split else 2), f"Unrecognized AdamW layout for {k}")
            else:
                require(len(groups) == 3, f"Unrecognized Muon layout for {k}")


def round_values(trainer, args, ck, r):
    v = trainer.values(args, r)
    result = {"entropy": [v["cur_ent"], v["cur_combat_ent"]], "log_floor": [v["cur_log_floor"]]}
    for k in OPTS:
        groups = ck[k] or []
        base = v["cur_lr_m"] if "muon" in k else v["cur_lr_t"]
        if "critic" in k:
            base = v["lr_scale"] * args["muon_lr_critic" if "muon" in k else "lr_critic"]
        result[k[4:]] = [base * (args["value_lr_mult"] if k == "opt_adam" and i >= 2 else 1.)
                         for i in range(len(groups))]
    return result


def scales(ann):
    return [*ann.scales_tuple(), ann.floor_scale, ann.key_scale]


def saved_boundary(parent, old, ck, row, problems):
    r, state = ck["round"], ck["reward_annealer"]
    required = [*STAGES, *EMAS]
    if parent.smooth:
        required.extend("target_" + k for k in STAGES)
    for k in required:
        value = state[k]
        require((k in EMAS and value is None) or (finite(value) and 0 <= value <= 1), f"Invalid saved {k}")
    for k in ("a2_start", "a2_full", "a3_start", "a3_full", "hw_start", "hw_full", "min_scale", "max_drop"):
        is_static = old.get("reward_preset", "legacy_annealed") != "legacy_annealed"
        expected = 1.0 if (k == "min_scale" and is_static) else old["shaping_" + k]
        require(close(expected, state[k]), f"Parent config conflicts with checkpoint {k}")
    endpoint = round_values(parent, old, ck, r)
    observed = [row["shaping_" + k] for k in ("a1", "a2", "a3", "fl", "key")]
    require(all(finite(x) and 0 <= x <= 1 for x in observed), "Invalid observed reward scales")
    require(observed[:3] == sorted(observed[:3]) and all(close(x, sum(observed[:3])/3) for x in observed[3:]),
            "Inconsistent reward endpoint in rounds row")
    def check(label, predicted, actual):
        if len(predicted) != len(actual) or not all(finite(b) and close(a, b) for a, b in zip(predicted, actual)):
            problems.append(f"R{r} {label}: parent predicts {predicted}, observed {actual}")
    for k in OPTS:
        stored = [g["lr"] for g in ck[k] or []]
        check(k, endpoint[k[4:]], stored)
        endpoint[k[4:]] = stored
    check("logged base LR", [parent.values(old, r)["cur_lr_t"]], [row["lr"]])
    require(all(finite(row[k]) for k in ("ent_coef", "combat_ent_coef")), "Invalid logged entropy")
    check("logged entropy", endpoint["entropy"], [row["ent_coef"], row["combat_ent_coef"]])
    endpoint["entropy"] = [row["ent_coef"], row["combat_ent_coef"]]
    for k, label in (("adam_group_lrs", "adam"), ("muon_group_lrs", "muon")):
        if k in row:
            check(k, endpoint[label], row[k])
    if "muon_lr" in row:
        check("logged Muon", (endpoint["muon"] or [0.])[:1], [row["muon_lr"]])
    # Reconstruct the save-time step using the pre-eval observed scales and the
    # *post-eval* targets/EMAs. There is no need to guess the evaluation result.
    ann, step = parent.restore(old, state, r + 1, False)
    ann.act1_scale, ann.act2_scale, ann.act3_scale = observed[:3]
    if parent.smooth:
        ann.step_round(step)
    elif r % old["eval_every"] == 0 or r == old["rounds"]:
        require(all(state[k] is not None for k in EMAS), "Missing post-eval EMA")
        ann.update(state["hw_ema"], frozen_a2_rate=state["a2_ema"], frozen_a3_rate=state["a3_ema"])
    check("post-step checkpoint reward", list(ann.scales_tuple()), [state[k] for k in STAGES])
    endpoint["reward"] = observed
    return endpoint


def projection(trainer, args, ck, count, apply_init):
    first = ck["round"] + 1
    lo, step = trainer.restore(args, ck["reward_annealer"], first, apply_init)
    hi = deepcopy(lo)
    result = []
    for r in range(first, first + count):
        values = round_values(trainer, args, ck, r)
        values["reward"] = scales(lo)
        result.append({"round": r, "values": values, "reward_upper": scales(hi)})
        at_eval = r % args["eval_every"] == 0 or r == args["rounds"]
        for ann, rate in ((lo, 1.), (hi, 0.)):
            if at_eval:
                observe = ann.observe_eval if trainer.smooth else ann.update
                observe(rate, frozen_a2_rate=rate, frozen_a3_rate=rate)
            if trainer.smooth:
                ann.step_round(step)
    return result


def audit(parent, current, old, new, ck, row, policy, count, env_pair=None):
    problems = []
    require(set(policy) <= {"changes", "curves"}, "Unknown policy sections")
    changes, curves = policy.get("changes", {}), policy.get("curves", {})
    require(set(curves) <= FAMILIES, "Unknown curve family")
    for name, limit in curves.items():
        require(finite(limit) and limit >= 0, f"Invalid per-round absolute bound for {name}")
    before, after = dict(old), dict(new)
    before["trainer.adv_norm_version"] = ck.get("adv_norm_version", parent.adv_norm_version)
    after["trainer.adv_norm_version"] = current.adv_norm_version
    before["trainer.critic_target_version"] = ck.get("critic_target_version", parent.critic_target_version)
    after["trainer.critic_target_version"] = current.critic_target_version
    if env_pair:
        for target, env in zip((before, after), env_pair):
            for k in ENV:
                require(env[k] is None or isinstance(env[k], str), f"Invalid environment value {k}")
                target["env." + k] = env[k]
    params = {}
    used = set()
    for k in sorted(before.keys() | after.keys()):
        a, b = before.get(k, MISSING), after.get(k, MISSING)
        status = "same"
        if not equal(a, b):
            if equal(changes.get(k), [a, b]):
                status = "allowed"
                used.add(k)
            else:
                status = "blocked"
                problems.append(f"{k}: {a!r} -> {b!r}")
        params[k] = {"parent": a, "candidate": b, "status": status}
    for k in sorted(set(changes) - used):
        problems.append(f"Unused or mismatched policy entry: {k}")
    ema_adv_versions = {"l1_ema_v1", "l1_ema_vstd_v1"}
    if (
        current.adv_norm_version in ema_adv_versions
        and ck.get("adv_norm_version") in ema_adv_versions
        and not ck.get("adv_scale_ema_valid", False)
    ):
        problems.append(f"Missing or invalid adv_scale_ema in {ck.get('adv_norm_version')} checkpoint")
    for cfg in (old, new):
        require(all(math.isfinite(v) for v in cfg.values() if isinstance(v, float)), "Non-finite CLI value")
        require(cfg["eval_every"] > 0 and cfg["macro_batch"] > 0, "Invalid eval or macro batch interval")
        for k in ("lr_teacher", "muon_lr", "lr_critic", "muon_lr_critic", "value_lr_mult", "min_lr_ratio"):
            require(cfg[k] >= 0, f"Negative {k}")
    r = ck["round"]
    require(1 <= count and old["rounds"] >= r and new["rounds"] > r, "Invalid planning horizon")
    group_layout(ck, old, new)
    end = saved_boundary(parent, old, ck, row, problems)
    n = min(count, new["rounds"] - r)
    reference = projection(parent, old, ck, n, False)
    candidate = projection(current, new, ck, n, True)
    # Schedule edits switch the seam to 'hold last applied' even if two distinct
    # configurations happen to predict the same next (already displaced) value.
    dirty = {k for k in params if params[k]["status"] != "same"}
    lr = {"lr_decay_rounds", "lr_warmup_rounds", "min_lr_ratio", "lr_decay_start_round"}
    entropy = {"ent_decay_start_round", "ent_decay_rounds"}
    if old["rounds"] != new["rounds"] and (not old["ent_decay_rounds"] or not new["ent_decay_rounds"]):
        entropy.add("rounds")
    inputs = {"adam": lr | {"lr_teacher", "value_lr_mult"}, "muon": lr | {"muon_lr"},
              "critic_adam": lr | {"lr_critic"}, "critic_muon": lr | {"muon_lr_critic"},
              "entropy": entropy | {"ent_start", "ent_end", "combat_ent_scale"},
              "log_floor": entropy | {"log_floor_start", "log_floor_end"},
              "reward": {"pure_heart_reward", "eval_every"} | {k for k in params if k.startswith("shaping_")}}
    for family in sorted(FAMILIES):
        start = candidate[0]["values"][family]
        hold = (family in curves or bool(dirty & inputs[family])
                or (family == "reward" and parent.smooth != current.smooth))
        if hold and any(not close(a, b) for a, b in zip(start, end[family])):
            problems.append(f"R{r+1} {family} seam: last applied {end[family]}, first {start}")
        prev = start
        for base, proposed in zip(reference, candidate):
            vals = proposed["values"][family]
            upper = proposed["reward_upper"] if family == "reward" else []
            ref_upper = base["reward_upper"] if family == "reward" else []
            if family not in curves:
                if any(not close(a, b) for a, b in zip(vals + upper, base["values"][family] + ref_upper)):
                    problems.append(f"R{proposed['round']} {family} differs from parent continuation")
                    break
            elif any(abs(a-b) > curves[family] + 1e-12 for a,b in zip(vals, prev)):
                problems.append(f"R{proposed['round']} {family} exceeds approved step {curves[family]}")
                break
            prev = vals
        if family == "reward" and family in curves:
            # Covers every possible future eval, even when both plotted envelopes saturate.
            bound = new["shaping_max_drop"] / (new["eval_every"] if current.smooth else 1)
            if bound > curves[family] + 1e-12:
                problems.append(f"reward configured step {bound} exceeds policy {curves[family]}")
    return {"status": "BLOCK" if problems else "PASS", "errors": problems, "parameters": params,
            "last_applied": end, "checkpoint_round": r, "saved_reward": ck["reward_annealer"],
            "restored_groups": {k: ck[k] for k in OPTS}, "model": ck["mcfg"], "critic_model": ck["critic_mcfg"],
            "parent_source_sha256": parent.sha256, "source_sha256": current.sha256,
            "parent_last_planned_round": old["rounds"], "parent_continuation": reference, "candidate": candidate,
            "environment_compared": bool(env_pair),
            "effective_weight_decay": {k: [g["weight_decay"] for g in ck[k] or []] for k in OPTS},
            "last_applied_sources": {"adam": "checkpoint param_groups, checked against parent and rounds.lr",
                                     "muon": "checkpoint param_groups, checked against parent",
                                     "critic_adam": "checkpoint param_groups", "critic_muon": "checkpoint param_groups",
                                     "reward": "rounds row before eval/step", "entropy": "rounds row",
                                     "log_floor": "reconstructed from parent source and args"}}


def save_manifest(path, tokens, args, source_sha, world, r, env, evidence):
    manifest = {"argv": tokens, "args_resolved_at_check": args, "source_sha256": source_sha,
                "world_size": world, "first_round": r + 1, "last_round": args["rounds"],
                "environment": env, "evidence": evidence}
    with Path(path).open("x") as f:
        json.dump(manifest, f, indent=2, allow_nan=False)
        f.write("\n")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "parent-source", "parent-config", "history"):
        p.add_argument("--" + key, required=True)
    p.add_argument("--metadata", help="Offline rank metadata JSON; otherwise read the actual rank .pt files")
    p.add_argument("--world-size", type=int, required=True)
    p.add_argument("--policy")
    p.add_argument("--candidate-argv", help="Resolved trainer argv as a JSON array, instead of inline flags")
    p.add_argument("--trusted-pickle", action="store_true",
                   help="Permit full pickle deserialization only for your own trusted rank files")
    p.add_argument("--env", help="JSON with parent and candidate mappings for tracked environment variables")
    p.add_argument("--manifest-out", help="After PASS, create a per-launch parent manifest for future resumes")
    p.add_argument("--steps", type=int, default=5)
    p.add_argument("--report", help="Write full JSON, including unchanged CLI fields and forecast")
    p.add_argument("trainer_args", nargs=argparse.REMAINDER, help="-- followed by resolved trainer flags")
    opt = p.parse_args(argv)
    try:
        if opt.candidate_argv:
            require(not opt.trainer_args, "Choose an argv file or arguments after --")
            tokens = read(opt.candidate_argv)
        else:
            require(opt.trainer_args[:1] == ["--"], "Pass the exact trainer flags after --")
            tokens = opt.trainer_args[1:]
        current, parent = Trainer(opt.source), Trainer(opt.parent_source)
        new = current.parse(tokens)
        ck, evidence = checkpoints(new, opt.world_size, opt.metadata, opt.trusted_pickle)
        parent_doc = read(opt.parent_config)
        require(parent_doc.get("world_size", opt.world_size) == opt.world_size, "Parent launch world size mismatch")
        if parent_doc.get("evidence") == "synthetic":
            require(evidence == "synthetic", "Synthetic parent config supplied for real checkpoint")
        old = resolved_parent(parent_doc, parent, ck["round"])
        row = history_row(opt.history, ck["round"])
        env = read(opt.env) if opt.env else None
        current_env = {k: os.environ.get(k) for k in ENV}
        if env is None and "environment" in parent_doc:
            env = {"parent": parent_doc["environment"], "candidate": current_env}
        report = audit(parent, current, old, new, ck, row, read(opt.policy) if opt.policy else {},
                       opt.steps, (env["parent"], env["candidate"]) if env is not None else None)
        report["evidence"] = evidence
        code = int(report["status"] != "PASS")
        if code == 0 and opt.manifest_out:
            save_manifest(opt.manifest_out, tokens, new, current.sha256, opt.world_size, ck["round"],
                          env["candidate"] if env is not None else current_env, evidence)
    except (Exception, SystemExit) as exc:
        report = {"status": "INPUT_ERROR", "errors": [f"{type(exc).__name__}: {exc}"]}
        code = 2
    out = json.dumps(report, indent=2, allow_nan=False, ensure_ascii=False)
    if opt.report:
        Path(opt.report).write_text(out + "\n")
        print(report["status"], report.get("evidence", ""), *report["errors"], sep="\n")
    else:
        print(out)
    return code


if __name__ == "__main__":
    sys.exit(main())
