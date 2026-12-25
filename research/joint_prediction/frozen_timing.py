"""Generate a no-update timing harness for the pinned joint PPO release.

The input is a copy built by prepare_precision_trial. Run it with the R10002
restore arguments, four ranks and a fresh output directory. Do not set
STS2_ROLLING_* or STS2_STOP_FILE. For "joint", enable compile-train,
compile-infer, joint rollout graphs and STS2_JOINT_REPLAY=1. For "infer",
omit compile-train. For "eager", disable all of them. Keep the same macro
batch, observations, PPO loss, two epochs and all-reduces. All variants
omit optimizer/EMA steps and saving.

Each rank writes six dry.jsonl records (the first is warmup) followed by a
frozen.json receipt. Wall times are synchronized at both GPU boundaries.
A frame is one environmental transition, including exit rows. Report natural
game actions and gradient batches separately. Trajectories can fork.
"""
from __future__ import annotations

import ast
import hashlib
import math


R10002_SHA = "0a5fafb0debedd587cb7a340c99f3d97172e95d5df95972f201757913f3e9eb5"
GRAPH_PINS = {
    "sts2/v2/joint_graph.py": "19b14759443be53134faf47a5e2d5dd658e34547241360eacb741f5ebf17ea5d",
    "sts2/v2/prefix_graph.py": "0e453dba29046d22d7840f7e2531ea7f2fd222bbc305e0682df42d96ba88d2d9",
    "sts2/v2/prefix_refresh.py": "5c2877610125be6b753c90ed41f6c4b90e4ba2d65ba29a7416a3069944c7fa78",
}


def _replace(text, old, new, count=1):
    if text.count(old) != count:
        raise ValueError(f"Unexpected source at {old!r}")
    return text.replace(old, new)


def fp32_graph_sources(sources):
    """Specialize a private copy. Leave the original BF16 release intact."""
    out = {}
    for key, pin in GRAPH_PINS.items():
        code = sources[key]
        if hashlib.sha256(code.encode()).hexdigest() != pin:
            raise ValueError(f"Unexpected graph source {key}")
        if key.endswith("/joint_graph.py"):
            code = _replace(code, 'torch.amp.autocast("cuda",dtype=torch.bfloat16)',
                            'torch.amp.autocast("cuda",enabled=False)', 3)
        elif key.endswith("/prefix_graph.py"):
            code = _replace(code, 'torch.amp.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False)',
                            'torch.amp.autocast("cuda", enabled=False, cache_enabled=False)', 2)
            code = _replace(code, 'or not torch.is_autocast_enabled("cuda")\n'
                            '            or torch.get_autocast_dtype("cuda") != torch.bfloat16',
                            'or torch.is_autocast_enabled("cuda")')
        else:
            code = _replace(code, 'bank.t_kv.dtype != torch.bfloat16', 'bank.t_kv.dtype != torch.float32')
        if "torch.bfloat16" in code:
            raise ValueError(f"Unexpected BF16 conversion in {key}")
        out[key] = code
    return out


def _joint_fp32(code, compile_train):
    code = _replace(code, 'or args.compile_train or args.compile_infer',
                    ('or not args.compile_train or not args.compile_infer' if compile_train else
                     'or args.compile_train or not args.compile_infer'))
    code = _replace(code, 'or args.rollout_graphs != "off" or not args.resume_dir',
                    'or args.rollout_graphs != "joint" or not args.resume_dir')
    code = _replace(code, 'if args.compile_infer and device.type == "cuda" and use_bf16 and bool(',
                    'if args.compile_infer and device.type == "cuda" and not use_bf16 and bool(')
    code = _replace(code, 'self._joint_replay is not None and use_bf16 and device.type=="cuda"',
                    'self._joint_replay is not None and not use_bf16 and device.type=="cuda"')
    code = _replace(code, 'self._prefix_refresh is not None and use_bf16 and not self.teacher.training',
                    'self._prefix_refresh is not None and not use_bf16 and not self.teacher.training')
    code = _replace(code, "Expected an isolated uncompiled joint trial with graphs off",
                    "Expected isolated compiled FP32 joint replay")
    return _replace(code, "    _fp32_guard.setup()", '''    _fp32_guard.setup()
    import torch._inductor.config as _inductor_options
    if hasattr(_inductor_options, "force_same_precision"):
        _inductor_options.force_same_precision = True''')


_PRECHECK = '''
    if (not __debug__ or not args.resume_dir or args.resume_round != 10002 or args.eval_only_ckpt
            or args.pred_sub_mode != "joint_pred91" or args.search_start_round <= 10008
            or args.compile_infer != _joint_probe or args.compile_train != _compile_learner
            or args.rollout_graphs != ("joint" if _joint_probe else "off")
            or os.environ.get("STS2_STOP_FILE") or os.environ.get("STS2_ROLLING_ROOT")
            or os.path.realpath(args.resume_dir) == os.path.realpath(args.out_dir)):
        raise ValueError("Expected a frozen six-batch R10002 probe in a separate directory")
    if _joint_probe and os.environ.get("STS2_JOINT_REPLAY") != "1":
        raise ValueError("Joint graph replay disabled")
    if any(os.path.exists(os.path.join(args.out_dir, name))
           for name in ("latest", "rounds.jsonl", "rolling.jsonl")):
        raise ValueError("Refusing to use a training directory")
    import hashlib as _digest
    with open(os.path.join(args.resume_dir, "rolling_integrity.json"), "rb") as _f:
        _anchor = _digest.sha256(_f.read()).hexdigest()
    if _anchor != _expected_anchor:
        raise ValueError("R10002 manifest mismatch")
    if os.environ.get("NVIDIA_TF32_OVERRIDE") != "0" or os.environ.get("TRITON_F32_DEFAULT") != "ieee":
        raise ValueError("Run frozen probes with TF32 disabled")
    _identity = dict(anchor=_anchor, run=os.path.realpath(args.out_dir), variant=_probe_mode,
                     compile_train=_compile_learner, compile_infer=_joint_probe)
'''


_BEGIN = '''        assert rolling is None and start_round == 10003 and world_size == 4
        assert args.num_envs == 256 and args.macro_batch == 8192 and args.ppo_epochs == 2
        assert bool(use_bf16) != _strict_probe
        def _forbid_update(*args, **kwargs):
            raise RuntimeError("Parameter updates and checkpoint writes disabled")
        _models = (teacher, actor_for_rollout, critic, ctrl, ref_teacher)
        _params = {id(p): p for model in _models if model is not None for p in model.parameters()}
        _snapshot = [(p, p.detach().clone()) for p in _params.values()]
        _ema_steps = teacher_ema.updates if teacher_ema is not None else None
        assert not decoupled_critic and opt_critic_adam is None and opt_critic_muon is None
        for _opt in (opt_adam, opt_muon, opt_wmt, opt_critic_adam, opt_critic_muon):
            if _opt is not None:
                _opt.step = _forbid_update
        if teacher_ema is not None:
            teacher_ema.update = _forbid_update
        torch.save = _forbid_update
        for r in range(start_round, start_round + 6):
'''


_END = '''
            assert local_n_upper + local_n_combat + local_n_exit == 65536
            assert t_upd["processed_rows"] == 131072 and t_upd["n_steps"] == 16
            assert teacher_ema is None or teacher_ema.updates == _ema_steps
            _compile_keys = sorted(teacher.__dict__.get("_compiled_train_warmed", ()))
            if _compile_learner:
                assert "_compiled_train_varlen_combat_blocks" in _compile_keys
            else:
                assert not _compile_keys
            _rec = dict(identity=_identity, compiled_keys=_compile_keys, batch=r-start_round, rank=rank, wall=_wall, roll=t_col, back=t_upd_s,
                        upper=local_n_upper, combat=local_n_combat, exit=local_n_exit,
                        valid=t_upd["pred91_valid_n"], cf=t_upd["pred91_cf_valid_n"],
                        rows=t_upd["processed_rows"], batches=t_upd["n_steps"], updates=0,
                        grad_norm=float(t_upd["grad_norm"]),
                        peak_alloc=torch.cuda.max_memory_allocated(device),
                        peak_res=torch.cuda.max_memory_reserved(device))
            if _strict_probe:
                _fp32_guard.check_math()
            if _joint_probe:
                from torch._dynamo.utils import counters as _counts
                assert fused_rollout is not None
                assert _kv_dtype == _packed_dtype
                if _strict_probe:
                    assert _kv_dtype == "torch.float32"
                _rec.update(graphs=fused_rollout.pop_graph_counts(),
                            kv_dtype=_kv_dtype, packed_dtype=_packed_dtype,
                            dynamo_graphs=int(_counts["stats"]["unique_graphs"]),
                            captured_ops=int(_counts["stats"]["calls_captured"]),
                            dynamo_breaks=int(sum(_counts["graph_break"].values())),
                            cache_misses=int(_counts["inductor"]["fxgraph_cache_miss"]))
            with open(os.path.join(rank_dir, "dry.jsonl"), "x" if r == start_round else "a") as _f:
                _f.write(json.dumps(_rec, allow_nan=False) + "\\n")
        assert all(torch.equal(p.detach(), old) for p, old in _snapshot)
        with open(os.path.join(rank_dir, "frozen.json"), "x") as _f:
            json.dump(dict(identity=_identity, rank=rank, parameters=sum(p.numel() for p in _params.values()),
                           passes=6, updates=0, unchanged=True), _f)
        dist.barrier()
'''


def freeze(code, *, fp32, joint, infer_only=False, numeric=False):
    """Remove the write paths entirely, including evaluation and checkpoints."""
    if fp32 != ('[timed-fp32]' in code) or '_fp32_guard.Audit(' in code:
        raise ValueError("Use timed for FP32, reference or numeric for BF16")
    if infer_only and not joint:
        raise ValueError("Inference compilation requires joint rollout graphs")
    compile_train = joint and not infer_only
    if fp32 and joint:
        code = _joint_fp32(code, compile_train)
    flags = f"\n    _strict_probe = {fp32}\n    _joint_probe = {joint}\n    _compile_learner = {compile_train}"
    mode = "timed" if fp32 else ("numeric" if numeric else "reference")
    flags += f"\n    _expected_anchor = {R10002_SHA!r}\n    _probe_mode = {mode!r}"
    parse = "    args = ap.parse_args()"
    code = _replace(code, parse, parse + flags + _PRECHECK)
    begin = code.index("                if opt_muon is not None and isinstance(opt_muon, PureFloat32Muon)")
    end = code.index("            t_opt_s += time.perf_counter() - t0", begin)
    removed = code[begin:end]
    if not all(expr in removed for expr in ("opt_adam.step()", "teacher_ema.update(teacher)", "opt_critic_adam.step()")):
        raise ValueError("Unexpected optimization block")
    code = code[:begin] + '                assert not decoupled\n' + code[end:]
    code = _replace(code, '        for r in range(start_round, args.rounds + 1):\n', _BEGIN)
    code = _replace(code, '            t_r0 = time.perf_counter()', '''            torch.cuda.synchronize(device)
            dist.barrier()
            torch.cuda.synchronize(device)
            t_r0 = time.perf_counter()''')
    code = _replace(code, '            t_col = time.perf_counter() - t_r0',
                    '            torch.cuda.synchronize(device)\n            t_col = time.perf_counter() - t_r0')
    code = _replace(code, '            t_upd_s = time.perf_counter() - t_u0', '''            torch.cuda.synchronize(device)
            t_upd_s = time.perf_counter() - t_u0
            _wall = time.perf_counter() - t_r0''')
    code = _replace(code, '            pbank.release_gpu_cache()', '''            _kv_dtype = str(pbank.t_kv.dtype) if pbank.t_kv is not None else None
            _packed_dtype = str(pbank.packed_slots.data.dtype) if pbank.packed_slots is not None else None
            pbank.release_gpu_cache()''')
    begin = code.index("\n", code.index('            local_n_exit = sum(len(rec["slots"]) for rec in exit_records)'))
    end = code.index("    finally:\n        try:\n            if rolling is not None:\n                rolling.close()", begin)
    code = code[:begin] + _END + code[end:]
    for node in ast.walk(ast.parse(code)):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in {"step", "save", "save_checkpoint"}:
                raise ValueError("Unexpected update or save path")
    return code


def summarize(data, meta, *, joint=False, fp32=False, legacy=False):
    """Combine synchronized durations only after all four freeze checks passed."""
    if (len(data) != 4 or len(meta) != 4 or any(
            rec["rank"] != k or rec["passes"] != 6 or rec["updates"] != 0
            or rec["unchanged"] is not True or rec["parameters"] <= 0 or len(data[k]) != 6
            for k, rec in enumerate(meta))):
        raise ValueError("Incomplete frozen run")
    if not legacy:
        identity = meta[0].get("identity", {})
        allowed = {"timed"} if fp32 else {"reference", "numeric"}
        if (identity.get("anchor") != R10002_SHA or not identity.get("run")
                or identity.get("variant") not in allowed or identity.get("compile_infer") is not joint
                or not isinstance(identity.get("compile_train"), bool)
                or (identity["compile_train"] and not joint)
                or any(m.get("identity") != identity for m in meta)):
            raise ValueError("Inconsistent run, variant or checkpoint")
    for k, rows in enumerate(data):
        for batch, row in enumerate(rows):
            if not legacy:
                if (row.get("identity") != identity or "compiled_keys" not in row or
                        ("_compiled_train_varlen_combat_blocks" in row["compiled_keys"]) != identity["compile_train"]):
                    raise ValueError("Missing run or learner execution receipt")
            if (row["rank"] != k or row["batch"] != batch or row["updates"] != 0
                    or row["rows"] != 131072 or row["batches"] != 16
                    or min(row["combat"], row["upper"], row["exit"]) < 0
                    or row["combat"] + row["upper"] + row["exit"] != 65536
                    or min(row["valid"], row["cf"]) <= 0
                    or not math.isfinite(row["grad_norm"])
                    or not all(math.isfinite(row[t]) and row[t] > 0 for t in ("roll", "back", "wall"))
                    or abs(row["roll"] + row["back"] - row["wall"]) > 0.02):
                raise ValueError("Unexpected workload or duration")
            if joint and (row["dynamo_graphs"] <= 0 or row["captured_ops"] <= 0
                          or row["kv_dtype"] != row["packed_dtype"]
                          or row["kv_dtype"] != ("torch.float32" if fp32 else "torch.bfloat16")
                          or row["graphs"]["joint_steps"] != 256
                          or row["graphs"]["joint_graph_fallbacks"] < 0
                          or row["graphs"]["joint_graph_hits"] + row["graphs"]["joint_graph_fallbacks"] != 256
                          or row["graphs"]["joint_graph_hits"] < int(batch != 0)):
                raise ValueError("Missing graph execution or incorrect dtype")
    seconds = [max(rank[i]["wall"] for rank in data) for i in range(6)]
    # Keep the original five-batch estimate even if Dynamo recompiles.
    # Also expose a fixed last-four window with an explicit stability flag.
    def changes(i):
        return any(a[k] != b[k] for rank in data for a, b in zip(rank[i - 1:], rank[i:])
                   for k in ("dynamo_graphs", "captured_ops", "cache_misses"))

    def graph_total(key):
        return sum(r["graphs"][key] for rank in data for r in rank[1:]) if joint else None

    if joint and graph_total("joint_graph_hits") < 0.95 * (4 * 5 * 256):
        raise ValueError("Excessive joint graph fallback for this timing comparison")
    return dict(cold_s=seconds[0], hot_s=seconds[1:], env_steps=5 * 262144,
                env_steps_per_second=5 * 262144 / sum(seconds[1:]),
                game_actions=sum(r["upper"] + r["combat"] for rank in data for r in rank[1:]),
                optimizer_updates=0, gradient_batches=80, search_leaves=0,
                new_graphs_after_warmup=changes(1) if joint else None,
                last_four_graph_changes=changes(2) if joint else None,
                last_four_env_steps_per_second=4 * 262144 / sum(seconds[2:]),
                joint_hits=graph_total("joint_graph_hits"), joint_fallbacks=graph_total("joint_graph_fallbacks"))
