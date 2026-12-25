"""Build separate disposable releases for L0-only and whole-run precision tests.

Use the unmodified 8bd1f41f release as input. All variants share the validated
post-decay LR migration and the original simulator and checkpoint contract.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from prepare_lr_trial import build as prepare_lr, TRAINER

NUMERIC = "sts2/v2/pred91_addon.py"
ATTN = "sts2/v2/varlen_attn.py"
MODEL = "sts2/v2/model.py"
PPO = "sts2/v2/ppo.py"
ROLLOUT = "sts2/v2/rollout.py"
GUARD = "sts2/v2/fp32_guard.py"
PIN = {
    NUMERIC: "8efb23d59e91bc7e578c50c96a0979e4c666616aec10e3f396cedd67a8b80551",
    ATTN: "2e39922a4136c8c74b1f80b6af055cfd9d0dfe2693f0b8201b64c213f86a9906",
    MODEL: "ba23cc9f6b41a1136d5c30f7bef5875b3f10842ed31d47bf4c0418e9daa981ab",
    PPO: "48446a931c7cf6d5bfbe4990190d1a34e712f97d6c8901c80465995a4fca72a6",
    ROLLOUT: "914fe7045f11a11c4a8d5e2726cb423c8c0cfe874eef8d8b4d9ad2b014c5c079",
}


def replace(code, original, new, count=1):
    if code.count(original) != count:
        raise ValueError(f"Unexpected source at {original!r}")
    return code.replace(original, new)


def numeric_only(code):
    """Preserve the outer, compiled BF16 token path. Convert once after L0."""
    start = code.index("        if x.is_cuda and self.use_bf16_gemm:")
    end = code.index("        w_dt = self.fc13.weight.dtype", start)
    assert "self.fc13(feats.to(torch.bfloat16))" in code[start:end]
    return code[:start] + '''        if x.is_cuda and self.use_bf16_gemm:
            with torch.amp.autocast("cuda", enabled=False):
                if (x.dtype != torch.float32 or feats.dtype != torch.float32 or f_in.dtype != torch.float32
                        or self.fc13.weight.dtype != torch.float32):
                    raise RuntimeError("Expected unrounded FP32 numerical inputs and weights")
                u, g = self.fc13(feats).chunk(2, dim=-1)
                u_n = F.silu(self.norm(u))
                f_h = F.silu(self.fourier_norm(self.fourier_fc1(f_in)))
                merged = self.fc2(u_n * g) + self.lin_path(xf) + self.fourier_fc2(f_h)
            if merged.dtype != torch.float32:
                raise RuntimeError("Numeric projection was not computed in FP32")
            return merged.to(torch.bfloat16)
''' + code[end:]


def strict_trainer(code, *, timed=False):
    """Keep the numerical contract fixed. Timings omit per-op and layer hooks."""
    code = replace(code, '    use_bf16 = device.type == "cuda"',
                   '''    use_bf16 = False
    if (args.pred_sub_mode != "joint_pred91" or args.compile_train or args.compile_infer
            or args.rollout_graphs != "off" or not args.resume_dir
            or not os.path.basename(args.out_dir).startswith("strict")):
        raise ValueError("Expected an isolated uncompiled joint trial with graphs off")''')
    if timed:
        code = replace(code, 'os.path.basename(args.out_dir).startswith("strict")',
                       'os.path.basename(args.out_dir).startswith("timed")')
        code = replace(code, "        for r in range(start_round, args.rounds + 1):",
                       '''        for r in range(start_round, args.rounds + 1):
            if r == start_round:
                _fp32_guard.verify_training_state(
                    (teacher, actor_for_rollout, critic, ref_teacher, ctrl), (opt_adam, opt_muon))
                print(f"[timed-fp32] initial rank={rank} round={r}", flush=True)''')
        code = replace(code, "            if finish_now or hot_stop_now:\n",
                       '''            if finish_now or hot_stop_now or r == args.rounds:
                _fp32_guard.verify_training_state(
                    (teacher, actor_for_rollout, critic, ref_teacher, ctrl), (opt_adam, opt_muon))
                print(f"[timed-fp32] final rank={rank} round={r}", flush=True)
            if finish_now or hot_stop_now:
''')
        return replace(code, 'if __name__ == "__main__":\n    main()',
                       '''if __name__ == "__main__":
    from . import fp32_guard as _fp32_guard
    _fp32_guard.setup()
    with _fp32_guard.no_autocast():
        main()''')
    code = replace(code, "        for r in range(start_round, args.rounds + 1):",
                   '''        for r in range(start_round, args.rounds + 1):
            _fp32_guard.verify_modules(teacher, actor_for_rollout, critic, ref_teacher, ctrl)
            if r == start_round:
                _fp32_coverage = _fp32_guard.ModelCoverage(teacher)
                for opt in (opt_adam, opt_muon):
                    if opt is not None:
                        for state in opt.state.values():
                            _fp32_guard.check(state, "restored optimizer")
                print(f"[strict-fp32] rank={rank} audited all parameters, buffers and moments", flush=True)''')
    code = replace(code, "            if finish_now or hot_stop_now:\n",
                   '''            _fp32_guard.check_math()
            if r == start_round or r % 10 == 0 or hot_stop_now or finish_now or r == args.rounds:
                for opt in (opt_adam, opt_muon):
                    if opt is not None:
                        for state in opt.state.values():
                            _fp32_guard.check(state, "updated optimizer")
                _hist = _fp32_audit.report()
                _report = {"rank": rank, "round": r, "ops": sum(_hist.values()),
                           "types": len(_hist), "max_allocated": torch.cuda.max_memory_allocated()}
                with open(os.path.join(rank_dir,"precision_audit.jsonl"),"a") as _file:
                    _file.write(json.dumps(dict(_report, counts=_hist, coverage=dict(_fp32_coverage.counts))) + "\\n")
                print("[strict-fp32]", _report, flush=True)
            if finish_now or hot_stop_now:
''')
    return replace(code, 'if __name__ == "__main__":\n    main()',
                   '''if __name__ == "__main__":
    from . import fp32_guard as _fp32_guard
    _fp32_guard.setup()
    with _fp32_guard.no_autocast(), _fp32_guard.Audit() as _fp32_audit:
        main()''')


def strict_sources(src, trainer, *, timed=False):
    result = {TRAINER: strict_trainer(trainer, timed=timed)}
    result[NUMERIC] = replace(replace(src[NUMERIC], "_use_fp32_res = not joint_mode",
                                      "_use_fp32_res = True"),
                              "_m.use_bf16_gemm = bool(joint_mode)", "_m.use_bf16_gemm = False")
    # The IEEE FP32 attention path never selects the low-precision epilogue.
    # Remove the internal round trip too, and force IEEE dot in fwd + bwd.
    code = replace(src[ATTN], 'DOT_PREC="ieee" if is_fp32 else "tf32"', 'DOT_PREC="ieee"', 4)
    result[ATTN] = replace(code, "dy.to(tl.bfloat16).to(tl.float32)", "dy.to(tl.float32)")
    result[PPO] = replace(replace(src[PPO], 'muon_tf32 = os.environ.get("STS2_MUON_TF32") == "1"',
                                  "muon_tf32 = False"), "np.float16", "np.float32")
    result[ROLLOUT] = replace(src[ROLLOUT], "np.float16", "np.float32", 3)
    result[GUARD] = Path(__file__).with_name("fp32_guard.py").read_bytes().decode()
    return result


def generate(mode, src, trainer):
    for key, expected in PIN.items():
        if hashlib.sha256(src[key].encode()).hexdigest() != expected:
            raise ValueError(f"Unexpected release for {key}")
    if mode == "numeric":
        result = {NUMERIC: numeric_only(src[NUMERIC])}
    elif mode in ("strict", "timed"):
        result = strict_sources(src, trainer, timed=mode == "timed")
    elif mode == "reference":
        result = {}
    else:
        raise ValueError(f"Unknown experiment {mode}")
    for name, code in result.items():
        compile(code, name, "exec")
    return result


def build(source, dest, mode, *, frozen=None):
    if frozen is not None and (frozen not in ("eager", "infer", "joint") or mode == "strict"):
        raise ValueError("Frozen timing accepts timed, reference or numeric")
    source = source.resolve(strict=True)
    if dest.exists() or dest.is_symlink() or source in dest.resolve().parents:
        raise ValueError("Use a separate new directory")
    prepare_lr(source, dest)
    src = {key: (dest / key).read_bytes().decode() for key in PIN}
    trainer = (dest / TRAINER).read_bytes().decode()
    files = generate(mode, src, trainer)
    if frozen is not None:
        from frozen_timing import GRAPH_PINS, fp32_graph_sources, freeze
        fp32, joint = mode == "timed", frozen in ("joint", "infer")
        files[TRAINER] = freeze(files.get(TRAINER, trainer), fp32=fp32, joint=joint,
                                infer_only=frozen == "infer", numeric=mode == "numeric")
        if fp32 and joint:
            files.update(fp32_graph_sources({key: (dest / key).read_bytes().decode() for key in GRAPH_PINS}))
    for name, code in files.items():
        compile(code, name, "exec")
        path = dest / name
        if path.is_symlink() or not path.resolve().is_relative_to(dest.resolve()):
            raise ValueError(f"Source outside trial: {path}")
        path.write_bytes(code.encode())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("destination", type=Path)
    ap.add_argument("mode", choices=("numeric", "strict", "reference", "timed"))
    ap.add_argument("--frozen", choices=("eager", "infer", "joint"),
                    help="Six batches, no optimizer or checkpoint writes. See frozen_timing.py.")
    args = ap.parse_args()
    build(args.source, args.destination, args.mode, frozen=args.frozen)
