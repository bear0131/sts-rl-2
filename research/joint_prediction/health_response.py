"""Does one fewer point of visible enemy HP reach the next-HP estimate?

The original labels score natural outcomes only. Edited observations probe
sensitivity, not simulator transitions or a set of training examples. Use
a trusted RAW joint checkpoint on CUDA with the deployed pred91 dependencies.
"""
from __future__ import annotations

import argparse
import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from prediction_panel import digest, load, read_raw, select, unpack_panel


PRECISIONS = ("fp32", "bf16", "enemy_fp32", "enemy_bf16")
TRUNK_PRECISIONS = ("trunk_bf16", "trunk_bf16_fp32_residual", "trunk_fp16")
OUTPUT_ROUNDING = ("round_gate_out", "round_enemy_out", "round_numeric_out", "round_projected_out")
RESIDUAL_ROUNDING = tuple(f"round_l{i}" for i in range(9)) + ("round_each_residual",)
INPUT_ROUNDING = {"round_linear": ("lin_path",), "round_gate": ("fc13",),
                  "round_fourier": ("fourier_fc1",),
                  "round_all": ("lin_path", "fc13", "fourier_fc1"),
                  "fp16_round_gate": ("fc13",), "round_gate_hp": ("fc13",),
                  "round_gate_other": ("fc13",), "round_gate_current": ("fc13",)}


def gate_round(values, key):
    """Round only the designated operands. Never change weight or result precision."""
    import torch
    if values.dtype != torch.float32:
        raise ValueError("Input-only rounding requires FP32")
    if key == "fp16_round_gate":
        return values.half().float()
    rounded = values.bfloat16().float()
    if key not in ("round_gate_hp", "round_gate_other", "round_gate_current"):
        return rounded
    if values.size(-1) != 3 * 63:
        raise ValueError("Expected the enemy projection with three 63-column blocks")
    if key == "round_gate_current":
        indices = [2]
    else:
        indices = [block * 63 + col for block in range(3) for col in (2, 3, 6)]
    if key == "round_gate_other":
        rounded[..., indices] = values[..., indices]
        return rounded
    selected = values.clone()
    selected[..., indices] = rounded[..., indices]
    return selected


def public_log_values(panels):
    """Take the simulator's exact float32 log1p from its input column.

    Computing the same mathematical log with a different math library can
    change a low bit. Ignore cases where a neighboring value wasn't observed.
    """
    parts = []
    for panel in panels:
        with np.load(panel, allow_pickle=False) as d:
            ef = d["ex__enemy_flt"]
            parts.append(ef[ef[..., 0] == 1][:, 2:4])
    pairs = np.unique(np.concatenate(parts), axis=0)
    keys = np.rint(pairs[:, 0] * 200).astype(int)
    if (not len(keys) or np.any((keys < 0) | (keys > 100000)) or len(np.unique(keys)) != len(keys)
            or not np.allclose(pairs[:, 1] * 7, np.log1p(keys), atol=2e-6)):
        raise ValueError("Inconsistent enemy HP encoding")
    result = np.full(int(keys.max()) + 1, np.nan, dtype=np.float32)
    result[keys] = pairs[:, 1]
    return result


def choose(ds, x, y, mask, names, logs, cap, seed):
    """Stratify action rows by HP range and outcome. No killing blow or end turn."""
    c = names.index("sum_enemy_hp")
    cols = [names.index(f"e{i}_hp") for i in range(5)]
    t = names.index("p_turn")
    v = ds["obs"]["legal_verb"][np.arange(len(x)), ds["act_idx"]]
    one = (x[:, names.index("n_alive_enemies")] == 1) & ((x[:, cols] > 0).sum(1) == 1)
    current = x[:, c]
    keep = (one & mask[:, c].astype(bool) & (current >= 5) & (y[:, c] >= 3)
            & (x[:, t] == y[:, t]) & np.isin(v, (1, 2)))
    for decrement in (0, 1):
        address = np.clip(current.astype(int) - decrement, 0, len(logs) - 1)
        keep &= (current < len(logs)) & np.isfinite(logs[address])
    rng = np.random.default_rng(seed)
    samples = []
    for lo, hi in ((5, 100), (100, 200), (200, 400), (400, np.inf)):
        for moved in (False, True):
            ids = np.flatnonzero(keep & (current >= lo) & (current < hi) & ((current != y[:, c]) == moved))
            if len(ids):
                samples.append(rng.choice(ids, min(len(ids), cap), replace=False))
    if not samples or cap < 1:
        raise ValueError("No eligible HP edits")
    rows = np.sort(np.concatenate(samples))
    slots = x[rows][:, cols].argmax(1)
    if not np.array_equal(x[rows, np.asarray(cols)[slots]], current[rows]):
        raise ValueError("Single-enemy total and slot disagree")
    return rows, slots


def edit(ef, slot, hp, logs, decrement):
    """Change current HP, log1p and fraction. Keep all other enemy features intact."""
    if (decrement not in (0, 1) or len(ef) != len(slot) or len(slot) != len(hp)
            or np.any((slot < 0) | (slot >= ef.shape[1]))):
        raise ValueError("Invalid HP edit")
    new = ef.copy()
    row = np.arange(len(ef))
    mx = np.rint(ef[row, slot, 4]*200)
    val = hp.astype(np.float32) - decrement
    if (not (ef[row, slot, 0] == 1).all() or np.any(mx <= 0) or not np.array_equal(val, np.rint(val))
            or np.any((val < 1) | (val >= len(logs))) or not np.isfinite(logs[val.astype(int)]).all()):
        raise ValueError("Invalid HP or missing simulator encoding")
    new[row, slot, 2] = val / 200
    new[row, slot, 3] = logs[val.astype(int)]
    new[row, slot, 6] = val / mx
    if decrement == 0 and not np.array_equal(ef, new):
        raise ValueError("No-op HP edit changed the inputs")
    return new


@contextmanager
def residual_rounding(model, key):
    """Round the packed combat residual, leaving the prefix and model weights intact.

    L0 is after the numeric, ID, role, slot and target features have been
    combined. L1-L8 are after each complete decision block. The cumulative
    test rounds L0-L8. All round trips immediately return to float32.
    """
    import torch
    if key not in RESIDUAL_ROUNDING or len(model.blocks) != 8:
        raise ValueError("Expected a supported eight-layer decision stack")
    selected = set(range(9)) if key == "round_each_residual" else {int(key[7:])}
    seen = set()
    installed = []

    def quantize(tensor, index):
        if not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.float32:
            raise ValueError("Expected unfused FP32 residuals")
        seen.add(index)
        return tensor.bfloat16().float()

    def wrap(original, layer):
        def run(x, meta, *args, **kwargs):
            if not meta.has_prefix:
                return original(x, meta, *args, **kwargs)
            if kwargs.get("defer_ffn_res") or kwargs.get("pre_res") is not None:
                raise ValueError("Fused residual path is not supported")
            if layer == 1 and 0 in selected:
                x = quantize(x, 0)
            y = original(x, meta, *args, **kwargs)
            return quantize(y, layer) if layer in selected else y
        return run

    try:
        for i, block in enumerate(model.blocks, 1):
            if i not in selected and not (i == 1 and 0 in selected):
                continue
            if "forward_varlen" in block.__dict__:
                raise ValueError("Expected unwrapped blocks")
            block.forward_varlen = wrap(block.forward_varlen, i)
            installed.append(block)
        yield
        if selected != seen:
            raise RuntimeError("Did not observe all requested combat boundaries")
    finally:
        for block in installed:
            del block.forward_varlen


@contextmanager
def trunk_precision(model, keep_residual, *, fp16=False):
    """Run only the two eight-block stacks under low-precision AMP.

    The prefix K/V leave the wrapper as FP32 values of already rounded data.
    Decision blocks cast those K/V to the type of the current keys/values.
    The residual variant keeps the main stream and its two norms in FP32.
    Its Q/K normalization, attention and MLPs still use BF16. FP16 is a
    separate inference-only check of the effect of mantissa precision.
    """
    import torch

    if keep_residual and fp16:
        raise ValueError("The deployed FP32 residual stream forces BF16 operands")
    dtype = torch.float16 if fp16 else torch.bfloat16
    stacks = ("_prefix_stack", "_decision_stack")
    if (len(model.blocks) != 8 or model.training
            or any(key in model.__dict__ for key in stacks)
            or any(getattr(model, key, None) is not None for key in
                   ("_compiled_varlen_combat_blocks", "_compiled_varlen_prefix_blocks"))):
        raise ValueError("Expected an unwrapped eager eight-layer evaluation model")
    flags = [(b, b.fp32_res_stream, b._infer_fwd_rms384) for b in model.blocks]
    outer = model.fp32_res_stream

    def wrap(original, prefix):
        def run(x, *args, **kwargs):
            if x.dtype != torch.float32 or not x.is_cuda or torch.is_autocast_enabled("cuda"):
                raise ValueError("Expected FP32 CUDA inputs outside autocast")
            with torch.autocast("cuda", dtype=dtype):
                out = original(x if keep_residual else x.to(dtype), *args, **kwargs)
            if not isinstance(out, tuple):
                raise ValueError("Expected prefix K/V or decision readout and residual")
            if prefix:
                if len(out) != 17 or any(v.dtype != dtype for v in out[1:]):
                    raise ValueError(f"Expected sixteen {dtype} K/V tensors")
            elif len(out) != 2 or out[1].dtype != (torch.float32 if keep_residual else dtype):
                raise ValueError("Unexpected decision residual precision")
            return tuple(v.float() if v is not None else None for v in out)
        return run

    try:
        model.fp32_res_stream = True
        for b, _, _ in flags:
            b.fp32_res_stream = keep_residual
            b._infer_fwd_rms384 = False
        for key in stacks:
            setattr(model, key, wrap(getattr(model, key), key == "_prefix_stack"))
        yield
    finally:
        for key in stacks:
            if key in model.__dict__:
                delattr(model, key)
        for b, before, fused in flags:
            b.fp32_res_stream = before
            b._infer_fwd_rms384 = fused
        model.fp32_res_stream = outer


@contextmanager
def precision(model, key):
    """Isolate enemy projection precision, or just round selected operands."""
    import torch
    if key in TRUNK_PRECISIONS:
        with precision(model, "fp32") as mixed, trunk_precision(
                model, key.endswith("_residual"), fp16=key == "trunk_fp16"):
            yield mixed
        return
    if key in RESIDUAL_ROUNDING:
        with precision(model, "fp32") as mixed, residual_rounding(model, key):
            yield mixed
        return
    if key not in (*PRECISIONS, *INPUT_ROUNDING, *OUTPUT_ROUNDING):
        raise ValueError(key)
    mixed = key in ("bf16", "enemy_fp32")
    flags = [(m, m.use_bf16_gemm) for m in model.modules() if hasattr(m, "use_bf16_gemm")]
    proj = model.enemy_proj
    old = proj.forward
    hooks = []

    def rounding(_, args):
        values, = args
        return (gate_round(values, key),)

    def round_result(_, args, result):
        if result.dtype != torch.float32:
            raise ValueError("Output-only rounding requires FP32")
        return result.bfloat16().float()

    def project(values):
        was = proj.flt_proj.use_bf16_gemm
        try:
            proj.flt_proj.use_bf16_gemm = not mixed
            with torch.autocast("cuda", enabled=not mixed, dtype=torch.bfloat16):
                return old(values.float())
        finally:
            proj.flt_proj.use_bf16_gemm = was

    override = key.startswith("enemy_")
    if override and "forward" in proj.__dict__:
        raise ValueError("Run on an unwrapped projection")
    try:
        for m, _ in flags:
            m.use_bf16_gemm = mixed
        if override:
            proj.forward = project
        for field in INPUT_ROUNDING.get(key, ()):
            hooks.append(getattr(proj.flt_proj, field).register_forward_pre_hook(rounding))
        if key in OUTPUT_ROUNDING:
            if key == "round_numeric_out":
                layers = [m for m in model.modules() if type(m) is type(proj.flt_proj)]
                if len(layers) != 11:
                    raise ValueError("Expected eleven numeric input projections")
            elif key == "round_gate_out":
                layers = [proj.flt_proj.fc13]
            elif key == "round_enemy_out":
                layers = [proj.flt_proj]
            else:
                layers = [proj]
            hooks.extend(layer.register_forward_hook(round_result) for layer in layers)
        yield mixed
    finally:
        for hook in hooks:
            hook.remove()
        if override:
            del proj.forward
        for m, value in flags:
            m.use_bf16_gemm = value


def summarize(pred, down, target):
    """Compare two independently rounded answers and their continuous response.

    The edited input has no simulated target. Only the original estimate can
    be scored against its label. A correct rounded response need not imply a
    continuous difference near one (or vice versa).
    """
    diff = pred.astype(np.float64) - down
    distance = np.abs(diff - 1)
    rounded = np.rint(pred) - np.rint(down) == 1
    near = (diff >= 0.9) & (diff <= 1.1)
    err = pred.astype(np.float64) - target
    return dict(n=len(pred), natural_exact=float((np.rint(pred) == target).mean()),
                natural_mae=float(np.abs(err).mean()), mean_response=float(diff.mean()),
                sd_response=float(diff.std()), response_mae=float(distance.mean()),
                response_p95_abs_error=float(np.quantile(distance, 0.95)),
                response_within_0_1=float(near.mean()), rounded_one=float(rounded.mean()),
                rounded_one_outside_0_1=int((rounded & ~near).sum()),
                rounded_miss_within_0_1=int((~rounded & near).sum()))


def run(checkpoint, panels, output, arm, cap, methods):
    import torch
    from sts2.v2 import pred91_addon as pa
    if output.exists():
        raise FileExistsError(output)
    device = torch.device("cuda")
    model = load(read_raw(checkpoint), "raw", device)
    names = list(pa.TARGET_NAMES_91)
    c = names.index("sum_enemy_hp")
    logs = public_log_values(panels)
    parts, hashes, seen = [], [], set()
    for i, path in enumerate(panels):
        ds = unpack_panel(path, arm)
        with np.load(path, allow_pickle=False) as z:
            start, games = int(z["first_seed"]), int(z["games"])
            seeds = set(range(start, start+games))
            gids = z[arm+"_game_id"]
            if (games <= 0 or seen & seeds or len(gids) != ds["n_rows"]
                    or np.any((gids < 0) | (gids >= games))):
                raise ValueError("Overlapping or invalid games")
            seen.update(seeds)
            x, y, w = [z[arm+"_"+k] for k in ("cur", "nxt", "mask")]
            if any(a.shape != (len(gids), len(names)) or not np.isfinite(a).all() for a in (x, y, w)):
                raise ValueError("Invalid label layout or values")
        hashes.append(digest(path))
        rows, slots = choose(ds, x, y, w, names, logs, cap, 7410+i)
        part = dict(game=start+gids[rows].astype(np.int64), hp=x[rows, c], target=y[rows, c], index=rows)
        piece = select(ds, rows)
        del ds
        edited = []
        for change in (0, 1):
            ef = edit(piece["obs"]["enemy_flt"], slots, part["hp"], logs, change)
            edited.append(dict(piece, obs=dict(piece["obs"], enemy_flt=ef)))
        for key in methods:
            with precision(model, key) as mixed:
                def predict(inputs):
                    return pa.predict_all_91_teacher(model, inputs, None, device,
                                                     use_bf16=mixed, batch_size=96)[:, c]
                natural = predict(piece)
                if not np.array_equal(natural, predict(edited[0])):
                    raise ValueError("No-op HP edit changed prediction")
                pair = np.column_stack([natural, predict(edited[1])])
                if not np.isfinite(pair).all():
                    raise ValueError("Non-finite prediction")
                part[key] = pair
        parts.append(part)
        print(path.name, len(rows), flush=True)
    data = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    hp = data["hp"]
    result = {}
    for label, band in [("lt100", hp < 100), ("ge200", hp >= 200), ("ge400", hp >= 400)]:
        for suffix, take in (("both", band), ("changed", band & (hp != data["target"])),
                             ("same", band & (hp == data["target"]))):
            if take.any():
                metrics = {k: summarize(*data[k][take].T, data["target"][take]) for k in methods}
                result[label+"/"+suffix] = dict(games=len(np.unique(data["game"][take])), metrics=metrics)
    meta = dict(checkpoint=digest(checkpoint), panels=hashes, cap=cap, arm=arm, stats=result)
    with output.open("xb") as f:
        np.savez(f, metadata=json.dumps(meta, allow_nan=False), **data)


if __name__ == "__main__":
    import torch
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("panels", nargs="+", type=Path)
    ap.add_argument("--arm", default="ex", choices=("ex", "cf"))
    ap.add_argument("--cap", type=int, default=256, help="Rows per panel, HP band and change status")
    ap.add_argument("--methods", nargs="+", choices=(*PRECISIONS, *TRUNK_PRECISIONS, *INPUT_ROUNDING, *OUTPUT_ROUNDING, *RESIDUAL_ROUNDING), default=PRECISIONS)
    args = ap.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    run(args.checkpoint, args.panels, args.output, args.arm, args.cap, args.methods)
