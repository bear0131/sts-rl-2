"""Read the Stage 2 CLI and CPU schedule expressions from a trusted checkout."""
from __future__ import annotations

import argparse
import ast
import hashlib
import math
from pathlib import Path
from types import SimpleNamespace

from .config import is_static_reward_preset

# Reviewed restore/step ordering and optimizer grouping. CLI declarations are read
# independently so a changed default is compared with the historical revision.
SUPPORTED = {
    "8602a3d62f67f701d2ba0e3a7901eea34b8866d2d7bd4a86c27de894b8178351": "R480",
    "90b1fc9b73e0faa4b9c0a4da60ebec40c30a3150637c60180fa5f8841c289549": "v35d",
    "d57391ca7f0c910fbeec443f770e96a0a1bdbfc5f84381efa150933bea9a9eac": "Muon logging",
    "f5b5172e9b9f532fe89340fc23da066a0e6efde87904c7647f097ef5ad63cc4d": "Mandatory resume admission",
    "b130f6c2d45797b5b9ae3752fe92085ff802ff98efe8e0c72462b78e69deb586": "Static 25:1 Heart reward & natural mid-start pool",
    "b656c09cec8bc1d4b6b82932d1e75693c7fe9e6e625f1f094eb3de9ca91f3e99": "DreamerV3-style EMA L1 advantage scaling & exact pooled symlog EV",
    "bf0619d0a7eea2aa0384ed9e3c69e056992607110e89a1d6b3d2403f91dafa79": "Paper-native GMAC SR(lambda) distributional critic targets & disjoint eval seed",
    "5883b00892059a4d29fb4e7246c1f7f57514327a4a462cc6a21e21495af20fcd": "Vectorized row-level PPO shuffling, post-replay mid_start config override, and per-step max grad telemetry",
    "bfd7093a73a07c655b3f03dcae8ad6fdfdcd17700fb1d3c5836617f4abfbd165": "Calibrated HLGaussHead cold-start bias prior (3*floor_reward + 1e-4 tail) on fresh starts only",
    "ce72d467259d6e28281263d951d4e869a9040497bcf34f1c3265f492d2b97a4e": "Damped state-conditional Critic sigma_theta(s) advantage scaling (l1_ema_vstd_v1, alpha=0.25) with one-time EMA seam calibration",
    "2ea0902a13aac55fa3f644b6dc76461ccece82c295166d0d3f2f5aa0fc959809": "AlphaDefect-style pure-RL framework: ad_ladder_v1 static progressive reward, zscore_v1 per-group DDP standardization, global union grad clip, and DDP-safe end-of-epoch target_kl early stopping",
    "616ff8991c8cf906db19107950d231d917105f69d4959d6adeb641b06cbf257b": "Sparse Tsallis q=2 (Gini) entropy bonus & AlphaDefect-style training-only combat outcome (win BCE + raw post-combat HP MSE) auxiliary head",
    "d5868308e902bc54174edc06d7008b148ba1aadb8dff12e124ae35a7a420d46d": "Pure-equivalence speedups (exit compact_map/prefetch, foreach grad norm/copy, value_probs reuse) & lossless env_replay slot expansion",
    "dedb5e1e4931fcd6061931301c42a377af12065aaa7a15fcaecde764f005c33d": "Lossless active token packing (s_tok, [b_tok, r_tok], r_tok) with zero-sync CPU upper bounds & endpoint-KL prefetch",
    "863fa754bdcdfcc9915b5dfe42546563874f4d8e11ae26d412070c14c0846b1e": "20k+ env_sps pure-equivalence engine: FP32 14-step parallel MapDAG, fused C++-wrapper rollout runners, max-autotune training blocks, zero-skip obs flatten",
    "1c7c852fa146f6425cbaac6e4984ceb2bff53bf416b6dbe9a5788a09e235d811": "Plan B 20%+ MFU pure-equivalence engine: 1D ragged varlen FlashAttention (Triton 64x32/32x64 tiles), single-shot GPU flat obs, batched GMAC-SR, GPU-resident val_probs_buf",
}


def contract_id(source, main, definitions):
    lines = source.splitlines()
    if main.decorator_list:
        raise ValueError("Unsupported decorator on main")
    parse = next(n for n in main.body if ast.unparse(n).startswith("args = ap.parse_args("))
    parts = [lines[parse.lineno - 1:main.end_lineno]]
    for name in sorted(definitions):
        if name in {"IntermediateRewardAnnealer", "_load_adamw_state_preserve_fused",
                    "_build_teacher_adam_and_muon", "build_stage2_optimizers",
                    "build_critic_optimizers", "scheduled_stage2_lr_scale", "scheduled_ref_kl_coef"}:
            node = definitions[name]
            if node.decorator_list:
                raise ValueError(f"Unsupported decorator on {name}")
            parts.append(lines[node.lineno - 1:node.end_lineno])
    return hashlib.sha256("\n".join(x for part in parts for x in part).encode()).hexdigest()


def block(nodes):
    # Postponed annotations let the pure annealer load without torch or the extension.
    return compile("from __future__ import annotations\n" + "\n".join(ast.unparse(n) for n in nodes),
                   "<stage2 CPU contract>", "exec")


class Trainer:
    def __init__(self, path):
        source = Path(path).read_text()
        parsed_mod = ast.parse(source)
        defs = {n.name: n for n in parsed_mod.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
        top_consts: dict[str, str] = {}
        for node in parsed_mod.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                    top_consts[node.targets[0].id] = node.value.value
        main = defs["main"]
        self.version = contract_id(source, main, defs)
        if self.version not in SUPPORTED:
            raise ValueError(f"Unreviewed trainer control flow {self.version} ({path})")
        self.sha256 = hashlib.sha256(source.encode()).hexdigest()
        self.ns = {"math": math, "argparse": argparse, "is_static_reward_preset": is_static_reward_preset}
        exec(block([defs["scheduled_stage2_lr_scale"], defs["IntermediateRewardAnnealer"]]), self.ns)
        self.smooth = hasattr(self.ns["IntermediateRewardAnnealer"], "step_round")
        self.adv_norm_version = top_consts.get(
            "ADV_NORM_VERSION",
            "l1_ema_v1" if "AdvantageScaleEMA" in defs else "l2_batch_v0",
        )
        self.critic_target_version = top_consts.get(
            "CRITIC_TARGET_VERSION",
            "gmac_sr_v1" if "compute_dual_clock_gmac_sr_targets" in defs else "scalar_gae_v0",
        )
        self.entropy_bonus_version = top_consts.get("ENTROPY_BONUS_VERSION", "shannon_v0")
        parse = next(i for i, n in enumerate(main.body) if ast.unparse(n).startswith("args = ap.parse_args("))
        end = next(i for i, n in enumerate(main.body) if ast.unparse(n).startswith("annealer = "))
        # Rebuild literal argparse declarations only. A future side effect in the
        # trainer preamble must never execute as part of this standalone gate.
        self.ns["ap"] = argparse.ArgumentParser()
        for stmt in main.body[1:parse]:
            if not isinstance(stmt, ast.Expr) or not isinstance(stmt.value, ast.Call):
                raise ValueError("Unsupported trainer CLI declaration")
            call = stmt.value
            if ast.unparse(call.func) != "ap.add_argument":
                raise ValueError("Unsupported trainer CLI declaration")
            kwargs = {}
            for kw in call.keywords:
                if kw.arg == "type":
                    kwargs[kw.arg] = {"int": int, "float": float, "str": str}[ast.unparse(kw.value)]
                else:
                    kwargs[kw.arg] = ast.literal_eval(kw.value)
            self.ns["ap"].add_argument(*(ast.literal_eval(n) for n in call.args), **kwargs)
        self.parser = self.ns["ap"]
        self.validate = block(main.body[parse + 1:end + 1])
        wanted = ["ent_decay_rounds", "lr_scale", "cur_lr_t", "cur_lr_m", "prog_ent", "cur_ent",
                  "cur_combat_ent", "cur_log_floor"]
        assignments = {n.targets[0].id: n for n in ast.walk(main)
                       if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
                       and n.targets[0].id in wanted}
        self.schedule = block([assignments[k] for k in wanted])
        self.step_expr = next((block([n]) for n in ast.walk(main) if isinstance(n, ast.Assign)
                               and ast.unparse(n.targets[0]) == "shaping_step_per_round"), None)

    def parse(self, argv):
        if not isinstance(argv, list) or not all(isinstance(s, str) for s in argv):
            raise ValueError("argv must be a JSON array of resolved trainer argument strings")
        return vars(self.parser.parse_args(argv))

    def restore(self, args, ck, first, apply_init):
        ns = dict(self.ns, args=SimpleNamespace(**args))
        exec(self.validate, ns)
        ann = ns["annealer"]
        ann.load_state_dict(ck)
        init = ns.get("parsed_shaping_init")
        if apply_init and init is not None and first == args["shaping_init_at_round"]:
            ann.reset_scales(*init)
        if self.smooth:
            ann.recompute_targets()
        if args.get("pure_heart_reward"):
            ann.scale = 0.
        if self.step_expr:
            exec(self.step_expr, ns)
        return ann, ns.get("shaping_step_per_round", 0.)

    def values(self, args, r):
        ns = dict(self.ns, args=SimpleNamespace(**args), r=r)
        exec(self.schedule, ns)
        return {k: ns[k] for k in ("lr_scale", "cur_lr_t", "cur_lr_m", "cur_ent", "cur_combat_ent", "cur_log_floor")}
