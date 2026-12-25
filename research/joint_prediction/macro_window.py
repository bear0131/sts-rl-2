"""Bounded comparison of two update batch sizes on the same four-rank joint run.

This module only checks arguments and training ledgers. The caller is responsible
for verifying the checkpoint, exclusive GPU access and isolated output paths.
The trial output is disposable and must never serve as a rolling resume source.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math


def _options(argv):
    result = {}
    for token in argv:
        if token.startswith("--"):
            key, _, value = token.partition("=")
            if key in result:
                raise ValueError(f"Duplicate option {key}")
            result[key] = value
    return result


@dataclass(frozen=True)
class MacroWindow:
    """The fixed 240-round window starts immediately after a regular evaluation."""
    start: int
    start_steps: int
    start_updates: int
    start_retries: int

    def __post_init__(self):
        if (any(type(x) is not int or x < 0 for x in vars(self).values())
                or self.start <= 11043 or self.start % 240 or self.end > 16000
                or self.start_updates != 16 * self.start
                or self.start_steps != 2517368832 + (self.start - 11043) * 262144):
            raise ValueError("Incompatible four-rank joint training boundary")

    @property
    def end(self):
        return self.start + 240

    def check_command(self, reference, candidate, *, trial, resume, original_out, out):
        """Allow only a new resume point, and for B its budget, directory and macro batch."""
        fixed = {
            "--num-envs": "256", "--horizon": "256", "--ppo-epochs": "2",
            "--ppo-row-rate": "1.0", "--batch-warmup-rounds": "0", "--initial-full-rounds": "0",
            "--macro-batch": "8192", "--micro-batch": "2560", "--combat-micro-batch": "2304",
            "--rollout-graphs": "joint", "--ent-start": "0.012", "--ent-end": "0.012",
            "--log-floor-start": "0.0", "--log-floor-end": "0.0",
            "--seed": "2026122201", "--env-seed": "698000000001", "--eval-seed": "900000000001",
            "--mid-start-frac": "0.0", "--pred-sub-mode": "joint_pred91",
            "--pred91-cf-weight": "1.0", "--pred91-cf-rate": "1.0", "--pred91-coef": "0.034",
            "--eval-games": "256", "--eval-every": "240", "--pred91-eval-every": "240",
            "--pred91-eval-rounds": "", "--ref-kl-coef": "0.0", "--lr-teacher": "0.00011",
            "--lr-decay-start-round": "1920", "--lr-decay-rounds": "480",
            "--min-lr-ratio": "0.1590909090909091", "--rounds": "16000",
            "--out-dir": str(original_out),
        }
        base = _options(reference)
        _options(candidate)
        for flag, value in fixed.items():
            if base.get(flag) != value:
                raise ValueError(f"Unexpected reference option {flag}")
        source, dest = Path(original_out).resolve(), Path(out).resolve()
        if (not base.get("--resume-dir") or not base.get("--resume-round")
                or not str(resume) or not str(out) or type(trial) is not bool
                or (source == dest) == trial or source in dest.parents or dest in source.parents
                or "--pred91-frozen-branch-mode" in base or base.get("--ref-kl-end", "0.0") != "0.0"):
            raise ValueError("Missing or overlapping trial and control paths")
        changes = {"--resume-round": str(self.start), "--resume-dir": str(resume)}
        if trial:
            changes.update({"--macro-batch": "16384", "--out-dir": str(out),
                            "--rounds": str(self.end)})
        expected = [key + "=" + changes[key] if (key := t.split("=", 1)[0]) in changes else t
                    for t in reference]
        if list(candidate) != expected:
            raise ValueError("Unexpected change to learner command")

    def summarize(self, rows, *, trial, partial=False):
        """Check real optimizer updates, fresh env rows and full-run counters, without inferring CF steps."""
        if type(trial) is not bool or not 1 <= len(rows) <= 240 or (not partial and len(rows) != 240):
            raise ValueError("Expected a complete or explicitly partial 240-round window")
        updates = 8 if trial else 16
        retries = self.start_retries
        for n, row in enumerate(rows, 1):
            if (row["round"] != self.start + n or row["global_timesteps"] != self.start_steps + n*262144
                    or row["full_rows"] != 262144 or row["mid_rows"] != 0 or row["nodes"] != 0
                    or row["n_steps"] != updates or row["ema_updates"] != self.start_updates + n*updates):
                raise ValueError(f"Budget or round mismatch at offset {n}")
            if (row["joint_precision"] != "fp32_inputs_fp16_trunk_fp32_heads"
                    or not retries <= row["joint_scale_retries"] < math.inf
                    or row["joint_scale"] not in {2.**i for i in range(-4, 11)}
                    or any(not math.isclose(row[k], target, rel_tol=1e-5)
                           for k, target in (("lr", 1.75e-5), ("muon_lr", 3.5e-5), ("ent_coef", .012)))):
                raise ValueError(f"Learning or precision regime changed at offset {n}")
            retries = row["joint_scale_retries"]
            if (row["ep_tr"] or not 0 <= row["ep_hw"] <= row["ep_n"] or row["n_exit_rows"] < 0
                    or min(row["pred91_valid_n"], row["pred91_cf_valid_n"]) <= 0
                    or min(row["n_combat_rows"], row["n_upper_rows"]) <= 0
                    or row["n_combat_rows"] + row["n_upper_rows"] + row["n_exit_rows"] != 262144
                    or not all(math.isfinite(row[k]) for k in
                               ("approx_kl", "grad_norm", "pred91_loss", "pred91_cf_loss"))):
                raise ValueError(f"Invalid data or metrics at offset {n}")

        def total(key):
            return sum(x[key] for x in rows)

        games = total("ep_n")
        if not games:
            raise ValueError("No complete games")
        return dict(first=rows[0]["round"], last=rows[-1]["round"], games=games,
                    heart_wins=total("ep_hw"), heart_rate=total("ep_hw") / games,
                    env_steps=total("full_rows"), actions=total("n_combat_rows")+total("n_upper_rows"),
                    search_leaves=total("nodes"), updates=int(total("n_steps")),
                    retries=retries-self.start_retries, counterfactual_valid_rank0=total("pred91_cf_valid_n"),
                    simulator_transitions=None)
