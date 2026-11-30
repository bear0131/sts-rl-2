"""RootLeafBank storage, loading, packing, and strict game/fight-level splitting."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

PUBLIC_BUTTONS = 198


@dataclass(frozen=True)
class RootView:
    """Read-only view of one combat root inside a RootLeafBank."""

    root_id: int
    n_actions: int
    w_search: int
    w_eval: int
    is_boss: bool
    budget: int
    public_order: np.ndarray        # int32[n_actions]
    search_values: np.ndarray       # float32[n_actions, w_search]
    search_outcomes: np.ndarray     # uint8[n_actions, w_search]
    search_transitions: np.ndarray  # uint16[n_actions, w_search]
    search_draws: np.ndarray        # uint16[n_actions, w_search]
    eval_values: np.ndarray         # float32[n_actions, w_eval]
    eval_outcomes: np.ndarray       # uint8[n_actions, w_eval]
    gpu_fast_visits: np.ndarray     # int32[n_actions]
    gpu_fast_means: np.ndarray      # float32[n_actions]
    gpu_fast_used_leaves: int
    gpu_fast_wave_worlds: int
    gpu_fast_wave_index: int
    gpu_fast_survivors: np.ndarray  # uint8[survivor_count]
    gpu_fast_leaf_specs: np.ndarray   # uint32[used_leaves]
    gpu_fast_leaf_values: np.ndarray  # float32[used_leaves]
    gpu_fast_logp: np.ndarray       # float32[n_actions]
    gpu_fast_value: float
    gpu_fast_chosen_idx: int
    gpu_normal_visits: np.ndarray   # int32[n_actions]
    gpu_normal_means: np.ndarray    # float32[n_actions]
    gpu_normal_logp: np.ndarray     # float32[n_actions]
    gpu_normal_value: float
    gpu_normal_chosen_idx: int
    no_search_logp: np.ndarray      # float32[n_actions]
    no_search_value: float
    ref_high_logp: np.ndarray       # float32[n_actions]
    ref_high_value: float
    meta: dict[str, Any]

    @property
    def eval_means(self) -> np.ndarray:
        return self.eval_values.astype(np.float64).mean(axis=1)

    @property
    def eval_best_idx(self) -> int:
        return int(np.argmax(self.eval_means))


class RootLeafBank:
    """Compact container for L0 root-leaf matrices, disjoint eval worlds, and GPU references."""

    def __init__(self, arrays: dict[str, np.ndarray], meta: dict[str, Any]):
        self.arrays = arrays
        self.meta = meta
        self.roots_meta: list[dict[str, Any]] = meta["roots"]
        self.num_roots = len(self.roots_meta)
        if int(arrays["n_actions"].shape[0]) != self.num_roots:
            raise ValueError("array root count disagrees with metadata root count")

    def __len__(self) -> int:
        return self.num_roots

    def root(self, idx: int) -> RootView:
        a = self.arrays
        n = int(a["n_actions"][idx])
        ws = int(a["w_search"][idx])
        we = int(a["w_eval"][idx])
        ao0, ao1 = int(a["action_offsets"][idx]), int(a["action_offsets"][idx + 1])
        so0, so1 = int(a["search_offsets"][idx]), int(a["search_offsets"][idx + 1])
        eo0, eo1 = int(a["eval_offsets"][idx]), int(a["eval_offsets"][idx + 1])
        su0, su1 = int(a["gpu_fast_survivor_offsets"][idx]), int(a["gpu_fast_survivor_offsets"][idx + 1])
        fl0, fl1 = int(a["gpu_fast_leaf_offsets"][idx]), int(a["gpu_fast_leaf_offsets"][idx + 1])
        return RootView(
            root_id=idx,
            n_actions=n,
            w_search=ws,
            w_eval=we,
            is_boss=bool(a["is_boss"][idx]),
            budget=int(a["budget"][idx]),
            public_order=a["public_order"][ao0:ao1],
            search_values=a["search_values"][so0:so1].reshape(n, ws),
            search_outcomes=a["search_outcomes"][so0:so1].reshape(n, ws),
            search_transitions=a["search_transitions"][so0:so1].reshape(n, ws),
            search_draws=a["search_draws"][so0:so1].reshape(n, ws),
            eval_values=a["eval_values"][eo0:eo1].reshape(n, we),
            eval_outcomes=a["eval_outcomes"][eo0:eo1].reshape(n, we),
            gpu_fast_visits=a["gpu_fast_visits"][ao0:ao1],
            gpu_fast_means=a["gpu_fast_means"][ao0:ao1],
            gpu_fast_used_leaves=int(a["gpu_fast_used_leaves"][idx]),
            gpu_fast_wave_worlds=int(a["gpu_fast_wave_worlds"][idx]),
            gpu_fast_wave_index=int(a["gpu_fast_wave_index"][idx]),
            gpu_fast_survivors=a["gpu_fast_survivors"][su0:su1],
            gpu_fast_leaf_specs=a["gpu_fast_leaf_specs"][fl0:fl1],
            gpu_fast_leaf_values=a["gpu_fast_leaf_values"][fl0:fl1],
            gpu_fast_logp=a["gpu_fast_logp"][ao0:ao1],
            gpu_fast_value=float(a["gpu_fast_value"][idx]),
            gpu_fast_chosen_idx=int(a["gpu_fast_chosen_idx"][idx]),
            gpu_normal_visits=a["gpu_normal_visits"][ao0:ao1],
            gpu_normal_means=a["gpu_normal_means"][ao0:ao1],
            gpu_normal_logp=a["gpu_normal_logp"][ao0:ao1],
            gpu_normal_value=float(a["gpu_normal_value"][idx]),
            gpu_normal_chosen_idx=int(a["gpu_normal_chosen_idx"][idx]),
            no_search_logp=a["no_search_logp"][ao0:ao1],
            no_search_value=float(a["no_search_value"][idx]),
            ref_high_logp=a["ref_high_logp"][ao0:ao1],
            ref_high_value=float(a["ref_high_value"][idx]),
            meta=self.roots_meta[idx],
        )

    def save(self, out_dir: str | Path) -> None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / "bank.npz", **self.arrays)
        (out / "meta.json").write_text(json.dumps(self.meta, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "RootLeafBank":
        p = Path(path)
        with np.load(p / "bank.npz", allow_pickle=False) as data:
            arrays = {k: data[k] for k in data.files}
        meta = json.loads((p / "meta.json").read_text(encoding="utf-8"))
        return cls(arrays, meta)

    @classmethod
    def from_raw_dump(cls, dump_dir: str | Path, collect_meta_path: str | Path | None = None) -> "RootLeafBank":
        """Pack one or more raw flat binary directories written by `sts-search-audit dump-bank`."""
        return cls.from_raw_dumps([dump_dir], collect_meta_path=collect_meta_path)

    @classmethod
    def from_raw_dumps(
        cls, dump_dirs: list[str | Path], collect_meta_path: str | Path | None = None
    ) -> "RootLeafBank":
        """Pack and concatenate chunked raw dump-bank directories into one RootLeafBank."""
        dirs = [Path(p) for p in dump_dirs]
        first_index = json.loads((dirs[0] / "bank_index.json").read_text(encoding="utf-8"))

        def cat_bin(name: str, dtype: Any) -> np.ndarray:
            return np.concatenate([np.fromfile(d / name, dtype=dtype) for d in dirs])

        n_actions = cat_bin("n_actions.i32", np.int32)
        w_search = cat_bin("w_search.i32", np.int32)
        w_eval = cat_bin("w_eval.i32", np.int32)
        is_boss = cat_bin("is_boss.u8", np.uint8)
        budget = cat_bin("budget.i32", np.int32)
        m = int(len(n_actions))

        action_offsets = np.zeros(m + 1, dtype=np.int64)
        np.cumsum(n_actions, out=action_offsets[1:])
        search_offsets = np.zeros(m + 1, dtype=np.int64)
        np.cumsum(n_actions.astype(np.int64) * w_search.astype(np.int64), out=search_offsets[1:])
        eval_offsets = np.zeros(m + 1, dtype=np.int64)
        np.cumsum(n_actions.astype(np.int64) * w_eval.astype(np.int64), out=eval_offsets[1:])

        gpu_fast_survivor_count = cat_bin("gpu_fast_survivor_count.i32", np.int32)
        gpu_fast_survivor_offsets = np.zeros(m + 1, dtype=np.int64)
        np.cumsum(gpu_fast_survivor_count, out=gpu_fast_survivor_offsets[1:])

        gpu_fast_used_leaves = cat_bin("gpu_fast_used_leaves.i32", np.int32)
        gpu_fast_leaf_offsets = np.zeros(m + 1, dtype=np.int64)
        np.cumsum(gpu_fast_used_leaves, out=gpu_fast_leaf_offsets[1:])

        arrays = {
            "n_actions": n_actions,
            "w_search": w_search,
            "w_eval": w_eval,
            "is_boss": is_boss,
            "budget": budget,
            "action_offsets": action_offsets,
            "public_order": cat_bin("public_order.i32", np.int32),
            "search_offsets": search_offsets,
            "search_values": cat_bin("search_values.f32", np.float32),
            "search_outcomes": cat_bin("search_outcomes.u8", np.uint8),
            "search_transitions": cat_bin("search_transitions.u16", np.uint16),
            "search_draws": cat_bin("search_draws.u16", np.uint16),
            "eval_offsets": eval_offsets,
            "eval_values": cat_bin("eval_values.f32", np.float32),
            "eval_outcomes": cat_bin("eval_outcomes.u8", np.uint8),
            "gpu_fast_visits": cat_bin("gpu_fast_visits.i32", np.int32),
            "gpu_fast_means": cat_bin("gpu_fast_means.f32", np.float32),
            "gpu_fast_used_leaves": gpu_fast_used_leaves,
            "gpu_fast_wave_worlds": cat_bin("gpu_fast_wave_worlds.i32", np.int32),
            "gpu_fast_wave_index": cat_bin("gpu_fast_wave_index.i32", np.int32),
            "gpu_fast_survivor_count": gpu_fast_survivor_count,
            "gpu_fast_survivor_offsets": gpu_fast_survivor_offsets,
            "gpu_fast_survivors": cat_bin("gpu_fast_survivors.u8", np.uint8),
            "gpu_fast_leaf_offsets": gpu_fast_leaf_offsets,
            "gpu_fast_leaf_specs": cat_bin("gpu_fast_leaf_specs.u32", np.uint32),
            "gpu_fast_leaf_values": cat_bin("gpu_fast_leaf_values.f32", np.float32),
            "gpu_fast_logp": cat_bin("gpu_fast_logp.f32", np.float32),
            "gpu_fast_value": cat_bin("gpu_fast_value.f32", np.float32),
            "gpu_fast_chosen_idx": cat_bin("gpu_fast_chosen_idx.i32", np.int32),
            "gpu_normal_visits": cat_bin("gpu_normal_visits.i32", np.int32),
            "gpu_normal_means": cat_bin("gpu_normal_means.f32", np.float32),
            "gpu_normal_logp": cat_bin("gpu_normal_logp.f32", np.float32),
            "gpu_normal_value": cat_bin("gpu_normal_value.f32", np.float32),
            "gpu_normal_chosen_idx": cat_bin("gpu_normal_chosen_idx.i32", np.int32),
            "no_search_logp": cat_bin("no_search_logp.f32", np.float32),
            "no_search_value": cat_bin("no_search_value.f32", np.float32),
            "ref_high_logp": cat_bin("ref_high_logp.f32", np.float32),
            "ref_high_value": cat_bin("ref_high_value.f32", np.float32),
        }

        roots_meta = []
        for d in dirs:
            for line in (d / "roots_meta.jsonl").read_text(encoding="utf-8").splitlines():
                if line.strip():
                    roots_meta.append(json.loads(line))
        if collect_meta_path is not None and Path(collect_meta_path).exists():
            by_slot = {}
            for line in Path(collect_meta_path).read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                by_slot[int(rec["slot"])] = rec
            for idx, rec in enumerate(roots_meta):
                rec["root_id"] = idx
                extra = by_slot.get(int(rec["slot"]))
                if extra:
                    for k, v in extra.items():
                        rec.setdefault(k, v)

        max_drift = max(
            float(json.loads((d / "bank_index.json").read_text(encoding="utf-8")).get("max_value_isolation_drift", 0.0))
            for d in dirs
        )
        meta = {
            "format": "sts2.search_research.root_leaf_bank/1",
            "checkpoint": first_index.get("checkpoint"),
            "round": first_index.get("round"),
            "rank": first_index.get("rank"),
            "num_roots": m,
            "eval_worlds": first_index.get("eval_worlds"),
            "max_value_isolation_drift": max_drift,
            "roots": roots_meta,
        }
        return cls(arrays, meta)


def assign_group_splits(
    bank: RootLeafBank,
    *,
    group_key: str = "game_id",
    holdout_fraction: float = 0.5,
    seed: int = 56801,
) -> tuple[list[int], list[int]]:
    """Split root indices into (dev, holdout) strictly grouped by game or fight.

    No two roots sharing the same `game_id` (or `fight_id`) can cross splits.
    """
    if not 0.0 < holdout_fraction < 1.0:
        raise ValueError("holdout_fraction must lie strictly in (0, 1)")
    dev: list[int] = []
    holdout: list[int] = []
    dev_groups: set[Any] = set()
    holdout_groups: set[Any] = set()
    dev_fights: set[Any] = set()
    holdout_fights: set[Any] = set()

    for idx, rec in enumerate(bank.roots_meta):
        if group_key not in rec:
            raise KeyError(f"root {idx} missing split key {group_key!r}")
        gid = rec[group_key]
        fid = rec.get("fight_id", gid)
        digest = hashlib.sha256(f"{seed}:{group_key}:{gid}".encode("utf-8")).digest()
        u = int.from_bytes(digest[:8], "little") / float(1 << 64)
        if u < holdout_fraction:
            holdout.append(idx)
            holdout_groups.add(gid)
            holdout_fights.add(fid)
        else:
            dev.append(idx)
            dev_groups.add(gid)
            dev_fights.add(fid)

    if not dev_groups.isdisjoint(holdout_groups):
        raise AssertionError(f"split leakage on {group_key}")
    if not dev_fights.isdisjoint(holdout_fights):
        raise AssertionError("split leakage across fight_id")
    return dev, holdout
