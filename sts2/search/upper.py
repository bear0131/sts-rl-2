"""Exact, bounded raw-network memoization owned by one collection.

Keys contain canonical input bytes plus physical execution widths, never tree,
environment or worldline identity. They do not stand for simulator equivalence.
"""

from collections import OrderedDict
import time

import numpy as np
import torch

from .inference import CombatLeafGraphs


CACHE_METRICS = (
    "requests",
    "misses",
    "hits",
    "batch_duplicates",
    "evictions",
    "bytes",
    "peak_bytes",
    "key_seconds",
    "forward_seconds",
)
GRAPH_METRICS = (
    "captures",
    "hits",
    "evictions",
    "cached_graphs",
    "capture_seconds",
    "copy_seconds",
    "output_seconds",
)
ROLLOUT_INFERENCE_METRICS = (
    *(f"{side}_cache_{key}" for side in ("upper", "lower") for key in CACHE_METRICS),
    *(f"upper_graph_{key}" for key in GRAPH_METRICS),
    "outer_settlement_seconds",
    "upper_prepare_seconds",
    "outer_overlap_batches",
    "outer_overlap_rows",
    "outer_exit_rows",
    "outer_value_seconds",
    "outer_value_rows",
    "outer_value_batches",
)


class _UnifiedUpperCore:
    """Static, all-upper forward consumed by the existing graph transport."""

    def __init__(self, core):
        self.core = core

    @property
    def training(self):
        return self.core.training

    def combat_actor_critic(self, observations, *, active_relic_width):
        return (
            self.core.upper_actor(observations, compact=False),
            self.core.upper_critic(observations, compact=False),
        )


class UpperPolicyInference:
    """One collection's upper inference; no graph state enters a checkpoint.

    CUDA unified-upper batches of at most 64 rows use bounded graphs.
    Deck consumers use the same transport for cached context and dynamic heads.
    Other devices and older policies retain their existing prediction path.
    The caller owns phase scheduling and categorical sampling, as before.
    """

    def __init__(
        self, core, device, *, context_bytes=128 * 1024**2, worker_snapshot=False
    ):
        self.core, self.device = core, device
        self.graphs = None
        self.closed = False
        self.deck = None
        if getattr(core, "model_contract", None) == "deck-latent-combat-v1":
            self.deck = _DeckConsumers(core, device, context_bytes)
            if worker_snapshot:
                # The full480 child exclusively owns this verified policy until shutdown.
                self.deck._check_weights()
                self.deck.worker_snapshot = True
        if (
            torch.device(device).type == "cuda"
            and getattr(getattr(core, "upper_config", None), "architecture", None)
            == "upper-latent-actions-v1"
        ):
            self.graphs = CombatLeafGraphs(
                _UnifiedUpperCore(core),
                device,
                amp="off",
                capacity=8,
                batch_multiple=8,
                compile_forward=False,
                device_outputs=True,
            )

    def __enter__(self):
        if self.closed:
            raise RuntimeError("upper inference collection already closed")
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.closed = True
        if self.graphs is not None:
            self.graphs.clear()
        if self.deck is not None:
            self.deck.close()

    def __call__(self, observations, *, with_search_context=False):
        if self.closed:
            raise RuntimeError("upper inference collection already closed")
        if self.deck is not None:
            return self.deck(observations, with_search_context=with_search_context)
        if with_search_context:
            raise ValueError("search context requires a deck consumer")
        from sts2.game import vocab as V
        from .support import observation_as_tensor

        count = len(observations["phase"])
        if (
            self.graphs is None
            or count > 64
            or np.any(observations["phase"] == V.PHASE_VOCAB_INDEX["combat"])
        ):
            with torch.inference_mode():
                return self.core.actor_critic(
                    observation_as_tensor(observations, self.device)
                )
        logits, values = self.graphs(observations, None)
        # Keep the existing device-side masking/log-probability computation and
        # per-game CPU categorical RNG. These small tensors own their storage.
        return logits, values[:, None]

    def statistics(self):
        if self.deck is not None:
            return self.deck.statistics()
        values = (
            self.graphs.statistics()
            if self.graphs is not None
            else dict.fromkeys(GRAPH_METRICS, 0)
        )
        return {f"upper_graph_{key}": values[key] for key in GRAPH_METRICS}

    def search_context_arrays(self, observations):
        if self.closed or self.deck is None:
            raise RuntimeError("search context requires an open deck consumer")
        _, combat, anchor = self.deck.context(observations)
        return combat, anchor

    def search_context(self, observations):
        """The current consumer's frozen context, shared by its branch rows."""
        from sts2.decision.deck_latent import SearchContext

        combat, anchor = self.search_context_arrays(observations)
        return SearchContext(
            torch.as_tensor(combat, device=self.device),
            torch.as_tensor(anchor, device=self.device),
        )

    def anchor_values(self, observations, projected_context):
        """Completion consumers reuse the exact anchor cache and static projection."""
        if self.closed or self.deck is None:
            raise RuntimeError("anchor values require an open deck consumer")
        self.deck._check_weights()
        inputs = dict(observations, _anchor_context=projected_context)
        # Limit temporary host keys while deduplicating leaves across GPU batches.
        batch_rows = 4096
        count = len(projected_context)
        if count <= batch_rows:
            return self.deck.anchor_values(inputs)
        return np.concatenate(
            [
                self.deck.anchor_values(
                    {k: v[i : i + batch_rows] for k, v in inputs.items()}
                )
                for i in range(0, count, batch_rows)
            ]
        )


class ExactInputCache:
    def __init__(self, max_bytes):
        if max_bytes < 0:
            raise ValueError("cache capacity must be nonnegative")
        self.max_bytes = max_bytes
        self.entries = OrderedDict()
        self.scopes = OrderedDict()
        self.next_scope = 0
        self.stats = dict.fromkeys(CACHE_METRICS, 0)

    def clear(self):
        self.entries.clear()
        self.scopes.clear()
        self.next_scope = 0
        self.stats["bytes"] = 0

    def forward(self, observations, forward, *, namespace=()):
        started = time.perf_counter()
        count = len(next(iter(observations.values())))
        if not count or any(len(v) != count for v in observations.values()):
            raise ValueError("cache inputs require an equal nonempty batch")
        if self.max_bytes == 0:
            self.stats["requests"] += count
            self.stats["misses"] += count
            result = forward(observations)
            self.stats["forward_seconds"] += time.perf_counter() - started
            return result
        schema = tuple(
            (k, v.shape[1:], v.dtype.str) for k, v in sorted(observations.items())
        )
        # Batch-wise packing avoids a Python field loop for every leaf. Python
        # bytes keys use hash tables with full equality on collision.
        columns = [
            np.ascontiguousarray(observations[k]).view(np.uint8).reshape(count, -1)
            for k, _, _ in schema
        ]
        packed = np.concatenate(columns, axis=1)
        scope = (namespace, schema)
        if scope not in self.scopes:
            if len(self.scopes) >= 64:
                self.scopes.popitem(last=False)
            # Hash the full schema once per batch, not once per row lookup.
            # Never recycle a number while an older entry can still exist.
            self.scopes[scope] = self.next_scope
            self.next_scope += 1
        scope = self.scopes[scope]
        keys = [(scope, row.tobytes()) for row in packed]
        found, missing, pending = {}, [], {}
        for i, key in enumerate(keys):
            if key in self.entries:
                self.entries.move_to_end(key)
                found[i] = self.entries[key][0]
                self.stats["hits"] += 1
            elif key in pending:
                self.stats["batch_duplicates"] += 1
            else:
                pending[key] = len(missing)
                missing.append(i)
        self.stats["requests"] += count
        self.stats["misses"] += len(missing)
        self.stats["key_seconds"] += time.perf_counter() - started
        if missing:
            started = time.perf_counter()
            logits, values = forward({k: v[missing] for k, v in observations.items()})
            results = np.concatenate(
                (
                    np.asarray(logits, np.float32),
                    np.asarray(values, np.float32).reshape(-1, 1),
                ),
                axis=1,
            )
            self.stats["forward_seconds"] += time.perf_counter() - started
            for i, result in zip(missing, results, strict=True):
                value = result.copy()
                key = keys[i]
                # Conservative allowance for entry/key/index Python objects.
                cost = len(key[1]) + value.nbytes + 512
                if cost <= self.max_bytes:
                    while self.entries and self.stats["bytes"] + cost > self.max_bytes:
                        _, (_, removed) = self.entries.popitem(last=False)
                        self.stats["bytes"] -= removed
                        self.stats["evictions"] += 1
                    self.entries[key] = value, cost
                    self.stats["bytes"] += cost
                    self.stats["peak_bytes"] = max(
                        self.stats["peak_bytes"], self.stats["bytes"]
                    )
        # Results own their memory; later mutation, eviction or graph replay
        # cannot modify the cache or a previously returned search response.
        output = np.stack(
            [
                found[i] if i in found else results[pending[key]]
                for i, key in enumerate(keys)
            ]
        )
        return output[:, :-1], output[:, -1]


class _DeckForward:
    """Only tensor interfaces for the old graph executor; no scheduling here."""

    inference_scratch_only = True

    def __init__(self, core, context=False):
        self.core, self.context = core, context

    @property
    def training(self):
        return self.core.training

    def prepare_inference_cache(self):
        self.core.combat.inference_card_table()

    def combat_actor_critic(self, obs, *, active_relic_width):
        core = self.core
        if self.context:
            z = core.context(
                obs,
                active_widths=active_relic_width[:2],
                packed_width=active_relic_width[2]
                if len(active_relic_width) == 3
                else None,
            )
            return torch.cat(
                (
                    z,
                    core.combat.context_projection(z),
                    core.anchor.context_projection(z),
                ),
                -1,
            ), z.new_zeros(len(z), 1)
        phase, anchor, deck_width, relic_width, choice_width = active_relic_width
        from sts2.game import vocab as V, native_actions as C

        if anchor:
            value = core.anchor_with_context(obs, obs["_anchor_context"])
            return value.new_empty(len(value), 0), value
        if phase == V.PHASE_VOCAB_INDEX["combat"]:
            return core.combat(dict(obs, _choice_width=choice_width))[:2]
        from sts2.decision.shared_wholerun import MERGED_UPPER_PHASE

        widths = (
            (deck_width, relic_width, choice_width)
            if phase == MERGED_UPPER_PHASE
            else (deck_width, relic_width)
        )
        return core.overworld(
            obs, core.upper_tokenizer, phase, upper_active_widths=widths
        )


def _observed_width(values):
    """Retain interior slots, including legal candidates whose card ID is PAD."""
    present = np.asarray(values, bool).any(axis=0)
    return max(1, int(np.flatnonzero(present)[-1]) + 1 if present.any() else 1)


def anchor_relic_width(ids):
    """Keep interior empty slots and use the same graph width for adjacent inventory sizes."""
    return min(ids.shape[1], max(16, 1 << (_observed_width(ids) - 1).bit_length()))


class _DeckConsumers:
    """Current model heads on the original exact cache and graph transport.

    The large encoder and both static projections are memoized together.
    Dynamic HP, counters, piles and candidate slots only reach the small heads.
    All cached rows and returned results have independent storage.
    """

    def __init__(self, core, device, context_bytes):
        if context_bytes <= 0:
            raise ValueError("deck sampling requires a positive context cache capacity")
        self.core, self.device = core, device
        self.cache = ExactInputCache(context_bytes)
        try:
            import slaythespire as sts
        except ModuleNotFoundError as error:
            if error.name != "slaythespire":
                raise
            sts = None
        self.native_anchor_cache = getattr(sts, "array_value_cache_version", 0) == 1
        self.anchor_cache = (
            sts.UpperValueRuntime(context_bytes, 8)
            if self.native_anchor_cache
            else ExactInputCache(context_bytes)
        )
        self.encoder = _DeckForward(core, context=True)
        self.head = _DeckForward(core)
        self.enc_graphs = self.head_graphs = self.anchor_graphs = None
        self.versions = self.addresses = None
        self.registrations, self.tensors = (), ()
        self.anchor_groups = OrderedDict()
        self.next_anchor_group = 0
        self.worker_snapshot = False
        if torch.device(device).type == "cuda":
            self.enc_graphs = CombatLeafGraphs(
                self.encoder,
                device,
                amp="off",
                capacity=32,
                batch_multiple=8,
                compile_forward=False,
            )
            self.head_graphs = CombatLeafGraphs(
                self.head,
                device,
                amp="off",
                # The old unified head needed eight batch buckets. Current
                # phase/choice/width specializations need several such sets;
                # retain their graphs in one bounded, shared scratch pool.
                capacity=256,
                batch_multiple=8,
                compile_forward=False,
                device_outputs=True,
            )
            self.anchor_graphs = CombatLeafGraphs(
                self.head,
                device,
                amp="off",
                capacity=32,
                batch_multiple=64,
                compile_forward=False,
                device_outputs=True,
            )

    def _check_weights(self):
        if self.core.training or torch.is_grad_enabled():
            raise RuntimeError(
                "deck collection requires frozen inference without gradients"
            )
        if self.worker_snapshot:
            return
        # Keep checking replacements, additions and mutable tensor versions,
        # without recursively rebuilding every qualified parameter name for
        # every root and completion batch. Registration dictionaries are the
        # Module boundary; any changed binding rebuilds this owned inventory.
        if not self.registrations or any(
            getattr(module, name) is not registry
            or tuple(registry) != keys
            or tuple(map(id, registry.values())) != identities
            for module, name, registry, keys, identities in self.registrations
        ):
            self.registrations = tuple(
                (
                    module,
                    name,
                    getattr(module, name),
                    tuple(getattr(module, name)),
                    tuple(map(id, getattr(module, name).values())),
                )
                for module in self.core.modules()
                for name in ("_parameters", "_buffers", "_modules")
            )
            self.tensors = tuple(self.core.parameters()) + tuple(self.core.buffers())
        tensors = self.tensors
        addresses = tuple((id(p), p.data_ptr(), p.device, p.dtype) for p in tensors)
        versions = tuple(p._version for p in tensors)
        if addresses != self.addresses:
            for graphs in (self.enc_graphs, self.head_graphs, self.anchor_graphs):
                if graphs is not None:
                    graphs.clear()
        if addresses != self.addresses or versions != self.versions:
            self.cache.clear()
            self.anchor_cache.clear()
        self.addresses, self.versions = addresses, versions

    def _forward(self, forward, graphs, obs, signature):
        if graphs is not None:
            return graphs(obs, signature)
        tensors = {k: torch.as_tensor(v, device=self.device) for k, v in obs.items()}
        logits, values = forward.combat_actor_critic(
            tensors, active_relic_width=signature
        )
        return logits.float().cpu().numpy(), values.float().flatten().cpu().numpy()

    def context(self, obs):
        self._check_weights()
        static = {k: np.asarray(obs[k]) for k in self.core.context.keys}
        width = self.core.combat.context_projection.in_features
        combat_width = self.core.combat.context_projection.out_features
        anchor_width = self.core.anchor.context_projection.out_features
        row_cost = (
            sum(v[0].nbytes for v in static.values())
            + (width + combat_width + anchor_width + 1) * 4
            + 512
        )
        if self.cache.max_bytes < row_cost:
            raise ValueError("context cache cannot hold even one complete context row")

        def encode(missing):
            widths = (
                _observed_width(missing["deck_ids"]),
                _observed_width(missing["relics"]),
            )
            missing, widths = _upper_graph_inputs(
                missing,
                widths,
                (missing["deck_ids"].shape[1], missing["relics"].shape[1]),
            )
            if not self.worker_snapshot:
                keep = (
                    1
                    + (missing["deck_ids"] != 0).sum(1)
                    + (missing["relics"] != 0).sum(1)
                    + (
                        (missing["map_full_rooms"] != 0)
                        | missing["map_full_features"].any(-1)
                    ).sum(1)
                )
                # Stable compaction keeps every visible token and its original role.
                # Power-of-two widths bound graph variants without a device readback.
                packed_width = min(
                    1 + sum(widths) + missing["map_full_rooms"].shape[1],
                    1 << (int(keep.max()) - 1).bit_length(),
                )
                widths = (*widths, packed_width)
            return self._forward(self.encoder, self.enc_graphs, missing, widths)

        encoded, _ = self.cache.forward(static, encode)
        return (
            encoded[:, :width],
            encoded[:, width : width + combat_width],
            encoded[:, width + combat_width :],
        )

    def __call__(self, obs, *, with_search_context=False):
        from sts2.game import vocab as V, native_actions as C
        from sts2.game.encode import upper_observation_keys
        from .observations import COMBAT_OBSERVATION_KEYS

        run, combat, anchor = self.context(obs)
        batch = dict(
            obs, _run_context=run, _combat_context=combat, _anchor_context=anchor
        )
        phases = np.asarray(obs["phase"]).reshape(-1)
        from sts2.decision.shared_wholerun import MERGED_UPPER_PHASE

        routes = phases.copy()
        if self.core.map_dag_enabled and "upper_public_context" in obs:
            ordinary = (phases != V.PHASE_VOCAB_INDEX["combat"]) & (
                phases != V.PHASE_VOCAB_INDEX["card_select"]
            )
            if np.unique(phases[ordinary]).size > 1:
                routes[ordinary] = MERGED_UPPER_PHASE
        anchored = np.asarray(obs["combat_exit_anchor"], bool).any(axis=1)
        logits = torch.empty((len(phases), C.AUTOREGRESSIVE_SIZE), device=self.device)
        values = torch.empty(len(phases), device=self.device)
        for phase in np.unique(routes):
            for at_anchor in (
                (False, True) if phase == V.PHASE_VOCAB_INDEX["combat"] else (False,)
            ):
                rows = np.flatnonzero((routes == phase) & (anchored == at_anchor))
                if not len(rows):
                    continue
                data = {k: v[rows] for k, v in batch.items()}
                if phase == V.PHASE_VOCAB_INDEX["combat"]:
                    data, _ = _upper_graph_inputs(
                        data,
                        (data["deck_ids"].shape[1], _observed_width(data["relics"])),
                        (data["deck_ids"].shape[1], data["relics"].shape[1]),
                    )
                    pick = C.JOINT_PICK - C.JOINT_END
                    required = (data["select_native_indices"] > 0) | data[
                        "combat_legal"
                    ][:, pick : pick + data["select_native_indices"].shape[1]].astype(
                        bool
                    )
                    # These small heads never consume deck/relic encoder widths.
                    # Including them used to evict an otherwise identical graph.
                    # The model already pads choices in groups of eight.
                    width = min(
                        required.shape[1], (_observed_width(required) + 7) // 8 * 8
                    )
                    signature = (int(phase), at_anchor, 0, 0, width)
                    keys = COMBAT_OBSERVATION_KEYS | {
                        "_combat_context",
                        "_anchor_context",
                        "pile_upgraded_counts",
                        "pile_upgrade_sums",
                    }
                else:
                    widths = (
                        _observed_width(data["deck_ids"]),
                        _observed_width(data["relics"]),
                    )
                    data, widths = _upper_graph_inputs(
                        data,
                        widths,
                        (data["deck_ids"].shape[1], data["relics"].shape[1]),
                    )
                    union_width = (
                        self.core.overworld.encoder.merged_width(data)
                        if phase == MERGED_UPPER_PHASE
                        else 0
                    )
                    signature = (int(phase), False, *widths, union_width)
                    keys = upper_observation_keys(phase, data) | {"_run_context"}
                    if phase == MERGED_UPPER_PHASE:
                        for screen in (
                            "combat_reward",
                            "map",
                            "shop",
                            "boss_relic",
                            "event",
                        ):
                            keys |= upper_observation_keys(
                                V.PHASE_VOCAB_INDEX[screen], data
                            )
                data = {key: value for key, value in data.items() if key in keys}
                index = torch.as_tensor(rows, device=self.device)
                if at_anchor:
                    value = self.anchor_values(data)
                    logits[index] = 0
                else:
                    out, value = self._forward(
                        self.head, self.head_graphs, data, signature
                    )
                    logits[index] = torch.as_tensor(out, device=self.device)
                values[index] = torch.as_tensor(value, device=self.device)
        if with_search_context:
            # The FIFO response owns these CPU arrays. Reuse this forward's
            # exact projections instead of a second lookup and GPU round trip.
            return logits, values[:, None], (combat, anchor)
        return logits, values[:, None]

    def _score_anchor_misses(self, missing):
        from sts2.game import vocab as V

        width = anchor_relic_width(missing["relics"])
        missing = dict(
            missing,
            relics=missing["relics"][:, :width],
            relic_counters=missing["relic_counters"][:, :width],
        )
        values = np.empty(len(missing["relics"]), dtype=np.float32)
        for start in range(0, len(values), 256):
            window = slice(start, start + 256)
            batch = {key: rows[window] for key, rows in missing.items()}
            _, value = self._forward(
                self.head,
                self.anchor_graphs,
                batch,
                (V.PHASE_VOCAB_INDEX["combat"], True, 0, 0, 0),
            )
            if isinstance(value, torch.Tensor):
                value = value.cpu().numpy()
            values[window] = value.reshape(-1)
        return values

    def grouped_anchor_values(self, packed, owners, contexts, relics, run_keys):
        """Pack shared root inputs once and expand them only for uncached leaves."""
        assert self.worker_snapshot and self.native_anchor_cache
        group_ids = []
        for fields in zip(contexts, relics, run_keys, strict=True):
            key = tuple(
                (field.dtype.str, field.shape, field.tobytes()) for field in fields
            )
            if key in self.anchor_groups:
                self.anchor_groups.move_to_end(key)
            else:
                if len(self.anchor_groups) == 4096:
                    self.anchor_groups.popitem(last=False)
                # Cached leaves can outlive this table entry. Never recycle its ID.
                self.anchor_groups[key] = self.next_anchor_group
                self.next_anchor_group += 1
            group_ids.append(self.anchor_groups[key])
        group_ids = np.asarray(group_ids, dtype=np.int64)
        order = np.argsort(group_ids)
        sorted_ids = group_ids[order]

        def score(missing):
            rows = order[np.searchsorted(sorted_ids, missing.pop("context_id"))]
            return self._score_anchor_misses(
                dict(
                    missing,
                    _anchor_context=contexts[rows],
                    relics=relics[rows],
                    run_keys=run_keys[rows],
                )
            )

        values = np.empty(len(packed), dtype=np.float32)
        for start in range(0, len(packed), 4096):
            window = slice(start, start + 4096)
            raw = packed[window]
            inputs = dict(
                player_scalars=raw[:, :2],
                potions=raw[:, 2:7].astype(np.int64),
                gold=raw[:, 7:8],
                combat_exit_anchor=raw[:, 8:10],
                relic_counters=raw[:, 10:],
                context_id=group_ids[owners[window]],
            )
            values[window] = self.anchor_cache.forward_arrays(inputs, score)
        return values

    def anchor_values(self, data):
        keys = (
            "player_scalars",
            "potions",
            "relics",
            "relic_counters",
            "_anchor_context",
            *self.core.anchor.dynamic_keys,
        )
        inputs = {k: np.asarray(data[k]) for k in keys}
        inputs["player_scalars"] = inputs["player_scalars"][:, :2]
        if self.native_anchor_cache:
            return self.anchor_cache.forward_arrays(inputs, self._score_anchor_misses)

        def score(missing):
            values = self._score_anchor_misses(missing)
            return np.empty((len(values), 0), np.float32), values

        _, values = self.anchor_cache.forward(inputs, score)
        return values

    def statistics(self):
        stats = {
            f"context_cache_{key}": value for key, value in self.cache.stats.items()
        }
        stats.update(
            {
                f"anchor_cache_{key}": value
                for key, value in self.anchor_cache.stats.items()
            }
        )
        for name, graphs in (
            ("context", self.enc_graphs),
            ("upper", self.head_graphs),
            ("anchor", self.anchor_graphs),
        ):
            values = (
                graphs.statistics()
                if graphs is not None
                else dict.fromkeys(GRAPH_METRICS, 0)
            )
            stats.update({f"{name}_graph_{key}": values[key] for key in GRAPH_METRICS})
        return stats

    def close(self):
        for graphs in (self.enc_graphs, self.head_graphs, self.anchor_graphs):
            if graphs is not None:
                graphs.clear()
        self.cache.clear()
        self.anchor_cache.clear()
        self.anchor_groups.clear()


class _UpperPhaseCore:
    def __init__(self, teacher, value_only=False):
        self.teacher = teacher
        self.value_only = value_only

    @property
    def training(self):
        return self.teacher.training

    def combat_actor_critic(self, observations, *, active_relic_width):
        phase, deck, relics = active_relic_width
        if self.value_only:
            values = self.teacher.forward_phase_values(
                observations, phase, (deck, relics)
            )
            return values.new_empty((len(values), 0)), values
        return self.teacher.forward_phase(observations, phase, (deck, relics))


def _upper_graph_inputs(observations, widths, capacities):
    """Group masked padding widths so small deck changes do not recapture.

    Token IDs, positions and counters stay intact. Only already masked PAD
    tokens are added, within the frozen checkpoint's positional capacity.
    """
    padded = tuple(
        min(cap, max(minimum, 1 << (width - 1).bit_length()))
        for width, cap, minimum in zip(widths, capacities, (16, 4), strict=True)
    )
    result = dict(observations)
    for keys, width, target in zip(
        (
            ("deck_ids", "deck_upgrades", "outer_deck_misc"),
            ("relics", "relic_counters"),
        ),
        widths,
        padded,
        strict=True,
    ):
        for key in keys:
            if key not in observations:
                continue
            result[key] = observations[key][:, :width]
            if width != target:
                result[key] = np.pad(result[key], ((0, 0), (0, target - width)))
    return result, padded
