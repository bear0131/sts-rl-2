"""SlayTheSpireEnv: the THIN, backend-agnostic Gymnasium env for a whole run.

This is the model's only interface (env-two-layer-abstraction): it wraps a THICK
backend env (`SimGameEnv` today, a future `RealGameEnv`) that speaks variable-
length *semantic actions*, and exposes the RL surface the policy wants — a fixed
`Discrete(N_ACTIONS)` action space + a per-step legal mask, and the structured
Dict observation. OBS_VERSION / ACTION_VERSION discipline lives HERE, at the one
seam a checkpoint is tied to.

It is the consumer of `action_space.py`'s autoregressive codec: a single env
`step(id)` advances a tiny sub-state machine. A targeted card play spans TWO
steps —

    step PLAY_CARD[h]   -> codec returns (None, pending=('play', h))   # no backend call
    step PICK_TARGET[t] -> codec returns ((COMBAT, encode_play(h,t)), None)  # NOW apply

so the thick layer (and the sim) only ever sees a COMPLETE semantic action. The
in-between step yields the same obs with reward 0 and the next mask (only the
legal targets lit), and `obs['arg_step']` flips to `pick_target` so the model
knows why the menu changed.

A second multi-step shape is the combat MULTI card-select (Exhaust Many / Gamble,
action_design §1.1): one Action resolves the WHOLE screen with a hand-index
bitset, so the thin env SELECTS hand cards monotonically and CONFIRMS once —

    step PICK_CARD[h]      -> add hand card h to the pending set (no backend call;
                              arg_step = pick_hand; selected cards become illegal)
    step CONFIRM_SELECT    -> emit (MULTI_SELECT, chosen_idxs) to the backend

The pending set rides in obs as select_hand_mask (OBS_VERSION 6) so the
feed-forward policy sees what it has already selected (mask != obs discipline,
obs_design §0.5). The thin env reconciles its accumulator against the live screen
each step via the backend's select_descriptor(), so leaving the screen (the sim
dismissed it after confirm) clears the set.

Masking lib-agnostic, exactly like SimCombatEnv: we expose `action_masks()` and
let rl/train.py bridge it to sb3-contrib via ActionMasker.
"""

import copy
import hashlib
import time

import numpy as np
import gymnasium as gym
from gymnasium import spaces



from . import native_actions as C
from sts2.game.combat_state import (
    combat_select_options,
    canonical_sim_potion,
    normalize_sim,
    normalize_sim_global,
    _POWER_DROP,
    _sim_card_id,
    _sim_monster_id,
)

from . import action_space as A
from . import actions
from . import combat_env
from . import encode
from . import game_actions as ga
from . import intents
from .vocab import ARG_STEP_VOCAB_INDEX
from .boss_value import context_value_mode
from .game_env import SimGameEnv


_UNCACHED = object()
_NOSL_COMPACT_LAYOUT = _UNCACHED
_NOSL_COMPACT_LUT = _UNCACHED
_NOSL_COMPACT_EMPTY = _UNCACHED
_NOSL_CARD_STATS = _UNCACHED
_NOSL_ROOT_GLOBAL_FIELDS = ('arg_step', 'ascension', 'character', 'gold',
                            'combat_is_boss', 'run_keys', 'relics', 'relic_counters')


def _nosl_compact_layout():
    """Load the native compact layout once, keeping vocab remaps off the leaf loop."""
    global _NOSL_COMPACT_LAYOUT
    if _NOSL_COMPACT_LAYOUT is _UNCACHED:
        try:
            import slaythespire as sts

            _NOSL_COMPACT_LAYOUT = dict(sts.nosl_compact_layout())
        except (AttributeError, ImportError, RuntimeError):
            _NOSL_COMPACT_LAYOUT = None
    return _NOSL_COMPACT_LAYOUT


def _nosl_compact_lut():
    """Build native enum -> model-vocab lookup arrays once per process."""
    global _NOSL_COMPACT_LUT
    if _NOSL_COMPACT_LUT is not _UNCACHED:
        return _NOSL_COMPACT_LUT
    layout = _nosl_compact_layout()
    if layout is None:
        _NOSL_COMPACT_LUT = None
        return None
    if layout.get("version") != 9 or layout.get("observation_version") != encode.OBS_VERSION:
        raise RuntimeError("observation v20 requires matching native compact layout v9; rebuild the simulator")
    if layout.get("grid_selection_slots") != 2 or encode.SELECT_PICK_SLOTS < 2:
        raise RuntimeError("native pending GRID selection capacity mismatch")
    from sts2.game.entity_ids import (
        LIVE_RELIC_STATE_FIELDS, LIVE_RELIC_COUNTER_MODULI, LIVE_RELIC_COUNTER_STOP_TURNS,
        COMPACT_PLAYER_SCALAR_FIELDS,
    )
    if tuple(layout.get('player_scalar_fields', ())) != tuple(COMPACT_PLAYER_SCALAR_FIELDS):
        raise RuntimeError("native player scalar field word table is incomplete or reordered")
    live_relic_names = tuple(layout.get("live_relic_names", ()))
    if live_relic_names != tuple(LIVE_RELIC_STATE_FIELDS):
        raise RuntimeError("native live-relic flag word table is incomplete or reordered")
    live_relics = tuple(encode._LIVE_RELIC_COUNTER)
    live_counter_columns = tuple(
        -5 if name == "NeowsBlessing" else -4 if name == "Pocketwatch" else encode.COMBAT_COUNTER_KEYS.index(encode._LIVE_RELIC_COUNTER[name])
        if name not in live_relic_names and encode._LIVE_RELIC_COUNTER[name] != "$turn" else
        -3 if encode._LIVE_RELIC_COUNTER[name] == "$turn" else -1 - live_relic_names.index(name)
        for name in live_relics
    )

    def _power_name(name):
        # Simulator enum names are intentionally normalized the same way as
        # bridge.schemas.combat_state._powers_sim().
        return {"Weak": "Weakened", "Enrage": "Anger"}.get(name, name)

    monster_lut = np.zeros(len(layout.get("monster_names", ())), dtype=np.int64)
    for native, name in enumerate(layout.get("monster_names", ())):
        if native == 0:
            continue
        canonical = _sim_monster_id(str(name))
        monster_lut[native] = encode._idx(
            encode.V.MONSTER_VOCAB_INDEX, canonical
        )
    move_names = tuple(str(name) for name in layout.get("move_names", ()))
    move_categories = tuple(layout.get("move_intent_categories", ()))
    if not move_names or len(move_categories) != len(move_names):
        raise RuntimeError("native compact layout omits the monster-move word table")
    move_lut = np.zeros(len(move_names), dtype=np.int64)
    for native, name in enumerate(move_names):
        if native == 0:
            if name != "INVALID":
                raise RuntimeError("native monster-move sentinel is not INVALID")
            continue
        move_lut[native] = encode._idx(encode.V.MOVE_VOCAB_INDEX, name)
        category = move_categories[native]
        expected = encode.V.INTENT_CATEGORY_INDEX[intents.derive(name, 0)]
        if type(category) is not int or category != expected:
            raise RuntimeError(
                "native monster-move intent word table disagrees with Python: "
                f"{name!r} native={category!r} expected={expected}"
            )
    select_context_names = tuple(
        str(name) for name in layout.get("select_context_names", ())
    )
    if not select_context_names or select_context_names[0] != "INVALID":
        raise RuntimeError("native compact layout omits the selection-context word table")
    select_context_lut = np.zeros(len(select_context_names), dtype=np.int64)
    for native, name in enumerate(select_context_names):
        if native == 0:
            continue
        select_context_lut[native] = encode._idx(
            encode.V.SELECT_CONTEXT_VOCAB_INDEX, name
        )
    potion_lut = np.zeros(len(layout.get("potion_names", ())), dtype=np.int64)
    for native, name in enumerate(layout.get("potion_names", ())):
        # Zero is reserved for structurally absent slots beyond potionCapacity;
        # live physical slots are validated by the native packer.  Only the
        # explicit EMPTY_POTION_SLOT identity maps to model PAD.
        if native == 0 or str(name) == "EMPTY_POTION_SLOT":
            continue
        potion_lut[native] = encode._idx(
            encode.V.POTION_VOCAB_INDEX, str(name)
        )
    card_lut = np.zeros(len(layout.get("card_names", ())), dtype=np.int64)
    language_card_index = np.full(len(card_lut), -1, dtype=np.int32)
    for native, name in enumerate(layout.get("card_names", ())):
        if native == 0:
            continue
        canonical = _sim_card_id(str(name))
        card_lut[native] = encode._card_id_idx(canonical)
        if canonical in encode.LANGUAGE_CARDS:
            language_card_index[native] = card_lut[native]
    # Compact pile histograms currently use native CardId columns directly.
    # Preserve that ABI only when the complete exported word table proves the
    # frozen canonical order identical; a future enum reorder must require an
    # explicit transport migration instead of silently relabeling every pile.
    if not np.array_equal(card_lut, np.arange(len(encode.CARD_VOCAB))):
        raise RuntimeError("native pile histogram order differs from the canonical card word table")
    player_status_lut = np.full(
        len(layout.get("player_status_names", ())), -1, dtype=np.int64
    )
    for native, name in enumerate(layout.get("player_status_names", ())):
        canonical = _power_name(str(name))
        if canonical in _POWER_DROP or canonical == "INVALID":
            continue
        player_status_lut[native] = encode._idx(
            encode.V.PLAYER_BUFF_VOCAB_INDEX, canonical
        )
    monster_status_lut = np.full(
        len(layout.get("monster_status_names", ())), -1, dtype=np.int64
    )
    for native, name in enumerate(layout.get("monster_status_names", ())):
        canonical = _power_name(str(name))
        if canonical in _POWER_DROP or canonical == "INVALID":
            continue
        monster_status_lut[native] = encode._idx(
            encode.V.MONSTER_BUFF_VOCAB_INDEX, canonical
        )

    def status_columns(mapping, width):
        # Preserve the scalar decoder's last-write-wins rule if native aliases
        # ever map to one model status, without repeated advanced-index writes.
        sources = {int(target): native for native, target in enumerate(mapping)
                   if 0 <= target < width}
        return (np.asarray(list(sources.values()), dtype=np.intp),
                np.asarray(list(sources), dtype=np.intp))

    _NOSL_COMPACT_LUT = {
        "layout": layout,
        "monster": monster_lut,
        "move": move_lut,
        "select_context": select_context_lut,
        "potion": potion_lut,
        "card": card_lut,
        "live_relic_ids": np.asarray([
            encode._idx(encode.V.RELIC_VOCAB_INDEX, name) for name in live_relics
        ], dtype=np.int64),
        "live_relic_counter_columns": np.asarray(live_counter_columns, dtype=np.int64),
        "live_relic_counter_moduli": np.asarray([LIVE_RELIC_COUNTER_MODULI.get(name, 0) for name in live_relics], dtype=np.int64),
        "live_relic_counter_stop_turns": np.asarray([LIVE_RELIC_COUNTER_STOP_TURNS.get(name, 0) for name in live_relics], dtype=np.int64),
        "language_card_index": language_card_index,
        "player_status": player_status_lut,
        "monster_status": monster_status_lut,
        "player_status_columns": status_columns(
            player_status_lut, encode.V.PLAYER_BUFF_VEC),
        "monster_status_columns": status_columns(
            monster_status_lut, encode.V.MONSTER_BUFF_VEC),
        "binary_counters": np.asarray([
            index for index, name in enumerate(encode.COMBAT_COUNTER_KEYS)
            if name in encode._BINARY_COMBAT_COUNTERS
        ], dtype=np.intp),
    }
    return _NOSL_COMPACT_LUT


def _nosl_compact_empty(*, card_language=False):
    """Return cached single-observation shapes for packed batch allocation."""
    global _NOSL_COMPACT_EMPTY
    if _NOSL_COMPACT_EMPTY is _UNCACHED:
        _NOSL_COMPACT_EMPTY = {
            False: encode._empty_combat(),
            True: encode._empty_combat(card_language=True),
        }
    return _NOSL_COMPACT_EMPTY[bool(card_language)]


def _nosl_card_stats(min_upgrades=128):
    """Precompute static Ironclad card damage/block for packed leaf decode.

    Native leaves already carry card ids and upgrade counts.  Looking up the
    two printed fields through ``card_numbers`` in a Python row/slot loop was
    needlessly expensive at million-leaf search volumes, so build a small
    canonical-vocab LUT once and gather it with NumPy instead.
    """
    global _NOSL_CARD_STATS
    required = max(128, int(min_upgrades))
    if required > 32768:
        raise RuntimeError(
            f"native card upgrade count exceeds int16 storage: {required - 1}"
        )
    if (_NOSL_CARD_STATS is not _UNCACHED
            and _NOSL_CARD_STATS["damage"].shape[1] >= required):
        return _NOSL_CARD_STATS
    max_upgrades = required
    damage = np.zeros((len(encode.CARD_VOCAB), max_upgrades), dtype=np.float32)
    block = np.zeros_like(damage)
    for card_index, card_id in enumerate(encode.CARD_VOCAB):
        base = encode.card_numbers(card_id, 0)
        upgraded = encode.card_numbers(card_id, 1)
        if base is None:
            continue
        if upgraded is None:
            raise RuntimeError(
                f"printed-card table has base data but no upgraded row: {card_id!r}"
            )
        damage[card_index, 0] = float(base[1])
        block[card_index, 0] = float(base[2])
        if max_upgrades > 1:
            damage[card_index, 1:] = float(upgraded[1])
            block[card_index, 1:] = float(upgraded[2])
        if card_id == "Searing Blow":
            levels = np.arange(max_upgrades, dtype=np.float64)
            values = levels * (levels + 7.0) / 2.0 + 12.0
            if np.any(values > np.finfo(np.float32).max):
                raise RuntimeError("Searing Blow damage exceeds observation precision")
            damage[card_index] = values.astype(np.float32)
    _NOSL_CARD_STATS = {"damage": damage, "block": block}
    return _NOSL_CARD_STATS


class SlayTheSpireEnv(gym.Env):
    """Thin gym.Env over a thick whole-run backend.

    backend_factory() -> a fresh thick env exposing reset/phase/obs_canonical/
    legal_semantic_actions/step/is_over (the SimGameEnv surface). Defaults to a
    sim-backed SimGameEnv; pass your own to swap backends without touching this
    layer."""

    metadata = {"render_modes": ["ansi"]}

    def __init__(self, backend_factory=None, character=None, ascension=0,
                 render_mode=None, global_map_view=False, upper_public_context=False,
                 card_language=False, combat_language=False,
                 deck_size_observation=False, neow_observation=False,
                 event_option_observation=False,
                 interactive_reasoning=False, combat_action_contract='legacy',
                 nosl_is_az_boss_transition_target=False, outer_return_context=False,
                 combat_value_objective=None, combat_exit_anchor=False, reward_flow='full',
                 deck_latent_context=False, combat_rules='standard-v1', split_targets=False):
        super().__init__()
        if combat_rules not in ('standard-v1', 'heavenly-punishment-v1'):
            raise ValueError('unsupported combat rules')
        self.combat_rules = combat_rules
        # Owned only by NativeSearchVecEnv during one synchronous step_wait.
        # Ordinary Gym/evaluation calls always construct their observation here.
        self._defer_combat_observation = False
        self._defer_normal_for_batch = False
        self._token_rollout_info = False
        self._combat_observation_pending = False
        self._step_observation_buffer = None
        self._step_observation_buffer_used = False
        self.deck_latent_context = bool(deck_latent_context)
        if deck_latent_context and (not combat_exit_anchor or not global_map_view or outer_return_context):
            raise ValueError('deck latent context requires anchors/public map and no legacy outer-return target')
        self.outer_return_context = bool(outer_return_context)
        from .outer_return import OBJECTIVE, SCALAR_OBJECTIVES, FINITE_OBJECTIVE, NORMALIZED_OBJECTIVE, MIXED_RAW_OBJECTIVE, MC_OBJECTIVE
        self.outer_return_monte_carlo = combat_value_objective == MC_OBJECTIVE
        self.outer_return_normalized = combat_value_objective == NORMALIZED_OBJECTIVE
        self.outer_return_mixed_raw = combat_value_objective == MIXED_RAW_OBJECTIVE
        self.outer_return_search_normalized = self.outer_return_normalized or self.outer_return_mixed_raw or self.outer_return_monte_carlo
        if self.outer_return_search_normalized and not self.outer_return_context:
            raise ValueError('remaining reward normalization requires public run context')
        if self.outer_return_search_normalized and ascension != 0:
            raise ValueError('remaining reward normalization currently supports A0 only')
        if self.outer_return_context and combat_value_objective not in (None, *SCALAR_OBJECTIVES, 'combat-outcome-quantiles-v1', 'combat-outcome-means-v1'):
            raise ValueError('unsupported public-context combat objective')
        self.outer_return_objective = self.outer_return_context and combat_value_objective in (None, *SCALAR_OBJECTIVES)
        self.finite_curve_objective = combat_value_objective == FINITE_OBJECTIVE
        if self.outer_return_context and (combat_action_contract != C.AUTOREGRESSIVE_CONTRACT
                                         or nosl_is_az_boss_transition_target):
            raise ValueError('outer return requires AR actions and no legacy HP objective')
        if combat_action_contract not in ('legacy', 'native-v1', *C.NEURAL_CONTRACTS):
            raise ValueError('combat_action_contract must be legacy, native-v1 or joint-v2')
        self.combat_action_contract = combat_action_contract
        self.split_targets = bool(split_targets)
        if self.split_targets and combat_action_contract != C.AUTOREGRESSIVE_CONTRACT:
            raise ValueError('split targeting requires the autoregressive combat transport')
        self._joint_actions = combat_action_contract in C.NEURAL_CONTRACTS
        self._autoregressive_actions = combat_action_contract == C.AUTOREGRESSIVE_CONTRACT
        self.combat_exit_anchor = bool(combat_exit_anchor)
        if reward_flow not in ('full', 'sequential-v1'):
            raise ValueError('unknown reward flow')
        self.reward_flow = reward_flow
        self._sequential_rewards = None
        if reward_flow == 'sequential-v1' and (not self._autoregressive_actions or outer_return_context):
            raise ValueError('sequential rewards require ordinary AR whole-run observations')
        if self.combat_exit_anchor and (not self._autoregressive_actions or outer_return_context
                                        or interactive_reasoning):
            raise ValueError('pre-reward anchor requires ordinary AR whole-run observations')
        self._neural_size = C.policy_size(combat_action_contract) if self._joint_actions else A.N_ACTIONS
        self._policy_offset = C.policy_offset(combat_action_contract)
        self._neural_width = self._neural_size - self._policy_offset
        if self._joint_actions and nosl_is_az_boss_transition_target:
            raise ValueError('joint-v2 requires combat-end-hp-v1')
        if self._joint_actions and _nosl_compact_layout().get('autoregressive_policy_size' if self._autoregressive_actions else 'joint_policy_size') != self._neural_size:
            raise RuntimeError('joint-v2 requires a native build with complete-policy support')
        if self._joint_actions and interactive_reasoning:
            raise ValueError('joint-v2 does not support legacy interactive reasoning steps')
        self._nosl_is_az_boss_transition_target = bool(
            nosl_is_az_boss_transition_target
        )
        self._backend_factory = backend_factory or (
            lambda: SimGameEnv(
                character=character,
                ascension=ascension,
                global_map_view=global_map_view,
                upper_public_context=upper_public_context,
                interactive_reasoning=interactive_reasoning,
                nosl_is_az_boss_transition_target=(
                    self._nosl_is_az_boss_transition_target
                ),
                emit_step_observation=False,
                emit_step_legal=False,
            )
        )
        self._upper_public_context = bool(upper_public_context)
        if upper_public_context and (not global_map_view or outer_return_context):
            raise ValueError("upper-public-context-v1 requires fresh global-map training without a frozen teacher")
        self._global_map_view = global_map_view
        self._card_language = card_language
        self._combat_language = combat_language
        self._deck_size_observation = deck_size_observation
        self._neow_observation = neow_observation
        self._event_option_observation = event_option_observation
        self._interactive_reasoning = bool(interactive_reasoning)
        self.render_mode = render_mode
        self.thick = None
        # autoregressive sub-state: None at ROOT, else ('play', hand_idx) awaiting
        # a PICK_TARGET. Lives in the thin layer only — the backend never sees it.
        self._pending = None
        # combat MULTI card-select accumulator (Exhaust Many / Gamble): the set of
        # selected hand indices awaiting CONFIRM_SELECT. None when not on a MULTI
        # screen. Thin-layer only; reconciled against the live screen each step.
        self._multi = None
        self._cached_phase = _UNCACHED
        self._cached_legal = _UNCACHED
        self._cached_multi_desc = _UNCACHED
        self._cached_combat_mask = _UNCACHED
        self._cached_combat_potions = _UNCACHED
        self._cached_action_mask = None
        self._cached_joint_actions = None
        self._nosl_is_az_session = None
        # Native C++ NOSL returns a complete simulator action. Keep it beside
        # the thin root id until the collector submits that id through step().
        self._nosl_cpp_pending = None
        self._rulebase_pending_multi = None
        self._rulebase_turn_policy_cache = None
        self._nosl_cpp_az_session = None
        # Completed session retained for the dashboard's lazy search-tree
        # inspection. It is replaced on the next combat decision/reset.
        self._nosl_cpp_last_session = None
        self._nosl_cpp_global_template = None
        self._nosl_cpp_encoded_global_template = None
        self._nosl_cpp_compact_observation = False
        self._nosl_cpp_stochastic = False
        self._nosl_cpp_state_nonce = 0
        self._nosl_cpp_decision_index = 0
        self._nosl_value_capture_pending = False
        # Operational collection scope, not checkpointed game state. Ordinary
        # NOSL callers retain boundary/terminal value observations by default.
        self._emit_nosl_value_observations = True
        self._episode_backend_seed = None
        self._episode_action_journal = []
        self._combat_exit_anchor_start_action = 0

        self.observation_space = encode.obs_space(
            global_map_view=global_map_view,
            upper_public_context=upper_public_context,
            card_language=card_language,
            combat_language=combat_language,
            deck_size_observation=deck_size_observation,
            neow_observation=neow_observation,
            event_option_observation=event_option_observation,
            interactive_reasoning=interactive_reasoning,
        )
        self.action_space = spaces.Discrete(self._neural_size)
        if self.outer_return_context:
            self.observation_space.spaces['outer_deck_misc'] = spaces.Box(
                low=0, high=np.inf, shape=(encode.DECK_SLOTS,), dtype=np.float32)
        if self.outer_return_monte_carlo:
            self.observation_space.spaces['combat_mc_exit'] = spaces.Box(
                low=0, high=1, shape=(1,), dtype=np.float32)
        if self._joint_actions:
            self.observation_space.spaces['combat_legal'] = spaces.Box(
                low=0, high=1, shape=(self._neural_width,), dtype=bool)
        if self.combat_exit_anchor:
            # Optional schema extension: [victory, escape], both zero in play.
            self.observation_space.spaces['combat_exit_anchor'] = spaces.Box(
                low=0, high=1, shape=(2,), dtype=np.float32)
        if self.reward_flow == 'sequential-v1':
            from .reward_flow import STAGES
            self.observation_space.spaces['reward_stage'] = spaces.Box(
                low=0, high=1, shape=(len(STAGES),), dtype=np.float32)

        if self.deck_latent_context:
            from .deck_context import extend_space
            extend_space(self.observation_space)

    # ---------------------------------------------------------------- gym API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.thick = self._backend_factory()
        if self.reward_flow == 'sequential-v1':
            from .reward_flow import SequentialRewardFlow
            if type(self.thick) is not SimGameEnv:
                raise ValueError('sequential rewards currently require SimGameEnv')
            self._sequential_rewards = SequentialRewardFlow()
        if self.combat_exit_anchor:
            if type(self.thick) is not SimGameEnv:
                raise ValueError('pre-reward anchor currently requires SimGameEnv')
            self.thick.combat_exit_anchor_enabled = True
        self.thick._finite_curve_objective = self.finite_curve_objective
        self.thick.heavenly_punishment_enabled = self.combat_rules == 'heavenly-punishment-v1'
        self.thick._actual_run_return = self.outer_return_monte_carlo
        if self._joint_actions and not hasattr(self.thick, 'bc'):
            raise ValueError('joint-v2 requires the native combat backend')
        if self._nosl_is_az_boss_transition_target:
            setattr(self.thick, "_nosl_is_az_boss_transition_target", True)
        # A new backend must continue Gym's seeded episode stream on autoreset.
        backend_seed = seed if seed is not None else int(self.np_random.integers(0, 2**63))
        self.thick.reset(seed=backend_seed)
        self._episode_backend_seed = int(backend_seed)
        self._episode_action_journal = []
        self._combat_exit_anchor_start_action = 0
        self._combat_rules_start_action = 0
        self._pending = None
        self._multi = None
        self._nosl_is_az_session = None
        self._nosl_cpp_pending = None
        self._rulebase_pending_multi = None
        self._nosl_cpp_az_session = None
        self._nosl_cpp_last_session = None
        self._nosl_cpp_global_template = None
        self._nosl_cpp_encoded_global_template = None
        self._nosl_cpp_compact_observation = False
        self._nosl_cpp_stochastic = False
        self._nosl_cpp_state_nonce = 0
        self._nosl_cpp_decision_index = 0
        self._nosl_value_capture_pending = False
        self._invalidate_backend_cache()
        return self._obs(), self._info()

    @staticmethod
    def _array_mapping_digest(values):
        digest = hashlib.sha256()
        for key in sorted(values):
            value = np.ascontiguousarray(values[key])
            digest.update(key.encode("utf-8"))
            digest.update(value.dtype.str.encode("ascii"))
            digest.update(repr(value.shape).encode("ascii"))
            digest.update(value.tobytes())
        return digest.hexdigest()

    def enable_combat_exit_anchor(self):
        """Enable the boundary in a live episode without replaying its past differently."""
        if (self.combat_exit_anchor or not self._autoregressive_actions
                or type(self.thick) is not SimGameEnv or self.outer_return_context
                or self.finite_curve_objective):
            raise ValueError('anchor migration requires a live ordinary autoregressive environment')
        self.combat_exit_anchor = True
        self._combat_exit_anchor_start_action = len(self._episode_action_journal)
        self.thick.combat_exit_anchor_enabled = True
        self.observation_space.spaces['combat_exit_anchor'] = spaces.Box(
            low=0, high=1, shape=(2,), dtype=np.float32)
        self._invalidate_backend_cache()
        return self._obs()

    def enable_heavenly_punishment(self):
        """Activate at this journal boundary; never charge historical actions."""
        if type(self.thick) is not SimGameEnv:
            raise ValueError('heavenly punishment requires the native whole-run backend')
        if self.combat_rules == 'heavenly-punishment-v1':
            return
        self.combat_rules = 'heavenly-punishment-v1'
        self._combat_rules_start_action = len(self._episode_action_journal)
        self.thick.heavenly_punishment_enabled = True
        if self.thick.bc is not None:
            self.thick.bc.heavenly_punishment = True

    def export_training_state(self):
        """Return a replayable snapshot of the current live episode.

        The native simulator contains callback objects that are not safely
        serializable.  A backend seed plus the exact committed action stream
        reconstructs those callbacks through the normal transition path.
        """
        if self.thick is None or self._episode_backend_seed is None:
            raise RuntimeError("cannot checkpoint an environment before reset")
        if self._nosl_is_az_session is not None or self._nosl_cpp_az_session is not None:
            raise RuntimeError("cannot checkpoint an active search session")
        observation = self._obs()
        action_mask = self.action_masks()
        pending_native = self._nosl_cpp_pending
        if pending_native is not None:
            pending_native = (int(pending_native[0]), int(pending_native[1]))
        return {
            "schema_version": 2 if self.thick.is_over else 1,
            "terminal": bool(self.thick.is_over),
            "combat_action_contract": self.combat_action_contract,
            **({'split_targets': True} if self.split_targets else {}),
            "combat_rules": self.combat_rules,
            "combat_rules_start_action": self._combat_rules_start_action,
            "combat_exit_anchor": self.combat_exit_anchor,
            "deck_latent_context": self.deck_latent_context,
            "combat_exit_anchor_start_action": self._combat_exit_anchor_start_action,
            "reward_flow": self.reward_flow,
            "outer_return_context": self.outer_return_context,
            "outer_return_objective": self.outer_return_objective,
            "outer_return_normalized": self.outer_return_normalized,
            "outer_return_mixed_raw": self.outer_return_mixed_raw,
            "outer_return_monte_carlo": self.outer_return_monte_carlo,
            "finite_curve_objective": self.finite_curve_objective,
            "backend_seed": int(self._episode_backend_seed),
            "backend_identity": (self.thick.training_identity()
                                 if hasattr(self.thick, 'training_identity') else None),
            "actions": copy.deepcopy(self._episode_action_journal),
            "np_random_state": copy.deepcopy(self.np_random.bit_generator.state),
            "pending": copy.deepcopy(self._pending),
            "multi": None if self._multi is None else sorted(self._multi),
            "nosl_cpp_pending": pending_native,
            "rulebase_pending_multi": self._rulebase_pending_multi,
            "nosl_cpp_state_nonce": int(self._nosl_cpp_state_nonce),
            "nosl_cpp_decision_index": int(self._nosl_cpp_decision_index),
            "nosl_cpp_stochastic": bool(self._nosl_cpp_stochastic),
            "nosl_value_capture_pending": bool(self._nosl_value_capture_pending),
            "observation_sha256": self._array_mapping_digest(observation),
            "action_mask_sha256": self._array_mapping_digest({"mask": action_mask}),
        }

    def restore_training_state(self, state):
        """Rebuild one live episode and reject any replay divergence."""
        if state.get("schema_version") not in (1, 2):
            raise ValueError("unsupported environment state schema")
        terminal = state.get('schema_version') == 2 and state.get('terminal') is True
        if state.get('schema_version') == 2 and not terminal:
            raise ValueError('terminal environment schema requires an explicit terminal state')
        if state.get("combat_action_contract") != self.combat_action_contract:
            raise ValueError("environment combat action contract mismatch")
        if state.get('split_targets', False) != self.split_targets:
            raise ValueError('environment targeting contract mismatch')
        if state.get('combat_rules', 'standard-v1') != self.combat_rules:
            raise ValueError('environment combat rules mismatch')
        rules_start = state.get('combat_rules_start_action', 0)
        if (type(rules_start) is not int or not 0 <= rules_start <= len(state['actions'])
                or (rules_start and self.combat_rules == 'standard-v1')):
            raise ValueError('invalid combat rules activation journal boundary')
        if state.get('deck_latent_context', False) != self.deck_latent_context:
            raise ValueError('environment deck latent context mismatch')
        if state.get('combat_exit_anchor', False) != self.combat_exit_anchor:
            raise ValueError('environment pre-reward anchor contract mismatch')
        anchor_start = state.get('combat_exit_anchor_start_action', 0)
        if (type(anchor_start) is not int or not 0 <= anchor_start <= len(state['actions'])
                or (anchor_start and not self.combat_exit_anchor)):
            raise ValueError('invalid anchor activation journal boundary')
        if state.get('reward_flow', 'full') != self.reward_flow:
            raise ValueError('environment reward flow contract mismatch')
        if state.get('outer_return_context', False) != self.outer_return_context:
            raise ValueError('environment outer-return context mismatch')
        if state.get('outer_return_objective', state.get('outer_return_context', False)) != self.outer_return_objective:
            raise ValueError('environment combat objective mismatch')
        if state.get('finite_curve_objective', False) != self.finite_curve_objective:
            raise ValueError('environment finite curve objective mismatch')
        if state.get('outer_return_monte_carlo', False) != self.outer_return_monte_carlo:
            raise ValueError('Monte Carlo return objective mismatch')
        if state.get('outer_return_mixed_raw', False) != self.outer_return_mixed_raw:
            raise ValueError('restored environment mixed raw objective differs')
        if state.get('outer_return_normalized', False) != self.outer_return_normalized:
            raise ValueError('environment outer-return normalization mismatch')

        # Bypass subclass reset hooks: production state is defined by this
        # environment's backend seed and journal, not fixture/setup actions.
        SlayTheSpireEnv.reset(self, seed=int(state["backend_seed"]))
        self._combat_exit_anchor_start_action = anchor_start
        self._combat_rules_start_action = rules_start
        punishment = self.combat_rules == 'heavenly-punishment-v1'
        self.thick.heavenly_punishment_enabled = punishment and rules_start == 0
        if self.combat_exit_anchor:
            self.thick.combat_exit_anchor_enabled = anchor_start == 0
        identity = (self.thick.training_identity()
                    if hasattr(self.thick, 'training_identity') else None)
        if identity != state.get('backend_identity'):
            raise ValueError('environment backend/dataset identity mismatch')
        for position, record in enumerate(state["actions"]):
            if punishment and position == rules_start:
                self.thick.heavenly_punishment_enabled = True
                if self.thick.bc is not None:
                    self.thick.bc.heavenly_punishment = True
            if self.combat_exit_anchor and position == anchor_start:
                self.thick.combat_exit_anchor_enabled = True
            kind = record.get("kind")
            if kind == "thin":
                pending = record.get("native_pending")
                self._nosl_cpp_pending = (
                    None if pending is None
                    else (int(pending[0]), int(pending[1]))
                )
                result = self._step_impl(int(record["action"]))
            elif kind == "native":
                result = self._step_native_combat_impl(int(record["action_bits"]))
            else:
                raise ValueError(f"invalid environment journal record at {position}")
            if result[3] or (result[2] and not (terminal and position == len(state['actions']) - 1)):
                raise ValueError(
                    f"environment journal terminated before live state at {position}"
                )

        if self.combat_exit_anchor:
            self.thick.combat_exit_anchor_enabled = True
        if bool(self.thick.is_over) != terminal:
            raise ValueError('environment journal terminal status mismatch')
        self.thick.heavenly_punishment_enabled = punishment
        if punishment and self.thick.bc is not None:
            self.thick.bc.heavenly_punishment = True

        self.np_random.bit_generator.state = copy.deepcopy(state["np_random_state"])
        pending_native = state.get("nosl_cpp_pending")
        if pending_native is None:
            self._nosl_cpp_pending = None
        else:
            if len(pending_native) != 2:
                raise ValueError("invalid pending native action state")
            self._nosl_cpp_pending = (
                int(pending_native[0]), int(pending_native[1])
            )
        pending_multi = state.get("rulebase_pending_multi")
        self._rulebase_pending_multi = (
            None if pending_multi is None else int(pending_multi)
        )
        self._nosl_cpp_state_nonce = int(state["nosl_cpp_state_nonce"])
        self._nosl_cpp_decision_index = int(state["nosl_cpp_decision_index"])
        self._nosl_cpp_stochastic = bool(state["nosl_cpp_stochastic"])
        self._nosl_value_capture_pending = bool(
            state["nosl_value_capture_pending"]
        )
        self._episode_action_journal = copy.deepcopy(state["actions"])

        expected_pending = state.get("pending")
        expected_multi = state.get("multi")
        actual_multi = None if self._multi is None else sorted(self._multi)
        if self._pending != expected_pending or actual_multi != expected_multi:
            raise ValueError("environment thin action state diverged during replay")
        observation = self._obs()
        action_mask = self.action_masks()
        if self._array_mapping_digest(observation) != state["observation_sha256"]:
            raise ValueError("environment observation diverged during replay")
        if self._array_mapping_digest({"mask": action_mask}) != state["action_mask_sha256"]:
            raise ValueError("environment action mask diverged during replay")
        return observation, self._info()

    def fork_combat(self):
        """Return an isolated thin-env branch for combat-only lookahead."""
        return self._fork(complete=False)

    def fork_run(self, *, worldline=None):
        return self._fork(complete=True, worldline=worldline)

    def _fork(self, *, complete, worldline=None):
        if self.thick is None or self.thick.is_over:
            raise RuntimeError("search requires a live run state")
        if self._phase() != "combat" and (not complete or worldline is not None):
            raise RuntimeError("combat search requires a live combat state")
        branch = copy.copy(self)
        branch.thick = (self.thick.fork_run(worldline=worldline) if complete
                        else self.thick.fork_combat())
        branch._nosl_outer_branch = None
        branch._pending = self._pending
        branch._multi = set(self._multi) if self._multi is not None else None
        branch._nosl_is_az_session = None
        branch._nosl_cpp_pending = None
        branch._rulebase_pending_multi = self._rulebase_pending_multi
        branch._rulebase_turn_policy_cache = None
        branch._nosl_cpp_az_session = None
        branch._nosl_cpp_last_session = None
        branch._nosl_cpp_global_template = None
        branch._nosl_cpp_encoded_global_template = None
        branch._nosl_cpp_compact_observation = False
        branch._nosl_cpp_stochastic = False
        branch._nosl_cpp_state_nonce = 0
        branch._nosl_cpp_decision_index = 0
        branch._episode_action_journal = copy.deepcopy(
            self._episode_action_journal
        )
        branch._sequential_rewards = copy.deepcopy(self._sequential_rewards)
        branch._np_random = copy.deepcopy(self._np_random)
        branch._invalidate_backend_cache()
        return branch

    def settle_search_combat_exit(self, battle, *, upper_value_only=False):
        """Settle independently; optionally omit upper-value transport's unused fields.

        Combat continuations always retain the complete observation contract.
        """
        base = getattr(self, '_nosl_outer_branch', None)
        if base is None:
            raise RuntimeError('outer-return search has no sampled full-run continuation')
        import slaythespire as sts
        native_upper = getattr(sts, 'UpperRewardObservationEncoder', None)
        if (upper_value_only and type(base) is SimGameEnv
                and not getattr(base, '_finite_curve_objective', False)
                and native_upper is not None and hasattr(native_upper, 'settle_reward')):
            from .native_observation import upper_reward_encoder
            encoder = upper_reward_encoder(self._deck_size_observation)
            settled = (encoder.settle_reward(base.gc, battle, packed=True)
                       if hasattr(encoder, 'encode_packed') else encoder.settle_reward(base.gc, battle))
            if settled is not None:
                from .outer_return import CombatExit, strategic_reward, remaining_reward_max
                act, floor, obs = settled
                reward = strategic_reward(base.gc.act, base.gc.floor_num,
                    dict(act=act, floor=floor), done=False, censored=False)
                scale = remaining_reward_max(base.gc.act, base.gc.floor_num) if self.outer_return_search_normalized else 1.
                return CombatExit(reward, 'upper', value_scale=scale), obs
        # This transient view only settles and encodes; it never resets or
        # escapes to a caller. Clone the mutable GC and terminal BC, leaving
        # reset RNG/read-only map alone. _rebuild_map replaces, not mutates, it.
        # The public fork/settlement APIs still own independent reset state.
        thick = copy.copy(base)
        thick.gc = base.gc.clone()
        outcome = thick._settle_combat_leaf(battle)
        if self.outer_return_mixed_raw:
            from dataclasses import replace
            from .outer_return import remaining_reward_max
            outcome = replace(outcome, value_scale=remaining_reward_max(base.gc.act, base.gc.floor_num))
        elif self.outer_return_normalized:
            from .outer_return import normalized_exit
            outcome = normalized_exit(outcome, base.gc.act, base.gc.floor_num,
                                      thick.gc.act, thick.gc.floor_num)
        if outcome.kind == 'terminal':
            return outcome, None
        if (upper_value_only and outcome.kind == 'upper'
                and hasattr(sts, 'UpperRewardObservationEncoder')
                and thick.phase() == 'combat_reward'):
            from .native_observation import upper_reward_encoder
            return outcome, upper_reward_encoder(self._deck_size_observation).encode(thick.gc)
        branch = copy.copy(self)
        branch.thick = thick
        branch._pending = branch._multi = None
        branch._invalidate_backend_cache()
        return outcome, branch._obs(
            upper_value_only=upper_value_only and outcome.kind == 'upper')

    def combat_action_advances(self, action_id):
        """Whether a legal thin action completes one simulator decision."""
        aid = int(action_id)
        if self._joint_actions:
            if not 0 <= aid < self.action_space.n or not self.action_masks()[aid]:
                raise ValueError(f'illegal joint combat action: {aid}')
            return True
        desc = self._multi_desc()
        if desc is not None:
            if aid not in set(A.multi_legal_ids(desc, self._multi)):
                raise ValueError(f"illegal combat search action: {aid}")
            return aid == A._CONFIRM

        legal = self._legal()
        phase = self._phase()
        if phase != "combat" or aid not in set(
            A.legal_ids(legal, self._pending, phase)
        ):
            raise ValueError(f"illegal combat search action: {aid}")
        semantic, _pending = A.resolve(aid, legal, self._pending, phase)
        return semantic is not None

    def _invalidate_thin_cache(self):
        self._cached_action_mask = None
        self._cached_joint_actions = None

    def _invalidate_backend_cache(self):
        self._nosl_current_context = None
        self._cached_phase = _UNCACHED
        self._cached_legal = _UNCACHED
        self._cached_multi_desc = _UNCACHED
        self._cached_combat_mask = _UNCACHED
        self._cached_combat_potions = _UNCACHED
        self._invalidate_thin_cache()

    def _phase(self):
        if self._cached_phase is _UNCACHED:
            self._cached_phase = self.thick.phase()
        return self._cached_phase

    def _legal(self):
        if self._cached_legal is _UNCACHED:
            self._cached_legal = tuple(self.thick.legal_semantic_actions())
        return self._cached_legal

    def _combat_native_mask(self):
        """Return the cached native combat mask for search branches."""
        if self._cached_combat_mask is _UNCACHED:
            self._cached_combat_mask = np.asarray(
                combat_env.legal_mask(self.thick.bc), dtype=bool
            )
        return self._cached_combat_mask

    def _combat_potions(self):
        if self._cached_combat_potions is _UNCACHED:
            self._cached_combat_potions = tuple(self.thick.bc.legal_potions())
        return self._cached_combat_potions

    def _combat_action_mask_fast(self):
        """Build the thin mask directly from native combat ids.

        Search branches only need the fixed thin action mask.  Going through
        ``legal_semantic_actions`` first creates and wraps every native action,
        then ``legal_ids`` walks that list again.  This preserves the same
        autoregressive root/target semantics without those intermediate lists.
        """
        mask = np.zeros(self.action_space.n, dtype=bool)
        if int(self.thick.bc.input_state) == 2:
            desc = self.thick.select_descriptor()
            if not desc["multi"]:
                mask[A._PICK:A._PICK + len(desc["candidates"])] = True
                return mask
        native = self._combat_native_mask()
        for combat_id in np.flatnonzero(native):
            kind = actions.decode(int(combat_id))
            if kind[0] == actions.KIND_END:
                mask[A.END_TURN] = True
            elif kind[0] == actions.KIND_PLAY:
                mask[A._PLAY + int(kind[1])] = True
            elif kind[0] == actions.KIND_SELECT:
                mask[A._PICK + int(kind[1])] = True
        for potion in self._combat_potions():
            mask[A._POTION + int(potion["slot"])] = True
        return mask

    def _resolve_search_combat_action(self, aid):
        """Resolve a legal thin combat id without rebuilding semantic actions."""
        if int(self.thick.bc.input_state) == 2 and self._pending is None:
            desc = self.thick.select_descriptor()
            if not desc["multi"]:
                index = aid - A._PICK
                if 0 <= index < len(desc["candidates"]):
                    return ga.select(index)
                raise ValueError(f"illegal combat selection: {aid}")
        native = self._combat_native_mask()
        if self._pending is not None:
            if self._pending[0] == "play":
                target = aid - A._TARGET
                hand = int(self._pending[1])
                if 0 <= target < actions.MAX_MONSTERS:
                    native_id = actions.encode_play(hand, target)
                    if native_id < len(native) and native[native_id]:
                        return ga.combat(native_id)
                raise ValueError(f"illegal combat search action: {aid}")
            if self._pending[0] == "potion":
                target = aid - A._TARGET
                slot = int(self._pending[1])
                if 0 <= target < actions.MAX_MONSTERS:
                    for potion in self._combat_potions():
                        if (int(potion["slot"]) == slot
                                and target in potion.get("targets", ())):
                            return ga.use_potion(slot, target)
                raise ValueError(f"illegal combat search action: {aid}")

        if aid == A.END_TURN:
            if native[actions.END_TURN]:
                return ga.combat(actions.END_TURN)
            raise ValueError(f"illegal combat search action: {aid}")
        if A._PLAY <= aid < A._PLAY + A.HAND_SLOTS:
            hand = aid - A._PLAY
            untargeted = actions.encode_play(hand, None)
            if untargeted < len(native) and native[untargeted]:
                return ga.combat(untargeted)
            if any(
                native[actions.encode_play(hand, target)]
                for target in range(actions.MAX_MONSTERS)
            ):
                self._pending = ("play", hand)
                return None
            raise ValueError(f"illegal combat search action: {aid}")
        if A._POTION <= aid < A._POTION + A.P_MAX:
            slot = aid - A._POTION
            for potion in self._combat_potions():
                if int(potion["slot"]) != slot:
                    continue
                if potion.get("requires_target"):
                    self._pending = ("potion", slot)
                    return None
                return ga.use_potion(slot, None)
            raise ValueError(f"illegal combat search action: {aid}")
        if A._PICK <= aid < A._PICK + A.G_MAX:
            select = aid - A._PICK
            native_id = actions.encode_select(select)
            if native_id < len(native) and native[native_id]:
                return ga.combat(native_id)
        raise ValueError(f"illegal combat search action: {aid}")

    def _capture_nosl_context(self):
        # The collector has already observed this state. Keep only the owned
        # public context needed for pre-settlement labels, rather than encoding
        # the entire current combat a second time immediately before acting.
        context = getattr(self, '_nosl_current_context', None)
        if context is None:
            self._obs()
            context = self._nosl_current_context
        self._nosl_context_before = context

    def _backend_step(self, semantic):
        if self.outer_return_context and (not self.outer_return_objective or self.outer_return_monte_carlo):
            self._capture_nosl_context()
        before = (self.thick.gc.act, self.thick.gc.floor_num) if self.outer_return_context else None
        capture_nosl_value = self._nosl_value_capture_pending and self._emit_nosl_value_observations
        self._nosl_value_capture_pending = False
        boundary_observation = None
        if capture_nosl_value and not self.outer_return_objective and semantic == ga.combat(actions.END_TURN):
            preview_boundary = getattr(
                self.thick, "preview_native_end_turn_boundary", None
            )
            if preview_boundary is not None:
                raw_boundary = preview_boundary(4 << 29)
                if raw_boundary is not None:
                    boundary_observation = self._native_leaf_observation(
                        raw_boundary, combat_only=True
                    )
        self.thick._actual_run_return = self.outer_return_monte_carlo
        result = self.thick.step(semantic)
        self._invalidate_backend_cache()
        return self._with_nosl_value_observations(
            result,
            boundary_observation=boundary_observation,
            include_terminal=capture_nosl_value,
            before=before,
        )

    def _backend_step_native_combat(self, action_bits):
        if self.outer_return_context and (not self.outer_return_objective or self.outer_return_monte_carlo):
            self._capture_nosl_context()
        before = (self.thick.gc.act, self.thick.gc.floor_num) if self.outer_return_context else None
        self._nosl_value_capture_pending = False
        capture_nosl_value = self._emit_nosl_value_observations
        step_native = getattr(self.thick, "step_native_combat", None)
        if step_native is None:
            raise RuntimeError("native combat step requires the simulator backend")
        boundary_observation = None
        preview_boundary = getattr(
            self.thick, "preview_native_end_turn_boundary", None
        )
        if capture_nosl_value and preview_boundary is not None and not self.outer_return_objective:
            raw_boundary = preview_boundary(int(action_bits))
            if raw_boundary is not None:
                boundary_observation = self._native_leaf_observation(
                    raw_boundary, combat_only=True
                )
        self.thick._actual_run_return = self.outer_return_monte_carlo
        result = step_native(int(action_bits))
        self._invalidate_backend_cache()
        return self._with_nosl_value_observations(
            result, boundary_observation=boundary_observation,
            include_terminal=capture_nosl_value, before=before
        )

    def _with_nosl_value_observations(
        self, result, *, boundary_observation=None, include_terminal=False, before=None
    ):
        canon, reward, terminated, transition_info = result
        has_terminal_state = "nosl_value_terminal_state" in transition_info
        has_terminal_target = "nosl_value_terminal_target" in transition_info
        if self.outer_return_objective:
            from .outer_return import strategic_reward
            if before is None:
                raise RuntimeError('outer-return transition omitted its before state')
            reward = strategic_reward(*before, self.thick.run_stats(), done=terminated, censored=False)
            terminal_state = transition_info.get('nosl_value_terminal_state')
            transition_info = {key: value for key, value in transition_info.items()
                               if not key.startswith('nosl_value_terminal_')}
            if self.outer_return_monte_carlo and terminal_state is not None:
                terminal_obs = self._native_leaf_observation(terminal_state, combat_only=True)
                terminal_obs['combat_mc_exit'][:] = 1.
                transition_info['nosl_value_terminal_observation'] = terminal_obs
            if has_terminal_state or transition_info.get('finite_curve_exit') is not None:
                transition_info['outer_combat_exit'] = True
            return canon, reward, terminated, transition_info
        if (
            boundary_observation is None
            and not has_terminal_state
            and not has_terminal_target
        ):
            return result
        transition_info = dict(transition_info)
        terminal_state = transition_info.pop("nosl_value_terminal_state", None)
        terminal_target = transition_info.pop(
            "nosl_value_terminal_target", None
        )
        if boundary_observation is not None:
            transition_info["nosl_value_boundary_observation"] = boundary_observation
        if include_terminal and terminal_state is not None:
            transition_info['nosl_value_terminal_max_hp'] = float(terminal_state['player']['max_hp'])
            transition_info["nosl_value_terminal_observation"] = (
                self._native_leaf_observation(terminal_state, combat_only=True)
            )
        if terminal_target is not None:
            # Keep zero-valued loss labels: truthiness checks would silently
            # discard the only target that distinguishes a failed boss fight.
            transition_info["nosl_value_terminal_target"] = float(terminal_target)
        return canon, reward, terminated, transition_info

    def _backend_step_fast(self, semantic):
        """Apply a combat branch action without constructing canonical state."""
        step_fast = getattr(self.thick, "step_fast", None)
        if step_fast is None:
            raise RuntimeError("search fast step requires a combat branch backend")
        terminated = bool(step_fast(semantic))
        self._invalidate_backend_cache()
        return terminated

    def _multi_desc(self):
        """The live combat MULTI card-select descriptor, or None. Also the single
        place that RECONCILES the accumulator with the screen: a MULTI screen ->
        ensure _multi is a set; anything else -> clear it (we left the screen)."""
        if self._joint_actions and not self._autoregressive_actions:
            return None
        if self._cached_multi_desc is _UNCACHED:
            self._cached_multi_desc = self.thick.select_descriptor()
        desc = self._cached_multi_desc
        if A.is_multi_select(desc):
            if self._multi is None:
                self._multi = set()
                self._invalidate_thin_cache()
            return desc
        if self._multi is not None:
            self._multi = None
            self._invalidate_thin_cache()
        return None

    def _no_legal_action(self):
        """True when the live backend screen exposes ZERO legal thin actions and
        is not a combat MULTI select screen — a "dead screen" the policy cannot
        act on. The known cause is an event the sim's own enumerator does not
        support yet (MATCH_AND_KEEP / BONFIRE_SPIRITS -> legal_event_options
        returns []), so SimGameEnv.legal_semantic_actions() yields [] and the run
        would otherwise park there forever with an all-False mask (game_env's
        comment: "the run stalls there honestly"). Computed fresh from the live
        backend so it reflects whatever screen we are on right now.

        NOTE: only meaningful while the run is NOT over — a genuinely terminal run
        also has no legal action, but that is a `terminated`, not a dead screen."""
        if self._multi_desc() is not None:
            return False
        if (self.combat_action_contract == 'native-v1'
                and self._phase() == 'combat' and self._pending is None):
            return not self.native_combat_actions()
        return not self.action_masks().any()

    def _joint_policy_actions(self):
        if self._cached_joint_actions is not None:
            return self._cached_joint_actions
        if self._autoregressive_actions:
            self._multi_desc()
            prefix = sum(1 << i for i in (self._multi or ()))
            actions = self.thick.bc.autoregressive_policy_actions(prefix)
            if self.split_targets:
                actions = C.split_policy_actions(actions, self._pending)
        else:
            actions = self.thick.bc.joint_policy_actions()
        self._cached_joint_actions = tuple(actions)
        return self._cached_joint_actions

    def native_combat_actions(self):
        """Complete legal bits for the current live root; no legacy slot mapping."""
        if (self.thick is None or self._phase() != 'combat'
                or self.thick.is_over or self._pending is not None):
            return ()
        if self._joint_actions:
            return tuple(bits for _, bits in self._joint_policy_actions())
        from .native_actions import complete_actions
        return complete_actions(self.thick.bc)



    def combat_selection_candidates(self):
        """Versioned public entity map for the currently open single-pick screen."""
        if self.thick is None or self._phase() != 'combat' or self.thick.is_over:
            return ()
        from .native_actions import selection_candidates
        return selection_candidates(self.thick.bc)

    def _step_native_combat_impl(self, action_bits):
        """Execute native-v1 bits atomically through the existing reward/settle path.

        Explicit opt-in preserves legacy checkpoint masks, observations and dead
        screen behavior. A pending thin target/multi pick cannot be bypassed.
        """
        if self.combat_action_contract not in ('native-v1', C.JOINT_CONTRACT):
            raise RuntimeError('complete actions require combat_action_contract=native-v1')
        if self._pending is not None or self._multi:
            raise ValueError('cannot replace an unfinished thin action with native bits')
        bits = int(action_bits)
        if bits != action_bits or bits not in self.native_combat_actions():
            raise ValueError(f'illegal native combat action {action_bits}')
        self._nosl_cpp_pending = None
        self._multi = None
        _canon, reward, terminated, tinfo = self._backend_step_native_combat(bits)
        result = self._post_step(reward, terminated, tinfo)
        result[4]['native_action'] = bits
        return result

    def step_native_combat(self, action_bits):
        result = self._step_native_combat_impl(action_bits)
        self._episode_action_journal.append({
            "kind": "native",
            "action_bits": int(action_bits),
        })
        return result

    def _truncate_dead(self):
        """The clean 5-tuple for truncating on a dead screen: a valid (current)
        obs, reward 0.0, terminated=False, truncated=True, with info["dead_screen"]
        set (mirrors the info["illegal"] convention) so callers can tell a dead-
        screen truncation apart from a step-cap (TimeLimit) truncation."""
        info = self._info()
        info["dead_screen"] = True
        return self._obs(), 0.0, False, True, info

    def _post_step(self, reward, terminated, transition_info=None,
                   action_id=None):
        """Assemble the 5-tuple AFTER a backend transition. If the run did not end
        but we LANDED on a dead screen (see _no_legal_action), truncate cleanly
        instead of returning a normal frame whose mask would be all-False.

        Ordering argument (why the policy never sees an all-False mask): the policy
        queries action_masks() to pick an action and THEN calls step(); so the
        dangerous moment is a sub-env that has *just transitioned into* a dead
        screen, which would be asked for a mask before its next step. By truncating
        ON the step that causes the dead landing, that step returns done=True; with
        VecMonitor autoreset the sub-env is reset before the next action_masks()
        query, so PPO's next mask is for the fresh run, never the dead screen. Non-
        vector consumers (eval/watch/test) loop `while not (terminated or
        truncated)` and break here too — so action_masks() is never handed to a
        policy as an all-False array for any consumer."""
        self._pending = None
        self._invalidate_thin_cache()
        if not terminated and self._no_legal_action():
            return self._truncate_dead()
        info = self._info()
        for key in ("chest_opened", "chest_relic_taken", "outer_combat_exit", "finite_curve_exit"):
            if key in (transition_info or {}):
                info[key] = transition_info[key]
        trace = (transition_info or {}).get("reasoning_trace")
        if trace is not None:
            trace = dict(trace)
            if action_id is not None:
                trace["thin_action_id"] = int(action_id)
            info["reasoning_trace"] = trace
        boundary_observation = (transition_info or {}).get(
            "nosl_value_boundary_observation"
        )
        if boundary_observation is not None:
            info["nosl_value_boundary_observation"] = boundary_observation
        terminal_observation = (transition_info or {}).get(
            "nosl_value_terminal_observation"
        )
        if terminal_observation is not None:
            info["nosl_value_terminal_observation"] = terminal_observation
        if 'nosl_value_terminal_max_hp' in (transition_info or {}):
            info['nosl_value_terminal_max_hp'] = transition_info['nosl_value_terminal_max_hp']
        if "nosl_value_terminal_target" in (transition_info or {}):
            info["nosl_value_terminal_target"] = float(
                transition_info["nosl_value_terminal_target"]
            )
        if 'nosl_value_terminal_outcome' in (transition_info or {}):
            info['nosl_value_terminal_outcome'] = transition_info['nosl_value_terminal_outcome']
        if (self._defer_combat_observation and not terminated
                and not self._at_combat_exit_anchor()
                and self.thick.bc is not None and self._phase() == 'combat'):
            self._combat_observation_pending = True
            # The native vector owner fills this before returning to callers.
            # Allowed wrappers only pass/project observations during step.
            return {}, reward, terminated, False, info
        destination = None if terminated else self._step_observation_buffer
        if (self._defer_normal_for_batch and not terminated and self._phase() == 'combat'
                and self.thick.bc is not None and not self._at_combat_exit_anchor()
                and int(self.thick.bc.input_state) == 1):
            return None, reward, False, False, info
        observation = self._obs() if destination is None else self._obs(_out=destination)
        self._step_observation_buffer_used = destination is not None
        return observation, reward, terminated, False, info

    def _step_impl(self, action_id, *, previous_observation=None):
        if self._sequential_rewards is not None and self._phase() == 'combat_reward':
            return self._sequential_rewards.step(self, int(action_id))
        if self._at_combat_exit_anchor():
            if int(action_id) != C.AUTOREGRESSIVE_END:
                raise ValueError('pre-reward combat anchor only accepts continue')
            _canon, reward, terminated, tinfo = self._backend_step(ga.proceed())
            result = self._post_step(reward, terminated, tinfo, action_id=int(action_id))
            result[4]['combat_anchor_continue'] = True
            result[4]['simulator_transition'] = False
            return result
        if self._joint_actions and self._phase() == 'combat':
            mapping = dict(self._joint_policy_actions())
            aid = int(action_id)
            if aid not in mapping:
                raise ValueError(f'illegal joint combat action: {aid}')
            if self._autoregressive_actions:
                bits = int(mapping[aid])
                if bits >> 29 in (5, 7):
                    if bits >> 29 == 7:
                        group = bits & 0xffff
                        self._pending = ('play', group) if group < A.HAND_SLOTS else ('potion', group - A.HAND_SLOTS)
                    else:
                        self._multi.add(bits & 0xffff)
                    self._nosl_cpp_pending = None
                    self._invalidate_thin_cache()
                    info = self._info()
                    if bits >> 29 == 7:
                        info['target_prefix'] = True
                    info['simulator_transition'] = False
                    if (info.get('target_prefix') and previous_observation is not None and
                            all(k in previous_observation for k in ('arg_step', 'pending_card_slot', 'pending_potion_slot', 'combat_legal'))):
                        # The backend has not advanced. Only the sub-step, source and legal targets change.
                        key = 'pending_card_slot' if self._pending[0] == 'play' else 'pending_potion_slot'
                        if self._defer_normal_for_batch:
                            # The collector treats published rows as immutable.
                            observation = dict(previous_observation)
                            observation['arg_step'] = observation['arg_step'].copy()
                            observation[key] = observation[key].copy()
                        else:
                            observation = {k: v.copy() for k, v in previous_observation.items()}
                        observation['arg_step'][0] = ARG_STEP_VOCAB_INDEX[A.PICK_TARGET]
                        observation[key][0] = self._pending[1] + 1
                        observation['combat_legal'] = self.action_masks()[self._policy_offset:]
                        info['reused_target_observation'] = True
                        return observation, 0.0, False, False, info
                    return self._obs(), 0.0, False, False, info
                if bits >> 29 == 6:
                    bits = (3 << 29) | sum(1 << i for i in self._multi)
                self._pending = None
                self._multi = None
                self._nosl_cpp_pending = None
                _canon, reward, terminated, tinfo = self._backend_step_native_combat(bits)
                result = self._post_step(reward, terminated, tinfo)
                result[4]['native_action'] = bits
                result[4]['simulator_transition'] = True
                return result
            return self._step_native_combat_impl(mapping[aid])
        aid = int(action_id)

        # Dead-screen guard at the TOP of step (defense in depth): if we are parked
        # on a screen with no legal action, do NOT enter the illegal-id penalty loop
        # (the original bug: -0.1 forever, env never resets, NaN GAE). Truncate
        # cleanly. This also covers the pathological case where an all-False mask
        # somehow reached the policy and it sampled a garbage id. (In practice the
        # _post_step truncation below means we never re-enter step on a dead screen,
        # but reset() landing on one — Neow always offers 4 options, so it does not —
        # would be caught here on the first step.)
        if not self.thick.is_over and self._no_legal_action():
            return self._truncate_dead()

        legal = self._legal()
        phase = self._phase()
        desc = self._multi_desc()

        # Native C++ search returns a complete simulator action. Apply it when
        # the matching thin root id is submitted, bypassing the intermediate
        # PICK_TARGET state used by ordinary policy steps.
        pending_native = self._nosl_cpp_pending
        if pending_native is not None:
            self._nosl_cpp_pending = None
            expected_id, native_bits = pending_native
            if (aid == expected_id and phase == "combat" and desc is None
                    and aid in set(A.legal_ids(legal, self._pending, phase))):
                self._pending = None
                self._invalidate_thin_cache()
                _canon, reward, terminated, tinfo = self._backend_step_native_combat(
                    native_bits
                )
                return self._post_step(
                    reward, terminated, tinfo, action_id=aid
                )

        # ---- combat MULTI card-select (monotonic select + confirm) ----
        if desc is not None:
            if aid not in set(A.multi_legal_ids(desc, self._multi)):
                info = self._info()
                info["illegal"] = True
                return self._obs(), -0.1, False, False, info
            self._multi, commit = A.multi_toggle(aid, self._multi)
            self._invalidate_thin_cache()
            if commit is None:
                # Selected a hand card; stay on the screen with no backend call.
                return self._obs(), 0.0, False, False, self._info()
            _canon, reward, terminated, tinfo = self._backend_step(
                ga.multi_select(commit)
            )
            self._multi = None
            return self._post_step(
                reward, terminated, tinfo, action_id=aid
            )

        # Illegal id: no-op + small penalty (the mask should prevent this; guard
        # is defense in depth, mirroring SimCombatEnv). Flag it in info too: the
        # -0.1 reward is ambiguous (a legit -20 hp turn yields the same value), so
        # callers that need to detect the penalty must read info["illegal"].
        if aid not in set(A.legal_ids(legal, self._pending, phase)):
            info = self._info()
            info["illegal"] = True
            return self._obs(), -0.1, False, False, info

        semantic, self._pending = A.resolve(aid, legal, self._pending, phase)
        self._invalidate_thin_cache()

        if semantic is None:
            # Parameter step: a partial action (targeted play awaiting its target).
            # Do NOT touch the backend — just advance the sub-step and re-mask.
            return self._obs(), 0.0, False, False, self._info()

        # Complete semantic action -> drive the thick backend one decision.
        _canon, reward, terminated, tinfo = self._backend_step(semantic)
        return self._post_step(reward, terminated, tinfo, action_id=aid)

    def step(self, action_id, *, previous_observation=None):
        pending_native = self._nosl_cpp_pending
        if previous_observation is None:
            result = self._step_impl(action_id)
        else:
            result = self._step_impl(action_id, previous_observation=previous_observation)
        self._episode_action_journal.append({
            "kind": "thin",
            "action": int(action_id),
            "native_pending": (
                None if pending_native is None
                else (int(pending_native[0]), int(pending_native[1]))
            ),
        })
        return result

    def search_step(self, action_id, *, validate=True):
        """Advance one legal combat action for model-free search.

        Unlike :meth:`step`, this deliberately omits observation, reward, info,
        and dead-screen truncation assembly.  It preserves the autoregressive
        thin action machine, updates backend/thin caches, and returns the next
        legal mask when the branch remains live.  Search callers already have
        a legal mask and treat an empty next mask as a failed/truncated rollout.
        Internal callers can set ``validate=False`` after selecting from that
        mask; this avoids enumerating the same legal ids a second time.
        """
        if self._joint_actions:
            raise ValueError("joint-v2 requires native neural search; legacy Python search_step is unsupported")
        aid = int(action_id)
        if self.thick is None or self._phase() != "combat":
            raise RuntimeError("search_step requires a live combat branch")

        desc = self._multi_desc()
        if desc is not None:
            if validate:
                legal = set(A.multi_legal_ids(desc, self._multi))
                if aid not in legal:
                    raise ValueError(f"illegal combat search action: {aid}")
            self._multi, commit = A.multi_toggle(aid, self._multi)
            self._invalidate_thin_cache()
            if commit is None:
                return False, self.action_masks()
            terminated = self._backend_step_fast(ga.multi_select(commit))
            self._multi = None
        else:
            if not validate:
                # The caller selected from the mask we just returned.  Resolve
                # directly against the cached native combat mask; rebuilding
                # the semantic-action list here was the hottest Python path in
                # fixed-prior search.
                semantic = self._resolve_search_combat_action(aid)
            else:
                legal_semantic = self._legal()
                phase = self._phase()
                legal = set(A.legal_ids(legal_semantic, self._pending, phase))
                if aid not in legal:
                    raise ValueError(f"illegal combat search action: {aid}")
                semantic, self._pending = A.resolve(
                    aid, legal_semantic, self._pending, phase
                )
            self._invalidate_thin_cache()
            if semantic is None:
                return False, self.action_masks()
            terminated = self._backend_step_fast(semantic)
            self._pending = None

        if terminated:
            return True, None
        return False, self.action_masks()








    def _native_leaf_observation(self, raw_state, *, combat_only=False):
        """Encode one C++ branch state without exposing hidden RNG/pile order."""
        canon = normalize_sim(raw_state)
        canon["phase"] = "combat"
        canon["arg_step"] = A.ROOT
        if int(raw_state.get("input_state", 1)) == 2:
            select = raw_state.get("select") or {}
            if select:
                canon["options"] = {
                    "select": combat_select_options(select)
                }
        if self._autoregressive_actions and 'selection_prefix' in raw_state:
            prefix = int(raw_state['selection_prefix'])
            sel = canon.get('options', {}).get('select')
            if sel is not None:
                sel['hand_selected'] = [i for i in range(10) if prefix >> i & 1]
                sel['pick_remaining'] = max(0, int(sel.get('pick_remaining', sel.get('pick_max', 0))) - prefix.bit_count())
        global_state = dict(self._nosl_cpp_global_template or
                            normalize_sim_global(self.thick.gc, combat=True))
        # The branch is a hypothetical world line.  Persistent metadata comes
        # from the live run, while combat HP/potions come from this branch.
        global_state["hp"] = int(raw_state["player"]["hp"])
        global_state["max_hp"] = int(raw_state["player"]["max_hp"])
        global_state["gold"] = int(raw_state["player"]["gold"])
        if "potions" in raw_state:
            global_state["potions"] = [
                canonical_sim_potion(potion)
                for potion in raw_state["potions"]
            ]
        canon["global"] = global_state
        if combat_only:
            obs = encode.encode_combat(
                canon,
                card_language=self._card_language,
                combat_language=self._combat_language,
            )
            if self.outer_return_context:
                from .outer_return import CONTEXT_KEYS, MISC_SCALE
                context = getattr(self, '_nosl_context_before', None)
                if context is None:
                    context = self._obs()
                obs.update({key: context[key].copy() for key in CONTEXT_KEYS})
                hp, maximum = raw_state['player']['hp'], raw_state['player']['max_hp']
                obs['run_hp'][:] = (hp / encode.HP_SCALE, maximum / encode.HP_SCALE,
                                     hp / maximum if maximum else 0.)
                if 'permanent_misc' not in raw_state:
                    raise RuntimeError('public-context HP labels require native permanent misc metadata')
                for index, value in raw_state['permanent_misc'].items():
                    if 0 <= index < len(obs['deck_ids']) and obs['deck_ids'][index] != 0:
                        obs['outer_deck_misc'][index] = value / MISC_SCALE
            return self._with_joint_legal(obs, raw_state.get('joint_action_ids', ()))
        obs = encode.encode(
            canon,
            global_map_view=self._global_map_view,
            upper_public_context=self._upper_public_context,
            card_language=self._card_language,
            combat_language=self._combat_language,
            deck_size_observation=self._deck_size_observation,
            neow_observation=self._neow_observation,
            event_option_observation=self._event_option_observation,
            interactive_reasoning=self._interactive_reasoning,
        )

        return self._with_joint_legal(obs, raw_state.get('joint_action_ids', ()))

    def _with_joint_legal(self, obs, policy_ids):
        if self.outer_return_monte_carlo:
            obs['combat_mc_exit'] = np.zeros(1, dtype=np.float32)
        if self._joint_actions:
            obs['combat_legal'] = C.joint_mask(policy_ids, contract=self.combat_action_contract)[self._policy_offset:]
        return obs

    def _leaf_policy_mask(self, policy_ids):
        if self._joint_actions:
            return C.joint_mask(policy_ids, contract=self.combat_action_contract)
        mask = np.zeros(self.action_space.n, dtype=bool)
        for policy_id in policy_ids:
            if int(policy_id) >= 0:
                mask[C.legacy_action_id(int(policy_id))] = True
        return mask




    def _native_action_targeted(self, bits: int) -> bool:
        """Whether a complete native action targets an enemy in the live root."""
        checker = getattr(getattr(self, "thick", None), "bc", None)
        checker = getattr(checker, "is_targeted_action", None)
        if checker is None:
            raise RuntimeError("native NOSL requires the complete-action target checker")
        return bool(checker(int(bits)))










    # ---------------------------------------------------------------- obs/mask
    def _arg_step(self):
        if self._joint_actions and self._phase() == 'combat':
            return A.PICK_TARGET if self._pending is not None else A.ROOT
        # On a combat MULTI screen the sub-step is pick_hand regardless of the
        # autoregressive play machine (they never overlap — different screens).
        if self._multi is not None:
            return A.PICK_HAND
        return A.arg_step_name(self._pending, self._legal(), self._phase())

    def _obs(self, *, upper_value_only=False, _out=None):
        """Structured Dict obs (encode v3): the thick layer's assembled canonical
        plus the thin layer's `arg_step` (which the backend cannot know). On a
        combat MULTI screen we also patch the thin-only progress into the select
        block: the selected hand indices (select_hand_mask) and pick_remaining =
        pick_max - already-selected (the sim can't know our pending set).

        Reconciles the MULTI accumulator FIRST so obs and the action mask never
        disagree within one step (e.g. the frame that just LANDED on the screen).
        upper_value_only is the internal sparse teacher transport, never a Gym
        observation or action-selection input."""
        if upper_value_only and self._phase() == 'combat':
            raise ValueError('upper value observations require a settled noncombat state')
        self._multi_desc()
        canonical = getattr(self.thick, 'encoding_canonical', self.thick.obs_canonical)
        map_projection = getattr(self.thick, 'encoding_map_observation', None)
        projection = (map_projection(dict(phase=self._phase()))
                      if map_projection is not None else None)
        global_projection = getattr(self.thick, 'encoding_global_observation', None)
        global_observation = (global_projection(card_language=self._card_language,
                              deck_size_observation=self._deck_size_observation)
                              if global_projection is not None else None)
        projected = {}
        if projection is not None:
            projected['_map_observation'] = projection
        if global_observation is not None:
            projected['_global_observation'] = global_observation
        canon = canonical(**projected)
        # Search's upper-value transport consumes neither a combat action mask
        # nor permanent combat card growth. Outside combat the argument step
        # depends only on pending/phase, so it needs no legal-action enumeration.
        # Ordinary environment observations keep their complete schema below.
        canon["arg_step"] = (
            A.PICK_HAND if self._multi is not None else
            A.arg_step_name(self._pending, (), self._phase())
        ) if upper_value_only else self._arg_step()
        canon["pending_card_slot"] = (
            int(self._pending[1]) + 1
            if self._pending is not None and self._pending[0] == "play" else 0)
        canon["pending_potion_slot"] = (
            int(self._pending[1]) + 1
            if self._pending is not None and self._pending[0] == "potion" else 0)
        if self._multi is not None:
            sel = canon.setdefault("options", {}).setdefault("select", {})
            sel = dict(sel)                                   # don't mutate backend's
            sel["hand_selected"] = sorted(self._multi)
            cap = int(sel.get("pick_max", 0))
            sel["pick_remaining"] = max(0, cap - len(self._multi))
            canon["options"]["select"] = sel
        obs = encode.encode(
            canon,
            _out=_out,
            _map_observation=projection,
            _global_observation=global_observation,
            global_map_view=self._global_map_view,
            upper_public_context=self._upper_public_context,
            card_language=self._card_language,
            combat_language=self._combat_language,
            deck_size_observation=self._deck_size_observation,
            neow_observation=self._neow_observation,
            event_option_observation=self._event_option_observation,
            interactive_reasoning=self._interactive_reasoning,
        )

        if self._joint_actions and not upper_value_only:
            legal = self.action_masks()[self._policy_offset:]
            if _out is None:
                obs['combat_legal'] = legal
            else:
                obs['combat_legal'][...] = legal
        if self.outer_return_context and not upper_value_only:
            from .outer_return import CONTEXT_KEYS, permanent_misc
            misc = permanent_misc(self.thick.gc, self.thick.bc)
            if _out is None:
                obs['outer_deck_misc'] = misc
            else:
                obs['outer_deck_misc'][...] = misc
            # A vector environment may reuse or mutate its observation storage.
            # These small arrays must survive that and the upcoming transition.
            self._nosl_current_context = {key: obs[key].copy() for key in CONTEXT_KEYS}
        if self.outer_return_monte_carlo and not upper_value_only and _out is None:
            obs['combat_mc_exit'] = np.zeros(1, dtype=np.float32)
        if self.combat_exit_anchor:
            marker = np.zeros(2, dtype=np.float32)
            if self._at_combat_exit_anchor():
                from .combat_value import combat_terminal_outcome
                marker[int(combat_terminal_outcome(self.thick.bc) == 'escape')] = 1.
            if _out is None:
                obs['combat_exit_anchor'] = marker
            else:
                obs['combat_exit_anchor'][...] = marker
        if self._sequential_rewards is not None:
            self._sequential_rewards.project(self, obs)
        if self.deck_latent_context:
            from .deck_context import project
            project(self, obs, canon)
        return obs

    def _at_combat_exit_anchor(self):
        return (self.combat_exit_anchor and self.thick is not None
                and self.thick.combat_exit_anchor_pending)

    def equivalent_action_groups(self):
        """Map complete card plays to executable representatives, keeping targets."""
        groups = np.arange(self.action_space.n, dtype=np.int64)
        if not self._joint_actions or self._phase() != 'combat' or self.thick.bc is None:
            return groups
        slots = self.thick.bc.equivalent_play_slots()
        mask = self.action_masks()
        base = C.AUTOREGRESSIVE_PLAY if self._autoregressive_actions else C.JOINT_PLAY
        for slot, representative in enumerate(slots):
            if slot == representative:
                continue
            for target in range(6):
                source = base + slot * 6 + target
                destination = base + representative * 6 + target
                if mask[source] and mask[destination]:
                    groups[source] = destination
        return groups

    def action_masks(self):
        """Bool[N_ACTIONS] legal mask for the CURRENT (phase, arg_step). Name
        matches sb3-contrib's ActionMasker convention."""
        if self._cached_action_mask is not None:
            return self._cached_action_mask.copy()
        mask = np.zeros(self.action_space.n, dtype=bool)
        if self._sequential_rewards is not None and self._phase() == 'combat_reward':
            return self._sequential_rewards.mask(self)
        if self._at_combat_exit_anchor():
            mask[C.AUTOREGRESSIVE_END] = True  # forced continue; never executes End Turn
            return mask
        if self._joint_actions and self._phase() == 'combat':
            # Settlement clears bc on death while the room still says combat.
            ids = [] if self.thick.bc is None else [aid for aid, _ in self._joint_policy_actions()]
            self._cached_action_mask = C.joint_mask(ids, contract=self.combat_action_contract)
            return self._cached_action_mask.copy()
        desc = self._multi_desc()
        if desc is not None:
            for i in A.multi_legal_ids(desc, self._multi):
                mask[i] = True
        elif (self.thick.bc is not None and self._phase() == "combat"
              and self._pending is None):
            # Combat search repeatedly asks for masks on cloned branches.  Use
            # the native fixed combat mask directly when the thin codec is at
            # its root; pending target selection still uses the general path.
            mask = self._combat_action_mask_fast()
        else:
            for i in A.legal_ids(self._legal(), self._pending, self._phase()):
                mask[i] = True
        self._cached_action_mask = mask
        return mask.copy()

    def _info(self):
        if self._token_rollout_info:
            return {}
        info = {
            "combat_action_contract": self.combat_action_contract,
            "action_mask": self.action_masks(),
            "phase": self._phase(),
            "arg_step": self._arg_step(),
            "pending": self._pending,
            "multi_selected": (sorted(self._multi)
                               if self._multi is not None else None),
        }
        run_stats = getattr(self.thick, "run_stats", None)
        if run_stats is not None:
            info["run_stats"] = run_stats()
        return info

    # ---------------------------------------------------------------- render


    def _combat_canon(self):
        if self.thick.bc is not None:
            return normalize_sim(self.thick.bc.to_dict())
        return None


def _card_label(canon, hand_idx):
    if not canon:
        return f"hand #{hand_idx}"
    try:
        c = canon["hand"][hand_idx]
    except (KeyError, IndexError, TypeError):
        return f"hand #{hand_idx}"
    return f"{c['id']}+" if c.get("up") else c["id"]
