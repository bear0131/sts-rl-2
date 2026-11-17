"""SimCombatEnv: a Gymnasium env for a single Slay the Spire combat, backed by
the sts_lightspeed sim.

This is the ONLY file in env/ that imports slaythespire. It owns the sim/Gym
glue; encode.py and actions.py stay backend-agnostic so a future RealCombatEnv
(real game via bridge) can reuse them unchanged — only this file is swapped.

Status: skeleton. reset() needs a GameContext advanced to a real pre-combat
state (Neow + map progression push miscRng into place — a vanilla gc does not
reproduce real combats; see DEVNOTES). For now reset() takes a gc_factory the
caller supplies. Reward shaping is a placeholder (win/loss + hp delta).
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces

# `import env.core` (the package __init__) puts the sim build dir and bridge/ on
# sys.path; that must run before importing slaythespire / schemas.
import slaythespire as sts
from sts2.game.combat_state import normalize_sim, normalize_sim_global, combat_select_options

from . import encode
from . import actions


# sim InputState ints (see DEVNOTES / bindings): 1 = PLAYER_NORMAL, 2 = CARD_SELECT
_PLAYER_NORMAL = 1
_CARD_SELECT = 2
# BattleContext.to_dict()["outcome"] uses the combat-side Outcome enum
# (BattleContext.h): UNDECIDED=0, PLAYER_VICTORY=1, PLAYER_LOSS=2, PLAYER_ESCAPE=3. This is NOT
# the same as the module-level sts.GameOutcome enum, whose ints are different
# (UNDECIDED=1, VICTORY=2, LOSS=0) — do not compare the two.
_OUTCOME_UNDECIDED = 0
_OUTCOME_VICTORY = 1
_OUTCOME_LOSS = 2
_OUTCOME_ESCAPE = 3


# ---- combat sts-glue, shared with SimGameEnv ----
# These two are the only combat helpers that touch the sim. SimGameEnv holds its
# own BattleContext mid-run and reuses them so the legal-action <-> 71-id mapping
# (RNG-verified) has a single source of truth.

def legal_mask(bc):
    """Return the fixed combat mask using the native path when available.

    The C++ binding and the fallback both use the simulator's legal-actions
    contract, so the abstract ids still line up with ``bc.execute``.
    """
    # Newer simulator builds perform the same mapping in C++ and return one
    # freshly allocated NumPy array. Keep the Python path for older builds and
    # alternate backends so the environment remains backwards compatible.
    native_mask = getattr(bc, "legal_combat_mask", None)
    if native_mask is not None:
        mask = np.asarray(native_mask(), dtype=bool)
        if mask.shape != (actions.N_ACTIONS,):
            raise RuntimeError(
                "legal_combat_mask returned unexpected shape "
                f"{mask.shape}; expected {(actions.N_ACTIONS,)}"
            )
        return mask

    mask = np.zeros(actions.N_ACTIONS, dtype=bool)
    for a in bc.legal_actions():
        t = a.action_type
        if t == sts.ActionType.END_TURN:
            mask[actions.END_TURN] = True
        elif t == sts.ActionType.CARD:
            tgt = a.target_idx
            # sim encodes "no target" as a sentinel; treat out-of-range as untargeted
            tgt = tgt if 0 <= tgt < actions.MAX_MONSTERS else None
            if a.source_idx < actions.HAND_SLOTS:
                mask[actions.encode_play(a.source_idx, tgt)] = True
        elif t == sts.ActionType.SINGLE_CARD_SELECT:
            if a.source_idx < actions.SELECT_SLOTS:
                mask[actions.encode_select(a.source_idx)] = True
        elif t == sts.ActionType.MULTI_CARD_SELECT:
            # The sim's single forced action for EXHAUST_MANY / GAMBLE card-select
            # tasks (it resolves the whole screen in one shot — no per-card choice
            # is modeled). Surface it as select slot 0; to_sts_action() consults bc
            # to emit MULTI rather than SINGLE for it.
            mask[actions.encode_select(0)] = True
    return mask


def _is_multi_select(bc):
    """True when the live card-select screen is the MULTI_CARD_SELECT catch-all
    (EXHAUST_MANY / GAMBLE) — its only legal action is one MULTI_CARD_SELECT."""
    if bc is None:
        return False
    return any(a.action_type == sts.ActionType.MULTI_CARD_SELECT
               for a in bc.legal_actions())


def to_sts_action(kind, bc=None):
    """Decoded abstract action tuple (from actions.decode) -> sts.Action.

    For KIND_SELECT the abstract id does not record whether the live screen is a
    SINGLE or MULTI card-select (they share the select-slot ids), so the caller
    passes the live `bc` and we read the screen type off it. Absent bc we default
    to SINGLE (the common case; MULTI only arises on EXHAUST_MANY / GAMBLE)."""
    if kind[0] == actions.KIND_END:
        return sts.Action(sts.ActionType.END_TURN)
    if kind[0] == actions.KIND_PLAY:
        _, h, t = kind
        if t is None:
            return sts.Action(sts.ActionType.CARD, h)
        return sts.Action(sts.ActionType.CARD, h, t)
    if kind[0] == actions.KIND_SELECT:
        if _is_multi_select(bc):
            return sts.Action(sts.ActionType.MULTI_CARD_SELECT, 0)
        return sts.Action(sts.ActionType.SINGLE_CARD_SELECT, kind[1])
    raise ValueError(kind)
