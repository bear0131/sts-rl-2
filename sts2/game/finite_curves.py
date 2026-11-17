"""Finite frozen-teacher continuation curves; no model or simulator imports."""
from copy import deepcopy
import hashlib
import json
import math

import numpy as np

OBJECTIVE = 'combat-finite-upper-curves-v1'
SCHEMA = 'frozen-upper-hp-curve-bank-v1'


def curve_key(act, encounter, outlet):
    return f'{int(act)}|{encounter}|{outlet}'


def exit_identity(gc, battle):
    """Capture the original encounter before settlement can advance the game."""
    if battle is None or not battle.is_battle_over:
        return None
    from .combat_value import combat_terminal_outcome
    outcome = combat_terminal_outcome(battle)
    if outcome not in ('win', 'escape', 'loss'):
        raise ValueError('unknown finite-curve combat outcome')
    return dict(act=int(gc.act), encounter=str(gc.encounter).split('.')[-1], outlet=outcome)


def settled_exit(identity, gc):
    if identity is None:
        return None
    return dict(identity, hp=int(gc.cur_hp), max_hp=int(gc.max_hp),
                potions=sum(str(p) not in ('EMPTY_POTION_SLOT', 'INVALID')
                            for p in gc.overworld_potions))
