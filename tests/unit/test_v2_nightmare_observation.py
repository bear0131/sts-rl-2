"""Semantic regression for the pending Nightmare target (TODO V2-OBS-NIGHTMARE)."""
import numpy as np
import pytest

import sts_v2_native as N


def _nightmare_pair():
    env = N.VecStsEnv(2, ascension=20, base_seed=731, num_threads=1, character="silent")
    env.test_enter_battle(0, N.encounter_id_by_name("JAW_WORM"))
    env.test_set_energy(0, 5)
    env.test_set_monster_hp(0, 0, 500)
    env.test_set_hand(0, [(N.card_id_by_name(name), 0, 0)
                          for name in ("NIGHTMARE", "STRIKE_GREEN", "DEFEND_GREEN")])
    env.test_step_slot(0, N.COMBAT_PLAY_UNTARGETED, False)
    env.clone_slot(0, 1)
    env.test_step_slot(0, N.COMBAT_PICK_CARD, False)
    env.test_step_slot(1, N.COMBAT_PICK_CARD + 1, False)
    return env


def test_nightmare_different_targets_produce_different_next_turn_cards():
    env = _nightmare_pair()
    assert env.slot_info(0)["hand_ids"] == env.slot_info(1)["hand_ids"]
    for slot in (0, 1):
        env.test_step_slot(slot, N.COMBAT_END_TURN, False)
    assert env.slot_info(0)["hand_ids"][:3] == [N.card_id_by_name("STRIKE_GREEN")] * 3
    assert env.slot_info(1)["hand_ids"][:3] == [N.card_id_by_name("DEFEND_GREEN")] * 3


@pytest.mark.xfail(strict=True, reason="TODO V2-OBS-NIGHTMARE: pending target identity is absent from both prefix and combat observations")
def test_nightmare_pending_target_must_be_observable():
    env = _nightmare_pair()
    slots = np.asarray([0, 1], dtype=np.int32)
    groups = (env.encode_static_prefixes(slots), env.encode_combat_batch(slots))
    assert any(not np.array_equal(value[0], value[1])
               for obs in groups for value in obs.values()), (
        "Nightmare on Strike and Defend must be distinguishable before next turn; "
        "the current encoder emits only the number of pending targets"
    )
