"""Count search roots opened for target picks in an existing native trajectory."""
import argparse
import json
from pathlib import Path

import numpy as np


def columns(directory, schema, section, widths, rows):
    spec = schema[section]
    size = schema[{"observations": "observation_bytes", "targets": "target_bytes"}[section]]
    names, formats, offsets = [], [], []
    for name, width in widths.items():
        dtype, offset, dims = spec[name]
        if tuple(dims) != width:
            raise ValueError(f"unexpected shape for {name}")
        names.append(name)
        formats.append((dtype, width) if width else dtype)
        offsets.append(offset)
    dtype = np.dtype(dict(names=names, formats=formats, offsets=offsets, itemsize=size))
    path = directory / (section + ".bin")
    if path.stat().st_size != rows * len(schema["slots"]) * size:
        raise ValueError(f"truncated {section}")
    return np.memmap(path, mode="r", dtype=dtype, shape=(rows, len(schema["slots"])))


def count(search, boss, card, potion, legal_count, actions, normal_budget, boss_budget):
    pending = (card > 0) | (potion > 0)
    if np.any((card > 0) & (potion > 0)) or np.any(search & (legal_count < 2)):
        raise ValueError("invalid target prefix or forced search root")
    budgets = np.where(boss, boss_budget, normal_budget)
    # A world is shared only by sibling first actions from the same root.
    # The final world can have fewer actions than the other worlds.
    searched_budgets = budgets[search]
    first_actions = legal_count[search]
    paired_worlds = int(((searched_budgets + first_actions - 1) // first_actions).sum())
    target_roots = search & pending
    paired = target_roots[1:] & search[:-1]
    # Public source IDs in split_target::project are 6 * (one-based group).
    source = 6 * np.where(card > 0, card, 10 + potion)
    if np.any(pending[1:] & (actions[:-1] != source[1:])):
        raise ValueError("target prefix does not match preceding actual source button")
    return dict(roots=int(search.sum()), leaves=int(searched_budgets.sum()),
                paired_worlds=paired_worlds, repeated_world_initializations=int(searched_budgets.sum()) - paired_worlds,
                target_steps=int(pending.sum()), forced_target_steps=int((pending & (legal_count == 1)).sum()),
                target_roots=int(target_roots.sum()), target_leaves=int(budgets[target_roots].sum()),
                target_roots_at_window_start=int(target_roots[0].sum()),
                back_to_back_searches=int(paired.sum()), second_root_leaves=int(budgets[1:][paired].sum()),
                normal_pairs=int((paired & ~boss[1:]).sum()), boss_pairs=int((paired & boss[1:]).sum()))


def audit(directory):
    schema = json.loads((directory / "schema.json").read_bytes())
    collection = json.loads((directory / "collection.json").read_bytes())
    if schema["format"] != "sts-native-rollout-v2":
        raise ValueError("unrecognized trajectory schema")
    h = schema["horizon"]
    physical = dict(player_scalars=(6,), player_buffs=(110,), combat_counters=(24,),
                    monster_id=(5,), monster_move=(5,), monster_scalars=(5, 6), monster_buffs=(5, 50),
                    hand_ids=(10,), hand_costs=(10,), draw_counts=(371,), discard_counts=(371,),
                    exhaust_counts=(371,), potions=(5,))
    observations = columns(directory, schema, "observations", dict(
        phase=(1,), search_seen=(198,), combat_legal=(198,), combat_exit_anchor=(2,), pending_card_slot=(1,), pending_potion_slot=(1,),
        combat_is_boss=(1,), **physical), h + 1)[:h]
    actions = columns(directory, schema, "targets", {"actions": ()}, h)["actions"]
    search = observations["search_seen"].any(axis=-1)
    card, potion, boss = (observations[k][..., 0] for k in
                         ("pending_card_slot", "pending_potion_slot", "combat_is_boss"))
    legal_count = observations["combat_legal"].sum(axis=-1)
    result = count(search, boss.astype(bool), card, potion, legal_count, actions,
                   schema["normal_budget"], schema["boss_budget"])
    # The forced button is known on device. Its next live decision still has
    # to wait for both receipts because the real-row storage is game-indexed.
    normal_battle = (observations["phase"][..., 0] == 1) & ~observations["combat_exit_anchor"].any(axis=-1)
    forced = (legal_count == 1) & normal_battle
    following = forced[:-1] & search[1:]
    result.update(forced_battle_steps=int(forced.sum()),
                  forced_immediately_before_search=int(following.sum()),
                  following_search_leaves=int(np.where(boss[1:], schema["boss_budget"],
                                                        schema["normal_budget"])[following].sum()))
    if result["roots"] != collection["search_roots"] or result["leaves"] != collection["search_leaves"]:
        raise ValueError("observations do not reconstruct recorded root and leaf counts")
    paired = search[:-1] & search[1:] & ((card[1:] > 0) | (potion[1:] > 0))
    steps, slots = np.nonzero(paired)
    changes = {}
    for name in physical:
        v = observations[name]
        changed = np.zeros(len(steps), dtype=bool)
        for lo in range(0, len(steps), 512):
            block = slice(lo, lo + 512)
            t, g = steps[block], slots[block]
            changed[block] = np.any(v[t, g] != v[t + 1, g], axis=tuple(range(1, v.ndim - 1)))
        changes[name] = int(changed.sum())
    return dict(rank=schema["rank"], checkpoint_sha256=schema["checkpoint_sha256"], steps=h,
                slots=len(schema["slots"]), search=result, pairs_with_field_changed=changes,
                work={k: collection[k] for k in ("real_actions", "transitions", "search_roots",
                      "search_leaves", "search_transitions", "optimizer_updates")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectory", type=Path)
    print(json.dumps(audit(parser.parse_args().trajectory), indent=2))
