#pragma once
#include "sim/search/Action.h"
#include "projected_buttons.h"
#include "split_targets.cuh"

namespace sts::train {
// One writer owns the six button positions and five native target handles of its
// card or potion. After a source choice only its writer participates.
inline unsigned normalGroup(const BattleContext &battle, int group, unsigned enemies, int prefix,
                            deck_input::ProjectedButtons &out) {
    using namespace search;
    const int pending = split_target::pending(prefix);
    if (pending >= 0 && pending != group) return 0;
    const bool card = group < 10;
    const int index = card ? group : group - 10;
    bool targeted;
    if (card) {
        if (index >= battle.cards.cardsInHand || !battle.cards.hand[index].canUseOnAnyTarget(battle)) return 0;
        targeted = battle.cards.hand[index].requiresTarget();
    } else {
        if (!battle.canDrinkPotion(index)) return 0;
        targeted = potionRequiresTarget(battle.potions[index]);
    }
    const auto kind = card ? ActionType::CARD : ActionType::POTION;
    const int base = 1 + 6 * group;
    if (!targeted) {
        if (pending >= 0) return 0;
        out.by_id[base + 5] = search::Action(kind, index).bits;
        return 32;
    }
    if (!enemies) return 0;
    for (int t = 0; t < 5; ++t)
        if (enemies & (1u << t)) out.by_id[(pending >= 0 ? 1 : base) + t] = search::Action(kind, index, t).bits;
    if (pending >= 0 || !(prefix & split_target::mode)) return enemies;
    out.sourceTargets[group] = static_cast<unsigned char>(enemies);
    out.by_id[base + 5] = split_target::select_source | unsigned(group);
    return 32;
}
}
