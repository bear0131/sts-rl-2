#pragma once
#include "training/incoming_damage.h"

namespace training_battle {
template<Hit hit>
inline void applyPlayerHit(sts::Player &p, sts::BattleContext &battle, int amount,
                           int enemy, bool selfDamage) {
    using namespace sts;
    if constexpr (hit == Hit::hpLoss) {
        if (amount <= 0) return;
    }
    if constexpr (hit == Hit::attack) assert(amount >= 0);
#ifdef sts_asserts
    if constexpr (hit == Hit::damage) assert(amount >= 0);
#endif
    const auto result = resolveHit<hit>({
        p.block, hit != Hit::attack && p.hasStatus<PS::INTANGIBLE>(),
        p.hasStatus<PS::BUFFER>(), hit == Hit::attack && p.hasRelic<R::TORII>(),
        p.hasRelic<R::TUNGSTEN_ROD>()}, amount);
    if constexpr (hit != Hit::hpLoss) p.block = result.block;
    if (result.spendBuffer) p.decrementStatus<PS::BUFFER>();
    if constexpr (hit == Hit::attack) {
        if (p.hasStatus<PS::THORNS>())
            battle.addToTop(Actions::DamageEnemy(enemy, p.getStatus<PS::THORNS>()));
        if (p.hasStatus<PS::FLAME_BARRIER>())
            battle.addToTop(Actions::DamageEnemy(enemy, p.getStatus<PS::FLAME_BARRIER>()));
        p.lastAttackUnblockedDamage = result.hpLoss > 0 ? std::min(result.hpLoss, int(p.curHp)) : 0;
        if (result.hpLoss > 0) {
            if (p.hasStatus<PS::PLATED_ARMOR>()) p.decrementStatus<PS::PLATED_ARMOR>();
            if (battle.monsters.arr[enemy].hasStatus<MS::PAINFUL_STABS>())
                battle.addToBot(Actions::MakeTempCardInDiscard({CardId::WOUND}));
        }
    }
    if (result.hpLoss > 0) p.hpWasLost(battle, result.hpLoss, selfDamage);
}
} // namespace training_battle
