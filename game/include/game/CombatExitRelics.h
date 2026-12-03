#pragma once
#include "game/GameContext.h"
#include <cmath>

namespace sts {
template <class PlayerState>
inline void applyCombatExitRelics(GameContext &g, const PlayerState &player, bool survived, bool hasTail) {
    // endBattle runs before the room leaves COMBAT, so Magic Flower applies.
    const auto heal = [&g](int amount) {
        if (g.hasRelic(RelicId::MAGIC_FLOWER)) {
            amount = static_cast<int>(std::round(static_cast<float>(amount) * 1.5f));
        }
        g.playerHeal(amount); // Still respects Mark of the Bloom.
    };
    // AbstractRoom triggers Meat before player.onVictory iterates the relics.
    if (survived && g.hasRelic(RelicId::MEAT_ON_THE_BONE) && g.curHp <= g.maxHp / 2) {
        heal(12);
    }
    if (survived && player.template hasStatus<PlayerStatus::SELF_REPAIR>()) {
        heal(player.template getStatus<PlayerStatus::SELF_REPAIR>());
    }
    for (auto &r : g.relics.relics) {
        switch (r.id) {
        case RelicId::ANCIENT_TEA_SET:
            r.data = 0;
            break;
        case RelicId::HAPPY_FLOWER:
            r.data = player.happyFlowerCounter;
            break;

        case RelicId::INCENSE_BURNER:
            r.data = player.incenseBurnerCounter;
            break;

        case RelicId::INK_BOTTLE:
            r.data = player.inkBottleCounter;
            break;

        case RelicId::INSERTER:
            r.data = player.inserterCounter;
            break;

        case RelicId::NEOWS_LAMENT:
            r.data = player.neowLamentRemaining;
            break;

        case RelicId::NUNCHAKU:
            r.data = player.nunchakuCounter;
            break;

        case RelicId::PEN_NIB:
            // possible bug
            if (player.penNibCounter == -1) {
                r.data = 9;
            } else {
                r.data = player.penNibCounter;
            }
            break;

        case RelicId::SUNDIAL:
            r.data = player.sundialCounter;
            break;

        case RelicId::LIZARD_TAIL:
            if (!hasTail) {
                r.data = 0;
            }
            break;

        case RelicId::BURNING_BLOOD:
            if (survived) {
                heal(6);
            }
            break;

        case RelicId::BLACK_BLOOD:
            if (survived) {
                heal(12);
            }
            break;

        case RelicId::FACE_OF_CLERIC:
            if (survived) {
                ++g.maxHp;
                heal(1);
            }
            break;

        default:
            break;
        }
    }
}
} // namespace sts
