#pragma once
#include "game/GameContext.h"
#include <array>
#include <vector>

namespace sts { class GameContext; }
namespace sts::search {
// Public combat entities v1. Row order is not a learned feature. Source row
// references are gather indices, never numeric policy inputs. Each monster
// retains its simulator slot, including gaps between living monsters.
enum class PlayoutKind { Battle, Player, Power, Relic, Card, Monster, MonsterPower,
                         Move, Potion, Selection, Counter, Order, Count };
constexpr int PLAYOUT_ENTITY_STRIDE = 512, PLAYOUT_ENTITY_FLOATS = 16;
enum class PlayoutZone { Battle, Player, Hand, HiddenDraw, KnownDraw, Discard,
                         Exhaust, Stasis, Generated, Pending, MasterDeck,
                         OwnedRelic, ActiveRelic, Potion, Monster, Count };
struct PlayoutEntity {
    int id, zone, monster = -1;
    std::array<float, PLAYOUT_ENTITY_FLOATS> numbers{};
};
std::vector<PlayoutEntity> playoutInventory(const GameContext &game);
}
