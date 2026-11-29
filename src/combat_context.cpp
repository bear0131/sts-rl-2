#include "combat_context.h"
#include <stdexcept>

namespace sts::train {
CombatContext::CombatContext(const GameContext &game, const BattleContext &battle) {
    run = {game.ascension / 20.f, game.act / 4.f, game.floorNum / 56.f};
    keys = {float(game.redKey), float(game.greenKey), float(game.blueKey)};
    character = game.cc == CharacterClass::INVALID ? 0 : 1 + int(game.cc);
    boss = int(game.boss);
    inventory.deckCount = game.deck.size();
    for (int j = 0; j < inventory.deckCount; ++j) {
        const auto &card = game.deck.cards[j];
        cards[j] = int(card.id);
        upgrades[j] = card.getUpgraded() / 5.f;
        inventory.misc[j] = card.misc;
    }
    readGrowth(battle, inventory.misc, inventory.deckCount);
    inventory.relicCount = int(game.relics.relics.size());
    if (inventory.relicCount > relicSlots)
        throw std::runtime_error("public relic capacity exceeded");
    for (int j = 0; j < inventory.relicCount; ++j) {
        const auto &r = game.relics.relics[j];
        inventory.relics[j] = int(r.id) + 1;
        inventory.initialCounters[j] = r.id == RelicId::ANCIENT_TEA_SET ? 0.f : r.data / 10.f;
    }

    if (!game.map)
        throw std::runtime_error("missing public act map");
    bool choices[15][7]{}, reachable[15][7]{};
    const int current = game.curMapNodeY;
    for (int col : game.getMapChoices()) {
        const int row = current < 14 ? current + 1 : 14;
        choices[row][col] = reachable[row][col] = true;
    }
    // Public room, coordinates, flags and physical children. Choice flags
    // include Wing Boots; descendants only follow physical edges. Beyond the
    // last row the boss has no slot in the public map.
    constexpr int roomId[] = {5, 4, 3, 2, 1, 6, 7, 8, 0, 9};
    for (int y = 0; y < 15; ++y)
        for (int x = 0; x < 7; ++x) {
            const auto &node = game.map->getNode(x, y);
            if (node.room == Room::NONE)
                continue;
            MapToken token{y * 7 + x, roomId[int(node.room)], {}};
            auto &f = token.features;
            f[0] = x / 6.f;
            f[1] = y / 14.f;
            f[2] = game.curMapNodeX == x && current == y;
            f[3] = choices[y][x];
            f[4] = reachable[y][x];
            if (y < 14)
                for (int k = 0; k < node.edgeCount; ++k) {
                    const int child = node.edges[k];
                    f[5 + child] = 1.f;
                    if (reachable[y][x])
                        reachable[y + 1][child] = true;
                }
            map.push_back(token);
        }
}
} // namespace sts::train
