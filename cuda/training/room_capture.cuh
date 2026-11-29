#pragma once
#include "training/room_result.h"
namespace sts::train {
inline void captureRoomResult(const BattleContext &b, RoomResult &r) {
    r.won = b.outcome == Outcome::PLAYER_VICTORY;
    r.escaped = b.outcome == Outcome::PLAYER_ESCAPE;
    const auto &p = b.player;
    r.hp = p.curHp;
    r.maxHp = p.maxHp;
    r.gold = p.gold;
    r.tail = p.hasRelicRuntime(RelicId::LIZARD_TAIL);
    r.omamori = p.hasRelicRuntime(RelicId::OMAMORI);
    r.happyFlowerCounter = p.happyFlowerCounter;
    r.incenseBurnerCounter = p.incenseBurnerCounter;
    r.inkBottleCounter = p.inkBottleCounter;
    r.inserterCounter = p.inserterCounter;
    r.neowLamentRemaining = p.neowLamentRemaining;
    r.nunchakuCounter = p.nunchakuCounter;
    r.penNibCounter = p.penNibCounter;
    r.sundialCounter = p.sundialCounter;
    r.potions = b.potions;
    r.potionCount = b.potionCount;
    r.ai = b.aiRng;
    r.cardRandom = b.cardRandomRng;
    r.misc = b.miscRng;
    r.monsterHp = b.monsterHpRng;
    r.potion = b.potionRng;
    r.shuffle = b.shuffleRng;
    const auto &first = b.monsters.arr[0];
    r.implanted = first.id == MonsterId::WRITHING_MASS && first.miscInfo == Monster::IMPLANT_PENDING;
    r.stolen = 0;
    if (!r.escaped && b.miscBits.test(0)) {
        for (int i = 0; i < b.monsters.monsterCount; ++i) {
            const auto &m = b.monsters.arr[i];
            const bool thief = m.id == MonsterId::LOOTER || m.id == MonsterId::MUGGER;
            const bool left = m.curHp > 0 && (m.moveHistory[0] == MonsterMoveId::LOOTER_ESCAPE ||
                                              m.moveHistory[0] == MonsterMoveId::MUGGER_ESCAPE);
            if (thief && !left)
                r.stolen += m.miscInfo;
        }
    }
    for (auto &mask : r.changed)
        mask = 0;
    auto visit = [&](const CardInstance &c) {
        const auto slot = unsigned(c.uniqueId);
        if (c.id == CardId::RITUAL_DAGGER && slot < Deck::MAX_SIZE) {
            r.dagger[slot] = c.specialData;
            r.changed[slot / 32] |= 1u << (slot % 32);
        }
    };
    for (const auto &c : b.cards.drawPile)
        visit(c);
    for (const auto &c : b.cards.discardPile)
        visit(c);
    for (const auto &c : b.cards.exhaustPile)
        visit(c);
    for (int j = 0; j < b.cards.cardsInHand; ++j)
        visit(b.cards.hand[j]);
}
} // namespace sts::train
