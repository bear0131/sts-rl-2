#pragma once
#include "game/GameContext.h"

namespace sts::train {
// Canonical room format shared by the on-disk checkpoint and the GPU's
// resident room. Its byte order and variable-length fields match STSBND02.
template <bool reading, class Bytes> struct RoomCodec {
    Bytes &io;
    template <class... T> void fields(T &...v) { (field(v), ...); }
    void field(bool &v) {
        std::uint8_t bit = reading ? 0 : static_cast<std::uint8_t>(v);
        field(bit);
        io.check(bit <= 1, "invalid boundary flag");
        if constexpr (reading)
            v = bit != 0;
    }
    template <class T> void field(T &scalar) {
        static_assert(__is_enum(T) || !__is_class(T), "room field requires a serializer");
        static_assert(sizeof(T) <= 8, "invalid room scalar");
        io.bytes(&scalar, sizeof(T));
    }
    template <class T, std::size_t n> void field(std::array<T, n> &a) {
        for (auto &v : a)
            field(v);
    }
    template <class T, std::size_t n> void field(T (&a)[n]) {
        for (auto &v : a)
            field(v);
    }
    template <class T, int limit> void field(fixed_list<T, limit> &a) {
        int n = a.size();
        field(n);
        io.check(unsigned(n) <= limit, "invalid fixed room list");
        if constexpr (reading)
            a.resize(n);
        for (auto &v : a)
            field(v);
    }
    template <class T> void field(std::vector<T> &a) {
        int n = int(a.size());
        field(n);
        io.check(unsigned(n) <= 4096, "invalid room pool size");
        if constexpr (reading)
            a.resize(n);
        for (auto &v : a)
            field(v);
    }
    void field(Card &v) { fields(v.id, v.misc, v.upgraded); }
    void field(Neow::Option &v) { fields(v.r, v.d); }
    void field(SelectScreenCard &v) { fields(v.card, v.deckIdx); }
    void field(RelicInstance &v) { fields(v.id, v.data); }
    void field(Random &v) { fields(v.seed0, v.seed1, v.counter); }
    void field(Deck &v) {
        fields(v.cards, v.cardTypeCounts, v.bottleIdxs, v.upgradeableCount, v.transformableCount);
    }
    void field(RelicContainer &v) { fields(v.relics, v.relicBits0, v.relicBits1, v.relicBits2); }
    void field(Shop &s) { fields(s.prices, s.removeCost, s.cards, s.potions, s.relics); }
    void field(Rewards &r) {
        fields(r.goldRewardCount, r.gold, r.cardRewardCount, r.cardRewards, r.relicCount, r.relics,
               r.potionCount, r.potions, r.emeraldKey, r.sapphireKey);
        io.check(unsigned(r.goldRewardCount) <= r.gold.size() &&
                     unsigned(r.cardRewardCount) <= r.cardRewards.size() &&
                     unsigned(r.relicCount) <= r.relics.size() && unsigned(r.potionCount) <= r.potions.size(),
                 "invalid reward counts");
    }
    void field(MapNode &v) {
        fields(v.x, v.y, v.parentCount, v.parents, v.edgeCount, v.edges, v.room);
        io.check(unsigned(v.parentCount) <= v.parents.size() && unsigned(v.edgeCount) <= v.edges.size(),
                 "invalid map adjacency");
    }
    void field(Map &v) { fields(v.burningEliteX, v.burningEliteY, v.burningEliteBuff, v.nodes); }
    void field(ScreenStateInfo &s) {
        fields(s.encounter, s.transformRng, s.selectScreenType, s.toSelectCount, s.toSelectCards,
               s.haveSelectedCards, s.eventData, s.hpAmount0, s.hpAmount1, s.hpAmount2, s.phase, s.rewards,
               s.upgradeOne, s.cleanUpIsRemoveCard, s.haveGold, s.chestSize, s.tier, s.goldLoss, s.potionIdx,
               s.gold, s.cardIdx, s.relicIdx0, s.relicIdx1, s.skillCardDeckIdx, s.powerCardDeckIdx,
               s.attackCardDeckIdx, s.bossRelics, s.neowRewards, s.rewardsContainer, s.stolenGold, s.shop);
    }
    void frame(std::shared_ptr<const GameContextAction::Frame> &f, int depth) {
        bool present = bool(f);
        field(present);
        if (!present)
            return;
        io.check(depth < 64, "invalid continuation depth");
        if constexpr (reading) {
            auto copy = std::make_shared<GameContextAction::Frame>();
            fields(copy->resume, copy->rewards);
            frame(copy->previous, depth + 1);
            f = std::move(copy);
        } else {
            auto &copy = const_cast<GameContextAction::Frame &>(*f);
            fields(copy.resume, copy.rewards);
            frame(copy.previous, depth + 1);
        }
    }
    void room(GameContext &g, int depth = 0) {
        fields(g.noteForYourselfCard, g.skipBattles, g.fixedRewardWorldline, g.seed, g.aiRng, g.cardRandomRng,
               g.cardRng, g.eventRng, g.mathUtilRng, g.merchantRng, g.miscRng, g.monsterHpRng, g.monsterRng,
               g.neowRng, g.potionRng, g.relicRng, g.shuffleRng, g.treasureRng, g.eventList, g.shrineList,
               g.specialOneTimeEventList, g.commonRelicPool, g.uncommonRelicPool, g.rareRelicPool,
               g.shopRelicPool, g.bossRelicPool, g.colorlessCardPool, g.monsterListOffset, g.monsterList,
               g.eliteMonsterListOffset, g.eliteMonsterList, g.secondBoss, g.outcome, g.screenState, g.info,
               g.lastRoom, g.curEvent, g.curRoom, g.boss, g.monsterChance, g.shopChance, g.treasureChance,
               g.potionChance, g.cardRarityFactor, g.shopRemoveCount, g.speedrunPace, g.curMapNodeX,
               g.curMapNodeY);
        bool map = bool(g.map);
        field(map);
        if (map) {
            if constexpr (reading)
                g.map = std::make_shared<Map>();
            field(*g.map);
        }
        fields(g.act, g.ascension, g.floorNum, g.cc, g.curHp, g.maxHp, g.gold, g.potionCount, g.potionCapacity,
               g.potions, g.relics, g.deck, g.blueKey, g.greenKey, g.redKey, g.regainControlAction.next);
        frame(g.regainControlAction.frame, 0);
        field(g.combatEntryOption);
        bool entry = bool(g.combatEntryState);
        field(entry);
        if (entry) {
            io.check(depth < 16, "invalid nested event entrance");
            bool sharedMap = false;
            if constexpr (!reading)
                sharedMap = g.map && g.map == g.combatEntryState->map;
            field(sharedMap);
            if constexpr (reading) {
                auto original = std::make_shared<GameContext>();
                room(*original, depth + 1);
                if (sharedMap)
                    original->map = g.map;
                g.combatEntryState = std::move(original);
            } else
                room(const_cast<GameContext &>(*g.combatEntryState), depth + 1);
        }
    }
};
} // namespace sts::train
