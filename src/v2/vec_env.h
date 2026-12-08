#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <functional>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <thread>
#include <vector>

#include "combat/BattleContext.h"
#include "game/GameContext.h"
#include "sim/search/Action.h"
#include "sim/search/CombatChoices.h"
#include "v2/obs_v21.h"
#include "v2/upper_obs_v21.h"

namespace sts::v2 {

constexpr int kPhaseUpper = 0;
constexpr int kPhaseCombat = 1;
constexpr int kPhaseExitAnchor = 2;

struct RewardConfig {
    float floor_reward = 0.002f;
    float act1_bonus = 0.10f;
    float act2_bonus = 0.20f;
    float act3_bonus = 0.30f;
    float key_bonus = 0.02f;
    float act4_entry_bonus = 0.0f;
    float heart_bonus = 1.00f;
    bool enable_act4 = true;
    bool force_last_chance_keys = true;
    bool heavenly_punishment = false;   // heavenly-punishment-v1: 20 unblockable HP loss at turn>=20 or >100 cards/turn
    int max_episode_steps = 4000;
};

struct EpisodeRecord {
    std::uint64_t seed = 0;
    int heart_win = 0;
    int act3_clear = 0;
    int act4_entry = 0;
    int end_act = 1;
    int end_floor = 0;
    int keys = 0;
    int steps = 0;
    int truncated = 0;
    float total_reward = 0.0f;
};

struct BehaviorCounters {
    std::int64_t camp_both_opp = 0;
    std::int64_t camp_both_smith = 0;
    std::int64_t camp_fullhp_opp = 0;
    std::int64_t camp_fullhp_smith = 0;
    std::int64_t camp_recall_chosen = 0;
    std::int64_t gold_opp = 0;
    std::int64_t gold_taken = 0;
    std::int64_t relic_opp = 0;
    std::int64_t relic_taken = 0;
    std::int64_t potion_opp = 0;
    std::int64_t potion_taken = 0;
    std::int64_t card_opp = 0;
    std::int64_t card_skipped = 0;
    std::int64_t boss_relic_opp = 0;
    std::int64_t boss_relic_skipped = 0;
};

// Lightweight persistent thread pool for parallel env stepping & MCTS expansion
class ThreadPool {
public:
    explicit ThreadPool(int nThreads) : n_(std::max(1, nThreads)) {
        if (n_ <= 1) return;
        workers_.reserve(n_ - 1);
        for (int i = 1; i < n_; ++i) {
            workers_.emplace_back([this, i]() { workerLoop(i); });
        }
    }

    ~ThreadPool() {
        if (workers_.empty()) return;
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++gen_;
        }
        cvStart_.notify_all();
        for (auto &t : workers_) t.join();
    }

    int numThreads() const { return n_; }

    template <typename Fn>
    void parallelFor(int count, Fn &&fn) {
        if (count <= 0) return;
        if (n_ <= 1 || count <= 1) {
            for (int i = 0; i < count; ++i) fn(i, 0);
            return;
        }
        const int active = std::min(n_, count);
        std::function<void(int, int)> task = [&](int tid, int nt) {
            for (int i = tid; i < count; i += nt) {
                fn(i, tid);
            }
        };
        {
            std::lock_guard<std::mutex> lk(mu_);
            fn_ = &task;
            activeThreads_ = active;
            doneCount_.store(0, std::memory_order_relaxed);
            ++gen_;
        }
        cvStart_.notify_all();
        // Main thread executes worker 0
        task(0, active);
        if (active > 1) {
            std::unique_lock<std::mutex> lk(mu_);
            cvDone_.wait(lk, [&]() { return doneCount_.load(std::memory_order_acquire) >= active - 1; });
        }
        fn_ = nullptr;
    }

private:
    void workerLoop(int tid) {
        std::uint64_t localGen = 0;
        while (true) {
            std::function<void(int, int)> *task = nullptr;
            int active = 0;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cvStart_.wait(lk, [&]() { return gen_ != localGen; });
                if (stop_) return;
                localGen = gen_;
                task = fn_;
                active = activeThreads_;
            }
            if (task && tid < active) {
                (*task)(tid, active);
                if (doneCount_.fetch_add(1, std::memory_order_acq_rel) + 1 >= active - 1) {
                    std::lock_guard<std::mutex> lk(mu_);
                    cvDone_.notify_one();
                }
            }
        }
    }

    int n_ = 1;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cvStart_;
    std::condition_variable cvDone_;
    std::uint64_t gen_ = 0;
    bool stop_ = false;
    int activeThreads_ = 0;
    std::atomic<int> doneCount_{0};
    std::function<void(int, int)> *fn_ = nullptr;
};

// Execute an atomic v2 combat action on BattleContext + multi-select mask.
inline void executeCombatAction(BattleContext &bc, std::uint16_t &pendingMultiMask, int actionId) {
    if (bc.outcome != Outcome::UNDECIDED) {
        throw std::logic_error("cannot execute combat action on finished battle");
    }
    if (actionId == kCombatEndTurn) {
        sts::search::Action(sts::search::ActionType::END_TURN).execute(bc);
        pendingMultiMask = 0;
        return;
    }
    if (actionId >= kCombatPlayUntargeted && actionId < kCombatPlayUntargeted + 10) {
        const int h = actionId - kCombatPlayUntargeted;
        sts::search::Action(sts::search::ActionType::CARD, h, 0).execute(bc);
        pendingMultiMask = 0;
        return;
    }
    if (actionId >= kCombatPlayTargeted && actionId < kCombatPlayTargeted + 50) {
        const int rel = actionId - kCombatPlayTargeted;
        const int h = rel / 5;
        const int t = rel % 5;
        sts::search::Action(sts::search::ActionType::CARD, h, t).execute(bc);
        pendingMultiMask = 0;
        return;
    }
    if (actionId >= kCombatPotUntargeted && actionId < kCombatPotUntargeted + 5) {
        const int p = actionId - kCombatPotUntargeted;
        sts::search::Action(sts::search::ActionType::POTION, p, 0).execute(bc);
        pendingMultiMask = 0;
        return;
    }
    if (actionId >= kCombatPotTargeted && actionId < kCombatPotTargeted + 25) {
        const int rel = actionId - kCombatPotTargeted;
        const int p = rel / 5;
        const int t = rel % 5;
        sts::search::Action(sts::search::ActionType::POTION, p, t).execute(bc);
        pendingMultiMask = 0;
        return;
    }
    if (const int pickIdx = combatPickCardIndexFromActionId(actionId); pickIdx >= 0) {
        if (bc.inputState != InputState::CARD_SELECT) {
            throw std::invalid_argument("PICK_CARD outside CARD_SELECT");
        }
        if (bc.cardSelectInfo.isMultiSelection()) {
            const int nCand = (bc.cardSelectInfo.cardSelectTask == CardSelectTask::SCRY)
                ? std::min(bc.cardSelectInfo.data0, static_cast<int>(bc.cards.drawPile.size()))
                : bc.cards.cardsInHand;
            if (pickIdx < 0 || pickIdx >= nCand) {
                throw std::invalid_argument("multi-select pick out of range");
            }
            pendingMultiMask |= static_cast<std::uint16_t>(1u << pickIdx);
            const int maxPick = std::max(0, std::min(nCand, bc.cardSelectInfo.pickCount));
            int cnt = 0;
            for (int i = 0; i < 16; ++i) if (pendingMultiMask & (1u << i)) ++cnt;
            if (cnt >= maxPick) {
                sts::search::Action(sts::search::ActionType::MULTI_CARD_SELECT,
                                    static_cast<int>(pendingMultiMask)).execute(bc);
                pendingMultiMask = 0;
            }
            return;
        }
        const auto choices = sts::search::combatChoices(bc, sts::search::CombatChoiceContract::NativeHandles);
        if (pickIdx < 0 || pickIdx >= static_cast<int>(choices.cards.size())) {
            throw std::invalid_argument("single-select pick out of range");
        }
        const int nativeIdx = choices.cards[pickIdx].nativeIndex;
        sts::search::Action(sts::search::ActionType::SINGLE_CARD_SELECT, nativeIdx).execute(bc);
        pendingMultiMask = 0;
        return;
    }
    if (actionId == kCombatConfirmSelect) {
        if (bc.inputState != InputState::CARD_SELECT || !bc.cardSelectInfo.isMultiSelection()) {
            throw std::invalid_argument("CONFIRM_SELECT outside multi-select");
        }
        sts::search::Action(sts::search::ActionType::MULTI_CARD_SELECT,
                            static_cast<int>(pendingMultiMask)).execute(bc);
        pendingMultiMask = 0;
        return;
    }
    throw std::invalid_argument("unknown combat action id");
}

struct EnvSlot {
    GameContext gc;
    BattleContext bc;
    RewardCursor cursor{};
    std::uint16_t pendingMultiMask = 0;
    bool inBattle = false;
    bool atExitAnchor = false;
    std::uint64_t prefixVersion = 1;
    std::uint64_t episodeStartSeed = 1;
    std::uint64_t nextSeed = 1;
    int episodeSteps = 0;
    float episodeReward = 0.0f;
    int clearedAct3 = 0;
    int enteredAct4 = 0;
    int heavenlyPunishmentStartAction = -1;  // -1=off, 0=from episode start, >0=hot-upgrade boundary step

    // Pre-battle tracking so exit anchor reward computes cleanly
    int battleStartAct = 1;
    int battleStartFloor = 0;
    bool battleStartRed = false;
    bool battleStartGreen = false;
    bool battleStartBlue = false;

    int phase() const {
        if (atExitAnchor) return kPhaseExitAnchor;
        if (inBattle) return kPhaseCombat;
        return kPhaseUpper;
    }
};

struct GameInventory {
    std::uint64_t seed;
    int act, floor, hp, maxHp, gold, actions, phase;
    int slot = -1;
    bool terminal = false, won = false, truncated = false;
    int heavenlyPunishmentStartAction = -1;
    double finishedAt = 0;
    std::vector<std::pair<CardId, int>> cards;
    std::vector<RelicId> relics;
    std::vector<std::int32_t> actionHistory;
};

inline GameInventory gameInventory(const EnvSlot &s) {
    GameInventory row{s.episodeStartSeed ? s.episodeStartSeed : s.gc.seed, s.gc.act, s.gc.floorNum,
        s.inBattle ? s.bc.player.curHp : s.gc.curHp,
        s.inBattle ? s.bc.player.maxHp : s.gc.maxHp,
        s.inBattle ? static_cast<int>(s.bc.player.gold) : s.gc.gold, s.episodeSteps, s.phase()};
    for (const auto &card : s.gc.deck.cards)
        row.cards.emplace_back(card.id, card.getUpgraded());
    for (const auto &relic : s.gc.relics.relics)
        row.relics.push_back(relic.id);
    return row;
}

class VecStsEnv {
public:
    VecStsEnv(int numEnvs, int ascension, std::uint64_t baseSeed, int numThreads,
              RewardConfig cfg = {}, CharacterClass cc = CharacterClass::IRONCLAD)
        : numEnvs_(numEnvs),
          ascension_(ascension),
          cc_(cc),
          cfg_(cfg),
          pool_(numThreads),
          slots_(numEnvs),
          slotActionHistory_(numEnvs) {
        for (int i = 0; i < numEnvs_; ++i) {
            slots_[i].nextSeed = baseSeed + static_cast<std::uint64_t>(i) * 1000003ULL + 1ULL;
            resetSlot(i);
        }
    }

    int numEnvs() const { return numEnvs_; }
    CharacterClass characterClass() const { return cc_; }
    void enableInventory() { lastInventories_.resize(numEnvs_); }
    const std::optional<GameInventory> &lastInventory(int i) const { return lastInventories_.at(i); }
    const std::vector<std::int32_t> &actionHistory(int i) const { return slotActionHistory_.at(i); }
    std::vector<GameInventory> drainNotableInventories() {
        std::vector<GameInventory> res;
        res.swap(notableCompleted_);
        return res;
    }
    int ascension() const { return ascension_; }
    const RewardConfig &config() const { return cfg_; }
    void setRewardConfig(const RewardConfig &cfg) { cfg_ = cfg; }
    ThreadPool &pool() { return pool_; }
    EnvSlot &slot(int idx) { return slots_.at(idx); }
    const EnvSlot &slot(int idx) const { return slots_.at(idx); }

    void resetSlot(int idx, std::uint64_t overrideSeed = 0, int hpStartOverride = -2) {
        auto &s = slots_[idx];
        const std::uint64_t seed = overrideSeed ? overrideSeed : s.nextSeed++;
        s.episodeStartSeed = seed;
        slotActionHistory_[idx].clear();
        s.gc = GameContext(cc_, seed, ascension_);
        s.bc = BattleContext{};
        s.cursor = {};
        s.pendingMultiMask = 0;
        s.inBattle = false;
        s.atExitAnchor = false;
        s.episodeSteps = 0;
        s.episodeReward = 0.0f;
        s.clearedAct3 = 0;
        s.enteredAct4 = 0;
        s.heavenlyPunishmentStartAction =
            (hpStartOverride == -2) ? (cfg_.heavenly_punishment ? 0 : -1) : hpStartOverride;
        ++s.prefixVersion;
        advanceRewardCursor(s.gc, s.cursor);
        float dummyRew = 0.0f;
        bool dummyDone = false;
        std::vector<EpisodeRecord> dummyComp;
        syncBattleEntry(idx, false, dummyRew, dummyDone, dummyComp, nullptr);
    }

    // Step all `numEnvs_` slots in parallel.
    // Outputs: rewards[N], dones[N], truncateds[N], phases[N], prefixVersions[N]
    void stepAll(
        const std::int32_t *actions,
        float *outRewards,
        std::int8_t *outDones,
        std::int8_t *outTruncated,
        std::int8_t *outPhases,
        std::uint64_t *outPrefixVersions,
        bool autoReset = true
    ) {
        const int nt = pool_.numThreads();
        std::vector<std::vector<EpisodeRecord>> threadCompleted(nt);
        std::vector<std::vector<GameInventory>> threadNotable(nt);
        std::vector<BehaviorCounters> threadBeh(nt);

        pool_.parallelFor(numEnvs_, [&](int i, int tid) {
            float rew = 0.0f;
            bool done = false;
            bool trunc = false;
            if (actions[i] >= 0) {
                stepSlotInternal(i, actions[i], autoReset, rew, done, trunc,
                                 threadCompleted[tid], threadBeh[tid],
                                 &threadNotable[tid], true);
            }
            outRewards[i] = rew;
            outDones[i] = done ? 1 : 0;
            outTruncated[i] = trunc ? 1 : 0;
            outPhases[i] = static_cast<std::int8_t>(slots_[i].phase());
            outPrefixVersions[i] = slots_[i].prefixVersion;
        });

        for (int t = 0; t < nt; ++t) {
            completed_.insert(completed_.end(), threadCompleted[t].begin(), threadCompleted[t].end());
            notableCompleted_.insert(
                notableCompleted_.end(),
                std::make_move_iterator(threadNotable[t].begin()),
                std::make_move_iterator(threadNotable[t].end()));
            beh_.camp_both_opp += threadBeh[t].camp_both_opp;
            beh_.camp_both_smith += threadBeh[t].camp_both_smith;
            beh_.camp_fullhp_opp += threadBeh[t].camp_fullhp_opp;
            beh_.camp_fullhp_smith += threadBeh[t].camp_fullhp_smith;
            beh_.camp_recall_chosen += threadBeh[t].camp_recall_chosen;
            beh_.gold_opp += threadBeh[t].gold_opp;
            beh_.gold_taken += threadBeh[t].gold_taken;
            beh_.relic_opp += threadBeh[t].relic_opp;
            beh_.relic_taken += threadBeh[t].relic_taken;
            beh_.potion_opp += threadBeh[t].potion_opp;
            beh_.potion_taken += threadBeh[t].potion_taken;
            beh_.card_opp += threadBeh[t].card_opp;
            beh_.card_skipped += threadBeh[t].card_skipped;
            beh_.boss_relic_opp += threadBeh[t].boss_relic_opp;
            beh_.boss_relic_skipped += threadBeh[t].boss_relic_skipped;
        }
    }

    // Parallel observation encoding for a list of slot indices
    void encodeStaticPrefixes(const std::int32_t *slotIds, int count, StaticPrefixObs *out) {
        pool_.parallelFor(count, [&](int k, int) {
            const auto &s = slots_[slotIds[k]];
            const bool inCombat = s.inBattle || s.atExitAnchor;
            const bool isBoss = inCombat && (s.gc.curRoom == Room::BOSS);
            encodeStaticPrefix(s.gc, s.cursor, inCombat, isBoss, out[k]);
        });
    }

    void encodeUpperBatch(const std::int32_t *slotIds, int count, UpperObs *out) {
        pool_.parallelFor(count, [&](int k, int) {
            const auto &s = slots_[slotIds[k]];
            encodeUpperObs(s.gc, s.cursor, cfg_.force_last_chance_keys && cfg_.enable_act4, out[k]);
        });
    }

    void encodeCombatBatch(const std::int32_t *slotIds, int count, CombatBoardObs *out) {
        pool_.parallelFor(count, [&](int k, int) {
            const auto &s = slots_[slotIds[k]];
            encodeCombatBoard(s.gc, s.bc, s.pendingMultiMask, out[k]);
        });
    }

    void encodeExitBatch(const std::int32_t *slotIds, int count, ResourcesObs *out) {
        pool_.parallelFor(count, [&](int k, int) {
            const auto &s = slots_[slotIds[k]];
            encodeCombatResources(s.gc, s.bc, true, out[k]);
        });
    }

    std::vector<EpisodeRecord> drainCompleted() {
        std::vector<EpisodeRecord> res;
        res.swap(completed_);
        return res;
    }

    BehaviorCounters drainBehaviorCounters() {
        BehaviorCounters res = beh_;
        beh_ = {};
        return res;
    }

    // Deep-copy a slot cleanly (including duplicating shared_ptr<Map> so Act transitions
    // in cloned/lookahead/forked slots NEVER mutate the source slot's map!).
    void cloneSlot(int src, int dst) {
        if (src == dst) return;
        slots_.at(dst) = slots_.at(src);
        if (slots_.at(src).gc.map) {
            slots_.at(dst).gc.map = std::make_shared<sts::Map>(*slots_.at(src).gc.map);
        }
        ++slots_.at(dst).prefixVersion;
    }

    // Step a single slot without auto-reset and return (reward, done, trunc, next_phase)
    // Used by leak-free upper-level diagnostic lookahead & counterfactual evaluators.
    void stepSingleSlot(
        int idx,
        int actionId,
        float &outRew,
        bool &outDone,
        bool &outTrunc,
        int &outPhase
    ) {
        std::vector<EpisodeRecord> tmpComp;
        BehaviorCounters tmpBeh{};
        stepSlotInternal(idx, actionId, false, outRew, outDone, outTrunc, tmpComp, tmpBeh, nullptr, false);
        outPhase = slots_[idx].phase();
    }

    // Leak-free overworld redeterminization: re-seeds gc.seed + all hidden overworld RNG streams,
    // canonically re-shuffles unrevealed relic/event/encounter pools, and re-samples hidden A20
    // Act 3 secondBoss so upper-level lookahead NEVER peeks at unrevealed future outcomes.
    void redeterminizeUpperSlot(int idx, std::uint64_t nonce) {
        auto &gc = slots_[idx].gc;
        auto mix = [](std::uint64_t x) -> std::uint64_t {
            x += 0x9e3779b97f4a7c15ULL;
            x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
            x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
            return x ^ (x >> 31);
        };
        auto stream = [&](std::uint64_t s) -> std::uint64_t { return mix(nonce ^ mix(s)); };

        gc.seed = stream(0);
        gc.aiRng = sts::Random(stream(1));
        gc.cardRandomRng = sts::Random(stream(2));
        gc.cardRng = sts::Random(stream(3));
        gc.eventRng = sts::Random(stream(4));
        gc.mathUtilRng = sts::Random(stream(5));
        gc.merchantRng = sts::Random(stream(6));
        gc.miscRng = sts::Random(stream(7));
        gc.monsterHpRng = sts::Random(stream(8));
        gc.monsterRng = sts::Random(stream(9));
        gc.neowRng = sts::Random(stream(10));
        gc.potionRng = sts::Random(stream(11));
        gc.relicRng = sts::Random(stream(12));
        gc.shuffleRng = sts::Random(stream(13));
        gc.treasureRng = sts::Random(stream(14));

        auto reshuffleVec = [&](auto &vec, std::uint64_t s) {
            if (vec.size() <= 1) return;
            std::sort(vec.begin(), vec.end());
            java::Collections::shuffle(vec.begin(), vec.end(), java::Random(stream(s)));
        };
        reshuffleVec(gc.commonRelicPool, 21);
        reshuffleVec(gc.uncommonRelicPool, 22);
        reshuffleVec(gc.rareRelicPool, 23);
        reshuffleVec(gc.shopRelicPool, 24);
        reshuffleVec(gc.bossRelicPool, 25);
        reshuffleVec(gc.eventList, 26);
        reshuffleVec(gc.shrineList, 27);
        reshuffleVec(gc.specialOneTimeEventList, 28);

        if (gc.monsterListOffset < static_cast<int>(gc.monsterList.size()) - 1) {
            auto beg = gc.monsterList.begin() + gc.monsterListOffset;
            auto end = gc.monsterList.end();
            std::sort(beg, end);
            java::Collections::shuffle(beg, end, java::Random(stream(29)));
        }
        if (gc.eliteMonsterListOffset < static_cast<int>(gc.eliteMonsterList.size()) - 1) {
            auto beg = gc.eliteMonsterList.begin() + gc.eliteMonsterListOffset;
            auto end = gc.eliteMonsterList.end();
            std::sort(beg, end);
            java::Collections::shuffle(beg, end, java::Random(stream(30)));
        }
        if (gc.act == 3 && gc.ascension >= 20 && gc.secondBoss != MonsterEncounter::INVALID) {
            MonsterEncounter cands[3] = {
                MonsterEncounter::AWAKENED_ONE,
                MonsterEncounter::DONU_AND_DECA,
                MonsterEncounter::TIME_EATER,
            };
            MonsterEncounter alt[2];
            int nAlt = 0;
            for (auto c : cands) {
                if (c != gc.boss && nAlt < 2) alt[nAlt++] = c;
            }
            if (nAlt == 2) {
                gc.secondBoss = alt[stream(31) & 1ULL];
            }
        }
    }

    // Parallel leak-free 1-step upper lookahead expansion: deep-copies `this->slots_[srcSlots[i]]`
    // into `dstEnv.slots_[dstSlots[i]]`, optionally redeterminizes (`nonces[i] != 0`), and
    // steps `actionIds[i]` without auto-reset. Safe when `&dstEnv == this` if `dstSlots` are
    // distinct and disjoint from `srcSlots`.
    void expandUpperLookahead(
        VecStsEnv &dstEnv,
        const std::int32_t *srcSlots,
        const std::int32_t *actionIds,
        const std::uint64_t *nonces,
        const std::int32_t *dstSlots,
        int count,
        float *outRewards,
        std::int8_t *outDones,
        std::int8_t *outTruncs,
        std::int8_t *outPhases,
        std::int32_t *outScreens
    ) {
        pool_.parallelFor(count, [&](int i, int) {
            const int src = srcSlots[i];
            const int dst = dstSlots[i];
            EnvSlot copy = slots_[src];
            if (copy.gc.map) {
                copy.gc.map = std::make_shared<sts::Map>(*copy.gc.map);
            }
            ++copy.prefixVersion;
            dstEnv.slots_[dst] = std::move(copy);
            if (nonces[i] != 0) {
                dstEnv.redeterminizeUpperSlot(dst, nonces[i]);
            }
            float rew = 0.0f;
            bool done = false;
            bool trunc = false;
            int ph = 0;
            dstEnv.stepSingleSlot(dst, actionIds[i], rew, done, trunc, ph);
            outRewards[i] = rew;
            outDones[i] = done ? 1 : 0;
            outTruncs[i] = trunc ? 1 : 0;
            outPhases[i] = static_cast<std::int8_t>(ph);
            outScreens[i] = static_cast<std::int32_t>(dstEnv.slots_[dst].gc.screenState);
        });
    }

    // Deterministic parallel replay restore for all numEnvs_ slots (preserves exact in-flight
    // GameContext, BattleContext, RewardCursor, RNG streams, heavenly-punishment boundary, and nextSeed).
    void loadReplayState(
        const std::uint64_t *episodeSeeds,
        const std::uint64_t *nextSeeds,
        const std::int32_t *offsets,
        const std::int32_t *actions,
        int totalActions,
        const std::int32_t *hpStartActions = nullptr,
        const float *episodeRewards = nullptr
    ) {
        completed_.clear();
        beh_ = {};
        pool_.parallelFor(numEnvs_, [&](int i, int) {
            const int beg = offsets[i];
            const int end = offsets[i + 1];
            if (beg < 0 || end < beg || end > totalActions) {
                throw std::invalid_argument("invalid replay action offsets");
            }
            const int origHpStart = (hpStartActions != nullptr) ? hpStartActions[i] : -1;
            resetSlot(i, episodeSeeds[i], origHpStart);
            std::vector<EpisodeRecord> dummyComp;
            BehaviorCounters dummyBeh{};
            for (int k = beg; k < end; ++k) {
                const int relStep = k - beg;
                if (origHpStart >= 0 && relStep == origHpStart && slots_[i].inBattle) {
                    slots_[i].bc.setHeavenlyPunishment(true);
                }
                float rew = 0.0f;
                bool done = false;
                bool trunc = false;
                stepSlotInternal(i, actions[k], false, rew, done, trunc, dummyComp, dummyBeh, nullptr, true);
                if (done || trunc) {
                    throw std::runtime_error("in-flight replay episode terminated unexpectedly");
                }
            }
            const int replayedSteps = end - beg;
            if (origHpStart >= 0 && replayedSteps == origHpStart && slots_[i].inBattle) {
                slots_[i].bc.setHeavenlyPunishment(true);
            }
            if (cfg_.heavenly_punishment && origHpStart < 0) {
                // Hot-upgrade boundary: never charge historical actions; activate from here onward.
                slots_[i].heavenlyPunishmentStartAction = replayedSteps;
                if (slots_[i].inBattle) {
                    slots_[i].bc.setHeavenlyPunishment(true);
                }
            }
            slots_[i].nextSeed = nextSeeds[i];
            if (episodeRewards != nullptr) {
                slots_[i].episodeReward = episodeRewards[i];
            }
            ++slots_[i].prefixVersion;
        });
    }

private:
    void syncBattleEntry(
        int idx,
        bool autoReset,
        float &outRew,
        bool &outDone,
        std::vector<EpisodeRecord> &compOut,
        std::vector<GameInventory> *notableOut
    ) {
        auto &s = slots_[idx];
        if (s.gc.outcome == GameOutcome::UNDECIDED && s.gc.screenState == ScreenState::BATTLE && !s.inBattle) {
            s.battleStartAct = s.gc.act;
            s.battleStartFloor = s.gc.floorNum;
            s.battleStartRed = s.gc.redKey;
            s.battleStartGreen = s.gc.greenKey;
            s.battleStartBlue = s.gc.blueKey;
            s.bc = BattleContext{};
            s.bc.init(s.gc);
            const bool hpActive = (s.heavenlyPunishmentStartAction >= 0) &&
                (s.episodeSteps >= s.heavenlyPunishmentStartAction);
            s.bc.setHeavenlyPunishment(hpActive);
            s.inBattle = true;
            s.pendingMultiMask = 0;
            ++s.prefixVersion;
            if (s.bc.outcome == Outcome::PLAYER_VICTORY || s.bc.outcome == Outcome::PLAYER_ESCAPE) {
                // Instant turn-0 win (e.g. Neow's Lament + Mercury Hourglass): jump straight to exit anchor!
                s.atExitAnchor = true;
            } else if (s.bc.outcome == Outcome::PLAYER_LOSS) {
                // Instant turn-0 loss: settle defeat immediately!
                s.bc.exitBattle(s.gc);
                s.inBattle = false;
                s.atExitAnchor = false;
                outRew = 0.0f;
                outDone = true;
                compOut.push_back(makeEpisodeRecord(idx, s, false, notableOut));
                if (autoReset) resetSlot(idx);
            } else {
                s.atExitAnchor = false;
            }
        }
    }

    float computeTransitionReward(
        int beforeAct,
        int beforeFloor,
        bool beforeRed,
        bool beforeGreen,
        bool beforeBlue,
        const GameContext &gc,
        bool ended,
        int &clearedAct3,
        int &enteredAct4
    ) const {
        float r = cfg_.floor_reward * static_cast<float>(std::max(0, gc.floorNum - beforeFloor));
        if (beforeAct <= 1 && gc.act > 1) r += cfg_.act1_bonus;
        if (beforeAct <= 2 && gc.act > 2) r += cfg_.act2_bonus;
        if (cfg_.enable_act4) {
            if (!clearedAct3 && ((beforeAct <= 3 && gc.act > 3) ||
                (ended && gc.act == 3 && gc.outcome == GameOutcome::PLAYER_VICTORY))) {
                r += cfg_.act3_bonus;
                clearedAct3 = 1;
            }
            if (!enteredAct4 && gc.act >= 4) {
                r += cfg_.act4_entry_bonus;
                enteredAct4 = 1;
            }
            if (!beforeRed && gc.redKey) r += cfg_.key_bonus;
            if (!beforeGreen && gc.greenKey) r += cfg_.key_bonus;
            if (!beforeBlue && gc.blueKey) r += cfg_.key_bonus;
            if (ended && gc.act == 4 && gc.outcome == GameOutcome::PLAYER_VICTORY) {
                r += cfg_.heart_bonus;
            }
        } else {
            if (ended && (gc.act > 3 || gc.outcome == GameOutcome::PLAYER_VICTORY)) {
                r += cfg_.heart_bonus;
                clearedAct3 = 1;
            }
        }
        return r;
    }

    void recordUpperBehavior(const EnvSlot &s, int actionId, BehaviorCounters &beh) const {
        const auto &gc = s.gc;
        if (gc.screenState == ScreenState::REST_ROOM) {
            const bool forcedRecall = cfg_.force_last_chance_keys && cfg_.enable_act4 &&
                gc.act == 3 && !gc.redKey && gc.curMapNodeY == 14;
            bool canRest = false, canSmith = false;
            for (const auto &a : RoomAction::getAllActionsInState(gc)) {
                if (a.getIdx1() == 0) canRest = true;
                if (a.getIdx1() == 1) canSmith = true;
            }
            if (!forcedRecall && canRest && canSmith) {
                ++beh.camp_both_opp;
                if (actionId == kUpperCampfire + 1) ++beh.camp_both_smith;
                if (gc.curHp >= gc.maxHp) {
                    ++beh.camp_fullhp_opp;
                    if (actionId == kUpperCampfire + 1) ++beh.camp_fullhp_smith;
                }
            }
            if (actionId == kUpperCampfire + 2) ++beh.camp_recall_chosen;
        } else if (gc.screenState == ScreenState::REWARDS) {
            const auto &r = gc.info.rewardsContainer;
            if (s.cursor.stage == kStageGold && s.cursor.gold < r.goldRewardCount) {
                ++beh.gold_opp;
                if (actionId != kUpperProceed) ++beh.gold_taken;
            } else if (s.cursor.stage == kStageRelic && s.cursor.relic < r.relicCount) {
                const bool linked = r.sapphireKey && (s.cursor.relic + 1 == r.relicCount);
                if (!linked) {
                    ++beh.relic_opp;
                    if (actionId != kUpperProceed) ++beh.relic_taken;
                }
            } else if (s.cursor.stage == kStagePotion && s.cursor.potion < r.potionCount &&
                       !gc.hasRelic(RelicId::SOZU) && gc.potionCount < gc.potionCapacity) {
                ++beh.potion_opp;
                if (actionId == kUpperRewardPotion + s.cursor.potion) ++beh.potion_taken;
            } else if (s.cursor.stage == kStageCard && r.cardRewardCount > 0) {
                ++beh.card_opp;
                if (actionId == kUpperRewardSkip || actionId == kUpperProceed) ++beh.card_skipped;
            }
        } else if (gc.screenState == ScreenState::BOSS_RELIC_REWARDS) {
            ++beh.boss_relic_opp;
            if (actionId == kUpperProceed) ++beh.boss_relic_skipped;
        }
    }

    void stepSlotInternal(
        int idx,
        int actionId,
        bool autoReset,
        float &outRew,
        bool &outDone,
        bool &outTrunc,
        std::vector<EpisodeRecord> &compOut,
        BehaviorCounters &behOut,
        std::vector<GameInventory> *notableOut,
        bool recordHistory
    ) {
        auto &s = slots_[idx];
        outRew = 0.0f;
        outDone = false;
        outTrunc = false;
        if (recordHistory) {
            slotActionHistory_[idx].push_back(actionId);
        }

        if (s.atExitAnchor) {
            // Settle completed combat into GameContext
            const int beforeAct = s.battleStartAct;
            const int beforeFloor = s.battleStartFloor;
            const bool beforeRed = s.battleStartRed;
            const bool beforeGreen = s.battleStartGreen;
            const bool beforeBlue = s.battleStartBlue;

            s.bc.exitBattle(s.gc);
            s.inBattle = false;
            s.atExitAnchor = false;
            s.pendingMultiMask = 0;
            advanceRewardCursor(s.gc, s.cursor);

            const bool naturalEnd = (s.gc.outcome != GameOutcome::UNDECIDED) ||
                                    (!cfg_.enable_act4 && s.gc.act > 3);
            outRew = computeTransitionReward(beforeAct, beforeFloor, beforeRed, beforeGreen,
                                             beforeBlue, s.gc, naturalEnd, s.clearedAct3, s.enteredAct4);
            s.episodeReward += outRew;
            ++s.episodeSteps;

            if (naturalEnd) {
                outDone = true;
                compOut.push_back(makeEpisodeRecord(idx, s, false, notableOut));
                if (autoReset) resetSlot(idx);
                return;
            }
            if (s.episodeSteps >= cfg_.max_episode_steps) {
                outTrunc = true;
                compOut.push_back(makeEpisodeRecord(idx, s, true, notableOut));
                if (autoReset) resetSlot(idx);
                return;
            }
            // Note: on A20 Act 3 Boss 1 -> Boss 2, screenState is immediately BATTLE!
            syncBattleEntry(idx, autoReset, outRew, outDone, compOut, notableOut);
            return;
        }

        if (s.inBattle) {
            executeCombatAction(s.bc, s.pendingMultiMask, actionId);
            ++s.episodeSteps;

            if (s.bc.outcome == Outcome::PLAYER_LOSS) {
                s.bc.exitBattle(s.gc);
                s.inBattle = false;
                s.atExitAnchor = false;
                outRew = 0.0f;
                outDone = true;
                compOut.push_back(makeEpisodeRecord(idx, s, false, notableOut));
                if (autoReset) resetSlot(idx);
                return;
            }
            if (s.bc.outcome == Outcome::PLAYER_VICTORY || s.bc.outcome == Outcome::PLAYER_ESCAPE) {
                // Pause at pre-reward combat exit anchor!
                s.atExitAnchor = true;
                return;
            }
            if (s.episodeSteps >= cfg_.max_episode_steps) {
                outTrunc = true;
                compOut.push_back(makeEpisodeRecord(idx, s, true, notableOut));
                if (autoReset) resetSlot(idx);
                return;
            }
            // Check if permanent deck misc changed mid-combat (Ritual Dagger)
            return;
        }

        // Upper (overworld) step
        const int beforeAct = s.gc.act;
        const int beforeFloor = s.gc.floorNum;
        const bool beforeRed = s.gc.redKey;
        const bool beforeGreen = s.gc.greenKey;
        const bool beforeBlue = s.gc.blueKey;

        recordUpperBehavior(s, actionId, behOut);
        applyUpperAction(s.gc, s.cursor, actionId);
        ++s.episodeSteps;

        const bool naturalEnd = (s.gc.outcome != GameOutcome::UNDECIDED) ||
                                (!cfg_.enable_act4 && s.gc.act > 3);
        outRew = computeTransitionReward(beforeAct, beforeFloor, beforeRed, beforeGreen,
                                         beforeBlue, s.gc, naturalEnd, s.clearedAct3, s.enteredAct4);
        s.episodeReward += outRew;

        if (naturalEnd) {
            outDone = true;
            compOut.push_back(makeEpisodeRecord(idx, s, false, notableOut));
            if (autoReset) resetSlot(idx);
            return;
        }
        if (s.episodeSteps >= cfg_.max_episode_steps) {
            outTrunc = true;
            compOut.push_back(makeEpisodeRecord(idx, s, true, notableOut));
            if (autoReset) resetSlot(idx);
            return;
        }
        syncBattleEntry(idx, autoReset, outRew, outDone, compOut, notableOut);
    }

    EpisodeRecord makeEpisodeRecord(
        int idx,
        const EnvSlot &s,
        bool truncated,
        std::vector<GameInventory> *notableOut
    ) {
        EpisodeRecord r;
        r.seed = s.episodeStartSeed ? s.episodeStartSeed : s.gc.seed;
        r.heart_win = (!truncated && cfg_.enable_act4 && s.gc.act == 4 &&
                       s.gc.outcome == GameOutcome::PLAYER_VICTORY) ? 1 : 0;
        r.act3_clear = s.clearedAct3;
        r.act4_entry = s.enteredAct4;
        r.end_act = s.gc.act;
        r.end_floor = s.gc.floorNum;
        r.keys = (s.gc.redKey ? 1 : 0) + (s.gc.greenKey ? 1 : 0) + (s.gc.blueKey ? 1 : 0);
        r.steps = s.episodeSteps;
        r.truncated = truncated ? 1 : 0;
        r.total_reward = s.episodeReward;
        if (!lastInventories_.empty()) {
            auto last = gameInventory(s);
            last.slot = idx;
            last.terminal = true;
            last.won = r.heart_win;
            last.truncated = truncated;
            last.heavenlyPunishmentStartAction = s.heavenlyPunishmentStartAction;
            last.finishedAt = std::chrono::duration<double>(
                std::chrono::system_clock::now().time_since_epoch()).count();
            if (last.won || last.act >= 4) {
                last.actionHistory = slotActionHistory_[idx];
                if (notableOut != nullptr) {
                    notableOut->push_back(last);
                }
            }
            lastInventories_[idx] = std::move(last);
        }
        return r;
    }

    int numEnvs_;
    int ascension_;
    CharacterClass cc_;
    RewardConfig cfg_;
    ThreadPool pool_;
    std::vector<EnvSlot> slots_;
    std::vector<std::vector<std::int32_t>> slotActionHistory_;
    std::vector<std::optional<GameInventory>> lastInventories_;
    std::vector<GameInventory> notableCompleted_;
    std::vector<EpisodeRecord> completed_;
    BehaviorCounters beh_{};
};

}  // namespace sts::v2
