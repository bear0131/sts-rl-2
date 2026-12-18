#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "combat/BattleContext.h"
#include "game/Random.h"
#include "v2/obs_v21.h"
#include "v2/vec_env.h"

namespace sts::v2 {

constexpr int kSearchFeatDim = 8;

inline std::uint64_t splitmix64(std::uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline std::uint64_t streamSeed64(std::uint64_t nonce, std::uint64_t stream) {
    return splitmix64(nonce ^ splitmix64(stream));
}

// Sample a monster's current hidden intent under Runic Dome strictly from publicly
// observable state (`moveHistory[1..2]`, HP, statuses, alive count, and redeterminized
// `bc.aiRng`) — NEVER reading hidden `m.moveHistory[0]` or `m.inactiveIntentDamage`!
inline MonsterMoveId sampleRunicDomeIntent(BattleContext &bc, const Monster &m) {
    using MMID = MonsterMoveId;
    using MS = MonsterStatus;

    // Build shadow monster whose moveHistory[0..1] holds ONLY past executed moves!
    Monster prev = m;
    prev.moveHistory[0] = m.moveHistory[1];
    prev.moveHistory[1] = m.moveHistory[2];
    prev.moveHistory[2] = MMID::INVALID;
    prev.inactiveIntentDamage = -1;

    const MMID last = prev.moveHistory[0];
    const MMID prev2 = prev.moveHistory[1];

    // Publicly forced state overrides (HP thresholds / public statuses)
    if (m.hasStatus<MS::ASLEEP>()) return MMID::LAGAVULIN_SLEEP;
    if (m.curHp <= m.maxHp / 2) {
        if (m.id == MonsterId::ACID_SLIME_L) return MMID::ACID_SLIME_L_SPLIT;
        if (m.id == MonsterId::SPIKE_SLIME_L) return MMID::SPIKE_SLIME_L_SPLIT;
        if (m.id == MonsterId::SLIME_BOSS) return MMID::SLIME_BOSS_SPLIT;
    }
    if (m.id == MonsterId::BYRD && !m.hasStatus<MS::FLIGHT>()) {
        if (last == MMID::BYRD_HEADBUTT) return MMID::BYRD_FLY;
        if (last == MMID::BYRD_STUNNED) return MMID::BYRD_HEADBUTT;
        return MMID::BYRD_STUNNED;
    }
    if (m.id == MonsterId::THE_GUARDIAN) {
        if (!m.hasStatus<MS::MODE_SHIFT>()) {
            if (last == MMID::THE_GUARDIAN_DEFENSIVE_MODE) return MMID::THE_GUARDIAN_ROLL_ATTACK;
            if (last == MMID::THE_GUARDIAN_ROLL_ATTACK) return MMID::THE_GUARDIAN_TWIN_SLAM;
            return MMID::THE_GUARDIAN_DEFENSIVE_MODE;
        }
        if (last == MMID::THE_GUARDIAN_CHARGING_UP) return MMID::THE_GUARDIAN_FIERCE_BASH;
        if (last == MMID::THE_GUARDIAN_FIERCE_BASH) return MMID::THE_GUARDIAN_VENT_STEAM;
        if (last == MMID::THE_GUARDIAN_VENT_STEAM || last == MMID::THE_GUARDIAN_TWIN_SLAM) {
            return MMID::THE_GUARDIAN_WHIRLWIND;
        }
        return MMID::THE_GUARDIAN_CHARGING_UP;
    }
    if (m.id == MonsterId::LAGAVULIN) {
        if (last == MMID::LAGAVULIN_SLEEP) {
            // Woke up naturally at miscInfo >= 3 -> ATTACK; woke via HP damage -> stunned (SLEEP)
            return (m.miscInfo >= 3) ? MMID::LAGAVULIN_ATTACK : MMID::LAGAVULIN_SLEEP;
        }
        if (last == MMID::LAGAVULIN_ATTACK && prev2 == MMID::LAGAVULIN_ATTACK) {
            return MMID::LAGAVULIN_SIPHON_SOUL;
        }
        return MMID::LAGAVULIN_ATTACK;
    }
    if (m.id == MonsterId::LOOTER) {
        if (last == MMID::INVALID) return MMID::LOOTER_MUG;
        if (last == MMID::LOOTER_MUG) {
            if (m.thiefSlashCount >= 2) {
                return bc.aiRng.randomBoolean(0.5f) ? MMID::LOOTER_SMOKE_BOMB : MMID::LOOTER_LUNGE;
            }
            return MMID::LOOTER_MUG;
        }
        if (last == MMID::LOOTER_LUNGE) return MMID::LOOTER_SMOKE_BOMB;
        return MMID::LOOTER_ESCAPE;
    }
    if (m.id == MonsterId::MUGGER) {
        if (last == MMID::INVALID) return MMID::MUGGER_MUG;
        if (last == MMID::MUGGER_MUG) {
            if (m.thiefSlashCount >= 2) {
                return bc.aiRng.randomBoolean(0.5f) ? MMID::MUGGER_SMOKE_BOMB : MMID::MUGGER_LUNGE;
            }
            return MMID::MUGGER_MUG;
        }
        if (last == MMID::MUGGER_LUNGE) return MMID::MUGGER_SMOKE_BOMB;
        return MMID::MUGGER_ESCAPE;
    }

    // Exact deterministic transitions after publicly observed `last` move
    switch (last) {
        case MMID::ACID_SLIME_S_LICK: return MMID::ACID_SLIME_S_TACKLE;
        case MMID::ACID_SLIME_S_TACKLE: return MMID::ACID_SLIME_S_LICK;
        case MMID::BEAR_BEAR_HUG: return MMID::BEAR_LUNGE;
        case MMID::BEAR_LUNGE: return MMID::BEAR_MAUL;
        case MMID::BEAR_MAUL: return MMID::BEAR_LUNGE;
        case MMID::ROMEO_MOCK: return MMID::ROMEO_AGONIZING_SLASH;
        case MMID::ROMEO_CROSS_SLASH:
            return (bc.ascension >= 17 && prev2 != MMID::ROMEO_CROSS_SLASH)
                ? MMID::ROMEO_CROSS_SLASH : MMID::ROMEO_AGONIZING_SLASH;
        case MMID::ROMEO_AGONIZING_SLASH: return MMID::ROMEO_CROSS_SLASH;
        case MMID::CULTIST_INCANTATION: return MMID::CULTIST_DARK_STRIKE;
        case MMID::HEXAGHOST_ACTIVATE: return MMID::HEXAGHOST_DIVIDER;
        case MMID::SENTRY_BEAM: return MMID::SENTRY_BOLT;
        case MMID::SENTRY_BOLT: return MMID::SENTRY_BEAM;
        case MMID::SHELLED_PARASITE_STUNNED: return MMID::SHELLED_PARASITE_FELL;
        case MMID::SHIELD_GREMLIN_PROTECT:
            return (bc.monsters.getAliveCount() > 1)
                ? MMID::SHIELD_GREMLIN_PROTECT : MMID::SHIELD_GREMLIN_SHIELD_BASH;
        case MMID::SLIME_BOSS_GOOP_SPRAY: return MMID::SLIME_BOSS_PREPARING;
        case MMID::SLIME_BOSS_PREPARING: return MMID::SLIME_BOSS_SLAM;
        case MMID::SLIME_BOSS_SLAM: return MMID::SLIME_BOSS_GOOP_SPRAY;
        case MMID::SPHERIC_GUARDIAN_ACTIVATE: return MMID::SPHERIC_GUARDIAN_ATTACK_DEBUFF;
        case MMID::SPHERIC_GUARDIAN_ATTACK_DEBUFF:
        case MMID::SPHERIC_GUARDIAN_HARDEN: return MMID::SPHERIC_GUARDIAN_SLAM;
        case MMID::SPHERIC_GUARDIAN_SLAM: return MMID::SPHERIC_GUARDIAN_HARDEN;
        case MMID::EXPLODER_SLAM:
            return (prev2 == MMID::EXPLODER_SLAM) ? MMID::EXPLODER_EXPLODE : MMID::EXPLODER_SLAM;
        case MMID::THE_MAW_NOM: return MMID::THE_MAW_DROOL;
        case MMID::TRANSIENT_ATTACK: return MMID::TRANSIENT_ATTACK;
        case MMID::DAGGER_STAB: return MMID::DAGGER_EXPLODE;
        case MMID::DONU_BEAM: return MMID::DONU_CIRCLE_OF_POWER;
        case MMID::DONU_CIRCLE_OF_POWER: return MMID::DONU_BEAM;
        case MMID::DECA_BEAM: return MMID::DECA_SQUARE_OF_PROTECTION;
        case MMID::DECA_SQUARE_OF_PROTECTION: return MMID::DECA_BEAM;
        case MMID::AWAKENED_ONE_REBIRTH: return MMID::AWAKENED_ONE_DARK_ECHO;
        case MMID::CORRUPT_HEART_BLOOD_SHOTS:
            return (prev2 == MMID::CORRUPT_HEART_ECHO)
                ? MMID::CORRUPT_HEART_BUFF : MMID::CORRUPT_HEART_ECHO;
        case MMID::CORRUPT_HEART_ECHO:
            return (prev2 == MMID::CORRUPT_HEART_BLOOD_SHOTS)
                ? MMID::CORRUPT_HEART_BUFF : MMID::CORRUPT_HEART_BLOOD_SHOTS;
        case MMID::SPIRE_SHIELD_BASH:
            return (prev2 == MMID::SPIRE_SHIELD_FORTIFY)
                ? MMID::SPIRE_SHIELD_SMASH : MMID::SPIRE_SHIELD_FORTIFY;
        case MMID::SPIRE_SHIELD_FORTIFY:
            return (prev2 == MMID::SPIRE_SHIELD_BASH)
                ? MMID::SPIRE_SHIELD_SMASH : MMID::SPIRE_SHIELD_BASH;
        case MMID::SPIRE_SPEAR_BURN_STRIKE:
            return (prev2 == MMID::SPIRE_SPEAR_PIERCER)
                ? MMID::SPIRE_SPEAR_SKEWER : MMID::SPIRE_SPEAR_PIERCER;
        case MMID::SPIRE_SPEAR_PIERCER:
            return (prev2 == MMID::SPIRE_SPEAR_BURN_STRIKE)
                ? MMID::SPIRE_SPEAR_SKEWER : MMID::SPIRE_SPEAR_BURN_STRIKE;
        default:
            break;
    }

    int tmpMisc = prev.miscInfo;
    return prev.getMoveForRoll(bc, tmpMisc, bc.aiRng.random(99));
}

// Information-preserving combat redeterminization:
// - Strictly preserves publicly known top-of-draw-pile cards (`knownDrawTop` from
//   Headbutt/Warcry, or entire drawPile under Frozen Eye), canonicalizing and
//   shuffling ONLY the hidden prefix `[0 .. drawSize - known)`.
// - Under Runic Dome, redeterminizes every living monster's hidden current intent
//   strictly from publicly observable history and the fresh world `aiRng` so MCTS
//   never leaks hidden monster moves (V2-DOME).
inline void redeterminizePreserveKnown(BattleContext &bc, std::uint64_t nonce) {
    bc.aiRng = sts::Random(streamSeed64(nonce, 1));
    bc.cardRandomRng = sts::Random(streamSeed64(nonce, 2));
    bc.miscRng = sts::Random(streamSeed64(nonce, 3));
    bc.monsterHpRng = sts::Random(streamSeed64(nonce, 4));
    bc.potionRng = sts::Random(streamSeed64(nonce, 5));
    bc.shuffleRng = sts::Random(streamSeed64(nonce, 6));

    const int n = static_cast<int>(bc.cards.drawPile.size());
    const int known = bc.player.hasRelic<RelicId::FROZEN_EYE>()
        ? n
        : std::clamp(bc.cards.knownDrawTop, 0, n);
    const int hidden = std::max(0, n - known);
    if (hidden > 1) {
        auto hiddenEnd = bc.cards.drawPile.begin() + hidden;
        std::sort(
            bc.cards.drawPile.begin(),
            hiddenEnd,
            [](const CardInstance &a, const CardInstance &b) {
                return a.getUniqueId() < b.getUniqueId();
            }
        );
        java::Collections::shuffle(
            bc.cards.drawPile.begin(),
            hiddenEnd,
            java::Random(streamSeed64(nonce, 7))
        );
    }

    if (bc.player.hasRelic<RelicId::RUNIC_DOME>()) {
        for (int i = 0; i < bc.monsters.monsterCount; ++i) {
            auto &m = bc.monsters.arr[i];
            if (m.id == MonsterId::INVALID || m.isDeadOrEscaped() || m.isHalfDead()) continue;
            m.moveHistory[0] = sampleRunicDomeIntent(bc, m);
            m.inactiveIntentDamage = -1;
        }
    }
}

struct MctsConfig {
    float c_puct = 1.25f;
    float fpu_reduction = 0.03f;
    float root_fpu_reduction = 0.01f;
    int max_forced_chain = 8;
    int max_tree_depth = 32;
    int vl_batch = 4;          // leaves expanded per tree per wave (1 = pure sequential)
    float vl_penalty = 0.15f;  // virtual loss Q offset for in-flight branch diversity
    bool robust_q_norm = false; // two-zone survival-aware Q normalization (prevents lethal Q=0 compression)
    float root_prior_mix = 0.0f; // optional uniform mixing on root priors for low-budget discovery
};

struct MctsEdge {
    std::int16_t actionId = 0;
    float prior = 0.0f;
    int visits = 0;
    int virtualLoss = 0;
    float valueSum = 0.0f;
    float surviveSum = 0.0f;
    int childNode = -1;
};

struct MctsNode {
    BattleContext bc;
    std::uint16_t pendingMultiMask = 0;
    int parentNode = -1;
    int parentEdge = -1;
    int depth = 0;
    int edgeOffset = 0;
    int nEdges = 0;
    int visits = 0;
    int virtualLoss = 0;
    float valueSum = 0.0f;
    float valueEst = 0.0f;
    float terminalValue = 0.0f;
    bool expanded = false;
    bool terminal = false;
    bool terminalSurvived = false;
    bool pendingEval = false;
};

struct PendingTreeEval {
    int nodeIdx = 0;
    int batchIdx = 0;
};

struct MctsTree {
    int rootIdx = 0;       // index into active roots list
    int slotId = 0;        // index into VecStsEnv
    int worldIdx = 0;
    int targetSims = 0;
    int doneSims = 0;
    int inflightSims = 0;
    float minQ = 0.0f;
    float minSurvQ = 0.0f;
    float maxQ = 0.0f;
    std::vector<MctsNode> nodes;
    std::vector<MctsEdge> edges;
    std::vector<PendingTreeEval> pendingMid;
    std::vector<PendingTreeEval> pendingExit;
};

// Multi-threaded Batched Determinized PUCT / MCTS Engine
class BatchedMctsEngine {
public:
    explicit BatchedMctsEngine(MctsConfig cfg = {}) : cfg_(cfg) {}

    void setConfig(MctsConfig cfg) { cfg_ = cfg; }
    const MctsConfig &config() const { return cfg_; }

    // Begin batched MCTS across `nRoots` combat slots.
    // rootPriors: [nRoots, kMaxCombatLegal] probabilities matching rootObs[r].legal_action_id
    // rootValues: [nRoots] Teacher V(root)
    // worldsPerRoot: [nRoots] number of paired worlds W (>= 0; 0 skips search)
    // simsPerWorld: [nRoots] number of PUCT iterations M per world
    void beginSearch(
        VecStsEnv &env,
        const std::int32_t *slotIds,
        const CombatBoardObs *rootObs,
        const float *rootPriors,
        const float *rootValues,
        const std::int32_t *worldsPerRoot,
        const std::int32_t *simsPerWorld,
        int nRoots,
        std::uint64_t seedNonce
    ) {
        nRoots_ = nRoots;
        rootSlotIds_.assign(slotIds, slotIds + nRoots);
        rootValues_.assign(rootValues, rootValues + nRoots);
        rootNLegal_.resize(nRoots);
        rootTreeStart_.resize(nRoots + 1, 0);

        int totalTrees = 0;
        for (int r = 0; r < nRoots; ++r) {
            rootNLegal_[r] = rootObs[r].n_legal;
            rootTreeStart_[r] = totalTrees;
            const int w = (rootObs[r].n_legal >= 2 && simsPerWorld[r] > 0) ? std::max(0, worldsPerRoot[r]) : 0;
            totalTrees += w;
        }
        rootTreeStart_[nRoots] = totalTrees;

        trees_.clear();
        trees_.resize(totalTrees);

        // Assign metadata for each tree
        for (int r = 0; r < nRoots; ++r) {
            const int start = rootTreeStart_[r];
            const int end = rootTreeStart_[r + 1];
            for (int t = start; t < end; ++t) {
                auto &tr = trees_[t];
                tr.rootIdx = r;
                tr.slotId = slotIds[r];
                tr.worldIdx = t - start;
                tr.targetSims = simsPerWorld[r];
                tr.doneSims = 0;
                tr.inflightSims = 0;
                tr.minQ = rootValues[r];
                tr.minSurvQ = rootValues[r];
                tr.maxQ = rootValues[r];
                tr.pendingMid.clear();
                tr.pendingExit.clear();
            }
        }

        // Parallel root cloning + redeterminization + edge initialization
        env.pool().parallelFor(totalTrees, [&](int t, int) {
            auto &tr = trees_[t];
            const int r = tr.rootIdx;
            const auto &slot = env.slot(tr.slotId);
            const auto &robs = rootObs[r];

            tr.nodes.reserve(tr.targetSims + 2);
            tr.edges.reserve((tr.targetSims + 2) * 10);

            MctsNode root;
            root.bc = slot.bc;
            root.pendingMultiMask = slot.pendingMultiMask;
            const std::uint64_t wNonce = splitmix64(
                seedNonce ^ (static_cast<std::uint64_t>(tr.slotId) * 0x9e3779b97f4a7c15ULL) ^
                (static_cast<std::uint64_t>(tr.worldIdx) * 0xbf58476d1ce4e5b9ULL));
            redeterminizePreserveKnown(root.bc, wNonce);
            root.parentNode = -1;
            root.parentEdge = -1;
            root.depth = 0;
            root.edgeOffset = 0;
            root.nEdges = robs.n_legal;
            root.visits = 1;
            root.valueEst = rootValues[r];
            root.valueSum = rootValues[r];
            root.expanded = true;
            root.terminal = false;
            tr.nodes.push_back(std::move(root));

            const float *priors = rootPriors + r * kMaxCombatLegal;
            float psum = 0.0f;
            for (int k = 0; k < robs.n_legal; ++k) psum += std::max(0.0f, priors[k]);
            const float inv = (psum > 1e-8f) ? (1.0f / psum) : (1.0f / std::max(1, robs.n_legal));
            const float unif = 1.0f / static_cast<float>(std::max(1, robs.n_legal));
            const float mix = std::clamp(cfg_.root_prior_mix, 0.0f, 0.5f);
            for (int k = 0; k < robs.n_legal; ++k) {
                MctsEdge e;
                e.actionId = robs.legal_action_id[k];
                const float baseP = (psum > 1e-8f) ? (std::max(0.0f, priors[k]) * inv) : inv;
                e.prior = (1.0f - mix) * baseP + mix * unif;
                tr.edges.push_back(e);
            }
        });
    }

    int totalTrees() const { return static_cast<int>(trees_.size()); }

    // Advance every unfinished tree by up to `cfg_.vl_batch` PUCT simulations in parallel
    // using AlphaZero virtual loss to diversify branches within a wave!
    // Writes mid-combat leaves into `midObsOut` (returns count in `nMidOut`)
    // and terminal victory/escape leaves into `exitObsOut` (returns count in `nExitOut`).
    // Terminal loss leaves & re-visited solved terminal nodes are backed up immediately!
    void selectLeaves(
        VecStsEnv &env,
        CombatBoardObs *midObsOut,
        std::int32_t *midSlotsOut,
        int &nMidOut,
        ResourcesObs *exitObsOut,
        std::int32_t *exitSlotsOut,
        int &nExitOut
    ) {
        selectLeavesRange(
            env, 0, static_cast<int>(trees_.size()),
            midObsOut, midSlotsOut, nMidOut,
            exitObsOut, exitSlotsOut, nExitOut
        );
    }

    // Range-scoped version for 2-group CPU/GPU double-buffered overlap (`[tBegin, tEnd)`).
    // Bit-for-bit identical per tree to unsplit `selectLeaves`!
    void selectLeavesRange(
        VecStsEnv &env,
        int tBegin,
        int tEnd,
        CombatBoardObs *midObsOut,
        std::int32_t *midSlotsOut,
        int &nMidOut,
        ResourcesObs *exitObsOut,
        std::int32_t *exitSlotsOut,
        int &nExitOut
    ) {
        const int T = static_cast<int>(trees_.size());
        tBegin = std::clamp(tBegin, 0, T);
        tEnd = std::clamp(tEnd, tBegin, T);
        const int count = tEnd - tBegin;
        if (count <= 0) {
            nMidOut = 0;
            nExitOut = 0;
            return;
        }
        const int nt = env.pool().numThreads();
        const int maxPerTree = std::max(1, cfg_.vl_batch);

        // Persistent thread-local staging lists (reuses capacity across waves -> zero malloc/free!)
        if (static_cast<int>(tMid_.size()) != nt) {
            tMid_.resize(nt);
            tExit_.resize(nt);
        }
        for (int tid = 0; tid < nt; ++tid) {
            tMid_[tid].clear();
            tExit_[tid].clear();
        }

        env.pool().parallelFor(count, [&](int dt, int tid) {
            const int t = tBegin + dt;
            auto &tr = trees_[t];
            tr.pendingMid.clear();
            tr.pendingExit.clear();
            const auto &gc = env.slot(tr.slotId).gc;

            int safetySteps = 0;
            const int maxSafety = tr.targetSims + 4;
            while (tr.doneSims + tr.inflightSims < tr.targetSims
                   && tr.inflightSims < maxPerTree
                   && safetySteps < maxSafety) {
                ++safetySteps;
                int nodeIdx = 0;
                bool collided = false;
                while (true) {
                    auto &node = tr.nodes[nodeIdx];
                    if (node.pendingEval) {
                        collided = true;
                        break;
                    }
                    if (node.terminal) {
                        backupPath(tr, nodeIdx, node.terminalValue, node.terminalSurvived ? 1.0f : 0.0f);
                        ++tr.doneSims;
                        break;
                    }
                    if (!node.expanded || node.nEdges <= 0) {
                        backupPath(tr, nodeIdx, node.valueEst, 1.0f);
                        ++tr.doneSims;
                        break;
                    }

                    // Per-tree Q-normalization: standard MuZero Min-Max or Two-Zone Survival-Aware
                    // Min-Max (maps surviving [minSurvQ, maxQ] -> [0.35, 1.0] so a single lethal
                    // Q=0 branch NEVER squashes tactical precision among Act 2/3/4 surviving lines!).
                    const int effParentN = node.visits + node.virtualLoss;
                    const bool twoZone = cfg_.robust_q_norm && (tr.minQ < tr.minSurvQ - 1e-6f);
                    const float qSpan = std::max(0.002f, tr.maxQ - tr.minQ);
                    const float survSpan = std::max(0.002f, tr.maxQ - tr.minSurvQ);
                    const float deadSpan = std::max(0.002f, tr.minSurvQ - tr.minQ);
                    auto normQ = [&](float qRaw) -> float {
                        if (!twoZone) {
                            return (qRaw - tr.minQ) / qSpan;
                        }
                        if (qRaw >= tr.minSurvQ) {
                            return 0.35f + 0.65f * ((qRaw - tr.minSurvQ) / survSpan);
                        }
                        return 0.35f * ((qRaw - tr.minQ) / deadSpan);
                    };
                    const float parentV = (node.visits > 0)
                        ? (node.valueSum / static_cast<float>(node.visits))
                        : node.valueEst;
                    const float parentVNorm = std::clamp(normQ(parentV), 0.0f, 1.0f);
                    const float fpuRed = (nodeIdx == 0) ? cfg_.root_fpu_reduction : cfg_.fpu_reduction;
                    const float fpuNorm = std::max(0.0f, parentVNorm - fpuRed);
                    const float activeSpan = (twoZone && parentV >= tr.minSurvQ) ? survSpan : qSpan;
                    const float vlRaw = parentV - cfg_.vl_penalty * activeSpan;
                    const float sqrtN = std::sqrt(static_cast<float>(std::max(1, effParentN)));

                    int bestLocal = 0;
                    float bestScore = -1e30f;
                    for (int k = 0; k < node.nEdges; ++k) {
                        const auto &e = tr.edges[node.edgeOffset + k];
                        const int effN = e.visits + e.virtualLoss;
                        float qNorm;
                        if (effN > 0) {
                            const float qRaw = (e.valueSum + static_cast<float>(e.virtualLoss) * vlRaw)
                                / static_cast<float>(effN);
                            qNorm = normQ(qRaw);
                        } else {
                            qNorm = fpuNorm;
                        }
                        const float u = cfg_.c_puct * e.prior * sqrtN / (1.0f + static_cast<float>(effN));
                        const float sc = qNorm + u;
                        if (sc > bestScore) {
                            bestScore = sc;
                            bestLocal = k;
                        }
                    }

                    const int globalEdgeIdx = node.edgeOffset + bestLocal;
                    auto &edge = tr.edges[globalEdgeIdx];
                    if (edge.childNode >= 0) {
                        nodeIdx = edge.childNode;
                        continue;
                    }

                    // Expand new child node!
                    const int childIdx = static_cast<int>(tr.nodes.size());
                    edge.childNode = childIdx;

                    MctsNode child;
                    child.bc = node.bc;
                    child.pendingMultiMask = node.pendingMultiMask;
                    child.parentNode = nodeIdx;
                    child.parentEdge = globalEdgeIdx;
                    child.depth = node.depth + 1;

                    executeCombatAction(child.bc, child.pendingMultiMask, edge.actionId);

                    // Fast-forward forced 1-action states (up to max_forced_chain)
                    CombatBoardObs obs{};
                    bool obsEncoded = false;
                    for (int chain = 0; chain < cfg_.max_forced_chain && child.bc.outcome == Outcome::UNDECIDED; ++chain) {
                        encodeCombatBoard(gc, child.bc, child.pendingMultiMask, obs);
                        obsEncoded = true;
                        if (obs.n_legal != 1) break;
                        executeCombatAction(child.bc, child.pendingMultiMask, obs.legal_action_id[0]);
                        obsEncoded = false;
                    }

                    if (child.bc.outcome == Outcome::PLAYER_LOSS) {
                        child.terminal = true;
                        child.terminalSurvived = false;
                        child.terminalValue = 0.0f;
                        child.expanded = true;
                        tr.nodes.push_back(std::move(child));
                        backupPath(tr, childIdx, 0.0f, 0.0f);
                        ++tr.doneSims;
                        break;
                    }

                    if (child.bc.outcome == Outcome::PLAYER_VICTORY || child.bc.outcome == Outcome::PLAYER_ESCAPE) {
                        child.terminal = true;
                        child.terminalSurvived = true;
                        child.expanded = true;
                        child.pendingEval = true;
                        tr.nodes.push_back(std::move(child));
                        applyVirtualLoss(tr, childIdx, +1);
                        ++tr.inflightSims;

                        ExitItem item;
                        item.treeIdx = t;
                        item.nodeIdx = childIdx;
                        item.slotId = tr.slotId;
                        encodeCombatResources(gc, tr.nodes[childIdx].bc, true, item.obs);
                        tExit_[tid].push_back(std::move(item));
                        break;
                    }

                    // Intermediate combat state (UNDECIDED): encode & queue for SearchNet!
                    if (!obsEncoded) {
                        encodeCombatBoard(gc, child.bc, child.pendingMultiMask, obs);
                    }
                    if (child.depth >= cfg_.max_tree_depth || obs.n_legal <= 0) {
                        child.edgeOffset = static_cast<int>(tr.edges.size());
                        child.nEdges = 0;
                        child.expanded = true;
                    } else {
                        child.edgeOffset = static_cast<int>(tr.edges.size());
                        child.nEdges = obs.n_legal;
                        for (int k = 0; k < obs.n_legal; ++k) {
                            MctsEdge ce;
                            ce.actionId = obs.legal_action_id[k];
                            tr.edges.push_back(ce);
                        }
                        child.expanded = false;
                    }
                    child.pendingEval = true;
                    tr.nodes.push_back(std::move(child));
                    applyVirtualLoss(tr, childIdx, +1);
                    ++tr.inflightSims;

                    MidItem item;
                    item.treeIdx = t;
                    item.nodeIdx = childIdx;
                    item.slotId = tr.slotId;
                    item.obs = obs;
                    tMid_[tid].push_back(std::move(item));
                    break;
                }
                if (collided) break;
            }
        });

        // Parallel scatter into contiguous output buffers (each tid owns disjoint treeIdx & output slice!)
        std::vector<int> mOff(nt + 1, 0);
        std::vector<int> eOff(nt + 1, 0);
        for (int tid = 0; tid < nt; ++tid) {
            mOff[tid + 1] = mOff[tid] + static_cast<int>(tMid_[tid].size());
            eOff[tid + 1] = eOff[tid] + static_cast<int>(tExit_[tid].size());
        }
        nMidOut = mOff[nt];
        nExitOut = eOff[nt];
        env.pool().parallelFor(nt, [&](int tid, int) {
            int mIdx = mOff[tid];
            for (const auto &it : tMid_[tid]) {
                midObsOut[mIdx] = it.obs;
                midSlotsOut[mIdx] = it.slotId;
                trees_[it.treeIdx].pendingMid.push_back({it.nodeIdx, mIdx});
                ++mIdx;
            }
            int eIdx = eOff[tid];
            for (const auto &it : tExit_[tid]) {
                exitObsOut[eIdx] = it.obs;
                exitSlotsOut[eIdx] = it.slotId;
                trees_[it.treeIdx].pendingExit.push_back({it.nodeIdx, eIdx});
                ++eIdx;
            }
        });
    }

    // Back up GPU-evaluated intermediate leaves (`midValues[nMid]`, `midPriors[nMid, kMaxCombatLegal]`)
    // and terminal victory/escape exits (`exitValues[nExit]`).
    // Parallelized per-tree so multiple leaves from the same tree never race!
    void backupLeaves(
        VecStsEnv &env,
        const float *midValues,
        const float *midPriors,
        int nMid,
        const float *exitValues,
        int nExit
    ) {
        backupLeavesRange(env, 0, static_cast<int>(trees_.size()), midValues, midPriors, nMid, exitValues, nExit);
    }

    void backupLeavesRange(
        VecStsEnv &env,
        int tBegin,
        int tEnd,
        const float *midValues,
        const float *midPriors,
        int nMid,
        const float *exitValues,
        int nExit
    ) {
        (void)nMid;
        (void)nExit;
        const int T = static_cast<int>(trees_.size());
        tBegin = std::clamp(tBegin, 0, T);
        tEnd = std::clamp(tEnd, tBegin, T);
        const int count = tEnd - tBegin;
        if (count <= 0) return;
        env.pool().parallelFor(count, [&](int dt, int) {
            const int t = tBegin + dt;
            auto &tr = trees_[t];
            if (tr.pendingMid.empty() && tr.pendingExit.empty()) return;

            for (const auto &p : tr.pendingMid) {
                auto &node = tr.nodes[p.nodeIdx];
                const int i = p.batchIdx;
                const float val = midValues[i];
                node.valueEst = val;
                if (node.nEdges > 0) {
                    const float *pr = midPriors + i * kMaxCombatLegal;
                    float psum = 0.0f;
                    for (int k = 0; k < node.nEdges; ++k) psum += std::max(0.0f, pr[k]);
                    const float inv = (psum > 1e-8f) ? (1.0f / psum) : (1.0f / static_cast<float>(node.nEdges));
                    for (int k = 0; k < node.nEdges; ++k) {
                        tr.edges[node.edgeOffset + k].prior = (psum > 1e-8f)
                            ? (std::max(0.0f, pr[k]) * inv) : inv;
                    }
                }
                node.expanded = true;
                node.pendingEval = false;
                applyVirtualLoss(tr, p.nodeIdx, -1);
                backupPath(tr, p.nodeIdx, val, 1.0f);
                ++tr.doneSims;
                --tr.inflightSims;
            }

            for (const auto &p : tr.pendingExit) {
                auto &node = tr.nodes[p.nodeIdx];
                const float val = exitValues[p.batchIdx];
                node.terminalValue = val;
                node.valueEst = val;
                node.pendingEval = false;
                applyVirtualLoss(tr, p.nodeIdx, -1);
                backupPath(tr, p.nodeIdx, val, 1.0f);
                ++tr.doneSims;
                --tr.inflightSims;
            }

            tr.pendingMid.clear();
            tr.pendingExit.clear();
        });
    }

    // Extract calibrated 8-dim search features + raw Q/visits per root & legal action.
    // Can be called at ANY intermediate iteration (for VoI budget snapshots) or at the end!
    void extractRootStats(
        VecStsEnv &env,
        float *outFeats,     // [nRoots, kMaxCombatLegal, kSearchFeatDim]
        float *outQ,         // [nRoots, kMaxCombatLegal]
        std::int32_t *outN   // [nRoots, kMaxCombatLegal]
    ) const {
        std::memset(outFeats, 0, static_cast<std::size_t>(nRoots_) * kMaxCombatLegal * kSearchFeatDim * sizeof(float));
        std::memset(outQ, 0, static_cast<std::size_t>(nRoots_) * kMaxCombatLegal * sizeof(float));
        std::memset(outN, 0, static_cast<std::size_t>(nRoots_) * kMaxCombatLegal * sizeof(std::int32_t));

        env.pool().parallelFor(nRoots_, [&](int r, int) {
            const int start = rootTreeStart_[r];
            const int end = rootTreeStart_[r + 1];
            const int W = end - start;
            const int K = rootNLegal_[r];
            if (W <= 0 || K <= 0) return;

            std::array<int, kMaxCombatLegal> totVisits{};
            std::array<float, kMaxCombatLegal> totVal{};
            std::array<float, kMaxCombatLegal> totSurv{};
            std::array<int, kMaxCombatLegal> worldCnt{};
            std::array<float, kMaxCombatLegal> cSum{};
            std::array<float, kMaxCombatLegal> cSqSum{};

            int grandVisits = 0;
            for (int t = start; t < end; ++t) {
                const auto &tr = trees_[t];
                const auto &root = tr.nodes[0];
                // World mean across visited actions for paired contrast SE
                float wMeanSum = 0.0f;
                int wVisitedActions = 0;
                for (int k = 0; k < K; ++k) {
                    const auto &e = tr.edges[root.edgeOffset + k];
                    if (e.visits > 0) {
                        wMeanSum += e.valueSum / static_cast<float>(e.visits);
                        ++wVisitedActions;
                    }
                }
                const float wMean = (wVisitedActions > 0) ? (wMeanSum / static_cast<float>(wVisitedActions)) : 0.0f;

                for (int k = 0; k < K; ++k) {
                    const auto &e = tr.edges[root.edgeOffset + k];
                    if (e.visits > 0) {
                        totVisits[k] += e.visits;
                        totVal[k] += e.valueSum;
                        totSurv[k] += e.surviveSum;
                        grandVisits += e.visits;
                        const float q = e.valueSum / static_cast<float>(e.visits);
                        const float contrast = q - wMean;
                        ++worldCnt[k];
                        cSum[k] += contrast;
                        cSqSum[k] += contrast * contrast;
                    }
                }
            }

            float bestQ = -1e30f;
            float worstQ = 1e30f;
            float worstSurvQ = 1e30f;
            bool anySeen = false;
            bool anySurv = false;
            std::array<float, kMaxCombatLegal> qMean{};
            for (int k = 0; k < K; ++k) {
                if (totVisits[k] > 0) {
                    qMean[k] = totVal[k] / static_cast<float>(totVisits[k]);
                    if (qMean[k] > bestQ) bestQ = qMean[k];
                    if (qMean[k] < worstQ) worstQ = qMean[k];
                    if (totSurv[k] >= 0.5f * static_cast<float>(totVisits[k])) {
                        if (qMean[k] < worstSurvQ) worstSurvQ = qMean[k];
                        anySurv = true;
                    }
                    anySeen = true;
                }
            }
            if (!anySeen) return;

            const float invGrand = 1.0f / static_cast<float>(std::max(1, grandVisits));
            const float vRoot = rootValues_[r];
            float rootSpan = std::max(0.005f, bestQ - worstQ);
            if (cfg_.robust_q_norm && anySurv && worstSurvQ > worstQ + 1e-5f) {
                rootSpan = std::max(0.005f, bestQ - worstSurvQ);
            }

            for (int k = 0; k < K; ++k) {
                const int nv = totVisits[k];
                outN[r * kMaxCombatLegal + k] = nv;
                outQ[r * kMaxCombatLegal + k] = (nv > 0) ? qMean[k] : 0.0f;
                float *f = outFeats + (r * kMaxCombatLegal + k) * kSearchFeatDim;
                if (nv > 0) {
                    float se = 0.0f;
                    if (worldCnt[k] >= 2) {
                        const float wc = static_cast<float>(worldCnt[k]);
                        const float meanC = cSum[k] / wc;
                        const float varC = std::max(0.0f, (cSqSum[k] - wc * meanC * meanC) / (wc - 1.0f));
                        se = std::min(2.0f, std::sqrt(varC / wc) / rootSpan);
                    } else {
                        se = 0.5f;  // single-world relative uncertainty prior
                    }
                    f[0] = qMean[k];
                    f[1] = std::clamp((qMean[k] - bestQ) / rootSpan, -2.0f, 0.0f); // scale-invariant, outlier-robust!
                    f[2] = std::clamp((qMean[k] - vRoot) / rootSpan, -2.0f, 2.0f);
                    f[3] = std::log1p(static_cast<float>(nv)) / 5.0f;
                    f[4] = static_cast<float>(nv) * invGrand;
                    f[5] = se;
                    f[6] = totSurv[k] / static_cast<float>(nv);
                    f[7] = 1.0f;
                }
            }
        });
    }

private:
    static void applyVirtualLoss(MctsTree &tr, int leafNodeIdx, int delta) {
        int cur = leafNodeIdx;
        while (cur >= 0) {
            auto &node = tr.nodes[cur];
            node.virtualLoss += delta;
            if (node.parentEdge >= 0) {
                tr.edges[node.parentEdge].virtualLoss += delta;
            }
            cur = node.parentNode;
        }
    }

    static void backupPath(MctsTree &tr, int leafNodeIdx, float value, float survived) {
        if (value < tr.minQ) tr.minQ = value;
        if (survived > 0.5f && value < tr.minSurvQ) tr.minSurvQ = value;
        if (value > tr.maxQ) tr.maxQ = value;
        int cur = leafNodeIdx;
        while (cur >= 0) {
            auto &node = tr.nodes[cur];
            ++node.visits;
            node.valueSum += value;
            if (node.parentEdge >= 0) {
                auto &pe = tr.edges[node.parentEdge];
                ++pe.visits;
                pe.valueSum += value;
                pe.surviveSum += survived;
                const float qEdge = pe.valueSum / static_cast<float>(pe.visits);
                if (qEdge < tr.minQ) tr.minQ = qEdge;
                if (pe.surviveSum >= 0.99f * static_cast<float>(pe.visits) && qEdge < tr.minSurvQ) {
                    tr.minSurvQ = qEdge;
                }
                if (qEdge > tr.maxQ) tr.maxQ = qEdge;
            }
            cur = node.parentNode;
        }
    }

    struct MidItem { int treeIdx; int nodeIdx; int slotId; CombatBoardObs obs; };
    struct ExitItem { int treeIdx; int nodeIdx; int slotId; ResourcesObs obs; };

    MctsConfig cfg_{};
    int nRoots_ = 0;
    std::vector<std::int32_t> rootSlotIds_;
    std::vector<float> rootValues_;
    std::vector<int> rootNLegal_;
    std::vector<int> rootTreeStart_;
    std::vector<MctsTree> trees_;
    std::vector<std::vector<MidItem>> tMid_;
    std::vector<std::vector<ExitItem>> tExit_;
};

}  // namespace sts::v2
