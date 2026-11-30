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

// Information-preserving combat redeterminization:
// Strictly preserves publicly known top-of-draw-pile cards (`knownDrawTop` from
// Headbutt/Warcry, or entire drawPile under Frozen Eye), canonicalizing and
// shuffling ONLY the hidden prefix `[0 .. drawSize - known)`.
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
}

struct MctsConfig {
    float c_puct = 1.25f;
    float fpu_reduction = 0.03f;
    float root_fpu_reduction = 0.01f;
    int max_forced_chain = 8;
    int max_tree_depth = 32;
    int vl_batch = 4;          // leaves expanded per tree per wave (1 = pure sequential)
    float vl_penalty = 0.15f;  // virtual loss Q offset for in-flight branch diversity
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
            for (int k = 0; k < robs.n_legal; ++k) {
                MctsEdge e;
                e.actionId = robs.legal_action_id[k];
                e.prior = (psum > 1e-8f) ? (std::max(0.0f, priors[k]) * inv) : inv;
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
        const int T = static_cast<int>(trees_.size());
        const int nt = env.pool().numThreads();
        const int maxPerTree = std::max(1, cfg_.vl_batch);

        // Thread-local staging lists to avoid mutex contention
        struct MidItem { int treeIdx; int nodeIdx; int slotId; CombatBoardObs obs; };
        struct ExitItem { int treeIdx; int nodeIdx; int slotId; ResourcesObs obs; };
        std::vector<std::vector<MidItem>> tMid(nt);
        std::vector<std::vector<ExitItem>> tExit(nt);

        env.pool().parallelFor(T, [&](int t, int tid) {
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

                    // MuZero per-tree Min-Max Q-normalization so PUCT balances Q vs U
                    // identically across Act 1 (V~0.04) through Act 4 Heart (V~1.70)!
                    const int effParentN = node.visits + node.virtualLoss;
                    const float qSpan = std::max(0.002f, tr.maxQ - tr.minQ);
                    const float invSpan = 1.0f / qSpan;
                    const float parentV = (node.visits > 0)
                        ? (node.valueSum / static_cast<float>(node.visits))
                        : node.valueEst;
                    const float parentVNorm = std::clamp((parentV - tr.minQ) * invSpan, 0.0f, 1.0f);
                    const float fpuRed = (nodeIdx == 0) ? cfg_.root_fpu_reduction : cfg_.fpu_reduction;
                    const float fpuNorm = std::max(0.0f, parentVNorm - fpuRed);
                    const float vlRaw = parentV - cfg_.vl_penalty * qSpan;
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
                            qNorm = (qRaw - tr.minQ) * invSpan;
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
                        tExit[tid].push_back(std::move(item));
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
                    tMid[tid].push_back(std::move(item));
                    break;
                }
                if (collided) break;
            }
        });

        int mIdx = 0;
        int eIdx = 0;
        for (int tid = 0; tid < nt; ++tid) {
            for (auto &it : tMid[tid]) {
                midObsOut[mIdx] = it.obs;
                midSlotsOut[mIdx] = it.slotId;
                trees_[it.treeIdx].pendingMid.push_back({it.nodeIdx, mIdx});
                ++mIdx;
            }
            for (auto &it : tExit[tid]) {
                exitObsOut[eIdx] = it.obs;
                exitSlotsOut[eIdx] = it.slotId;
                trees_[it.treeIdx].pendingExit.push_back({it.nodeIdx, eIdx});
                ++eIdx;
            }
        }
        nMidOut = mIdx;
        nExitOut = eIdx;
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
        (void)nMid;
        (void)nExit;
        const int T = static_cast<int>(trees_.size());
        env.pool().parallelFor(T, [&](int t, int) {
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
            bool anySeen = false;
            std::array<float, kMaxCombatLegal> qMean{};
            for (int k = 0; k < K; ++k) {
                if (totVisits[k] > 0) {
                    qMean[k] = totVal[k] / static_cast<float>(totVisits[k]);
                    if (qMean[k] > bestQ) bestQ = qMean[k];
                    if (qMean[k] < worstQ) worstQ = qMean[k];
                    anySeen = true;
                }
            }
            if (!anySeen) return;

            const float invGrand = 1.0f / static_cast<float>(std::max(1, grandVisits));
            const float vRoot = rootValues_[r];
            const float rootSpan = std::max(0.005f, bestQ - worstQ);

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
                    f[1] = (qMean[k] - bestQ) / rootSpan;                        // [-1, 0] scale-invariant!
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
                if (qEdge > tr.maxQ) tr.maxQ = qEdge;
            }
            cur = node.parentNode;
        }
    }

    MctsConfig cfg_{};
    int nRoots_ = 0;
    std::vector<std::int32_t> rootSlotIds_;
    std::vector<float> rootValues_;
    std::vector<int> rootNLegal_;
    std::vector<int> rootTreeStart_;
    std::vector<MctsTree> trees_;
};

}  // namespace sts::v2
