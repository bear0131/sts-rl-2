#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "combat/BattleContext.h"
#include "v2/mcts.h"
#include "v2/obs_v21.h"
#include "v2/vec_env.h"

namespace sts::v2 {

constexpr int kSearchNodeRoot = 0;
constexpr int kSearchNodeMidCombat = 1;
constexpr int kSearchNodeWinExit = 2;
constexpr int kSearchNodeLoss = 3;

// Deterministic 64-bit hash strictly over publicly observable fields of CombatBoardObs.
// NEVER reads hidden draw-pile order, hidden monster intents under Runic Dome, or RNG states.
inline std::uint64_t hashBytesFNV1a(std::uint64_t h, const void *ptr, std::size_t len) {
    const auto *p = static_cast<const std::uint8_t *>(ptr);
    for (std::size_t i = 0; i < len; ++i) {
        h ^= static_cast<std::uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

inline std::uint64_t computePublicBoardHash(const CombatBoardObs &obs) {
    std::uint64_t h = 14695981039346656037ULL;
    h = hashBytesFNV1a(h, obs.res.hp_cur_flt, sizeof(obs.res.hp_cur_flt));
    h = hashBytesFNV1a(h, obs.res.hp_max_flt, sizeof(obs.res.hp_max_flt));
    h = hashBytesFNV1a(h, obs.res.res_flt, sizeof(obs.res.res_flt));
    h = hashBytesFNV1a(h, &obs.res.n_rcounters, sizeof(obs.res.n_rcounters));
    if (obs.res.n_rcounters > 0) {
        h = hashBytesFNV1a(h, obs.res.rcounter_id, obs.res.n_rcounters * sizeof(std::int16_t));
        h = hashBytesFNV1a(h, obs.res.rcounter_flt, obs.res.n_rcounters * kRCounterFltDim * sizeof(float));
    }
    h = hashBytesFNV1a(h, &obs.res.n_potions, sizeof(obs.res.n_potions));
    if (obs.res.n_potions > 0) {
        h = hashBytesFNV1a(h, obs.res.potion_set_id, obs.res.n_potions * sizeof(std::int16_t));
    }
    h = hashBytesFNV1a(h, obs.player_flt, sizeof(obs.player_flt));
    h = hashBytesFNV1a(h, &obs.n_hand, sizeof(obs.n_hand));
    if (obs.n_hand > 0) {
        h = hashBytesFNV1a(h, obs.hand_id, obs.n_hand * sizeof(std::int16_t));
        h = hashBytesFNV1a(h, obs.hand_flt, obs.n_hand * kHandFltDim * sizeof(float));
    }
    h = hashBytesFNV1a(h, &obs.n_enemies, sizeof(obs.n_enemies));
    if (obs.n_enemies > 0) {
        h = hashBytesFNV1a(h, obs.enemy_int, obs.n_enemies * kEnemyIntDim * sizeof(std::int16_t));
        h = hashBytesFNV1a(h, obs.enemy_flt, obs.n_enemies * kEnemyFltDim * sizeof(float));
    }
    h = hashBytesFNV1a(h, &obs.n_known_top, sizeof(obs.n_known_top));
    if (obs.n_known_top > 0) {
        h = hashBytesFNV1a(h, obs.known_top_id, obs.n_known_top * sizeof(std::int16_t));
        h = hashBytesFNV1a(h, obs.known_top_flt, obs.n_known_top * kKnownTopFltDim * sizeof(float));
    }
    h = hashBytesFNV1a(h, &obs.n_stasis, sizeof(obs.n_stasis));
    if (obs.n_stasis > 0) {
        h = hashBytesFNV1a(h, obs.stasis_id, obs.n_stasis * sizeof(std::int16_t));
        h = hashBytesFNV1a(h, obs.stasis_flt, obs.n_stasis * kStasisFltDim * sizeof(float));
    }
    h = hashBytesFNV1a(h, &obs.n_pile_entries, sizeof(obs.n_pile_entries));
    if (obs.n_pile_entries > 0) {
        h = hashBytesFNV1a(h, obs.pile_zone, obs.n_pile_entries * sizeof(std::int8_t));
        h = hashBytesFNV1a(h, obs.pile_card_id, obs.n_pile_entries * sizeof(std::int16_t));
        h = hashBytesFNV1a(h, obs.pile_flt, obs.n_pile_entries * kPileFltDim * sizeof(float));
    }
    h = hashBytesFNV1a(h, obs.pile_totals, sizeof(obs.pile_totals));
    h = hashBytesFNV1a(h, &obs.select_task, sizeof(obs.select_task));
    h = hashBytesFNV1a(h, &obs.select_zone, sizeof(obs.select_zone));
    h = hashBytesFNV1a(h, &obs.n_select, sizeof(obs.n_select));
    if (obs.n_select > 0) {
        h = hashBytesFNV1a(h, obs.select_id, obs.n_select * sizeof(std::int16_t));
        h = hashBytesFNV1a(h, obs.select_flt, obs.n_select * kSelectFltDim * sizeof(float));
    }
    h = hashBytesFNV1a(h, obs.pot_phys_id, sizeof(obs.pot_phys_id));
    h = hashBytesFNV1a(h, &obs.n_legal, sizeof(obs.n_legal));
    if (obs.n_legal > 0) {
        h = hashBytesFNV1a(h, obs.legal_action_id, obs.n_legal * sizeof(std::int16_t));
        h = hashBytesFNV1a(h, obs.legal_act_flt, obs.n_legal * kCombatActFltDim * sizeof(float));
    }
    return h;
}

struct SearchPoolNode {
    BattleContext bc;
    std::uint16_t pendingMultiMask = 0;
    int parentNode = -1;
    int rootActionSlot = -1;
    int worldId = -1;
    int depth = 0;
    int birthWave = 0;
    int atomicSteps = 0;
    int nodeType = kSearchNodeRoot;
    std::int16_t incomingActionId = -1;
    std::int16_t incomingLegalIdx = -1;
    std::uint64_t publicHash = 0;
    int nLegal = 0;
    std::vector<std::int16_t> legalActionIds;
    std::vector<std::uint8_t> edgeExpanded;
};

struct SearchPoolSlot {
    bool active = false;
    BattleContext rootBc;
    std::uint16_t rootPendingMask = 0;
    int nWorlds = 0;
    std::vector<BattleContext> worldRoots;
    std::vector<std::vector<std::uint8_t>> rootEdgeExpanded;
    std::vector<SearchPoolNode> nodes;
};

struct SearchExpandResult {
    int nQueries = 0;
    std::vector<std::int32_t> newNodeIds;      // [Q], -1 if skipped/invalid
    std::vector<std::int32_t> nodeTypes;       // [Q]
    std::vector<std::int32_t> parentNodes;     // [Q]
    std::vector<std::int32_t> worldIds;        // [Q]
    std::vector<std::int32_t> rootActionSlots; // [Q]
    std::vector<std::int32_t> depths;          // [Q]
    std::vector<std::int32_t> atomicSteps;     // [Q]
    std::vector<std::int32_t> midQueryIdx;     // [nMid] -> index in [0..Q-1]
    std::vector<std::int32_t> midSlots;        // [nMid] -> env slot_id
    std::vector<CombatBoardObs> midObs;        // [nMid]
    std::vector<std::int32_t> exitQueryIdx;    // [nExit] -> index in [0..Q-1]
    std::vector<std::int32_t> exitSlots;       // [nExit] -> env slot_id
    std::vector<ResourcesObs> exitObs;         // [nExit]
};

struct AvailableEdgesResult {
    std::vector<std::int32_t> slotPos;      // [E] index in input slot_ids [0..B-1]
    std::vector<std::int32_t> nodeIdx;      // [E]
    std::vector<std::int32_t> legalIdx;     // [E]
    std::vector<std::int16_t> actionId;     // [E]
    std::vector<std::int32_t> worldId;      // [E] (-1 if is_new_world == 1)
    std::vector<std::int8_t> isNewWorld;    // [E] 0 or 1
};

// Leak-free, thread-safe working-memory combat search pool for Wave-WMT.
// Strictly isolates all simulated states from the real VecStsEnv; NEVER steps rootBc
// directly without redeterminizePreserveKnown().
class CombatSearchPool {
public:
    CombatSearchPool(int numEnvs, int maxNodes = 36, int maxWorlds = 6, int maxForcedChain = 8)
        : numEnvs_(numEnvs),
          maxNodes_(std::max(2, maxNodes)),
          maxWorlds_(std::max(1, maxWorlds)),
          maxForcedChain_(std::max(1, maxForcedChain)),
          slots_(numEnvs) {
        for (auto &s : slots_) {
            s.nodes.reserve(maxNodes_);
            s.worldRoots.resize(maxWorlds_);
            s.rootEdgeExpanded.resize(maxWorlds_);
        }
    }

    int numEnvs() const { return numEnvs_; }
    int maxNodes() const { return maxNodes_; }
    int maxWorlds() const { return maxWorlds_; }

    // Clone read-only root snapshots from VecStsEnv and initialize leak-free world 0.
    // Returns packed root CombatBoardObs for each requested slot_id (length B).
    void resetRoots(
        VecStsEnv &env,
        const std::int32_t *slotIds,
        const std::uint64_t *world0Nonces,
        int B,
        std::vector<CombatBoardObs> &rootObsOut
    ) {
        rootObsOut.resize(B);
        env.pool().parallelFor(B, [&](int i, int) {
            const int sid = slotIds[i];
            if (sid < 0 || sid >= numEnvs_) return;
            const auto &es = env.slot(sid);
            auto &sp = slots_[sid];
            sp.nodes.clear();
            sp.active = es.inBattle && !es.atExitAnchor && es.bc.outcome == Outcome::UNDECIDED;
            if (!sp.active) {
                rootObsOut[i] = CombatBoardObs{};
                return;
            }
            sp.rootBc = es.bc;
            sp.rootPendingMask = es.pendingMultiMask;

            CombatBoardObs obs{};
            encodeCombatBoard(es.gc, sp.rootBc, sp.rootPendingMask, obs);
            rootObsOut[i] = obs;

            SearchPoolNode rootNode;
            // Note: rootNode.bc is intentionally left unused for stepping; all root
            // expansions clone redeterminized worldRoots[w] to guarantee zero leakage!
            rootNode.pendingMultiMask = sp.rootPendingMask;
            rootNode.parentNode = -1;
            rootNode.rootActionSlot = -1;
            rootNode.worldId = -1;
            rootNode.depth = 0;
            rootNode.birthWave = 0;
            rootNode.atomicSteps = 0;
            rootNode.nodeType = kSearchNodeRoot;
            rootNode.incomingActionId = -1;
            rootNode.incomingLegalIdx = -1;
            rootNode.publicHash = computePublicBoardHash(obs);
            rootNode.nLegal = obs.n_legal;
            rootNode.legalActionIds.assign(obs.legal_action_id, obs.legal_action_id + obs.n_legal);
            rootNode.edgeExpanded.assign(obs.n_legal, 0);
            sp.nodes.push_back(std::move(rootNode));

            // Initialize leak-free World 0 immediately via redeterminizePreserveKnown
            sp.nWorlds = 1;
            sp.worldRoots[0] = sp.rootBc;
            redeterminizePreserveKnown(sp.worldRoots[0], world0Nonces[i]);
            sp.rootEdgeExpanded[0].assign(obs.n_legal, 0);
            for (int w = 1; w < maxWorlds_; ++w) {
                sp.rootEdgeExpanded[w].clear();
            }
        });
    }

    // Collect compact 1D ragged list of all currently valid unexpanded edges for active slots.
    // Includes:
    //   - unexpanded root edges in each open world w in [0..nWorlds-1]
    //   - virtual "open new world" root edges (isNewWorld=1, worldId=-1) if nWorlds < maxWorlds
    //   - unexpanded edges of all MID_COMBAT child nodes (nodeIdx >= 1)
    void getAvailableEdges(
        const std::int32_t *slotIds,
        int B,
        bool allowNewWorld,
        AvailableEdgesResult &out
    ) const {
        out.slotPos.clear();
        out.nodeIdx.clear();
        out.legalIdx.clear();
        out.actionId.clear();
        out.worldId.clear();
        out.isNewWorld.clear();

        for (int b = 0; b < B; ++b) {
            const int sid = slotIds[b];
            if (sid < 0 || sid >= numEnvs_) continue;
            const auto &sp = slots_[sid];
            if (!sp.active || sp.nodes.empty()) continue;
            if (static_cast<int>(sp.nodes.size()) >= maxNodes_) continue;

            const auto &root = sp.nodes[0];
            // 1. Existing worlds from root node 0
            for (int w = 0; w < sp.nWorlds; ++w) {
                const auto &exp = sp.rootEdgeExpanded[w];
                for (int l = 0; l < root.nLegal; ++l) {
                    if (exp[l]) continue;
                    out.slotPos.push_back(b);
                    out.nodeIdx.push_back(0);
                    out.legalIdx.push_back(l);
                    out.actionId.push_back(root.legalActionIds[l]);
                    out.worldId.push_back(w);
                    out.isNewWorld.push_back(0);
                }
            }
            // 2. Virtual "open new world" root edges (if room for another world)
            if (allowNewWorld && sp.nWorlds < maxWorlds_) {
                for (int l = 0; l < root.nLegal; ++l) {
                    out.slotPos.push_back(b);
                    out.nodeIdx.push_back(0);
                    out.legalIdx.push_back(l);
                    out.actionId.push_back(root.legalActionIds[l]);
                    out.worldId.push_back(-1);
                    out.isNewWorld.push_back(1);
                }
            }
            // 3. Non-terminal MID_COMBAT descendant nodes
            const int N = static_cast<int>(sp.nodes.size());
            for (int ni = 1; ni < N; ++ni) {
                const auto &nd = sp.nodes[ni];
                if (nd.nodeType != kSearchNodeMidCombat || nd.nLegal <= 0) continue;
                for (int l = 0; l < nd.nLegal; ++l) {
                    if (nd.edgeExpanded[l]) continue;
                    out.slotPos.push_back(b);
                    out.nodeIdx.push_back(ni);
                    out.legalIdx.push_back(l);
                    out.actionId.push_back(nd.legalActionIds[l]);
                    out.worldId.push_back(nd.worldId);
                    out.isNewWorld.push_back(0);
                }
            }
        }
    }

    // Batch-expand Q queries (may contain multiple queries per slot_id in a wave!).
    // Main thread deterministically pre-allocates disjoint node/world slots in O(Q),
    // then ThreadPool steps all Q BattleContexts in parallel with zero locks!
    void expandBatch(
        VecStsEnv &env,
        const std::int32_t *slotIds,
        const std::int32_t *parentNodes,
        const std::int32_t *legalIndices,
        const std::int32_t *worldIds,
        const std::int8_t *openNewWorld,
        const std::uint64_t *worldNonces,
        int Q,
        int waveIdx,
        SearchExpandResult &out
    ) {
        out.nQueries = Q;
        out.newNodeIds.assign(Q, -1);
        out.nodeTypes.assign(Q, -1);
        out.parentNodes.assign(Q, -1);
        out.worldIds.assign(Q, -1);
        out.rootActionSlots.assign(Q, -1);
        out.depths.assign(Q, 0);
        out.atomicSteps.assign(Q, 0);
        out.midQueryIdx.clear();
        out.midSlots.clear();
        out.midObs.clear();
        out.exitQueryIdx.clear();
        out.exitSlots.clear();
        out.exitObs.clear();

        if (Q <= 0) return;

        struct WorkItem {
            bool valid = false;
            int slotId = -1;
            int parentNode = -1;
            int childNode = -1;
            int legalIdx = -1;
            int worldId = -1;
            int rootActionSlot = -1;
            int depth = 0;
            std::int16_t actionId = -1;
        };
        struct NewWorldInit {
            int slotId = -1;
            int worldId = -1;
            std::uint64_t worldNonce = 0;
        };
        std::vector<WorkItem> items(Q);
        std::vector<NewWorldInit> newWorldsToInit;
        std::vector<int> waveNewWorld(numEnvs_, -1);

        // Phase 1: deterministic O(Q) slot/world/node reservation on main thread.
        // Multiple open_new_world=1 queries for the SAME slot in the SAME wave share ONE
        // freshly allocated CRN paired world `waveNewWorld[sid]`!
        for (int q = 0; q < Q; ++q) {
            const int sid = slotIds[q];
            if (sid < 0 || sid >= numEnvs_) continue;
            auto &sp = slots_[sid];
            if (!sp.active || sp.nodes.empty()) continue;
            if (static_cast<int>(sp.nodes.size()) >= maxNodes_) continue;

            const int pIdx = parentNodes[q];
            if (pIdx < 0 || pIdx >= static_cast<int>(sp.nodes.size())) continue;
            auto &pNode = sp.nodes[pIdx];
            const int lIdx = legalIndices[q];
            if (lIdx < 0 || lIdx >= pNode.nLegal) continue;

            WorkItem wi;
            wi.slotId = sid;
            wi.parentNode = pIdx;
            wi.legalIdx = lIdx;
            wi.actionId = pNode.legalActionIds[lIdx];

            if (pIdx == 0) {
                if (openNewWorld[q]) {
                    int wid = waveNewWorld[sid];
                    if (wid < 0) {
                        if (sp.nWorlds >= maxWorlds_) continue;
                        wid = sp.nWorlds++;
                        waveNewWorld[sid] = wid;
                        sp.rootEdgeExpanded[wid].assign(pNode.nLegal, 0);
                        newWorldsToInit.push_back(NewWorldInit{sid, wid, worldNonces[q]});
                    }
                    if (sp.rootEdgeExpanded[wid][lIdx]) continue; // duplicate edge blocked!
                    sp.rootEdgeExpanded[wid][lIdx] = 1;
                    wi.worldId = wid;
                } else {
                    const int wid = worldIds[q];
                    if (wid < 0 || wid >= sp.nWorlds) continue;
                    if (sp.rootEdgeExpanded[wid][lIdx]) continue; // duplicate edge blocked!
                    sp.rootEdgeExpanded[wid][lIdx] = 1;
                    wi.worldId = wid;
                }
                wi.rootActionSlot = lIdx;
                wi.depth = 1;
            } else {
                if (pNode.nodeType != kSearchNodeMidCombat) continue;
                if (pNode.edgeExpanded[lIdx]) continue; // duplicate edge blocked!
                pNode.edgeExpanded[lIdx] = 1;
                wi.worldId = pNode.worldId;
                wi.rootActionSlot = pNode.rootActionSlot;
                wi.depth = pNode.depth + 1;
            }

            const int childIdx = static_cast<int>(sp.nodes.size());
            SearchPoolNode child;
            child.nodeType = -1; // Sentinel until Phase 2 completes (blocks same-wave chaining)
            child.parentNode = pIdx;
            child.rootActionSlot = wi.rootActionSlot;
            child.worldId = wi.worldId;
            child.depth = wi.depth;
            child.birthWave = waveIdx;
            child.incomingActionId = wi.actionId;
            child.incomingLegalIdx = static_cast<std::int16_t>(lIdx);
            sp.nodes.push_back(std::move(child));

            wi.childNode = childIdx;
            wi.valid = true;
            items[q] = wi;
        }

        // Phase 1.5: initialize all newly opened CRN worlds ONCE before Phase 2 starts
        // (100% disjoint (slotId, worldId) writes -> zero read/write race in Phase 2!).
        if (!newWorldsToInit.empty()) {
            env.pool().parallelFor(static_cast<int>(newWorldsToInit.size()), [&](int i, int) {
                const auto &nw = newWorldsToInit[i];
                auto &sp = slots_[nw.slotId];
                sp.worldRoots[nw.worldId] = sp.rootBc;
                redeterminizePreserveKnown(sp.worldRoots[nw.worldId], nw.worldNonce);
            });
        }

        // Phase 2: parallel C++ combat simulation & obs encoding (100% read-only on worldRoots!)
        std::vector<CombatBoardObs> perQueryMidObs(Q);
        std::vector<ResourcesObs> perQueryExitObs(Q);
        std::vector<std::uint8_t> perQueryKind(Q, 0); // 1=mid, 2=exit, 3=loss

        env.pool().parallelFor(Q, [&](int q, int) {
            const auto &wi = items[q];
            if (!wi.valid) return;
            auto &sp = slots_[wi.slotId];
            const auto &gc = env.slot(wi.slotId).gc;
            auto &child = sp.nodes[wi.childNode];

            if (wi.parentNode == 0) {
                child.bc = sp.worldRoots[wi.worldId];
                child.pendingMultiMask = sp.rootPendingMask;
            } else {
                const auto &pNode = sp.nodes[wi.parentNode];
                child.bc = pNode.bc;
                child.pendingMultiMask = pNode.pendingMultiMask;
            }

            executeCombatAction(child.bc, child.pendingMultiMask, wi.actionId);
            int steps = 1;

            CombatBoardObs obs{};
            bool obsEncoded = false;
            for (int chain = 0; chain < maxForcedChain_ && child.bc.outcome == Outcome::UNDECIDED; ++chain) {
                encodeCombatBoard(gc, child.bc, child.pendingMultiMask, obs);
                obsEncoded = true;
                if (obs.n_legal != 1) break;
                executeCombatAction(child.bc, child.pendingMultiMask, obs.legal_action_id[0]);
                ++steps;
                obsEncoded = false;
            }

            child.atomicSteps = steps;
            out.newNodeIds[q] = wi.childNode;
            out.parentNodes[q] = wi.parentNode;
            out.worldIds[q] = wi.worldId;
            out.rootActionSlots[q] = wi.rootActionSlot;
            out.depths[q] = wi.depth;
            out.atomicSteps[q] = steps;

            if (child.bc.outcome == Outcome::PLAYER_LOSS) {
                child.nodeType = kSearchNodeLoss;
                child.nLegal = 0;
                out.nodeTypes[q] = kSearchNodeLoss;
                perQueryKind[q] = 3;
                return;
            }
            if (child.bc.outcome == Outcome::PLAYER_VICTORY || child.bc.outcome == Outcome::PLAYER_ESCAPE) {
                child.nodeType = kSearchNodeWinExit;
                child.nLegal = 0;
                out.nodeTypes[q] = kSearchNodeWinExit;
                encodeCombatResources(gc, child.bc, true, perQueryExitObs[q]);
                perQueryKind[q] = 2;
                return;
            }

            if (!obsEncoded) {
                encodeCombatBoard(gc, child.bc, child.pendingMultiMask, obs);
            }
            child.nodeType = kSearchNodeMidCombat;
            child.publicHash = computePublicBoardHash(obs);
            child.nLegal = obs.n_legal;
            child.legalActionIds.assign(obs.legal_action_id, obs.legal_action_id + obs.n_legal);
            child.edgeExpanded.assign(obs.n_legal, 0);
            out.nodeTypes[q] = kSearchNodeMidCombat;
            perQueryMidObs[q] = obs;
            perQueryKind[q] = 1;
        });

        // Phase 3: compact mid and exit observations in deterministic query order
        for (int q = 0; q < Q; ++q) {
            if (perQueryKind[q] == 1) {
                out.midQueryIdx.push_back(q);
                out.midSlots.push_back(items[q].slotId);
                out.midObs.push_back(perQueryMidObs[q]);
            } else if (perQueryKind[q] == 2) {
                out.exitQueryIdx.push_back(q);
                out.exitSlots.push_back(items[q].slotId);
                out.exitObs.push_back(perQueryExitObs[q]);
            }
        }
    }

    // Persistent-WMT helper: check if a direct child of root (in any simulated world)
    // matches the newly observed real combat state strictly by public observable hash +
    // exact legal action list. Returns matched old node_id (or -1 if no match).
    // If matched, returns the list of surviving old node indices in the subtree!
    std::vector<std::int32_t> matchSubtreeAfterCommit(
        const VecStsEnv &env,
        int slotId,
        int committedRootActionSlot
    ) const {
        std::vector<std::int32_t> kept;
        if (slotId < 0 || slotId >= numEnvs_) return kept;
        const auto &sp = slots_[slotId];
        const auto &es = env.slot(slotId);
        if (!sp.active || sp.nodes.size() <= 1 || !es.inBattle || es.atExitAnchor || es.bc.outcome != Outcome::UNDECIDED) {
            return kept;
        }
        CombatBoardObs liveObs{};
        encodeCombatBoard(es.gc, es.bc, es.pendingMultiMask, liveObs);
        const std::uint64_t liveHash = computePublicBoardHash(liveObs);

        int matchRoot = -1;
        for (int ni = 1; ni < static_cast<int>(sp.nodes.size()); ++ni) {
            const auto &nd = sp.nodes[ni];
            if (nd.parentNode == 0 && nd.rootActionSlot == committedRootActionSlot &&
                nd.nodeType == kSearchNodeMidCombat && nd.publicHash == liveHash &&
                nd.nLegal == liveObs.n_legal) {
                bool sameLeg = true;
                for (int l = 0; l < nd.nLegal; ++l) {
                    if (nd.legalActionIds[l] != liveObs.legal_action_id[l]) {
                        sameLeg = false;
                        break;
                    }
                }
                if (sameLeg) {
                    matchRoot = ni;
                    break;
                }
            }
        }
        if (matchRoot < 0) return kept;

        // Collect all nodes in matchRoot's subtree (BFS order)
        kept.push_back(matchRoot);
        for (std::size_t head = 0; head < kept.size(); ++head) {
            const int cur = kept[head];
            for (int ni = 1; ni < static_cast<int>(sp.nodes.size()); ++ni) {
                if (sp.nodes[ni].parentNode == cur) {
                    kept.push_back(ni);
                }
            }
        }
        return kept;
    }

private:
    int numEnvs_ = 0;
    int maxNodes_ = 36;
    int maxWorlds_ = 6;
    int maxForcedChain_ = 8;
    std::vector<SearchPoolSlot> slots_;
};

} // namespace sts::v2
