#pragma once
#include "mapped_trajectory.h"
#include "training/teacher_frame.h"
#include "training/upper_room.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <type_traits>
#include <vector>

namespace sts::train {
struct Observation {
#define STS_FIELD(name, type, n, m) type name[(n) * ((m) ? (m) : 1)];
#include "rollout_fields.inc"
#undef STS_FIELD
};
struct TrainingTarget {
    long long actions;
    float behavior[198], values, rewards, logp;
    bool starts;
    unsigned char ending;
    std::int16_t endAct, endFloor;
};
class RolloutFile {
    std::filesystem::path target, staging;
    MappedTrajectory observations{sizeof(Observation)}, targets{sizeof(TrainingTarget)};
    std::vector<UpperRow> bases;
    std::vector<int> column;
    std::vector<unsigned char> written, targetsWritten;
    int count, steps;
    std::size_t size(int t, int owner) const {
        if (t < 0 || t > steps || owner < 0 || owner >= count)
            throw std::out_of_range("native trajectory coordinate");
        return std::size_t(t) * count + column[owner];
    }
    void put(int t, int owner, const Observation &row) {
        const auto offset = size(t, owner);
        if (written[offset])
            throw std::runtime_error("duplicate native observation");
        observations.put(offset, row);
        written[offset] = 1;
    }
    template <class T, std::size_t H, std::size_t W>
    static void copyGrid(const T (&grid)[H][W], T (&flat)[H * W]) {
        for (std::size_t j = 0; j < H; ++j)
            std::copy_n(grid[j], W, flat + j * W);
    }
    static Observation upper(const UpperRow &base) {
        Observation row{};
        row.phase[0] = base.phase;
        row.arg_step[0] = base.arg;
        row.character[0] = base.character;
        row.next_boss[0] = base.boss;
        row.event_id[0] = base.event;
        row.select_zone[0] = base.zone;
        row.select_context[0] = base.context;
        row.gold[0] = base.gold;
        std::copy_n(base.keys, 3, row.run_keys);
        std::copy_n(base.hp, 3, row.run_hp);
        std::copy_n(base.deck, 96, row.deck_ids);
        std::copy_n(base.upgrades, 96, row.deck_upgrades);
        std::copy_n(base.misc, 96, row.outer_deck_misc);
        std::copy_n(base.relic, 208, row.relics);
        std::copy_n(base.counters, 208, row.relic_counters);
        std::copy_n(base.potion, 5, row.potions);
        std::copy_n(base.mapRoom, 105, row.map_full_rooms);
        copyGrid(base.map, row.map_full_features);
        std::copy_n(base.preview, 3, row.map_node_rooms);
        std::copy_n(base.previewX, 3, row.map_node_x);
        std::copy_n(base.offer, 5, row.offer_card_ids);
        std::copy_n(base.offerUp, 5, row.offer_card_upgrades);
        std::copy_n(base.offeredRelic, 3, row.reward_relic_ids);
        std::copy_n(base.offeredPotion, 5, row.reward_potion_ids);
        std::copy_n(base.offeredGold, 2, row.reward_gold);
        std::copy_n(base.offeredKey, 2, row.reward_keys);
        std::copy_n(base.bossRelic, 3, row.boss_relic_ids);
        std::copy_n(base.select, 96, row.select_card_ids);
        std::copy_n(base.selectUp, 96, row.select_card_upgrades);
        std::copy_n(base.selectCost, 96, row.select_card_costs);
        std::copy_n(base.selected, 3, row.selected_card_ids);
        std::copy_n(base.selectedUp, 3, row.selected_card_upgrades);
        std::copy_n(base.shopCard, 7, row.shop_card_ids);
        std::copy_n(base.shopUp, 7, row.shop_card_upgrades);
        std::copy_n(base.cardPrice, 7, row.shop_card_prices);
        std::copy_n(base.shopRelic, 3, row.shop_relic_ids);
        std::copy_n(base.relicPrice, 3, row.shop_relic_prices);
        std::copy_n(base.shopPotion, 3, row.shop_potion_ids);
        std::copy_n(base.potionPrice, 3, row.shop_potion_prices);
        std::copy_n(base.bonus, 4, row.neow_bonus_ids);
        std::copy_n(base.drawback, 4, row.neow_drawback_ids);
        copyGrid(base.neowFeatures, row.neow_features);
        std::copy_n(base.option, 10, row.event_option_ids);
        copyGrid(base.optionFeatures, row.event_option_features);
        std::copy_n(base.kind, 10, row.event_choice_kinds);
        std::copy_n(base.eventCard, 10, row.event_choice_card_ids);
        std::copy_n(base.eventUp, 10, row.event_choice_card_upgrades);
        std::copy_n(base.eventRelic, 10, row.event_choice_relic_ids);
        std::copy_n(base.eventPotion, 10, row.event_choice_potion_ids);
        copyGrid(base.detail, row.event_choice_features);
        std::copy_n(base.legal, 198, row.combat_legal);
        row.ascension[0] = base.run[0];
        row.act[0] = base.run[1];
        row.floor[0] = base.run[2];
        row.upper_public_context[0] = row.deck_latent_context[0] = 1;
        row.pick_remaining[0] = base.menu[0];
        row.can_pick_zero[0] = base.menu[1];
        row.can_pick_any[0] = base.menu[2];
        row.shop_remove_cost[0] = base.menu[3];
        std::copy_n(base.menu + 4, 7, row.reward_stage);
        for (int j = 0; j < 96; ++j)
            if (base.select[j])
                row.select_native_indices[j] = j + 1;
        for (int j = 0; j < 10; ++j)
            if (base.option[j])
                row.event_option_event_ids[j] = base.event;
        return row;
    }
    static std::fstream open(const std::filesystem::path &path) {
        std::fstream stream(path, std::ios::binary | std::ios::in | std::ios::out | std::ios::trunc);
        stream.exceptions(std::ios::failbit | std::ios::badbit);
        return stream;
    }

  public:
    std::filesystem::path nextBoundary() const { return staging / "next-state.stsbat"; }
    RolloutFile(const std::filesystem::path &path, const std::vector<int> &slots, int horizon, int rank,
                int round, const std::string &digest)
        : target(path), staging(path.string() + ".partial"), bases(slots.size()), column(slots.size()),
          written(slots.size() * (std::size_t(horizon) + 1)),
          targetsWritten(slots.size() * std::size_t(horizon)), count(int(slots.size())), steps(horizon) {
        auto order = slots;
        std::sort(order.begin(), order.end());
        if (order.empty() || order.front() < 0 || std::adjacent_find(order.begin(), order.end()) != order.end())
            throw std::invalid_argument("empty or duplicate trajectory slots");
        for (int i = 0; i < count; ++i)
            column[i] = int(std::lower_bound(order.begin(), order.end(), slots[i]) - order.begin());
        if (std::filesystem::exists(target) || !std::filesystem::create_directory(staging))
            throw std::runtime_error("trajectory destination or partial directory already exists");
        observations.create(staging / "observations.bin", written.size());
        targets.create(staging / "targets.bin", targetsWritten.size());
        auto schema = open(staging / "schema.json");
        schema << "{\"format\":\"sts-native-rollout-v1\",\"checkpoint_sha256\":\"" << digest
               << "\",\"horizon\":" << steps << ",\"rank\":" << rank << ",\"weight_round\":" << round
               << ",\"slots\":[";
        for (int i = 0; i < count; ++i)
            schema << (i ? "," : "") << order[i];
        schema << "],\"observation_bytes\":" << sizeof(Observation)
               << ",\"target_bytes\":" << sizeof(TrainingTarget) << ",\"observations\":{";
        bool first = true;
        auto field = [&](const char *name, const char *type, std::size_t offset, int n, int m) {
            schema << (first ? "" : ",") << "\"" << name << "\":[\"" << type << "\"," << offset << ",[" << n;
            if (m)
                schema << "," << m;
            schema << "]]";
            first = false;
        };
#define STS_FIELD(name, type, n, m)                                                                            \
    field(#name,                                                                                               \
          std::is_same_v<type, float>  ? "<f4"                                                                 \
          : std::is_same_v<type, bool> ? "|b1"                                                                 \
                                       : "<i8",                                                                \
          offsetof(Observation, name), n, m);
#include "rollout_fields.inc"
#undef STS_FIELD
        schema << "},\"targets\":{";
        first = true;
        auto scalar = [&](const char *name, const char *type, std::size_t offset) {
            schema << (first ? "" : ",") << "\"" << name << "\":[\"" << type << "\"," << offset << ",[]]";
            first = false;
        };
        scalar("actions", "<i8", offsetof(TrainingTarget, actions));
        field("behavior", "<f4", offsetof(TrainingTarget, behavior), 198, 0);
        scalar("values", "<f4", offsetof(TrainingTarget, values));
        scalar("logp", "<f4", offsetof(TrainingTarget, logp));
        scalar("rewards", "<f4", offsetof(TrainingTarget, rewards));
        scalar("starts", "|b1", offsetof(TrainingTarget, starts));
        scalar("ending", "|u1", offsetof(TrainingTarget, ending));
        scalar("end_act", "<i2", offsetof(TrainingTarget, endAct));
        scalar("end_floor", "<i2", offsetof(TrainingTarget, endFloor));
        schema << "}}";
        schema.close();
    }
    void setBase(const UpperRow &r) { bases.at(r.owner) = r; }
    void room(const UpperRow &r, int t) { put(t, r.owner, upper(r)); }
    void combat(const TeacherRow &r) {
        if (r.owner < 0 || r.cut >= 0)
            return;
        auto row = upper(bases.at(r.owner));
        if (row.phase[0] != 1)
            throw std::runtime_error("combat row refers to a noncombat room");
        const auto &res = r.resources;
        auto &hp = row.player_scalars;
        hp[0] = res.hp;
        hp[1] = res.maxHp;
        hp[2] = r.player[0];
        hp[3] = r.player[1];
        hp[4] = r.player[2];
        hp[5] = r.hpFraction;
        row.run_hp[0] = hp[0];
        row.run_hp[1] = hp[1];
        row.run_hp[2] = hp[5];
        row.gold[0] = res.gold;
        std::copy_n(res.potions, 5, row.potions);
        for (int j = 0; j < 208; ++j)
            if (row.relics[j])
                row.relic_counters[j] = res.counters[j];
        for (int j = 0; j < 96; ++j)
            if (row.deck_ids[j])
                row.outer_deck_misc[j] = res.misc[j] / 100.f;
        std::copy_n(r.player + 3, 110, row.player_buffs);
        std::copy_n(r.player + 113, 24, row.combat_counters);
        const float *flags = r.player + 137;
        row.post_enemy_turn_boundary[0] = flags[0];
        row.combat_is_boss[0] = flags[1];
        row.pick_remaining[0] = flags[2];
        row.can_pick_zero[0] = flags[3];
        row.can_pick_any[0] = flags[4];
        row.arg_step[0] = r.category[0];
        row.select_context[0] = r.category[1];
        row.select_zone[0] = r.category[2];
        const int pending = (r.prefix >> 10) & 15;
        row.pending_card_slot[0] = pending <= 10 ? pending : 0;
        row.pending_potion_slot[0] = r.potionSlot;
        std::copy_n(r.handId, 10, row.hand_ids);
        std::copy_n(r.handUp, 10, row.hand_upgrades);
        for (int j = 0; j < 10; ++j) {
            row.hand_costs[j] = r.handFeatures[j][0];
            row.hand_damage[j] = r.handFeatures[j][1];
            row.hand_block[j] = r.handFeatures[j][2];
            row.select_hand_mask[j] = r.handFeatures[j][3];
        }
        std::copy_n(r.pickId, 96, row.select_card_ids);
        std::copy_n(r.pickHandle, 96, row.select_native_indices);
        std::copy_n(r.pickUp, 96, row.select_card_upgrades);
        std::copy_n(r.pickCost, 96, row.select_card_costs);
        std::copy_n(r.enemyId, 5, row.monster_id);
        std::copy_n(r.enemyMove, 5, row.monster_move);
        std::copy_n(r.intent, 5, row.monster_intent_cat);
        for (int j = 0; j < 5; ++j) {
            std::copy_n(r.enemy[j], 6, row.monster_scalars + 6 * j);
            std::copy_n(r.enemy[j] + 6, 50, row.monster_buffs + 50 * j);
        }
        float *piles[] = {row.draw_counts, row.discard_counts, row.exhaust_counts};
        for (int i = 0; i < r.nPile; ++i) {
            const int z = r.pileZone[i], id = r.pileId[i];
            if (unsigned(z) >= 3 || unsigned(id) >= 371)
                throw std::runtime_error("invalid public pile");
            piles[z][id] = r.pileFields[i][0];
            row.pile_upgraded_counts[z * 371 + id] = r.pileFields[i][1];
            row.pile_upgrade_sums[z * 371 + id] = r.pileFields[i][2];
        }
        for (int i = 0; i < r.nLegal; ++i) {
            int a = r.ids[i];
            row.combat_legal[a] = true;
            row.search_mean[a] = r.search[i][0];
            row.search_seen[a] = r.search[i][1] != 0;
        }
        if (r.anchor)
            row.combat_exit_anchor[r.anchor - 1] = 1;
        put(r.step, r.owner, row);
    }
    void outcome(int step, int owner, const TrainingTarget &row) {
        const auto index = size(step, owner);
        if (step == steps || targetsWritten.at(index))
            throw std::runtime_error("duplicate or late native target");
        targets.put(index, row);
        targetsWritten[index] = 1;
    }
    void finish(const std::vector<unsigned char> &tailStarts, double seconds, long long actions,
                long long moves, int roots, long long leaves, long long branchActions, long long branchMoves,
                int pages, long long studentDecisions, long long cutoffs) {
        if (std::find(written.begin(), written.end(), 0) != written.end())
            throw std::runtime_error("missing native observation");
        if (std::find(targetsWritten.begin(), targetsWritten.end(), 0) != targetsWritten.end())
            throw std::runtime_error("missing native decision target");
        if (!std::filesystem::is_regular_file(nextBoundary()) ||
            std::filesystem::file_size(nextBoundary()) == 0)
            throw std::runtime_error("missing next game boundary");
        const auto flushStarted = std::chrono::steady_clock::now();
        auto last = open(staging / "tail-starts.bin");
        std::vector<unsigned char> sorted(count);
        for (int i = 0; i < count; ++i)
            sorted[column[i]] = tailStarts.at(i);
        last.write(reinterpret_cast<const char *>(sorted.data()), sorted.size());
        last.close();
        targets.finish();
        observations.finish();
        seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - flushStarted).count();
        auto stats = open(staging / "collection.json");
        stats << "{\"rollout_sec\":" << seconds << ",\"real_actions\":" << actions
              << ",\"transitions\":" << moves << ",\"search_roots\":" << roots
              << ",\"search_leaves\":" << leaves << ",\"search_game_actions\":" << branchActions
              << ",\"search_decisions\":" << studentDecisions << ",\"search_cutoff\":" << cutoffs
              << ",\"search_transitions\":" << branchMoves << ",\"battle_pages\":" << pages
              << ",\"optimizer_updates\":0}";
        stats.close();
        std::filesystem::rename(staging, target);
    }
};
} // namespace sts::train
