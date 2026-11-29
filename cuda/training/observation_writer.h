#pragma once
#include "training/teacher_frame.h"
#include "training/upper_room.h"

namespace sts::train {
struct Observation {
#define STS_FIELD(name, type, n, m) type name[(n) * ((m) ? (m) : 1)];
#include "../../src/rollout_fields.inc"
#undef STS_FIELD
};

// One CUDA block writes a public observation directly into its final slot.
// Host readers use a single lane when checking the same data contract.
struct ObservationWriter {
    int lane, stride;
    template <class From, class To> void copy(const From *source, int count, To *destination) const {
        for (int i = lane; i < count; i += stride) destination[i] = source[i];
    }
    template <class T, unsigned long long H, unsigned long long W>
    void copyGrid(const T (&grid)[H][W], T (&flat)[H * W]) const {
        for (int i = lane; i < int(H * W); i += stride) flat[i] = grid[i / W][i % W];
    }
    void upper(Observation &row, const UpperRow &base) const {
        if (!lane) {
            row.phase[0] = base.phase;
            row.arg_step[0] = base.arg;
            row.character[0] = base.character;
            row.next_boss[0] = base.boss;
            row.event_id[0] = base.event;
            row.select_zone[0] = base.zone;
            row.select_context[0] = base.context;
            row.gold[0] = base.gold;
        }
        copy(base.keys, 3, row.run_keys);
        copy(base.hp, 3, row.run_hp);
        copy(base.deck, 96, row.deck_ids);
        copy(base.upgrades, 96, row.deck_upgrades);
        copy(base.misc, 96, row.outer_deck_misc);
        copy(base.relic, 208, row.relics);
        copy(base.counters, 208, row.relic_counters);
        copy(base.potion, 5, row.potions);
        copy(base.mapRoom, 105, row.map_full_rooms);
        copyGrid(base.map, row.map_full_features);
        copy(base.preview, 3, row.map_node_rooms);
        copy(base.previewX, 3, row.map_node_x);
        copy(base.offer, 5, row.offer_card_ids);
        copy(base.offerUp, 5, row.offer_card_upgrades);
        copy(base.offeredRelic, 3, row.reward_relic_ids);
        copy(base.offeredPotion, 5, row.reward_potion_ids);
        copy(base.offeredGold, 2, row.reward_gold);
        copy(base.offeredKey, 2, row.reward_keys);
        copy(base.bossRelic, 3, row.boss_relic_ids);
        copy(base.select, 96, row.select_card_ids);
        copy(base.selectUp, 96, row.select_card_upgrades);
        copy(base.selectCost, 96, row.select_card_costs);
        copy(base.selected, 3, row.selected_card_ids);
        copy(base.selectedUp, 3, row.selected_card_upgrades);
        copy(base.shopCard, 7, row.shop_card_ids);
        copy(base.shopUp, 7, row.shop_card_upgrades);
        copy(base.cardPrice, 7, row.shop_card_prices);
        copy(base.shopRelic, 3, row.shop_relic_ids);
        copy(base.relicPrice, 3, row.shop_relic_prices);
        copy(base.shopPotion, 3, row.shop_potion_ids);
        copy(base.potionPrice, 3, row.shop_potion_prices);
        copy(base.bonus, 4, row.neow_bonus_ids);
        copy(base.drawback, 4, row.neow_drawback_ids);
        copyGrid(base.neowFeatures, row.neow_features);
        copy(base.option, 10, row.event_option_ids);
        copyGrid(base.optionFeatures, row.event_option_features);
        copy(base.kind, 10, row.event_choice_kinds);
        copy(base.eventCard, 10, row.event_choice_card_ids);
        copy(base.eventUp, 10, row.event_choice_card_upgrades);
        copy(base.eventRelic, 10, row.event_choice_relic_ids);
        copy(base.eventPotion, 10, row.event_choice_potion_ids);
        copyGrid(base.detail, row.event_choice_features);
        copy(base.legal, 198, row.combat_legal);
        if (!lane) {
            row.ascension[0] = base.run[0];
            row.act[0] = base.run[1];
            row.floor[0] = base.run[2];
            row.upper_public_context[0] = row.deck_latent_context[0] = 1;
            row.pick_remaining[0] = base.menu[0];
            row.can_pick_zero[0] = base.menu[1];
            row.can_pick_any[0] = base.menu[2];
            row.shop_remove_cost[0] = base.menu[3];
        }
        copy(base.menu + 4, 7, row.reward_stage);
        for (int j = lane; j < 96; j += stride)
            if (base.select[j])
                row.select_native_indices[j] = j + 1;
        for (int j = lane; j < 10; j += stride)
            if (base.option[j])
                row.event_option_event_ids[j] = base.event;
    }
    bool combat(Observation &row, const TeacherRow &r) const {
        const auto &res = r.resources;
        auto &hp = row.player_scalars;
        if (!lane) {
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
        }
        copy(res.potions, 5, row.potions);
        for (int j = lane; j < 208; j += stride)
            if (row.relics[j])
                row.relic_counters[j] = res.counters[j];
        for (int j = lane; j < 96; j += stride)
            if (row.deck_ids[j])
                row.outer_deck_misc[j] = res.misc[j] / 100.f;
        copy(r.player + 3, 110, row.player_buffs);
        copy(r.player + 113, 24, row.combat_counters);
        const float *flags = r.player + 137;
        if (!lane) {
            row.post_enemy_turn_boundary[0] = flags[0];
            row.combat_is_boss[0] = flags[1];
            row.pick_remaining[0] = flags[2];
            row.can_pick_zero[0] = flags[3];
            row.can_pick_any[0] = flags[4];
            row.arg_step[0] = r.category[0];
            row.select_context[0] = r.category[1];
            row.select_zone[0] = r.category[2];
        }
        const int pending = (r.prefix >> 10) & 15;
        if (!lane) {
            row.pending_card_slot[0] = pending <= 10 ? pending : 0;
            row.pending_potion_slot[0] = r.potionSlot;
        }
        copy(r.handId, 10, row.hand_ids);
        copy(r.handUp, 10, row.hand_upgrades);
        for (int j = lane; j < 10; j += stride) {
            row.hand_costs[j] = r.handFeatures[j][0];
            row.hand_damage[j] = r.handFeatures[j][1];
            row.hand_block[j] = r.handFeatures[j][2];
            row.select_hand_mask[j] = r.handFeatures[j][3];
        }
        copy(r.pickId, 96, row.select_card_ids);
        copy(r.pickHandle, 96, row.select_native_indices);
        copy(r.pickUp, 96, row.select_card_upgrades);
        copy(r.pickCost, 96, row.select_card_costs);
        copy(r.enemyId, 5, row.monster_id);
        copy(r.enemyMove, 5, row.monster_move);
        copy(r.intent, 5, row.monster_intent_cat);
        for (int j = 0; j < 5; ++j) {
            copy(r.enemy[j], 6, row.monster_scalars + 6 * j);
            copy(r.enemy[j] + 6, 50, row.monster_buffs + 50 * j);
        }
        float *piles[] = {row.draw_counts, row.discard_counts, row.exhaust_counts};
        for (int i = lane; i < r.nPile; i += stride) {
            const int z = r.pileZone[i], id = r.pileId[i];
            if (unsigned(z) >= 3 || unsigned(id) >= 371)
                return false;
            piles[z][id] = r.pileFields[i][0];
            row.pile_upgraded_counts[z * 371 + id] = r.pileFields[i][1];
            row.pile_upgrade_sums[z * 371 + id] = r.pileFields[i][2];
        }
        for (int i = lane; i < r.nLegal; i += stride) {
            const int a = r.ids[i];
            if (unsigned(a) >= 198) return false;
            row.combat_legal[a] = true;
            row.search_mean[a] = r.search[i][0];
            row.search_seen[a] = r.search[i][1] != 0;
        }
        if (!lane && r.anchor)
            row.combat_exit_anchor[r.anchor - 1] = 1;
        return true;
    }
};
struct DeviceTrajectory {
    Observation *observations;
    UpperRow *bases;
    int *seen, *arrivals;
    const int *column;
    int owners, steps;
};
} // namespace sts::train
