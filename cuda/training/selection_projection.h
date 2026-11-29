#pragma once
#include "sim/search/CombatChoices.h"
#include "projected_buttons.h"
#include "split_targets.cuh"

namespace sts::train {
constexpr int firstPick = search::kJointPick - search::kJointEnd;
constexpr int firstMulti = search::kJointMulti - search::kJointEnd;
constexpr int pickSlots = firstMulti - firstPick;

// While the student owns a page, its battle and public slot -> native handle
// mapping are immutable. Both the button mask and observation use this order.
struct SelectionCards {
    const BattleContext &battle;
    const deck_input::ProjectedButtons &page;
    int size() const { return page.selection.count; }
    search::CombatChoice operator[](int slot) const {
        const int index = search::Action(page.by_id[firstPick + slot]).getSelectIdx();
        if (battle.cardSelectInfo.cardSelectTask == CardSelectTask::CODEX && index == 3)
            return {index, CardId::INVALID, 0, 0, true};
        const auto card = search::combatChoiceCard(battle, page.selection.zone, index);
        return {index, card.getId(), card.getUpgradeCount(), card.freeToPlayOnce ? 0 : card.costForTurn, false};
    }
};

inline int selectionExtent(const BattleContext &b, unsigned char &zone) {
    using Task = CardSelectTask;
    switch (b.cardSelectInfo.cardSelectTask) {
    case Task::SECRET_TECHNIQUE: case Task::SECRET_WEAPON:
        zone = 2; return b.cards.drawPile.size();
    case Task::HEADBUTT: case Task::LIQUID_MEMORIES_POTION:
        zone = 3; return b.cards.discardPile.size();
    case Task::EXHUME: zone = 4; return b.cards.exhaustPile.size();
    case Task::DISCOVERY: zone = 5; return 3;
    case Task::CODEX: zone = 5; return 4;
    case Task::ARMAMENTS: case Task::DUAL_WIELD: case Task::EXHAUST_ONE:
    case Task::FORETHOUGHT: case Task::WARCRY: case Task::EXHAUST_MANY: case Task::GAMBLE:
        zone = 1; return b.cards.cardsInHand;
    default: device_state::require(false); return 0;
    }
}

inline bool earlierDrawChoice(const CardInstance &a, const CardInstance &b) {
    if (a.getId() != b.getId()) return a.getId() < b.getId();
    if (a.getUpgradeCount() != b.getUpgradeCount()) return a.getUpgradeCount() < b.getUpgradeCount();
    return (a.freeToPlayOnce ? 0 : a.costForTurn) < (b.freeToPlayOnce ? 0 : b.costForTurn);
}

// Stream legal handles into their final slots. Oversize piles restart in
// equivalence mode only when there are >96 legal choices. Equal cards have
// the same public sort key, so compacting before the stable sort keeps the
// same first native handle as the public observation contract.
inline void singlePickHandles(const BattleContext &b, int extent, deck_input::ProjectedButtons &out) {
    using namespace search;
    using search::Action;
    int n = 0;
    bool compact = false;
    for (int i = 0; i < extent; ++i) {
        const Action action(ActionType::SINGLE_CARD_SELECT, i);
        if (!action.isValidAction(b)) continue;
        if (compact) {
            const auto card = combatChoiceCard(b, out.selection.zone, i);
            bool duplicate = false;
            for (int j = 0; j < n && !duplicate; ++j) {
                const int other = Action(out.by_id[firstPick + j]).getSelectIdx();
                duplicate = Action::equivalentCards(card, combatChoiceCard(b, out.selection.zone, other));
            }
            if (duplicate) continue;
        }
        if (n == pickSlots) {
            device_state::require(!compact);
            compact = true;
            n = 0;
            i = -1;
            continue;
        }
        out.by_id[firstPick + n++] = action.bits;
    }
    if (out.selection.zone == 2) {
        for (int j = 1; j < n; ++j) {
            const unsigned bits = out.by_id[firstPick + j];
            const auto &card = b.cards.drawPile[Action(bits).getSelectIdx()];
            int pos = j;
            while (pos > 0) {
                const unsigned prev = out.by_id[firstPick + pos - 1];
                if (!earlierDrawChoice(card, b.cards.drawPile[Action(prev).getSelectIdx()])) break;
                out.by_id[firstPick + pos] = prev;
                --pos;
            }
            out.by_id[firstPick + pos] = bits;
        }
    }
    out.selection.count = n;
    out.count = n;
    for (int i = 0; i < n; ++i) out.mask.add(firstPick + i);
}

inline void projectSelection(const BattleContext &b, int prefix, deck_input::ProjectedButtons &out) {
    using namespace search;
    using search::Action;
    device_state::require(b.inputState == InputState::CARD_SELECT && split_target::pending(prefix) < 0);
    const int selected = prefix & split_target::hand_mask;
    const int extent = selectionExtent(b, out.selection.zone);
    out.mask = {};
    if (b.cardSelectInfo.isMultiSelection()) {
        device_state::require(out.selection.zone == 1 && unsigned(extent) <= 10 && selected < (1 << extent));
        const auto task = b.cardSelectInfo.cardSelectTask;
        device_state::require(task == CardSelectTask::EXHAUST_MANY || task == CardSelectTask::GAMBLE ||
                              task == CardSelectTask::FORETHOUGHT);
        int taken = 0, last = -1;
        for (int i = 0; i < extent; ++i) {
            out.by_id[firstPick + i] = Action(ActionType::SINGLE_CARD_SELECT, i).bits;
            if (selected & (1 << i)) { ++taken; last = i; }
        }
        out.selection.count = extent;
        out.count = 0;
        const int limit = task == CardSelectTask::EXHAUST_MANY ? b.cardSelectInfo.pickCount : extent;
        if (taken < limit) {
            for (int i = last + 1; i < extent; ++i) {
                out.by_id[firstMulti + i] = Action(kSelectNext, i).bits;
                out.mask.add(firstMulti + i);
                ++out.count;
            }
        }
        if (taken <= limit) {
            out.by_id[firstMulti + 10] = Action(kSelectStop).bits;
            out.mask.add(firstMulti + 10);
            ++out.count;
        }
    } else {
        device_state::require(selected == 0);
        singlePickHandles(b, extent, out);
    }
    device_state::require(out.count > 0);
}
} // namespace sts::train
