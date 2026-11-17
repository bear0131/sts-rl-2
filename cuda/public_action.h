#pragma once
namespace mirror_semantics {
using namespace sts;using namespace sts::search;
struct StrongPublicHash {
    std::uint64_t value;
    StrongPublicHash(std::uint64_t initial): value(initial) {}
    operator std::uint64_t() const { return value; }
};
inline void hashCombine(StrongPublicHash &hash, std::uint64_t value) {
    hash.value = noslMix(hash.value ^ noslMix(value));
}


template <typename H, typename T>
inline void hashValue(H &hash, T value) {
    hashCombine(hash, static_cast<std::uint64_t>(value));
}


int cardRetentionExhaustSignature(const CardInstance &card) {
    // Keep the exact old hash input for ordinary printed cards. The spare bit
    // distinguishes an independent exhaust mutation without changing normal
    // search tie-breaking / determinization identities for existing weights.
    return (card.retain ? 1 : 0)
        | (card.exhaust != doesCardExhaust(card.id, card.upgraded) ? 2 : 0);
}

int persistentCardIdentity(const CardInstance &card) {
    return card.id == CardId::RITUAL_DAGGER || card.id == CardId::GENETIC_ALGORITHM
        ? card.uniqueId : -1;
}


enum class ActionCardCollection : int {
    HAND = 1,
    DRAW,
    DISCARD,
    EXHAUST,
};

int cardSelectionCollection(CardSelectTask task) {
    switch (task) {
        case CardSelectTask::ARMAMENTS:
        case CardSelectTask::DUAL_WIELD:
        case CardSelectTask::EXHAUST_ONE:
        case CardSelectTask::FORETHOUGHT:
        case CardSelectTask::NIGHTMARE:
        case CardSelectTask::RECYCLE:
        case CardSelectTask::SETUP:
        case CardSelectTask::WARCRY:
            return static_cast<int>(ActionCardCollection::HAND);
        case CardSelectTask::EXHUME:
            return static_cast<int>(ActionCardCollection::EXHAUST);
        case CardSelectTask::HEADBUTT:
        case CardSelectTask::HOLOGRAM:
        case CardSelectTask::LIQUID_MEMORIES_POTION:
        case CardSelectTask::MEDITATE:
            return static_cast<int>(ActionCardCollection::DISCARD);
        case CardSelectTask::SECRET_TECHNIQUE:
        case CardSelectTask::SECRET_WEAPON:
        case CardSelectTask::SEEK:
            return static_cast<int>(ActionCardCollection::DRAW);
        default:
            return 0;
    }
}

template <typename H>
void hashActionCard(H &hash, const CardInstance &card,
                    bool includeCost) {
    hashValue(hash, static_cast<int>(card.getId()));
    hashValue(hash, static_cast<int>(card.specialData));
    hashValue(hash, static_cast<int>(card.cost));
    hashValue(hash, static_cast<int>(card.costForTurn));
    hashValue(hash, card.upgraded ? 1 : 0);
    hashValue(hash, card.freeToPlayOnce ? 1 : 0);
    hashValue(hash, cardRetentionExhaustSignature(card));
    hashValue(hash, persistentCardIdentity(card));
    if (includeCost) {
        hashValue(hash, card.freeToPlayOnce ? 0 : card.costForTurn);
    }
    if (card.id == CardId::MIND_BLAST) {
        hashValue(hash, 0x4d696e64426c6173ULL);
        hashValue(hash, card.cachedBaseDamage);
    }
}

const CardInstance *actionCardAt(const BattleContext &bc, int collection,
                                 int index) {
    switch (static_cast<ActionCardCollection>(collection)) {
        case ActionCardCollection::HAND:
            return index >= 0 && index < bc.cards.cardsInHand
                ? &bc.cards.hand[index] : nullptr;
        case ActionCardCollection::DRAW:
            return index >= 0 && index < static_cast<int>(bc.cards.drawPile.size())
                ? &bc.cards.drawPile[index] : nullptr;
        case ActionCardCollection::DISCARD:
            return index >= 0 && index < static_cast<int>(bc.cards.discardPile.size())
                ? &bc.cards.discardPile[index] : nullptr;
        case ActionCardCollection::EXHAUST:
            return index >= 0 && index < static_cast<int>(bc.cards.exhaustPile.size())
                ? &bc.cards.exhaustPile[index] : nullptr;
        default:
            return nullptr;
    }
}

// Action ids use hand/pile indexes, but those indexes are not stable across
// NOSL samples when the corresponding collection is treated as a composition.
// This key lets a selected edge be remapped to the equivalent current index.
template <typename H = std::uint64_t>
__noinline__ std::uint64_t publicActionKey(const BattleContext &bc, const sts::search::Action &action) {
    H hash = 0xcbf29ce484222325ULL;
    hashValue(hash, static_cast<int>(action.getActionType()));
    if (action.getActionType() == kSelectNext) {
        hashValue(hash, action.getSourceIdx());
        return hash;
    }
    switch (action.getActionType()) {
        case ActionType::CARD: {
            hashValue(hash, action.getTargetIdx());
            const auto *card = actionCardAt(
                bc, static_cast<int>(ActionCardCollection::HAND),
                action.getSourceIdx());
            if (card != nullptr) {
                hashActionCard(hash, *card, true);
            } else {
                hashValue(hash, action.getSourceIdx());
            }
            break;
        }
        case ActionType::POTION:
            // Potion slots are observable and remain positional.
            hashValue(hash, action.getSourceIdx());
            hashValue(hash, action.getTargetIdx());
            if (action.getSourceIdx() >= 0 &&
                action.getSourceIdx() < bc.potionCapacity) {
                hashValue(hash, static_cast<int>(
                    bc.potions[action.getSourceIdx()]));
            }
            break;
        case ActionType::SINGLE_CARD_SELECT: {
            hashValue(hash, static_cast<int>(
                bc.cardSelectInfo.cardSelectTask));
            const int collection = cardSelectionCollection(
                bc.cardSelectInfo.cardSelectTask);
            const auto *card = actionCardAt(
                bc, collection, action.getSelectIdx());
            if (card != nullptr) {
                hashActionCard(
                    hash, *card,
                    collection == static_cast<int>(ActionCardCollection::HAND));
            } else if (bc.cardSelectInfo.cardSelectTask == CardSelectTask::CODEX ||
                       bc.cardSelectInfo.cardSelectTask == CardSelectTask::DISCOVERY) {
                const int index = action.getSelectIdx();
                if (index >= 0 && index < static_cast<int>(bc.cardSelectInfo.cards.size())) {
                    hashValue(hash, static_cast<int>(bc.cardSelectInfo.cards[index]));
                } else {
                    hashValue(hash, index);
                }
            } else {
                hashValue(hash, action.getSelectIdx());
            }
            break;
        }
        case ActionType::MULTI_CARD_SELECT: {
            hashValue(hash, static_cast<int>(
                bc.cardSelectInfo.cardSelectTask));
            std::array<std::uint64_t, CardManager::MAX_HAND_SIZE> selected{};
            std::size_t selectedCount = 0;
            for (const int index : action.getSelectedIdxs()) {
                const auto *card = actionCardAt(
                    bc, static_cast<int>(ActionCardCollection::HAND), index);
                if (card == nullptr) {
                    device_state::require(false);
                }
                // A set of card names/current costs is not a set of complete
                // instances (upgrades, free-once, exhaust, etc. can differ).
                // Reuse the single-card identity, retaining multiplicity.
                H cardKey = 0xcbf29ce484222325ULL;
                hashActionCard(cardKey, *card, true);
                selected[selectedCount++] = cardKey;
            }
            std::sort(selected.begin(), selected.begin() + selectedCount);
            hashValue(hash, selectedCount);
            for (std::size_t i = 0; i < selectedCount; ++i) {
                hashValue(hash, selected[i]);
            }
            break;
        }
        case ActionType::END_TURN:
        default:
            break;
    }
    return hash;
}

}
