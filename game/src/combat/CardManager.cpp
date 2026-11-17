//
// Created by gamerpuppy on 7/24/2021.
//

#include <algorithm>
#include "combat/CardManager.h"
#include "combat/BattleContext.h"

#include "game/GameContext.h"
#include "game/Card.h"


using namespace sts;

namespace {
    CardInstance resetMovedCardTurnCost(CardInstance card) {
        // Soul.update clears powers on arrival in draw/discard. Java's
        // resetAttributes restores the current base cost, not printed cost,
        // and does not clear freeToPlayOnce, retain or MindBlast.baseDamage.
        card.costForTurn = card.cost;
        return card;
    }

    // AbstractCard.modifyCostForCombat(-9), not a turn-only setCostForTurn.
    void reduceSkillCostForCorruption(CardInstance &c) {
        if (c.getType() != CardType::SKILL) return;
        if (c.costForTurn > 0) {
            c.costForTurn = static_cast<std::int8_t>(std::max(0, c.costForTurn - 9));
            c.cost = c.costForTurn;
        } else if (c.cost >= 0) {
            c.cost = static_cast<std::int8_t>(std::max(0, c.cost - 9));
            c.costForTurn = 0;
        }
    }
}

void CardManager::init(const sts::GameContext &gc, BattleContext &bc) {
    knownDrawTop = 0;
    drawEvents = 0;

//    masterDeckSize = gc.deck.size();
    nextUniqueCardId = gc.deck.size();
    handPainCount = false;
    handNormalityCount = false;
    strikeCount = 0;

    fixed_list<int, Deck::MAX_SIZE> idxs(gc.deck.size());
    for (int i = 0; i < idxs.size(); ++i) {
        idxs[i] = i;
    }
    java::Collections::shuffle(idxs.begin(), idxs.end(), java::Random(bc.shuffleRng.randomLong()));

    drawPile.resize(gc.deck.size());
    discardPile.clear();
    exhaustPile.clear();

    int normalCount = 0;
    bool isInnateMemo[Deck::MAX_SIZE];

    for (int i = 0; i < gc.deck.size(); ++i) {
        const int deckIdx = idxs[i];
        const auto &deckCard = gc.deck.cards[deckIdx];
//        if (deckCard.isStrikeCard()) { ++strikeCount; } do at createDeckCardInstanceInDrawPile

        bool isBottled = std::find(gc.deck.bottleIdxs.begin(), gc.deck.bottleIdxs.end(), deckIdx) != gc.deck.bottleIdxs.end();
        isInnateMemo[i] = deckCard.isInnate() || isBottled;

        if (!isInnateMemo[i]) {
            ++normalCount;
        }
    }

    int normalIdx = 0;
    int innateIdx = normalCount;

    for (int i = 0; i < gc.deck.size(); ++i) {
        const int deckIdx = idxs[i];
        const auto &deckCard = gc.deck.cards[deckIdx];

        if (isInnateMemo[i]) {
            createDeckCardInstanceInDrawPile(deckCard, deckIdx, innateIdx);
            ++innateIdx;
        } else {
            createDeckCardInstanceInDrawPile(deckCard, deckIdx, normalIdx);
            ++normalIdx;
        }
    }

    int innateCount =  innateIdx - normalCount;
    if (innateCount  > bc.player.cardDrawPerTurn) {
        bc.addToBot( Actions::DrawCards(innateCount-bc.player.cardDrawPerTurn) );
    }
}

void CardManager::createDeckCardInstanceInDrawPile(const Card &card, int deckIdx, int drawIdx) {
    auto &c = drawPile[drawIdx];
    c = CardInstance(card);
    c.setUniqueId(deckIdx);
#ifdef sts_asserts
    if (card.getId() == CardId::INVALID) {
        std::cerr << *g_debug_bc << '\n';
        std::cerr << "attempted to create invalid deck instance in draw pile" << std::endl;
        assert(false);
    }
#endif
    notifyAddCardToCombat(c);
    notifyAddToDrawPile(c);
}

void CardManager::createTempCardInDrawPile(int idx, CardInstance c) {
#ifdef sts_asserts
    if (c.getId() == CardId::INVALID) {
        std::cerr << *g_debug_bc << '\n';
        std::cerr << "attempted to create invalid card in draw pile" << std::endl;
        assert(false);
    }
#endif

    c.uniqueId = static_cast<std::int16_t>(nextUniqueCardId++);
    c = resetMovedCardTurnCost(c);
    notifyAddCardToCombat(c);
    notifyAddToDrawPile(c);
    drawPile.insert(drawPile.begin()+idx, c);
    knownDrawTop = 0; // random insertion position is not public
}

void CardManager::createTempCardInDiscard(CardInstance c) {
    c.uniqueId = static_cast<std::int16_t>(nextUniqueCardId++);
    c = resetMovedCardTurnCost(c);
#ifdef sts_asserts
    if (c.getId() == CardId::INVALID) {
        std::cerr << *g_debug_bc << '\n';
        std::cerr << "attempted to create invalid card in discard" << std::endl;
        assert(false);
    }
#endif
    notifyAddCardToCombat(c);
    notifyAddToDiscardPile(c);
    discardPile.push_back(c);
}

void CardManager::createTempCardInHand(BattleContext &bc, CardInstance c) {
    c.uniqueId = static_cast<std::int16_t>(nextUniqueCardId++);
#ifdef sts_asserts
    if (c.getId() == CardId::INVALID) {
        std::cerr << *g_debug_bc << '\n';
        std::cerr << "attempted to create invalid card in hand" << std::endl;
        assert(false);
    }
#endif
    notifyAddCardToCombat(c);
    bc.moveGeneratedCardToHand(c);
}

// **************** START Remove Methods ****************

void CardManager::removeFromDrawPileAtIdx(int idx) {
    if (idx >= int(drawPile.size()) - knownDrawTop) knownDrawTop = std::max(0, knownDrawTop - 1);
    notifyRemoveFromDrawPile(drawPile[idx]);
    drawPile.erase(drawPile.begin()+idx);
}

CardInstance CardManager::popFromDrawPile() {
    knownDrawTop = std::max(0, knownDrawTop - 1);
    ++drawEvents;
    auto c = drawPile.back();
    notifyRemoveFromDrawPile(c);
    drawPile.pop_back();
    return c;
}

void CardManager::removeFromHandAtIdx(int idx) {
    notifyRemoveFromHand(hand[idx]);
    eraseAtIdxInHand(idx);
}

void CardManager::removeFromHandById(std::uint16_t uniqueId) {
    for (int i = 0; i < cardsInHand; ++i) {
        if (hand[i].getUniqueId() == uniqueId) {
            notifyRemoveFromHand(hand[i]);
            eraseAtIdxInHand(i);
        }
    }
}

void CardManager::removeFromDiscard(int idx) {
    notifyRemoveFromDiscardPile(*(discardPile.begin()+idx));
    discardPile.erase(discardPile.begin()+idx);
}

void CardManager::removeFromExhaustPile(int idx) {
    exhaustPile.erase(exhaustPile.begin()+idx);
}

// **************** END Remove Methods ****************

// **************** START Move Methods ****************

void CardManager::moveToHand(const CardInstance &c) {
#ifdef sts_asserts
    assert(cardsInHand < 10);
#endif
    notifyAddToHand(c);
    hand[cardsInHand++] = c;
}

void CardManager::moveToExhaustPile(const CardInstance &c) {
    notifyRemoveFromCombat(c);
    exhaustPile.push_back(c);
}


void CardManager::insertToDrawPile(int drawPileIdx, const CardInstance &c) {
#ifdef sts_asserts
    if (c.getId() == CardId::INVALID) {
        std::cerr << *g_debug_bc << '\n';
        std::cerr << "attempted to insert invalid card to draw pile" << std::endl;
        assert(false);
    }
#endif
    notifyAddToDrawPile(c);
    drawPile.insert(drawPile.begin()+drawPileIdx, resetMovedCardTurnCost(c));
    knownDrawTop = 0; // this entry point is random insertion, not top placement
}

void CardManager::moveToDrawPileTop(const CardInstance &c) {
#ifdef sts_asserts
    if (c.getId() == CardId::INVALID) {
        std::cerr << *g_debug_bc << '\n';
        std::cerr << "attempted to move invalid card to draw pile" << std::endl;
        assert(false);
    }
#endif
    notifyAddToDrawPile(c);
    drawPile.push_back(resetMovedCardTurnCost(c));
    ++knownDrawTop;
}

void CardManager::shuffleIntoDrawPile(Random &cardRandomRng, const CardInstance &c) {
    if (drawPile.empty()) {
        moveToDrawPileTop(c);
    } else {
        int idx = cardRandomRng.random(static_cast<int>(drawPile.size()-1));
        insertToDrawPile(idx, c);
    }
}

void CardManager::moveToDiscardPile(const CardInstance &c) {
    // todo check flurries, weave
#ifdef sts_asserts
    if (c.getId() == CardId::INVALID) {
        std::cerr << *g_debug_bc << '\n';
        std::cerr << "attempted to move invalid card to discard pile" << std::endl;
        assert(false);
    }
#endif
    notifyAddToDiscardPile(c);
    discardPile.push_back(resetMovedCardTurnCost(c));
}

void CardManager::moveDiscardPileIntoToDrawPile() {
    if (drawPile.empty()) {
        drawPileBloodCardCount = discardPileBloodCardCount;
        drawPile = discardPile;
        for (auto &card : drawPile) card = resetMovedCardTurnCost(card);

    } else {
        for (const auto &c : discardPile) {
            moveToDrawPileTop(c);
        }
    }

    discardPileBloodCardCount = 0;
    discardPile.clear();
    knownDrawTop = 0;
}

// **************** END Move Methods ****************


// **************** BEGIN NOTIFY METHODS ****************

void CardManager::notifyAddCardToCombat(const CardInstance &c) {
    if (c.isStrikeCard()) {
        ++strikeCount;
    }
}

void CardManager::notifyRemoveFromCombat(const CardInstance &c) {
    if (c.isStrikeCard()) {
        --strikeCount;
    }
}

void CardManager::notifyAddToHand(const CardInstance &c) {
#ifdef sts_asserts
    if (c.getId() == CardId::INVALID) {
        std::cerr << *g_debug_bc << '\n';
        std::cerr << "attempted to notify of invalid card in hand" << std::endl;
        assert(false);
    }
#endif

    if (c.isBloodCard()) {
        ++handBloodCardCount;
    }

    switch (c.id) {
        case CardId::NORMALITY:
            ++handNormalityCount;
            break;

        case CardId::PAIN:
            ++handPainCount;
            break;

        default:
            break;
    }
}

void CardManager::notifyRemoveFromHand(const CardInstance &c) {
    if (c.isBloodCard()) {
        --handBloodCardCount;
    }

    switch (c.id) {
        case CardId::NORMALITY:
            --handNormalityCount;
            break;

        case CardId::PAIN:
            --handPainCount;
            break;

        default:
            break;
    }
}

void CardManager::notifyAddToDrawPile(const CardInstance &c) {

#ifdef sts_asserts
    if (c.getId() == CardId::INVALID) {
        std::cerr << *g_debug_bc << '\n';
        std::cerr << "attempted to notify of invalid card in draw pile" << std::endl;
        assert(false);
    }
#endif

    if (c.isBloodCard()) {
        ++drawPileBloodCardCount;
    }
}

void CardManager::notifyRemoveFromDrawPile(const CardInstance &c) {
    if (c.isBloodCard()) {
        --drawPileBloodCardCount;
    }
}

void CardManager::notifyAddToDiscardPile(const CardInstance &c) {
#ifdef sts_asserts
    if (c.getId() == CardId::INVALID) {
        std::cerr << *g_debug_bc << '\n';
        std::cerr << "attempted to notify of invalid card in discard pile" << std::endl;
        assert(false);
    }
#endif

    if (c.isBloodCard()) {
        ++discardPileBloodCardCount;
    }
}


void CardManager::notifyRemoveFromDiscardPile(const CardInstance &c) {
    if (c.isBloodCard()) {
        --discardPileBloodCardCount;
    }
}

// **************** END NOTIFY METHODS ****************

void CardManager::eraseAtIdxInHand(int idx) {
#ifdef sts_asserts
    if (idx >= cardsInHand) {
        assert(false);
    }
#endif

    for (int x = idx; x < cardsInHand-1; ++x) {
        hand[x] = hand[x+1];
    }
    --cardsInHand;
}

int CardManager::getRandomCardIdxInHand(Random &rng) {
    return rng.random(cardsInHand-1);
}

void CardManager::resetAttributesAtEndOfTurn() {
    for (int i = 0; i < cardsInHand; ++i) {
        hand[i].setCostForTurn(hand[i].cost);
    }

    for (auto &c : discardPile) {
        c.setCostForTurn(c.cost);
    }

    for (auto &c : drawPile) {
        c.setCostForTurn(c.cost);
    }
}

void CardManager::recomputeDerivedState() {
    handNormalityCount = 0;
    handPainCount = 0;
    strikeCount = 0;
    handBloodCardCount = 0;
    drawPileBloodCardCount = 0;
    discardPileBloodCardCount = 0;

    for (int i = 0; i < cardsInHand; ++i) {
        const auto &card = hand[i];
        handNormalityCount += card.getId() == CardId::NORMALITY;
        handPainCount += card.getId() == CardId::PAIN;
        handBloodCardCount += card.isBloodCard();
        strikeCount += card.isStrikeCard();
    }
    for (const auto &card : drawPile) {
        drawPileBloodCardCount += card.isBloodCard();
        strikeCount += card.isStrikeCard();
    }
    for (const auto &card : discardPile) {
        discardPileBloodCardCount += card.isBloodCard();
        strikeCount += card.isStrikeCard();
    }
}

// **************** BEGIN SPECIAL HELPERS ****************

void CardManager::draw(BattleContext &bc, int amount) {
    int evolve = bc.player.getStatus<PS::EVOLVE>();
    int fireBreathing = bc.player.getStatus<PS::FIRE_BREATHING>();

    for (int i = 0; i < amount; i++) {
        auto c = popFromDrawPile();

        if (bc.player.hasStatus<PS::CONFUSED>()) {
            if (c.cost >= 0) {  // todo status and curses affected by this?
                const auto newCost = static_cast<std::int8_t>(bc.cardRandomRng.random(3));
                if (c.cost != newCost) {
                    c.costForTurn = newCost;
                    c.cost = newCost;
                }
                c.freeToPlayOnce = false;
            }
        }

        if (c.getType() == CardType::SKILL) {
            if (bc.player.hasStatus<PS::CORRUPTION>()) {
                c.setCostForTurn(-9);
            }

        } else if (c.getType() == CardType::STATUS) {
            if (evolve) {
                bc.addToBot( OpeningAction::create(OpeningAction::Draw, evolve) );
            }
            if (fireBreathing) {
                bc.addToBot( OpeningAction::create(OpeningAction::DamageAll, fireBreathing) );
            }
            if (c.getId() == CardId::VOID) {
                // VoidCard queues LoseEnergyAction. Existing actions such as
                // Warcry's selection must still see the pre-loss energy.
                bc.addToBot(OpeningAction::create(OpeningAction::VoidEnergy));
            }

        } else if (c.getType() == CardType::CURSE) {
            if (fireBreathing) {
                bc.addToBot( OpeningAction::create(OpeningAction::DamageAll, fireBreathing) );
            }

        }

        // do we need to check this?
        if (cardsInHand < 10) {
            moveToHand(c);
        } else {
            moveToDiscardPile(c);
        }
        bc.onCardDrawOrDiscard();
    }

}

void CardManager::onTookDamage() {
    // Search and real-game root injection can replace whole card groups.  Keep
    // the cached counts from turning a stale value into an out-of-bounds scan,
    // and repair any drift from unusual generated-card/exhaust sequences.
    recomputeDerivedState();
    const bool hasAnyBloodCards = handBloodCardCount | drawPileBloodCardCount | discardPileBloodCardCount;
    if (!hasAnyBloodCards) {
        return;
    }

    for (int i = 0; i < cardsInHand; ++i) {
        if (hand[i].isBloodCard()) {
            hand[i].tookDamage();
        }
    }
    for (auto &card : drawPile) {
        if (card.isBloodCard()) {
            card.tookDamage();
        }
    }
    for (auto &card : discardPile) {
        if (card.isBloodCard()) {
            card.tookDamage();
        }
    }
}

void CardManager::onBuffCorruption() {
    for (int i = 0; i < cardsInHand; ++i) {
        reduceSkillCostForCorruption(hand[i]);
    }
    for (auto &c : drawPile) {
        reduceSkillCostForCorruption(c);
    }
    for (auto &c : discardPile) {
        reduceSkillCostForCorruption(c);
    }
    for (auto &c : exhaustPile) {
        reduceSkillCostForCorruption(c);
    }
}

void CardManager::onCorruptionDrawOrDiscard() {
    // The later callback touches only nonzero-cost skills still in hand.
    // In particular, preserve a zero turn cost with a nonzero base cost.
    for (int i = 0; i < cardsInHand; ++i) {
        if (hand[i].costForTurn != 0) reduceSkillCostForCorruption(hand[i]);
    }
}

// **************** END SPECIAL HELPERS ****************


namespace sts {

//    std::ostream &operator<<(std::ostream &os, const CardInstance &c) {
//        return os << "("
//            << c.getName()
//            << ", uid:" << std::to_string(c.uniqueId)
//            << ", u:" << std::to_string(c.upgraded)
//            << ", c:" << c.cost
//            << ", ct:" << c.costForTurn
//            << ")";
//    }

    template<typename Forward_Iterator>
    void printArray(std::ostream &os, Forward_Iterator begin, Forward_Iterator end) {
        os << "{ ";
        while (begin != end && begin+1 != end) {
            os << *begin << ", ";
            ++begin;
        }
        if (begin != end) {
            os << *begin;
        }
        os << " }";
    }

    std::ostream &operator<<(std::ostream &os, const CardManager &c) {
        os << "CardManager: {";

        os << "\n\tdrawPile: " << c.drawPile.size() << " ";
        printArray(os, c.drawPile.begin(), c.drawPile.end());

        os << ",\n\tdiscardPile: " << c.discardPile.size() << " ";
        printArray(os, c.discardPile.begin(), c.discardPile.end());

        os << ",\n\texhaustPile: " << c.exhaustPile.size() << " ";
        printArray(os, c.exhaustPile.begin(), c.exhaustPile.end());

        os << ",\n\thand: " << c.cardsInHand << " ";
        printArray(os, c.hand.begin(), c.hand.begin()+c.cardsInHand);

        os << "\n\tstasisCards{" << c.stasisCards[0] << "," << c.stasisCards[1] << "}";

        os << "\n\t" << "handNormalityCount: " << c.handNormalityCount;
        const auto s = ", ";
        os << s << "handPainCount: " << c.handPainCount;
        os << s << "strikeCount: " << c.strikeCount;

        os << s << "handBloodCardCount: " << c.handBloodCardCount;
        os << s << "drawPileBloodCardCount: " << c.drawPileBloodCardCount;
        os << s << "discardPileBloodCardCount: " << c.discardPileBloodCardCount;

        os << "\n}\n";

        return os;
    }


}
