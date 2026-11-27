// Drawing without reactive powers has no intermediate hand decision. The
// per-card pile counters and deferred Void effect still run in their native order.
#pragma once
void sts::CardManager::draw(BattleContext &bc, int amount) {
    if (amount <= 0) return;
    if (bc.player.hasStatus<PS::CORRUPTION>() || bc.player.hasStatus<PS::CONFUSED>() ||
        bc.player.hasStatus<PS::EVOLVE>() || bc.player.hasStatus<PS::FIRE_BREATHING>()) {
        drawWithTriggers(bc, amount);
        return;
    }
    for (int i = 0; i < amount; ++i) {
        const auto c = popFromDrawPile();
        if (c.id == CardId::VOID) bc.addToBot(OpeningAction::create(OpeningAction::VoidEnergy));
        if (cardsInHand < MAX_HAND_SIZE) moveToHand(c);
        else moveToDiscardPile(c);
    }
    bc.applyPowersToHand();
}
