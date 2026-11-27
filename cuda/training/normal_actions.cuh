#pragma once
bool parallel_capable(const sts::BattleContext& b){
 if(b.inputState!=sts::InputState::PLAYER_NORMAL)return false;
 int draw=b.cards.drawPile.size();
 int known=b.player.hasRelic<sts::R::FROZEN_EYE>()?draw:std::clamp(b.cards.knownDrawTop,0,draw);
 return draw-known<=64;
}

namespace sts::search {
struct NormalActionSink {
 unsigned bits[76];int n=0;
 template<class...T>void emplace_back(T...args){device_state::require(n<76);bits[n++]=Action(args...).bits;}
 int size()const{return n;}
 Action operator[](int i)const{device_state::require(i>=0&&i<n);return Action(bits[i]);}
};
NormalActionSink normal_legal(const BattleContext&bc, int selected_group=-1, bool source_only=false){
 device_state::require(bc.inputState==InputState::PLAYER_NORMAL&&bc.outcome==Outcome::UNDECIDED);
 device_state::require(bc.cards.cardsInHand<=10&&bc.potionCapacity<=5&&bc.monsters.monsterCount<=5);
 NormalActionSink actions;
 if(bc.player.cardsPlayedThisTurn>=device_state::TURN_CARD_LIMIT){actions.emplace_back(ActionType::END_TURN);return actions;}
 constexpr bool allowDiscard=false;

    if (bc.isCardPlayAllowed()) {
        for (int handIdx = 0; handIdx < bc.cards.cardsInHand; ++handIdx) {
            if (selected_group >= 0 && selected_group != handIdx) continue;
            const auto &card = bc.cards.hand[handIdx];
            if (!card.canUseOnAnyTarget(bc)) {
                continue;
            }
            if (card.requiresTarget()) {
                for (int targetIdx = 0; targetIdx < bc.monsters.monsterCount; ++targetIdx) {
                    if (bc.monsters.arr[targetIdx].isTargetable()) {
                        actions.emplace_back(ActionType::CARD, handIdx, targetIdx);
                        if (source_only) break;
                    }
                }
            } else {
                actions.emplace_back(ActionType::CARD, handIdx);
            }
        }
    }

    const bool hasValidTarget = bc.monsters.getTargetableCount() > 0;
    for (int potionIdx = 0; potionIdx < bc.potionCapacity; ++potionIdx) {
        if (selected_group >= 0 && selected_group != 10 + potionIdx) continue;
        const auto potion = bc.potions[potionIdx];
        if (potion == Potion::INVALID || potion == Potion::EMPTY_POTION_SLOT) {
            continue;
        }
        if (!bc.canDrinkPotion(potionIdx) ||
            (potionRequiresTarget(potion) && !hasValidTarget)) {
            if (allowDiscard) actions.emplace_back(ActionType::POTION, potionIdx, -1);
        } else if (!potionRequiresTarget(potion)) {
            actions.emplace_back(ActionType::POTION, potionIdx);
        } else {
            for (int targetIdx = 0; targetIdx < bc.monsters.monsterCount; ++targetIdx) {
                if (bc.monsters.arr[targetIdx].isTargetable()) {
                    actions.emplace_back(ActionType::POTION, potionIdx, targetIdx);
                    if (source_only) break;
                }
            }
        }
    }
    if (selected_group < 0) actions.emplace_back(ActionType::END_TURN);

 return actions;
}
}
