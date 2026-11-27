// Read the existing player and monster presence bits at the event itself.
// A card or queued effect may have changed any of them since admission.
#pragma once
namespace training_battle {
using namespace sts;

template<int word, PlayerStatus... states>
constexpr unsigned long long statusMask() {
    static_assert(((int(states) < 96) && ...));
    return ((int(states) / 64 == word ? (1ull << (int(states) % 64)) : 0ull) | ...);
}

template<CardType type, int word>
constexpr unsigned long long onUsePowers() {
    constexpr auto common = statusMask<word, PS::AFTER_IMAGE, PS::DUPLICATION, PS::ECHO_FORM, PS::PANACHE>();
    if constexpr (type == CardType::ATTACK)
        return common | statusMask<word, PS::DOUBLE_TAP, PS::VIGOR, PS::FREE_ATTACK_POWER, PS::RAGE, PS::PEN_NIB>();
    if constexpr (type == CardType::SKILL) return common | statusMask<word, PS::HEX, PS::BURST>();
    return common | statusMask<word, PS::HEX>();
}

template<CardType type>
inline bool hasCardListener(const BattleContext &b) {
    const auto &p = b.player;
    // STATUS and CURSE share the native handler but have different relics.
    const CardType kind = type == CardType::STATUS ? b.curCardQueueItem.card.getType() : type;
    if ((p.statusBits0 & onUsePowers<type, 0>()) ||
        (p.statusBits1 & onUsePowers<type, 1>()) || b.onUseRelicOrder.has(kind)) return true;
    if constexpr (type != CardType::STATUS) {
        constexpr auto power = type == CardType::ATTACK ? MS::SHARP_HIDE :
                               type == CardType::SKILL ? MS::ENRAGE : MS::CURIOSITY;
        for (int i = 0; i < b.monsters.monsterCount; ++i) {
            const auto &m = b.monsters.arr[i];
            if (m.id != MonsterId::INVALID && m.hasStatus<power>()) return true;
        }
    }
    return false;
}
} // namespace training_battle
