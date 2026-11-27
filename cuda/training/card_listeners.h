// Ordered relic callbacks carry a derived card-type mask. The logical save
// still contains only the original ordered list, including repeated relics.
#pragma once

namespace sts {
class CardUseRelics {
    std::vector<RelicId> order;
    unsigned types = 0;

    static constexpr unsigned bit(CardType type) { return 1u << int(type); }
    static constexpr unsigned listens(RelicId relic) {
        switch (relic) {
        case R::BIRD_FACED_URN: case R::MUMMIFIED_HAND: return bit(CardType::POWER);
        case R::BLUE_CANDLE: return bit(CardType::CURSE);
        case R::MEDICAL_KIT: return bit(CardType::STATUS);
        case R::LETTER_OPENER: return bit(CardType::SKILL);
        case R::KUNAI: case R::ORNAMENTAL_FAN: case R::SHURIKEN: case R::NECRONOMICON:
        case R::PEN_NIB: case R::DUALITY: case R::NUNCHAKU: return bit(CardType::ATTACK);
        // Ink Bottle, Orange Pellets, and future unclassified hooks must enter
        // the original ordered handler on every type.
        default: return ~0u;
        }
    }
    void rebuild() {
        types = 0;
        for (RelicId relic : order) types |= listens(relic);
    }
public:
    void clear() { order.clear(); types = 0; }
    void push_back(RelicId relic) { order.push_back(relic); types |= listens(relic); }
    CardUseRelics &operator=(std::vector<RelicId> updated) {
        order = std::move(updated);
        rebuild();
        return *this;
    }
    auto size() const { return order.size(); }
    auto begin() const { return order.begin(); }
    auto end() const { return order.end(); }
    RelicId operator[](int index) const { return order[index]; }
    bool has(CardType type) const { return (types & bit(type)) != 0; }
    template<class Archive> friend void visit(Archive &archive, CardUseRelics &relics) {
        archive.field(relics.order);
        if constexpr (Archive::reading) relics.rebuild();
    }
};
} // namespace sts
