// Each physical search branch owns the entity vectors it can reuse at its next decision.
#pragma once
namespace training_battle {
struct BranchInputs {
#ifdef STS_FRAME_SELECTIONS
    // Player, hand, monsters, potions, relics, piles and the pending source.
    // Later slots describe a choice list at the current decision.
    static constexpr int cached_slots = 26;
#else
    static constexpr int cached_slots = deck_input::TOKENS;
#endif
    unsigned valid[4], legal[7], bits[198];
    float vectors[cached_slots][64];
#ifdef STS_TRACK_PILES
    unsigned long long pile_revision[3];

    void follow_piles(const sts::BattleContext& b, unsigned previously_valid) {
        const unsigned long long current[] = {b.cards.drawPile.revision(), b.cards.discardPile.revision(),
                                              b.cards.exhaustPile.revision()};
        for (int i = 0; i < 3; ++i) {
            const unsigned bit = 1u << (22 + i);
            if ((previously_valid & bit) && current[i] == pile_revision[i]) valid[0] |= bit;
            else valid[0] &= ~bit;
            pile_revision[i] = current[i];
        }
    }
#endif

    void discard_vectors() {
        for (auto& word : valid) word = 0;
    }
    // A policy snapshot can be requested again after a packed-frame overflow.
    // Initialize only membership when the lane is admitted for another branch.
    void admit() {
        discard_vectors();
        for (auto& word : legal) word = 0;
    }
    void select(int before, int after) {
        const unsigned changed = (before ^ after) & split_target::hand_mask;
        valid[0] &= ~((changed << 1) | unsigned(changed != 0));
        if (split_target::pending(before) != split_target::pending(after))
            valid[0] &= ~(1u << 25);
    }
    void played_plain_card() {
        // The plain rule pays, discards one hand card and settles a quiet hit
        // or block. Intent damage can depend on the player as well as the
        // enemy. Only potions, draw and exhaust are guaranteed untouched.
        constexpr unsigned retained = (31u << 16) | (1u << 22) | (1u << 24);
        valid[0] &= retained;
        for (int i = 1; i < 4; ++i) valid[i] = 0;
    }
};

struct BranchActions {
    static constexpr bool write_frame_mask = true;
    BranchInputs* state;
    unsigned set(int id, unsigned value) const {
        if (!(state->legal[id / 32] & (1u << (id % 32))) || state->bits[id] != value)
            state->bits[id] = value;
        return state->bits[id];
    }
    void mask(int word, unsigned current) const {
        if (state->legal[word] != current) state->legal[word] = current;
    }
};

struct BranchVectors {
    static constexpr bool active = true, indexed = true;
    static constexpr int cached_slots = BranchInputs::cached_slots;
    BranchInputs* state;
    int physical_lane;
    // The student reads FP32 words relative to the start of the allocation.
    // Reordering a packed batch moves one offset, leaving the vector in place.
    long long offset(int slot) const {
        const auto bytes = reinterpret_cast<const unsigned char*>(&state->vectors[slot][0])
                           - reinterpret_cast<const unsigned char*>(state);
        return (static_cast<long long>(physical_lane) * sizeof(BranchInputs) + bytes) / sizeof(float);
    }
    template<class Scalars, class Categories>
    void update(const sts::BattleContext& b, const unsigned long long* w, Scalars s, Categories c,
                  const float* inputs, const int* ids, const float* counters, int prefix,
                  int slot, int dim) const {
        auto& out = state->vectors[slot][dim];
        if (!(state->valid[slot / 32] & (1u << (slot % 32))))
            out = deck_input::token<true>(b, w, s, c, inputs, ids, counters, prefix, slot, dim);
    }
};
} // namespace training_battle
