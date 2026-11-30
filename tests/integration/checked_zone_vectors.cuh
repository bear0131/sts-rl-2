// Included by check_zone_vectors.py inside the device student dispatcher.
__device__ unsigned zoneMatches[6];
struct CheckedZoneVectors : training_battle::PageVectors<StudentPageInputs> {
    CheckedZoneVectors(training_battle::BranchVectors vectors, long long offset, StudentPageInputs *page)
        : PageVectors<StudentPageInputs>{vectors, offset, page} {}
    template<class Scalars, class Categories>
    void update(const sts::BattleContext &battle, const unsigned long long *weights, Scalars scalars, Categories cats,
                const float *context, const int *ids, const float *counters, int prefix, int slot, int dim) const {
        const bool reuse = slot < 25 && (training_battle::zoneSlots & state->valid[0] & (1u << slot));
        PageVectors::update(battle, weights, scalars, cats, context, ids, counters, prefix, slot, dim);
        if (!reuse) return;
        const float expected = deck_input::token<true>(battle, weights, scalars, cats, context, ids, counters,
                                                       prefix, slot, dim);
        if (__float_as_uint(expected) != __float_as_uint(state->vectors[slot][dim])) {
            printf("stale_zone_vector slot=%d channel=%d\n", slot, dim);
            asm volatile("trap;");
        }
        if (!dim) {
            const int family = slot <= 10 ? 0 : slot <= 15 ? 1 : slot <= 20 ? 2 : slot - 19;
            if (atomicAdd(zoneMatches + family, 1u) == 0) {
                const char *names[] = {"hand", "monster", "potion", "draw", "discard", "exhaust"};
                printf("zone_vector_matches=%s\n", names[family]);
            }
        }
    }
};
