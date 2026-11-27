// Device-only replay of the saved policy frames. Allocate and restore outside
// the timed interval. Every active slot is owned by the same lane throughout.
using Word = unsigned long long;
using NativeAction = sts::search::Action;
using NativeType = sts::search::ActionType;
using Battle = sts::BattleContext;
extern "C" __global__ void corpus_layout(int *out) {
#ifdef STS_CORPUS_COLUMNS
    *out = Battle::columnBytes();
#else
    *out = sizeof(Battle);
#endif
}

extern "C" __global__ void corpus_restore(Battle *b, const unsigned *header, Word *words,
                                          const int *offset, int *prefix, int *status, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const auto *h = header + i * 10;
#ifdef STS_CORPUS_COLUMNS
    Battle::constructAt(b, i, n);
#else
    new (b + i) Battle{};
#endif
    device_state::Archive<true> reader{words + offset[i], int(h[8])};
    reader.field(b[i]);
    device_state::require(reader.at == int(h[8]));
    prefix[i] = int(h[4]);
    status[i] = 0;
}
extern "C" __global__ void corpus_clone(Battle *branches, const Battle *parents, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
#ifdef STS_CORPUS_COLUMNS
    Battle::cloneAt(branches, i, n, parents[i]);
#else
    new (branches + i) Battle(parents[i]);
#endif
}
static inline void start_step(Battle *b, const unsigned *header, int *prefix,
                              unsigned *chosen, int *status, int substep, int i) {
    const auto *h = header + i * 10;
    if (substep >= int(h[3])) { status[i] = 0; return; }
    unsigned bits = h[6];
    if (substep) {
        int group = split_target::pending(prefix[i]);
        if (group < 0) bits = NativeAction(NativeType::END_TURN).bits;
        else {
            int target = -1;
            for (int j = 0; j < b[i].monsters.monsterCount; ++j)
                if (b[i].monsters.arr[j].isTargetable()) { device_state::require(target == -1); target = j; }
            device_state::require(target >= 0);
            bits = NativeAction(group < 10 ? NativeType::CARD : NativeType::POTION,
                                group < 10 ? group : group - 10, target).bits;
        }
    }
    chosen[i] = bits;
    NativeAction a(bits);
    status[i] = 0;
    if ((bits >> 29) == 7) { prefix[i] |= int((bits & 0xffff) + 1) << 10; return; }
    if (a.getActionType() == sts::search::kSelectNext) { prefix[i] |= 1 << a.getSourceIdx(); return; }
    if (a.getActionType() == sts::search::kSelectStop)
        a = NativeAction(NativeType::MULTI_CARD_SELECT, prefix[i] & split_target::hand_mask);
    status[i] = beginNative(a, b[i]) ? 1 : 0;
    prefix[i] &= split_target::mode;
}
extern "C" __global__ void corpus_begin(Battle *b, const unsigned *header, int *prefix,
                                        unsigned *chosen, int *status, int substep, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) start_step(b, header, prefix, chosen, status, substep, i);
}
extern "C" __global__ void corpus_complete(Battle *b, int *status, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && status[i]) { b[i].executeActions(); status[i] = 0; }
}
#ifdef STS_PLAIN_DECISION
extern "C" __global__ void corpus_plain(Battle *b, int *status, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && status[i] && b[i].tryPlainPlayerCard()) status[i] = 0;
}
extern "C" __global__ void corpus_remaining(Battle *b, int *status, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && status[i]) { b[i].executeRemainingRules(); status[i] = 0; }
}
#endif
extern "C" __global__ void corpus_save(Battle *b, const unsigned *header, Word *words,
                                       const int *offset, const int *prefix, const unsigned *chosen, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const auto *h = header + i * 10;
    device_state::require(unsigned(prefix[i]) == h[5] && chosen[i] == h[7]);
    device_state::Archive<false> writer{words + offset[i], int(h[9])};
    writer.field(b[i]);
    device_state::require(writer.at == int(h[9]));
    b[i].~Battle();
}
