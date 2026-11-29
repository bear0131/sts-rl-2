#pragma once
// A finished battle cannot run another queued combat effect. exitBattle reads
// its final fields and run RNGs. Live checkpoints retain every pending effect.
__device__ inline void export_battle(sts::BattleContext &state, unsigned long long *words, int *header) {
    device_state::Archive<false> output{words, 8192};
    output.settled_battle = state.outcome != sts::Outcome::UNDECIDED;
    output.field(state);
    header[0] = output.at;
    header[1] = state.actionQueue.size;
    header[2] = int(state.inputState);
    header[3] = int(state.outcome);
    header[4] = int(output.portable);
}
extern "C" __global__ void live_export_battles(sts::BattleContext* states, const int* slots,
                                               unsigned long long* words, int* headers, int rows) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < rows) export_battle(states[slots[row]], words + row * 8192, headers + row * 5);
}
