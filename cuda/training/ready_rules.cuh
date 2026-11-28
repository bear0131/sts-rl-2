// A settled search branch can hand its ID to the next student frame. Its state
// stays in the original arena and its sampled action uses the original RNG.
extern "C" __global__ void packed_apply_publish(FRAME_PARAMS, unsigned *ready, unsigned *finished) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (!control[2] || control[3] || summary[2] || row >= dispatch[0]) return;
    const int job = live[row];
    run_rule_frame<RulePhase::apply>(FRAME_ARGS, nullptr);
    const unsigned state = alive[job] ? 1u : 2u;
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(ready + job), "r"(state) : "memory");
    const unsigned mask = __activemask();
    if ((threadIdx.x & 31) == __ffs(mask) - 1) atomicAdd(finished, __popc(mask));
}
