#include "ready_roots.cuh"
#include "policy.cuh"

extern "C" __global__ void rollout_choose_policy(const sts::rollout::ReadyPolicy* ready, const int* count,
                                                 const float* logp, const sts::rollout::Decision* cursors,
                                                 int* chosen, sts::rollout::U64* mailboxes) {
    const int i = blockIdx.x;
    if (i >= *count) return;
    if (blockDim.x != 32) asm volatile("trap;");
    const auto job = ready[i];
    int acquired = 0;
    if (threadIdx.x == 0)
        acquired = sts::rollout::claim(mailboxes + job.game, job.ordinal,
            sts::rollout::Stage::Scored, sts::rollout::Stage::Sampling);
    if (!__shfl_sync(0xffffffffu, acquired, 0)) return;
    __syncwarp();  // Relay lane zero's acquire before any lane reads the published logits.
    const auto cursor = cursors[job.game];
    if (cursor.ordinal != job.ordinal) asm volatile("trap;");
    __shared__ double cdf[sts::rollout::public_buttons];
    const int button = sts::rollout::chooseButton(logp + job.model_row * sts::rollout::public_buttons,
        sts::rollout::ticket(cursor, sts::rollout::Draw::RealAction), cdf);
    if (threadIdx.x == 0) {
        chosen[job.game] = button;
        sts::rollout::publish(mailboxes + job.game, job.ordinal, sts::rollout::Stage::Chosen);
    }
}

extern "C" __global__ void rollout_real_tickets(const sts::rollout::Decision* decisions,
                                                const int* games, const int* count,
                                                sts::rollout::U64* tickets) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < *count) {
        const int game = games[i];
        tickets[game] = sts::rollout::ticket(decisions[game], sts::rollout::Draw::RealAction);
    }
}

// The upstream device producer publishes a contiguous ready list. Its GPU
// dependency event orders this launch. No root-count readback is needed.
extern "C" __global__ void rollout_ready_roots(const sts::rollout::ReadyRoot* ready, const int* count,
                                               sts::rollout::RootTables tables) {
    constexpr int warps = 4;
    if (blockDim.x != warps * 32) asm volatile("trap;");
    const int warp = threadIdx.x >> 5;
    const int input = blockIdx.x * warps + warp;
    if (input >= *count) return;
    __shared__ int buttons[warps][sts::rollout::public_buttons];
    sts::rollout::publishRoot(ready[input], tables, buttons[warp]);
}
