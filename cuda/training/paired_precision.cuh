#pragma once

// Every action sees the same pilot worlds. Subtracting the common world mean
// measures uncertainty in the action contrasts even when all returns move
// together. Difficult roots finish the exact uniform budget in the same order.
extern "C" __global__ void rollout_reduce_paired_precision(sts::train::ScoreWork work, int cap,
        const int *budgets, const successor_branches::ActionOrder *orders, int *remaining,
        const int *, sts::train::BattlePages pool, sts::train::SearchRaceConfig) {
    using Config = sts::train::SearchRaceConfig;
    __shared__ int root;
    __shared__ float worldMean[Config::pilotWorlds];
    if (!threadIdx.x)
        root = successor_branches::popTask(work.rootHead, work.rootNext);
    __syncthreads();
    if (root < 0) return;

    const int n = orders[root].count, budget = budgets[root], used = work.waveEnd[root];
    const float *values = work.values + root * cap;
    if (used < budget) {
        constexpr int worlds = Config::pilotWorlds;
        device_state::require(used == n * worlds);
        bool nonzero = false;
        for (int w = threadIdx.x; w < worlds; w += blockDim.x) {
            float sum = 0.f;
            for (int a = 0; a < n; ++a) {
                const float v = values[w * n + a];
                nonzero |= fabsf(v) > 1e-4f;
                sum += v;
            }
            worldMean[w] = sum / n;
        }
        const bool informative = __syncthreads_or(nonzero);
        bool uncertain = false;
        for (int a = threadIdx.x; a < n; a += blockDim.x) {
            float mean = 0.f, m2 = 0.f;
            for (int w = 0; w < worlds; ++w) {
                const float x = values[w * n + a] - worldMean[w];
                const float delta = x - mean;
                mean += delta / (w + 1);
                m2 += delta * (x - mean);
            }
            uncertain |= m2 > Config::maxContrastSE * Config::maxContrastSE * worlds * (worlds - 1);
        }
        const bool extend = __syncthreads_or(uncertain);
        if (!informative || extend) {
            if (!threadIdx.x) {
                work.waveEnd[root] = budget;
                atomicAdd(remaining, budget - used);
                sts::train::publishWorldRange(pool, root, unsigned(used), unsigned(budget - used));
                atomicSub(remaining, 1);
            }
            return;
        }
    }
    publishUniformMeans(work, root, cap, n, used, remaining);
}
