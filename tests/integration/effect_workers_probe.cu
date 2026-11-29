#include "training/effect_workers.cuh"

namespace effect_probe {
constexpr int capacity = 97;
struct Case {
    unsigned left, completed;
    int rows[capacity];
    unsigned starts[capacity], steps[capacity], order[capacity];
};
__device__ unsigned length(int task, int n) {
    return task == n - 1 ? 128u : 1u + unsigned(task % 3);
}
struct Worker {
    Case &c;
    int n;
    __device__ bool advance(int task, bool first) {
        if (first) atomicAdd(c.starts + task, 1u);
        return atomicAdd(c.steps + task, 1u) + 1 < length(task, n);
    }
    __device__ void publish(int task) {
        c.order[task] = atomicAdd(&c.completed, 1u) + 1;
    }
};
}

// Launch the three phases in stream order, with one or more whole warps.
extern "C" __global__ void effect_worker_probe(effect_probe::Case *state, int n, int phase, int singleWarp) {
    using namespace effect_probe;
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    auto &c = *state;
    if (phase == 0) {
        if (!row) {
            c.left = n;
            c.completed = 0;
        }
        if (row < n) {
            c.rows[row] = row;
            c.starts[row] = c.steps[row] = c.order[row] = 0;
        }
    } else if (phase == 1) {
        Worker worker{c, n};
        sts::train::runEffectWorkers({&c.left, c.rows}, worker);
    } else {
        if (!row && (c.left || c.completed != unsigned(n))) asm volatile("trap;");
        if (row < n && (c.starts[row] != 1 || c.steps[row] != length(row, n) ||
                        !c.order[row] || c.order[row] > unsigned(n))) asm volatile("trap;");
        // The last task is in the first claim. A second wave of short tasks
        // must finish before it. This distinguishes lane refill from a warp join.
        if (singleWarp && n > 32 && row == n - 1 && c.order[row] != unsigned(n)) asm volatile("trap;");
    }
}
