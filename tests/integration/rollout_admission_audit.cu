// The whole-game comparator supplies actual CP568 roots. On the GPU, hold
// the first search slot until every other request in the packet is served.
#include <cuda_runtime.h>
#include "root_admission.cuh"
#include <vector>

using namespace sts::rollout;
namespace {
struct Audit {
    RootLease held, retired;
    int pass, copied, previous, first;
};
struct Runner {
    cudaGraph_t graph{};
    cudaGraphExec_t executable{};
    std::vector<void*> memory;
    template<class T> cudaError_t allocate(T*& address, size_t n) {
        const auto status = cudaMalloc(&address, n*sizeof(T));
        if (status == cudaSuccess) memory.push_back(address);
        return status;
    }
    ~Runner() {
        if (executable) cudaGraphExecDestroy(executable);
        if (graph) cudaGraphDestroy(graph);
        for (void* ptr : memory) cudaFree(ptr);
    }
};

__global__ void begin(Audit* audit) { *audit = {}; }

__global__ void copyPublished(RootAdmission pool, const ReadyRoot* jobs, const int* count, RootTables scratch,
                              RootTables output, Audit* audit) {
    const int row = blockIdx.x, lane = threadIdx.x;
    if (row >= *count) return;
    const auto job = jobs[row];
    if (loadEpoch(pool.game_state + job.game) != (((job.decision.ordinal+1)<<3) | U64(RootPhase::Ready)))
        asm volatile("trap;");
    const auto lease = pool.leases[job.game];
    if (lease.game != job.game || lease.arena != job.arena || loadEpoch(pool.slot_state + job.arena) != lease.generation)
        asm volatile("trap;");
    if (audit->pass && job.arena == audit->held.arena) asm volatile("trap;");
    const int buttons = scratch.action_count[job.arena];
    if (!lane) {
        output.action_count[job.game] = buttons;
        output.nonce[job.game] = scratch.nonce[job.arena];
    }
    for (int b=lane; b<buttons; b+=32) {
        const int to = job.game*public_buttons+b, from = job.arena*public_buttons+b;
        output.public_order[to] = scratch.public_order[from];
        output.native_order[to] = scratch.native_order[from];
        if (output.legal_bits[to-b+output.public_order[to]] != int(output.native_order[to])) asm volatile("trap;");
    }
    const int words = 5*((job.budget+buttons-1)/buttons);
    for (int w=lane; w<words; w+=32)
        output.worlds[U64(job.game)*output.budget_capacity*5+w] = scratch.worlds[U64(job.arena)*scratch.budget_capacity*5+w];
    __syncwarp();
    if (!lane) {
        // After another root has occupied the physical slot, repeat the real
        // prior owner's completion to exercise its generation check.
        if (audit->pass && !row) retireRoot(pool, audit->retired);
        if (!audit->pass && !row) audit->held = lease;
        else {
            if (!audit->pass && row==1) audit->retired = lease;
            retireRoot(pool, lease);
            retireRoot(pool, lease);  // an old completion must never free a slot twice
        }
        atomicAdd(&audit->copied, 1);
    }
}

__global__ void continuePacket(Audit* audit, const int* posted, cudaGraphConditionalHandle h, bool after) {
    if (after) {
        if (audit->previous >= audit->copied || audit->copied > *posted) asm volatile("trap;");
        if (!audit->pass) audit->first = audit->copied;
        audit->previous = audit->copied;
        ++audit->pass;
    }
    cudaGraphSetConditional(h, audit->copied < *posted);
}

__global__ void finish(RootAdmission pool, Audit* audit, const int* posted, U64* totals) {
    if (*posted != audit->copied) asm volatile("trap;");
    if (*posted) retireRoot(pool, audit->held);
    totals[0] += audit->copied;
    totals[1] += audit->copied - audit->first;
    totals[2] += audit->pass > 1;
    totals[3] += audit->pass;
}

template<class F, class... Args>
cudaError_t kernel(cudaGraph_t graph, cudaGraphNode_t& last, F function, int grid, int threads, Args... args) {
    void* argv[] = {static_cast<void*>(&args)...};
    cudaKernelNodeParams p{};
    p.func = reinterpret_cast<void*>(function);
    p.gridDim = dim3(grid); p.blockDim = dim3(threads); p.kernelParams = argv;
    const auto previous = last;
    return cudaGraphAddKernelNode(&last, graph, previous ? &previous : nullptr, previous ? 1 : 0, &p);
}
}

#ifdef _WIN32
#define AUDIT_API extern "C" __declspec(dllexport)
#else
#define AUDIT_API extern "C" __attribute__((visibility("default")))
#endif
AUDIT_API int make_admission_check(void** out, int games, int slots, RootRequest* jobs, int* posted,
                                   RootTables stable, U64* totals, cudaStream_t stream) {
    if (slots<2 || slots>games || stable.budget_capacity<1) return cudaErrorInvalidValue;
    auto* run = new Runner;
    *out = nullptr;
#define TRY(call) do { const auto rc=(call); if (rc!=cudaSuccess) { delete run; return rc; } } while (0)
    RootAdmission pool{}; pool.games=games; pool.slots=slots;
    TRY(run->allocate(pool.requests,games)); TRY(run->allocate(pool.pending,(games+31)/32));
    TRY(run->allocate(pool.free_slots,(slots+31)/32)); TRY(run->allocate(pool.slot_state,slots));
    TRY(run->allocate(pool.game_state,games)); TRY(run->allocate(pool.leases,games)); TRY(run->allocate(pool.next_game,1));
    ReadyRoot* assigned; int* count; Audit* audit;
    TRY(run->allocate(assigned,slots)); TRY(run->allocate(count,1)); TRY(run->allocate(audit,1));
    RootTables scratch{}; scratch.budget_capacity=stable.budget_capacity; scratch.legal_bits=stable.legal_bits;
    TRY(run->allocate(scratch.action_count,slots)); TRY(run->allocate(scratch.nonce,slots));
    TRY(run->allocate(scratch.public_order,slots*public_buttons)); TRY(run->allocate(scratch.native_order,slots*public_buttons));
    TRY(run->allocate(scratch.worlds,size_t(slots)*stable.budget_capacity*5));
    const auto leaves = size_t(slots)*stable.budget_capacity;
    TRY(run->allocate(pool.results.leaf_ticket,leaves)); TRY(run->allocate(pool.results.value,leaves));
    TRY(run->allocate(pool.results.remaining,slots)); TRY(run->allocate(pool.results.ready,games));
    TRY(run->allocate(pool.results.available,(games+31)/32));
    TRY(run->allocate(pool.results.mean,games*public_buttons)); TRY(run->allocate(pool.results.visits,games*public_buttons));
    rollout_open_root_pool<<<(games+127)/128,128,0,stream>>>(pool,stable.budget_capacity);
    TRY(cudaGetLastError());
    TRY(cudaGraphCreate(&run->graph,0));
    cudaGraphConditionalHandle h;
    TRY(cudaGraphConditionalHandleCreate(&h,run->graph,0,cudaGraphCondAssignDefault));
    cudaGraphNode_t last=nullptr;
    TRY(kernel(run->graph,last,begin,1,1,audit));
    TRY(kernel(run->graph,last,rollout_post_roots,(games+127)/128,128,pool,jobs,posted));
    TRY(kernel(run->graph,last,rollout_post_roots,(games+127)/128,128,pool,jobs,posted));
    TRY(kernel(run->graph,last,continuePacket,1,1,audit,posted,h,false));
    cudaGraphNodeParams conditional{};
    conditional.type=cudaGraphNodeTypeConditional;
    conditional.conditional.type=cudaGraphCondTypeWhile;
    conditional.conditional.handle=h; conditional.conditional.size=1;
    cudaGraphNode_t loop;
    TRY(cudaGraphAddNode(&loop,run->graph,&last,1,&conditional));
    const auto body=conditional.conditional.phGraph_out[0];
    cudaGraphNode_t tail=nullptr;
    TRY(kernel(body,tail,rollout_assign_roots,1,32,pool,assigned,count));
    TRY(kernel(body,tail,rollout_prepare_roots,(slots+3)/4,128,pool,assigned,count,scratch));
    TRY(kernel(body,tail,copyPublished,slots,32,pool,assigned,count,scratch,stable,audit));
    TRY(kernel(body,tail,continuePacket,1,1,audit,posted,h,true));
    TRY(kernel(run->graph,loop,finish,1,1,pool,audit,posted,totals));
    TRY(cudaGraphInstantiate(&run->executable,run->graph,0));
    *out=run; return cudaSuccess;
#undef TRY
}
AUDIT_API int run_admission_check(void* context, cudaStream_t stream) {
    return cudaGraphLaunch(static_cast<Runner*>(context)->executable,stream);
}
AUDIT_API void close_admission_check(void* context) { delete static_cast<Runner*>(context); }
