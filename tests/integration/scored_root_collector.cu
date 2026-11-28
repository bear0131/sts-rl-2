// Adapter for the historical CP568 sampler. Its final value vector is contiguous
// and already carries the original action order, including the partial world.
#include <cuda_runtime.h>
#include "root_results.cuh"
#include <vector>
using namespace sts::rollout;
namespace {
constexpr int stride = 3 + public_buttons;
struct Runtime {
    RootAdmission pool{};
    RootTables tables{};
    ReadyRoot* assigned{};
    int* count{};
    float* model_means{};
    int* model_visits{};
    std::vector<void*> owned;
    template<class T> void allocate(T*& ptr,size_t n) {
        auto rc=cudaMalloc(&ptr,n*sizeof(T));
        if(rc!=cudaSuccess) throw rc;
        owned.push_back(ptr);
    }
    ~Runtime(){for(auto* ptr:owned) cudaFree(ptr);}
};
__global__ void postRows(RootAdmission pool,const int* rows,U64 ordinal,float* means,int* visits) {
    const int game=blockIdx.x,t=threadIdx.x;
    const int* row=rows+game*stride;
    if(row[0]>=0) {
        if(!t) postRoot(pool,{{newLaneKey(568,game),ordinal},game,row[1]});
    } else {
        for(int b=t;b<public_buttons;b+=blockDim.x) {
            means[game*public_buttons+b]=0;
            visits[game*public_buttons+b]=0;
        }
    }
}
__global__ void bindRows(RootAdmission pool,RootTables tables,const int* rows,const ReadyRoot* assigned,const int* count) {
    const int i=blockIdx.x,t=threadIdx.x;
    if(i>=*count) return;
    const auto job=assigned[i]; const int* row=rows+job.game*stride;
    if(!t) tables.action_count[job.arena]=row[2];
    for(int a=t;a<row[2];a+=32) tables.public_order[job.arena*public_buttons+a]=row[3+a];
    armRootResults(pool,job,tables.budget_capacity);
}
struct Range {
    const float* values;
    int first;
    __device__ ScoredLeaf operator[](int i) const {return {first+i,values[first+i]};}
};
__global__ void deliver(RootAdmission pool,RootTables tables,const int* rows,const float* values,
                        const ReadyRoot* assigned,const int* count,float* means,int* visits) {
    // Four fragments may arrive in any order. The final producer gives its
    // game actual training features and makes the device slot available.
    const int i=blockIdx.x/4,part=blockIdx.x%4;
    if(i>=*count) return;
    const auto job=assigned[i];
    const int first=job.budget*part/4, end=job.budget*(part+1)/4;
    Range fragment{values+rows[job.game*stride],first};
    if (!acceptScoredLeaves(pool,tables,pool.leases[job.game],fragment,end-first)) return;
    if (!threadIdx.x && !takeRootResult(pool.results,job.game,job.decision.ordinal)) asm volatile("trap;");
    __syncthreads();
    for (int b=threadIdx.x; b<public_buttons; b+=blockDim.x) {
        const int i=job.game*public_buttons+b;
        means[i]=pool.results.mean[i];
        visits[i]=pool.results.visits[i];
    }
    __syncthreads();
    if (!threadIdx.x) finishRootRead(pool.results,job.game,job.decision.ordinal);
}
}
extern "C" int open_scored_collector(void** handle,int games,int cap,float* mean,int* visits,cudaStream_t stream) {
    *handle=nullptr;
    auto* r=new Runtime;
    auto& p=r->pool;p.games=p.slots=games;
    auto& out=p.results;r->model_means=mean;r->model_visits=visits;
    try {
        r->allocate(p.requests,games);r->allocate(p.pending,(games+31)/32);r->allocate(p.free_slots,(games+31)/32);
        r->allocate(p.game_state,games);r->allocate(p.slot_state,games);r->allocate(p.leases,games);r->allocate(p.next_game,1);
        r->allocate(out.leaf_ticket,size_t(games)*cap);r->allocate(out.value,size_t(games)*cap);
        r->allocate(out.remaining,games);r->allocate(out.ready,games);
        r->allocate(out.available,(games+31)/32);
        r->allocate(out.mean,games*public_buttons);r->allocate(out.visits,games*public_buttons);
        r->tables.budget_capacity=cap;r->allocate(r->tables.public_order,games*public_buttons);
        r->allocate(r->tables.action_count,games);r->allocate(r->assigned,games);r->allocate(r->count,1);
        rollout_open_root_pool<<<(games+127)/128,128,0,stream>>>(p,cap);
        auto rc=cudaGetLastError();if(rc!=cudaSuccess) throw rc;
    } catch(cudaError_t rc) {delete r;return rc;}
    *handle=r;return cudaSuccess;
}
extern "C" int collect_scored(void* handle,const int* rows,const float* values,U64 ordinal,cudaStream_t stream) {
    auto& r=*static_cast<Runtime*>(handle);const int games=r.pool.games;
    postRows<<<games,32,0,stream>>>(r.pool,rows,ordinal,r.model_means,r.model_visits);
    rollout_assign_roots<<<1,32,0,stream>>>(r.pool,r.assigned,r.count);
    bindRows<<<games,32,0,stream>>>(r.pool,r.tables,rows,r.assigned,r.count);
    deliver<<<4*games,128,0,stream>>>(r.pool,r.tables,rows,values,r.assigned,r.count,r.model_means,r.model_visits);
    return cudaGetLastError();
}
extern "C" void close_scored_collector(void* handle) {delete static_cast<Runtime*>(handle);}
