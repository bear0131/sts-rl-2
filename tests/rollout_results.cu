// Replay scored leaves from the original sampler with no per-step CPU calls.
// A held Boss leaf prevents only its game from issuing its next recorded root.
#include <cuda_runtime.h>
#include "root_results.cuh"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace sts::rollout;
namespace {
struct Record { int game, ordinal, budget, actions, first_action, first_leaf, next=-1; };
struct Button { int id; float mean; };
struct Trace {
    std::vector<Record> records;
    std::vector<Button> buttons;
    std::vector<ScoredLeaf> leaves;
    std::array<int,128> head, tail;
    int held=-1;
    Trace() { head.fill(-1); tail.fill(-1); }
    void add(Record r, const std::vector<int>& order, const std::vector<float>& means, const std::vector<float>& values) {
        int i=int(records.size());
        if (r.game<0 || r.game>=128 || r.ordinal<0 || r.budget<1 || r.budget>1024 ||
            r.actions<2 || r.actions>public_buttons) throw std::runtime_error("invalid recorded root");
        auto& previous=tail[r.game];
        if (previous<0) head[r.game]=i;
        else {
            if (records[previous].ordinal>=r.ordinal) throw std::runtime_error("out-of-order game");
            records[previous].next=i;
        }
        previous=i;
        r.first_action=int(buttons.size()); r.first_leaf=int(leaves.size());
        records.push_back(r);
        std::array<bool,public_buttons> used{};
        for (int a=0; a<r.actions; ++a) {
            if (order[a]<0 || order[a]>=public_buttons || used[order[a]]) throw std::runtime_error("invalid public button");
            used[order[a]]=true;
            buttons.push_back({order[a],means[a]});
        }
        for (int j=r.budget-1; j>=0; --j) leaves.push_back({j,values[j]});
        if (held<0 && r.budget==1024) held=i;
    }
};
template<class T> void read(std::ifstream& file,T* data,size_t count) {
    if (!file.read(reinterpret_cast<char*>(data),count*sizeof(T))) throw std::runtime_error("truncated capture");
}
Trace load(const char* path) {
    Trace tr;
    std::ifstream f(path,std::ios::binary);
    char magic[8]; read(f,magic,8);
    if (std::memcmp(magic,"STSLEAF1",8)) throw std::runtime_error("capture format");
    while (f.peek()!=EOF) {
        int h[4]; read(f,h,4);
        if (h[2]<=0 || h[2]>1024 || h[3]<2 || h[3]>public_buttons) throw std::runtime_error("bad dimensions");
        std::vector<int> ids(h[3]); std::vector<float> means(h[3]), values(h[2]);
        read(f,ids.data(),ids.size()); read(f,means.data(),means.size()); read(f,values.data(),values.size());
        tr.add({h[0],h[1],h[2],h[3]},ids,means,values);
    }
    return tr;
}
Trace fixture() {
    Trace tr;
    for (int step=0;step<19;++step) for (int g=0;g<37;++g) {
        const int n=g==2?1024:(g%5?67:2);
        std::vector<int> ids{57,3,104}; std::vector<float> means(3),values(n);
        for (int j=0;j<n;++j) values[j]=j%9==0?0x1p-100f:(j%7==0?-1.f:float(j+g)/129.f);
        for (int a=0;a<std::min(3,n);++a) {
            double sum=0; int count=0;
            for (int j=a;j<n;j+=3) {sum+=values[j]; ++count;}
            means[a]=float(sum/count);
        }
        tr.add({g,3*step+g,n,3},ids,means,values);
    }
    return tr;
}
void check(cudaError_t e) { if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
struct Memory {
    std::vector<void*> items;
    template<class T> T* alloc(size_t n) {
        T* p; check(cudaMalloc(&p,n*sizeof(T))); items.push_back(p); return p;
    }
    template<class T> T* copy(const T* ptr,size_t n) {
        auto* p=alloc<T>(n); check(cudaMemcpy(p,ptr,n*sizeof(T),cudaMemcpyHostToDevice)); return p;
    }
    ~Memory(){for(void* item:items) cudaFree(item);}
};
struct Progress { RootLease held; int roots, games, before, at_release, released, passes; };
struct Issued { RootLease lease; int record; };
struct Replay {
    Record* records; Button* buttons; ScoredLeaf* leaves; int* cursor; Progress* progress;
    Issued* issued;
    int held,total,active_games;
};
__device__ void post(RootAdmission pool,Record r) {
    postRoot(pool,{{newLaneKey(568,r.game),U64(r.ordinal)},r.game,r.budget});
}
__global__ void seed(RootAdmission pool,Replay r) {
    int g=threadIdx.x;
    if(g<pool.games && r.cursor[g]>=0) post(pool,r.records[r.cursor[g]]);
}
__global__ void install(RootAdmission pool,RootTables tables,ReadyRoot* assigned,const int* count,Replay r) {
    const int i=blockIdx.x,t=threadIdx.x;
    if(i>=*count) return;
    const auto job=assigned[i]; const int index=r.cursor[job.game];
    const auto rec=r.records[index];
    if(job.decision.ordinal!=rec.ordinal || job.budget!=rec.budget) asm volatile("trap;");
    if(!t) {
        tables.action_count[job.arena]=rec.actions;
        r.issued[i]={pool.leases[job.game],index};
        if(index==r.held) {
            r.progress->held=pool.leases[job.game];
            r.progress->before=r.progress->roots;
        }
    }
    for(int a=t;a<rec.actions;a+=32)
        tables.public_order[job.arena*public_buttons+a]=r.buttons[rec.first_action+a].id;
    armRootResults(pool,job,tables.budget_capacity);
}
__device__ void consumeReady(RootAdmission pool,Replay r,int index);
__global__ void pieces(RootAdmission pool,RootTables tables,const int* count,Replay r) {
    const int i=blockIdx.x/3, part=blockIdx.x%3;
    if(i>=*count) return;
    const auto issued=r.issued[i];
    const int index=issued.record;
    const auto rec=r.records[index]; const int half=rec.budget/2;
    const int start=part==1?half:0;
    const int n=part==1?rec.budget-half-int(index==r.held):half;
    // Two different CTAs deliberately return the first fragment.
    if (acceptScoredLeaves(pool,tables,issued.lease,r.leaves+rec.first_leaf+start,n))
        consumeReady(pool,r,index);
}
__device__ void consumeReady(RootAdmission pool,Replay r,int index) {
    const auto rec=r.records[index];
    const int g=rec.game,t=threadIdx.x;
    if(!t && (!takeRootResult(pool.results,g,rec.ordinal) || r.cursor[g]!=index)) asm volatile("trap;");
    __syncthreads();
    __shared__ int expected[public_buttons]; __shared__ float mean[public_buttons];
    for(int a=t;a<public_buttons;a+=blockDim.x) {expected[a]=0; mean[a]=0;}
    __syncthreads();
    for(int a=t;a<min(rec.actions,rec.budget);a+=blockDim.x) {
        const auto b=r.buttons[rec.first_action+a];
        expected[b.id]=1+(rec.budget-1-a)/rec.actions; mean[b.id]=b.mean;
    }
    __syncthreads();
    for(int a=t;a<public_buttons;a+=blockDim.x) {
        const int dest=g*public_buttons+a;
        if(pool.results.visits[dest]!=expected[a] || __float_as_uint(pool.results.mean[dest])!=__float_as_uint(mean[a]))
            asm volatile("trap;");
    }
    __syncthreads();
    if(!t) {
        finishRootRead(pool.results,g,rec.ordinal);
        r.cursor[g]=rec.next;
        atomicAdd(&r.progress->roots,1);
        if(rec.next>=0) post(pool,r.records[rec.next]); else atomicAdd(&r.progress->games,1);
    }
}
__global__ void releaseHeld(RootAdmission pool,RootTables tables,Replay r) {
    if(r.progress->released || r.progress->games!=r.active_games-1 || !r.progress->held.generation) return;
    const auto rec=r.records[r.held];
    if(r.cursor[rec.game]!=r.held) asm volatile("trap;");
    if(!acceptScoredLeaves(pool,tables,r.progress->held,r.leaves+rec.first_leaf+rec.budget-1,1)) asm volatile("trap;");
    if(!threadIdx.x) {r.progress->at_release=r.progress->roots;r.progress->released=1;}
    __syncthreads();
    consumeReady(pool,r,r.held);
}
__global__ void repeat(Replay r,cudaGraphConditionalHandle h) {
    if(++r.progress->passes>2*r.total+8) asm volatile("trap;");
    cudaGraphSetConditional(h,r.progress->roots<r.total);
}
template<class F, class... A> void node(cudaGraph_t graph,cudaGraphNode_t& tail,F f,int blocks,int threads,A... a) {
    void* args[]={static_cast<void*>(&a)...};
    cudaKernelNodeParams p{}; p.func=reinterpret_cast<void*>(f);p.gridDim=dim3(blocks);p.blockDim=dim3(threads);p.kernelParams=args;
    const auto before=tail;
    check(cudaGraphAddKernelNode(&tail,graph,before?&before:nullptr,before?1:0,&p));
}
void run(const Trace& tr) {
    constexpr int games=128,slots=9,cap=1024;
    if(tr.held<0) throw std::runtime_error("no Boss root");
    Memory m; RootAdmission p{}; p.games=games;p.slots=slots;
    p.requests=m.alloc<RootRequest>(games);p.pending=m.alloc<U32>((games+31)/32);p.free_slots=m.alloc<U32>(1);
    p.game_state=m.alloc<U64>(games);p.slot_state=m.alloc<U64>(slots);p.leases=m.alloc<RootLease>(games);p.next_game=m.alloc<int>(1);
    p.results={m.alloc<U64>(slots*cap),m.alloc<float>(slots*cap),m.alloc<int>(slots),
               m.alloc<float>(games*public_buttons),m.alloc<int>(games*public_buttons),m.alloc<U64>(games),
               m.alloc<U32>((games+31)/32)};
    RootTables tbl{};tbl.action_count=m.alloc<int>(slots);tbl.public_order=m.alloc<int>(slots*public_buttons);tbl.budget_capacity=cap;
    Progress initial{};auto* progress=m.copy(&initial,1);
    int active=int(std::count_if(tr.head.begin(),tr.head.end(),[](int i){return i>=0;}));
    Replay r{m.copy(tr.records.data(),tr.records.size()),m.copy(tr.buttons.data(),tr.buttons.size()),
             m.copy(tr.leaves.data(),tr.leaves.size()),m.copy(tr.head.data(),games),progress,m.alloc<Issued>(slots),
             tr.held,int(tr.records.size()),active};
    ReadyRoot* jobs=m.alloc<ReadyRoot>(slots);int* n=m.alloc<int>(1);
    rollout_open_root_pool<<<1,games>>>(p,cap);seed<<<1,games>>>(p,r);check(cudaGetLastError());
    cudaGraph_t graph;cudaGraphExec_t exec;cudaGraphConditionalHandle h;cudaGraphNode_t loop,tail=nullptr;
    check(cudaGraphCreate(&graph,0));check(cudaGraphConditionalHandleCreate(&h,graph,1,cudaGraphCondAssignDefault));
    cudaGraphNodeParams cond{};cond.type=cudaGraphNodeTypeConditional;cond.conditional.type=cudaGraphCondTypeWhile;
    cond.conditional.handle=h;cond.conditional.size=1;check(cudaGraphAddNode(&loop,graph,nullptr,0,&cond));
    auto body=cond.conditional.phGraph_out[0];
    node(body,tail,rollout_assign_roots,1,32,p,jobs,n);
    node(body,tail,install,slots,32,p,tbl,jobs,n,r);
    node(body,tail,pieces,slots*3,128,p,tbl,n,r);
    node(body,tail,releaseHeld,1,128,p,tbl,r);
    node(body,tail,repeat,1,1,r,h);
    check(cudaGraphInstantiate(&exec,graph,0));check(cudaGraphLaunch(exec,nullptr));check(cudaDeviceSynchronize());
    Progress done{};check(cudaMemcpy(&done,progress,sizeof(done),cudaMemcpyDeviceToHost));
    int suffix=0;for(int i=tr.held;i>=0;i=tr.records[i].next) ++suffix;
    if(done.roots!=r.total || done.games!=active || done.at_release!=r.total-suffix || !done.released ||
       done.at_release<=done.before) throw std::runtime_error("held root or unrelated game did not progress independently");
    std::printf("{\"games\":%d,\"roots\":%d,\"leaves\":%zu,\"held_game\":%d,\"held_step\":%d,\"held_budget\":%d,"
                "\"other_roots_completed_during_hold\":%d,\"passes\":%d}\n",active,done.roots,tr.leaves.size(),
                tr.records[tr.held].game,tr.records[tr.held].ordinal,tr.records[tr.held].budget,done.at_release-done.before,done.passes);
    check(cudaGraphExecDestroy(exec));check(cudaGraphDestroy(graph));
}
}
int main(int argc,char** argv) {
    int devices=0; const auto status=cudaGetDeviceCount(&devices);
    if(status==cudaErrorNoDevice || (status==cudaSuccess&&!devices)) return 77;
    try { check(status); run(argc==2?load(argv[1]):fixture()); }
    catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 1;}
}
