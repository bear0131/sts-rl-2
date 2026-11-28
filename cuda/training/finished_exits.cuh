// Input descriptors belong to physical search slots: generation, logical owner,
// destination leaf offset, and whether a permanent card can change in this root.
// Call on the rule producer's stream, after it has updated rootDone and before
// retiring the battle pages. A launch may publish zero, one, or many whole roots.
namespace training_battle {
struct TeacherResources {
    float* row;
    __device__ float& operator[](int i) const {
        // Public teacher order: owner, HP, maximum HP, gold, outcome flags,
        // five potions, relic counters, and permanent deck data.
        if (i < 2) return row[1+i];
        if (i < 7) return row[4+i];
        if (i < 10) return row[i-4];
        return row[1+i];
    }
};
}
extern "C" __global__ void deck_finished_exits(unsigned char* arena, const long long* roots,
    const long long* generations, const int* budgets, const int* rootDone, const int* outcomes,
    const unsigned long long* weights, const int* relics, const float* counters, const float* fixedCounters,
    const float* initialMisc, long long* published, int* packetRows, long long* leafIds, float* features,
    int slots, int budgetCapacity, int miscWidth) {
    int slot=blockIdx.x;
    if (slot>=slots) return;
    __shared__ int active, start, prefix[32];
    const long long* root=roots+4*slot;
    int budget=budgets[slot], t=threadIdx.x, lane=t&31, warp=t/32;
    // Only the first thread reads or writes the generation receipt. Every
    // other thread, including late warps, follows the same CTA decision.
    if (!t) {
        active = root[1]>=0 && generations[slot]==root[0] && published[slot]!=root[0] &&
                 budget>0 && rootDone[slot]==budget;
        if (active) {
            device_state::require(budget<=budgetCapacity && budgetCapacity<=1024 && !(blockDim.x%32));
            published[slot]=root[0];
        }
    }
    __syncthreads();
    if (!active) return;
    const int warps=(budget+31)/32, base=slot*budgetCapacity;
    for (int w=warp;w<warps;w+=blockDim.x/32) {
        int leaf=32*w+lane;
        int outcome=leaf<budget ? outcomes[base+leaf] : -1;
        unsigned mask=__ballot_sync(~0u,outcome==1 || outcome==3);
        if(!lane) prefix[w]=__popc(mask);
    }
    __syncthreads();
    if(!t) {
        int total=0;
        for(int w=0;w<warps;++w) {
            int count=prefix[w]; prefix[w]=total; total+=count;
        }
        start=atomicAdd(packetRows,total);
    }
    __syncthreads();
    constexpr int relicWidth=deck_input::RELIC_WIDTH;
    int width=11+relicWidth+miscWidth;
    for(int w=warp;w<warps;w+=blockDim.x/32) {
        int leaf=32*w+lane, job=base+leaf;
        int outcome=leaf<budget ? outcomes[job] : -1;
        bool won=outcome==1 || outcome==3;
        unsigned mask=__ballot_sync(~0u,won);
        if(!won) continue;
        int row=start+prefix[w]+__popc(mask&((1u<<lane)-1));
        leafIds[row]=root[2]+leaf;
        float* out=features+size_t(row)*width;
        out[0]=float(root[1]);
        const auto& battle=*reinterpret_cast<const sts::BattleContext*>(packed_address(arena,job));
        const int* ids=relics+slot*relicWidth;
        training_battle::writeExitResources(battle,weights,ids,counters+slot*relicWidth,
                                             training_battle::TeacherResources{out});
        for(int c=0;c<relicWidth;++c) {
            float fixed=fixedCounters[ids[c]];
            if(fixed>=0) out[11+c]=fixed;
        }
        float* misc=out+11+relicWidth;
        for(int c=0;c<miscWidth;++c) misc[c]=initialMisc[size_t(slot)*miscWidth+c];
        if(root[3]) {
            for(const auto& card:battle.cards.drawPile) deck_misc_card(card,misc,miscWidth);
            for(const auto& card:battle.cards.discardPile) deck_misc_card(card,misc,miscWidth);
            for(const auto& card:battle.cards.exhaustPile) deck_misc_card(card,misc,miscWidth);
            for(int i=0;i<battle.cards.cardsInHand;++i) deck_misc_card(battle.cards.hand[i],misc,miscWidth);
        }
    }
}
