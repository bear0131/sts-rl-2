// Whole-game token actor search. Reuse the trained simulator's hidden-world sampler and action codec.
#define STS_TOKEN_WAVE_ONLY
#include "rules_entry.cu"
#include "compact-observation-device.h"

using Word = unsigned long long;
using Battle = sts::BattleContext;
constexpr int buttons = 198;
static_assert(sizeof(Battle) == 16864);
static_assert(sts::Deck::MAX_SIZE == 96);

template<class Pile>
inline void token_pile(const Pile& pile, float* upgraded, float* levels) {
    for (const auto& c:pile) {
        int up=c.getUpgradeCount(), id=int(c.id);
        upgraded[id]+=up>0;
        levels[id]+=up;
    }
}

__noinline__ void token_public_state(Battle& b,int* cats,float* scalars,float* piles,Word* misc) {
    // Use the production observation writer on its destination. The token student
    // needs all three pile histograms as well as the per-card upgrade counts.
    struct Output { int* categorical; float* scalars; int selectionCount; };
    Output packed{cats, scalars, 0};
    for(int j=0;j<compact_leaf::kCatSize;++j)cats[j]=0;
    for(int j=0;j<compact_leaf::kFloatSize;++j)scalars[j]=0.f;
    compact_leaf::packInto<true>(b,packed);
    const int C=compact_leaf::kCardIds;
    for(int j=0;j<6*C;++j)piles[j]=0.f;
    token_pile(b.cards.drawPile,piles,piles+3*C);
    token_pile(b.cards.discardPile,piles+C,piles+4*C);
    token_pile(b.cards.exhaustPile,piles+2*C,piles+5*C);
    deck_chain::permanent_state(b,misc);
}

extern "C" __global__ void token_frame(unsigned char* states,const int* lanes,int* prefix,
        int* counters,int* status,int* action_bits,int* cats,float* scalars,float* piles,
        Word* misc,int* counts,double* draw,Word* rng,int depth_limit,int n) {
    int row=blockIdx.x*blockDim.x+threadIdx.x;
    if(row>=n)return;
    int i=lanes[row];
    auto& b=*reinterpret_cast<Battle*>(states+i*sizeof(Battle));
    int* st=counters+i*3;
    int* bits=action_bits+row*buttons;
    for(int j=0;j<buttons;++j)bits[j]=-1;
    counts[row]=0;
    if (b.outcome==sts::Outcome::UNDECIDED) {
        auto actions=sts::search::autoregressiveActions(b,prefix[i]&split_target::hand_mask);
        device_state::require(actions.size()>0);
        for(const auto& a:actions) {
            int id=sts::search::jointActionId(a,b)-sts::search::kJointEnd;
            device_state::require(id>=0&&id<buttons);
            unsigned choice=a.bits;id=split_target::project(id,prefix[i],choice);
            if(id<0)continue;
            if(bits[id]==-1)++counts[row];
            bits[id]=int(choice);
        }
    }
    int kind=int(b.outcome);
    if(!kind && st[0]>=depth_limit)kind=4;
    status[row]=kind;
    if(kind==2)return;
    if(!kind)draw[row]=paired_pcg::uniform(rng+4*i);
    token_public_state(b,cats+row*compact_leaf::kCatSize,scalars+row*compact_leaf::kFloatSize,
                       piles+row*6*compact_leaf::kCardIds,misc+row*sts::Deck::MAX_SIZE);
}

// Observe states owned by the existing paged BattlePool. That pool owns all
// scheduling, random draws, game actions, depth accounting and reclamation.
__noinline__ int token_copy_actions(Battle& b,int selection,unsigned* bits) {
    const auto actions=sts::search::autoregressiveActions(b,selection);
    int count=actions.size();
    device_state::require(count>0 && count<=buttons);
    for(int i=0;i<count;++i)bits[i]=actions[i].bits;
    return count;
}

__noinline__ int token_pool_buttons(Battle& b,int selection,int* dense,unsigned* bits,int* ids) {
    // The rules use an inline vector of up to 2,048 actions. Release its stack
    // frame before jointActionId enters the game's nested card-choice callbacks.
    int count=token_copy_actions(b,selection,bits);
    if(count==1)return 1;
    for(int j=0;j<buttons;++j)dense[j]=-1;
    for(int i=0;i<count;++i){
        int id=sts::search::jointActionId(sts::search::Action(bits[i]),b)-sts::search::kJointEnd;
        device_state::require(id>=0 && id<buttons && dense[id]==-1);
        dense[id]=int(bits[i]);
    }
    int out=0;
    for(int j=0;j<buttons;++j)if(dense[j]!=-1){bits[out]=unsigned(dense[j]);ids[out++]=j;}
    return count;
}

extern "C" __global__ void token_pool_observe(const Word* pages,const int* live,const int* dispatch,
        const int* selections,int* meta,unsigned* packed_bits,int* button_ids,int* dense_bits,
        int* cats,float* scalars,float* piles,Word* misc,int* status,int leaves,int capacity) {
    int row=blockIdx.x*blockDim.x+threadIdx.x;
    if(row>=capacity)return;
    int* m=meta+4*row;
    m[0]=m[1]=m[3]=0; m[2]=row*buttons;
    if(row>=*dispatch)return;
    int job=live[row];
    auto& b=*reinterpret_cast<Battle*>(pages[job]);
    status[row]=int(b.outcome);
    if(!leaves)device_state::require(b.outcome==sts::Outcome::UNDECIDED);
    if(b.outcome==sts::Outcome::UNDECIDED){
        int offset=row*buttons;
        m[0]=token_pool_buttons(b,selections[job],dense_bits+offset,packed_bits+offset,button_ids+offset);
        m[3]=1;
        if(m[0]==1){
            if(!leaves)return;
            int* dense=dense_bits+offset;
            for(int j=0;j<buttons;++j)dense[j]=-1;
            int id=sts::search::jointActionId(sts::search::Action(packed_bits[offset]),b)-sts::search::kJointEnd;
            device_state::require(id>=0 && id<buttons);
            dense[id]=int(packed_bits[offset]);
        }
    }
    token_public_state(b,cats+row*compact_leaf::kCatSize,scalars+row*compact_leaf::kFloatSize,
                       piles+row*6*compact_leaf::kCardIds,misc+row*sts::Deck::MAX_SIZE);
}

extern "C" __global__ void token_free(unsigned char* states,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)reinterpret_cast<Battle*>(states+i*sizeof(Battle))->~BattleContext();
}
