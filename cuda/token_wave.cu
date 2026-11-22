// Whole-game token actor search. Reuse the trained simulator's hidden-world sampler and action codec.
#define STS_TOKEN_WAVE_ONLY
#include "rules_entry.cu"
#include "compact-observation-device.h"

using Word = unsigned long long;
using Battle = sts::BattleContext;
constexpr int buttons = 198;
static_assert(sizeof(Battle) == 16864);
static_assert(sts::Deck::MAX_SIZE == 96);

extern "C" __global__ void token_start(unsigned char* roots, unsigned char* states, const int* owners,
        const unsigned* first, const Word* semantic, const Word* worlds, const int* root_prefix,
        Word* rng, int* prefix, int* counters, int n) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    int root = owners[i];
    auto& b = *new(states+i*sizeof(Battle)) Battle(*reinterpret_cast<Battle*>(roots+root*sizeof(Battle)));
    const auto* world = worlds+i*5;
    sts::search::noslRedeterminize(b,world[0]);
    for (int j=0;j<4;++j) rng[i*4+j]=world[j+1];
    prefix[i]=root_prefix[root];
    unsigned bits=first[i];
    if ((bits>>29)<5) bits=battle_actions::resolve(b,bits,semantic[i]);
    int* stats=counters+i*3;
    stats[0]=1;
    stats[1]=deck_chain::execute(bits,b,prefix[i]);
    stats[2]=0;
}

template<class Pile>
inline void token_pile(const Pile& pile, float* upgraded, float* levels) {
    for (const auto& c:pile) {
        int up=c.getUpgradeCount(), id=int(c.id);
        upgraded[id]+=up>0;
        levels[id]+=up;
    }
}

// Keep the deep simulator callback stack separate from the packed public observation.
extern "C" __global__ void token_forced(unsigned char* states,const int* lanes,int* prefix,
        int* counters,int depth_limit,int n) {
    int row=blockIdx.x*blockDim.x+threadIdx.x;
    if(row>=n)return;
    int i=lanes[row];
    auto& b=*reinterpret_cast<Battle*>(states+i*sizeof(Battle));
    int* st=counters+i*3;
    while (b.outcome==sts::Outcome::UNDECIDED && st[0]<depth_limit) {
        unsigned bits;
        {
            auto actions=sts::search::autoregressiveActions(b,prefix[i]);
            device_state::require(actions.size()>0);
            if(actions.size()!=1)return;
            bits=actions[0].bits;
        }
        st[0]++;
        st[1]+=deck_chain::execute(bits,b,prefix[i]);
    }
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
        auto actions=sts::search::autoregressiveActions(b,prefix[i]);
        device_state::require(actions.size()>0);
        counts[row]=actions.size();
        for(const auto& a:actions) {
            int id=sts::search::jointActionId(a,b)-sts::search::kJointEnd;
            device_state::require(id>=0&&id<buttons);
            bits[id]=a.bits;
        }
    }
    int kind=int(b.outcome);
    if(!kind && st[0]>=depth_limit)kind=4;
    status[row]=kind;
    if(kind==2)return;
    if(!kind)draw[row]=paired_pcg::uniform(rng+4*i);
    const auto packed=compact_leaf::pack(b);
    for(int j=0;j<compact_leaf::kCatSize;++j)cats[row*compact_leaf::kCatSize+j]=packed.categorical[j];
    for(int j=0;j<compact_leaf::kFloatSize;++j)scalars[row*compact_leaf::kFloatSize+j]=packed.scalars[j];
    auto* data=piles+row*6*compact_leaf::kCardIds;
    for(int j=0;j<6*compact_leaf::kCardIds;++j)data[j]=0.f;
    const int C=compact_leaf::kCardIds;
    token_pile(b.cards.drawPile,data,data+3*C);
    token_pile(b.cards.discardPile,data+C,data+4*C);
    token_pile(b.cards.exhaustPile,data+2*C,data+5*C);
    deck_chain::permanent_state(b,misc+row*sts::Deck::MAX_SIZE);
}

extern "C" __global__ void token_apply(unsigned char* states,const int* lanes,const int* bits,
        int* prefix,int* counters,int n) {
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=n)return;
    int i=lanes[j];
    auto& b=*reinterpret_cast<Battle*>(states+i*sizeof(Battle));
    counters[i*3]++;
    counters[i*3+1]+=deck_chain::execute(unsigned(bits[j]),b,prefix[i]);
    counters[i*3+2]++;
}

extern "C" __global__ void token_free(unsigned char* states,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)reinterpret_cast<Battle*>(states+i*sizeof(Battle))->~BattleContext();
}
