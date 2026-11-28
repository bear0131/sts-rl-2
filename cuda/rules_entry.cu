#include "device_std.h"
#include "src/combat/Actions.cpp"
#include "src/combat/BattleContext.cpp"
#include "src/combat/CardInstance.cpp"
#include "src/combat/CardManager.cpp"
#include "src/combat/CardQueue.cpp"
#include "src/combat/Monster.cpp"
#include "src/combat/MonsterGroup.cpp"
#include "src/combat/MonsterMoveDamage.cpp"
#include "src/combat/MonsterSpecific.cpp"
#include "src/combat/Player.cpp"
#include "src/game/Game.cpp"
#include "src/game/Card.cpp"
#include "src/sim/search/Action.cpp"
#include "src/sim/search/Nosl.cpp"
#ifdef STS_TRAINING_BATTLE
#include "training_state_codec.h"
#elif defined(STS_FULL480_DECK)
#include "native/include/state_codec.h"
#else
#include "state_codec.h"
#endif
#include "device_observation.h"
#include "small_features.cuh"
#include "src/sim/search/PlayoutEntities.cpp"


#include "bridge_common.h"

#include "small_redeterminize.cuh"
constexpr int POLICY_STATS=12;
#ifdef STS_FULL480_DECK
#include "split_targets.cuh"
#include "training/permanent_state.cuh"
#ifdef STS_NORMAL_TURNS
#include "training/normal_turn.cuh"
#ifdef STS_POLICY_TURNS
#include "training/policy_turn.cuh"
#endif
inline void publish_branch_turn(sts::BattleContext& b, int prefix, bool alive) {
#ifdef STS_POLICY_TURNS
 training_battle::policy_turn(b).publish(b,prefix,alive);
#else
 training_battle::publish_turn(b,prefix,alive);
#endif
}
#endif
namespace paired_pcg {
inline unsigned long long next(unsigned long long*s){
 const unsigned long long lo=s[0],hi=s[1],ml=0x4385df649fccf645ull,mh=0x2360ed051fc65da4ull;
 const unsigned long long product=lo*ml,next=product+s[2];
 s[0]=next;s[1]=hi*ml+lo*mh+__umul64hi(lo,ml)+s[3]+(next<product);
 const unsigned long long x=s[1]^s[0];const unsigned r=s[1]>>58;
 return (x>>r)|(x<<((-r)&63));
}
inline double uniform(unsigned long long*s){return double(next(s)>>11)*0x1.0p-53;}
}
namespace deck_chain {
inline bool select_source(unsigned bits,int&prefix){
 if((bits>>29)==7){
  const unsigned group=bits&0xffff;
  device_state::require(prefix==split_target::mode && group<15);
  prefix|=int(group+1)<<10; return true;
 }
 const sts::search::Action action(bits);
 if(action.getActionType()==sts::search::kSelectNext){prefix|=1<<action.getSourceIdx();return true;}
 return false;
}
__noinline__ bool execute(unsigned bits,sts::BattleContext&s,int&prefix){
 if(select_source(bits,prefix))return false;
 const sts::search::Action action(bits);
#ifdef STS_POLICY_TURNS
 auto& turn=training_battle::policy_turn(s);
 if (turn.normal.upgrade_levels && action.getActionType()==sts::search::ActionType::CARD) {
    const int source=action.getSourceIdx(), before=s.cards.cardsInHand;
    device_state::require(source>=0 && source<before);
    const sts::CardQueueItem item(s.cards.hand[source],action.getTargetIdx(),s.player.energy);
    s.addToBotCard(item);
    s.inputState=sts::InputState::EXECUTING_ACTIONS;
    training_battle::QuietEffect effect;
    if (s.cardQueue.size==1 && training_battle::preparePlainCard(s,s.cardQueue.front(),effect)) {
        // The engine removes the first matching instance ID. On restored
        // hands with duplicate IDs its removal can differ from this source.
        bool same_source=true;
        for (int j=0;j<source;++j) same_source &= s.cards.hand[j].uniqueId!=item.card.uniqueId;
        training_battle::settlePlainCard(s,effect);
        if (same_source && s.cards.cardsInHand==before-1) turn.after_quiet_card(s,source);
        else turn.normal.upgrade_levels=0;
    } else {
        turn.normal.upgrade_levels=0;
        s.executeRemainingRules();
    }
    prefix&=split_target::mode;
    return true;
 }
 turn.normal.upgrade_levels=0;
#endif
 if(action.getActionType()==sts::search::kSelectStop)sts::search::Action(sts::search::ActionType::MULTI_CARD_SELECT,prefix&split_target::hand_mask).execute(s);
 else action.execute(s);
 prefix&=split_target::mode;return true;
}
inline void context_changed(const sts::BattleContext&s,int i,int root,unsigned long long*previous,int*dirty,const int*enabled){
 if(!enabled[root])return;
 unsigned long long current[sts::Deck::MAX_SIZE];permanent_state(s,current);
 for(int j=0;j<sts::Deck::MAX_SIZE;++j){auto&old=previous[i*sts::Deck::MAX_SIZE+j];if(old!=current[j]){old=current[j];dirty[i]=1;}}
}
inline int only_target(const sts::BattleContext& s){
 int target=-1;
 for(int i=0;i<s.monsters.monsterCount;++i)if(s.monsters.arr[i].isTargetable()){
  if(target>=0)return -1;
  target=i;
 }
 return target;
}
// A normal, zero-energy state can still play free cards or drink a potion.
// Leave ambiguous cases to the complete action enumerator in the observer.
inline bool forced_end_turn(const sts::BattleContext& s){
 if(s.inputState!=sts::InputState::PLAYER_NORMAL || s.player.energy!=0)return false;
 if(s.player.cardsPlayedThisTurn>=device_state::TURN_CARD_LIMIT)return true;
 if(s.isCardPlayAllowed())
  for(int j=0;j<s.cards.cardsInHand;++j)if(s.cards.hand[j].canUseOnAnyTarget(s))return false;
 for(int j=0;j<s.potionCapacity;++j){
  const auto p=s.potions[j];
  if(p!=sts::Potion::INVALID && p!=sts::Potion::EMPTY_POTION_SLOT && s.canDrinkPotion(j))return false;
 }
 return true;
}
}
extern "C" __global__ void paired_pcg_probe(unsigned long long*state,unsigned long long*out,int count,int draws){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=count)return;
 for(int j=0;j<draws;++j)out[i*draws+j]=paired_pcg::next(state+i*4);
}
#define DECK_START const unsigned long long*paired_words,unsigned long long*pcg,int*prefix,const int*root_prefix,unsigned long long*context_hash,int*context_dirty,const int*context_roots,
#define DECK_STEP unsigned long long*pcg,int*prefix,unsigned long long*context_hash,int*context_dirty,const int*context_roots,const int*root_stop_turn,
#define DECK_DYNAMIC ,unsigned long long*pcg,int*prefix,unsigned long long*context_hash,int*context_dirty,const int*context_roots,const int*root_stop_turn
#define DECK_HORIZON(root) ,root_stop_turn[root]
#else
#define DECK_START
#define DECK_STEP
#define DECK_DYNAMIC
#define DECK_HORIZON(root)
#endif
#include "public_action.h"

// Keep action enumeration and semantic validation out of the execution frame.
// Their temporary vectors must be destroyed before nested game callbacks execute.
namespace battle_actions {
__noinline__ bool legal(const sts::BattleContext &state,unsigned bits){
 for(auto action:device_state::legal_actions(state))if(action.bits==bits)return true;
 return false;
}
__noinline__ unsigned resolve(const sts::BattleContext &state,unsigned bits,unsigned long long wanted){
 sts::search::Action action(bits);
 if(action.isValidAction(state)&&mirror_semantics::publicActionKey<mirror_semantics::StrongPublicHash>(state,action)==wanted)return bits;
 for(auto candidate:device_state::legal_actions(state)){
  if(mirror_semantics::publicActionKey<mirror_semantics::StrongPublicHash>(state,candidate)==wanted)return candidate.bits;
 }
 device_state::require(false);return 0;
}
}

// Finite root-action-world jobs. All states and queued callbacks belong to this module.
namespace finite_search {
inline double quiet_nan(){union{unsigned long long bits;double value;}v;v.bits=0x7ff8000000000000ull;return v.value;}
inline void finish(const sts::BattleContext&s,unsigned long long*st,int&alive,int&outcome,double&value,int boss,int maximum,int limit,int stop_turn=0){
 outcome=int(s.outcome);

 if(s.outcome!=sts::Outcome::UNDECIDED){
  alive=0;value=boss?(s.outcome==sts::Outcome::PLAYER_VICTORY?1.:0.):double(std::max(0,s.player.curHp))/double(maximum);
  if(s.outcome==sts::Outcome::PLAYER_VICTORY)st[3]=1;
  else if(s.outcome==sts::Outcome::PLAYER_LOSS)st[4]=1;
  else if(s.outcome==sts::Outcome::PLAYER_ESCAPE)st[9]=1;
  else device_state::require(false);
 }else if(stop_turn>0&&s.turn>=stop_turn){alive=0;value=quiet_nan();st[6]=1;}
 else if(st[7]>=static_cast<unsigned long long>(limit)){alive=0;value=quiet_nan();st[5]=1;}
 else {alive=1;value=quiet_nan();}
}
}
// Persistent root segments. Root and chain objects share one owning module.
namespace stream_search {
__device__ void finish(const sts::BattleContext&s,unsigned long long*st,int&alive,int&outcome,double&value,int boss,int maximum,int limit,int*done,int stop_turn=0){
 finite_search::finish(s,st,alive,outcome,value,boss,maximum,limit,stop_turn);
 if(!alive)atomicAdd(done,1);
}
}
extern "C" __global__ void stream_clear(unsigned char*arena,int*constructed,int*alive,int*root_ids,int count,int budget_cap){
 int k=blockIdx.x*blockDim.x+threadIdx.x;if(k>=count*budget_cap)return;
 int i=root_ids[k/budget_cap]*budget_cap+k%budget_cap;
 device_state::require(!alive[i]);
 if(constructed[i]){reinterpret_cast<sts::BattleContext*>(arena+i*sizeof(sts::BattleContext))->~BattleContext();constructed[i]=0;}
}
extern "C" __global__ void stream_load(unsigned char*roots,int*constructed,int*root_ids,unsigned long long*words,int*lengths,int count){
 int k=blockIdx.x*blockDim.x+threadIdx.x;if(k>=count)return;int r=root_ids[k];
 auto*address=roots+r*sizeof(sts::BattleContext);
 if(constructed[r])reinterpret_cast<sts::BattleContext*>(address)->~BattleContext();
 auto&s=*new(address)sts::BattleContext{};
 device_state::Archive<true> a{words+k*8192,lengths[k]};a.field(s);device_state::require(a.at==lengths[k]);
 device_state::require(s.outcome==sts::Outcome::UNDECIDED&&(s.inputState==sts::InputState::PLAYER_NORMAL||s.inputState==sts::InputState::CARD_SELECT));
 constructed[r]=1;
}
#ifndef STS_TOKEN_WAVE_ONLY
extern "C" __global__ void stream_start(unsigned char*roots,unsigned char*arena,int*root_ids,unsigned long long*job_generation,
 unsigned long long*root_generation,unsigned long long*root_nonce,int*budgets,int*action_counts,unsigned*ordered_bits,
 unsigned long long*stats,int*constructed,int*alive,unsigned long long*world_seeds,unsigned long long*policy_seeds,unsigned*initial_bits,
 int count,int budget_cap,int action_cap){
 int k=blockIdx.x*blockDim.x+threadIdx.x;if(k>=count*budget_cap)return;
 int r=root_ids[k/budget_cap],j=k%budget_cap,i=r*budget_cap+j;
 device_state::require(!constructed[i]&&!alive[i]);
 if(j>=budgets[r])return;
 int na=action_counts[r];device_state::require(na>0&&na<=action_cap);
 auto&root=*reinterpret_cast<sts::BattleContext*>(roots+r*sizeof(sts::BattleContext));
 auto&s=*new(arena+i*sizeof(sts::BattleContext))sts::BattleContext(root);constructed[i]=1;alive[i]=1;
 auto*st=stats+i*POLICY_STATS;for(int x=0;x<POLICY_STATS;++x)st[x]=0;
 job_generation[i]=root_generation[r];
 unsigned long long seed=sts::search::noslMix(sts::search::noslMix(root_nonce[r])+static_cast<unsigned long long>(j/na));
 world_seeds[i]=seed;policy_seeds[i]=sts::search::noslMix(seed^0x504149524544ull);initial_bits[i]=ordered_bits[r*action_cap+j%na];
 sts::search::smallRedeterminize(s,seed);
}
extern "C" __global__ void stream_begin(unsigned char*arena,int*root_ids,int*budgets,unsigned*initial_bits,unsigned long long*stats,
 int*alive,int*outcomes,double*values,int*root_boss,int*root_maximum,int*root_limits,int*root_done,unsigned long long*ordered_semantic,int*action_counts,unsigned*root_executed,int count,int budget_cap,int action_cap){
 int k=blockIdx.x*blockDim.x+threadIdx.x;if(k>=count*budget_cap)return;int r=root_ids[k/budget_cap],j=k%budget_cap;
 if(j>=budgets[r])return;int i=r*budget_cap+j;
 auto&s=*reinterpret_cast<sts::BattleContext*>(arena+i*sizeof(sts::BattleContext));auto*st=stats+i*POLICY_STATS;
 const unsigned bits=battle_actions::resolve(s,initial_bits[i],ordered_semantic[r*action_cap+j%action_counts[r]]);
 root_executed[i]=bits;sts::search::Action(bits).execute(s);
 stream_search::finish(s,st,alive[i],outcomes[i],values[i],root_boss[r],root_maximum[r],root_limits[r],root_done+r);
}
extern "C" __global__ void stream_snapshot(unsigned char*arena,int*constructed,int*selected,unsigned long long*words,int*meta,unsigned*actions,int count){
 int k=blockIdx.x*blockDim.x+threadIdx.x;if(k>=count)return;int i=selected[k];device_state::require(constructed[i]);
 auto&s=*reinterpret_cast<sts::BattleContext*>(arena+i*sizeof(sts::BattleContext));
 device_state::Archive<false> a{words+k*8192,8192};a.field(s);auto legal=device_state::legal_actions(s);device_state::require(legal.size()<=2048);
 auto*m=meta+k*6;m[0]=a.at;m[1]=s.actionQueue.size;m[2]=int(a.max_vector);m[3]=int(s.inputState);m[4]=int(s.outcome);m[5]=legal.size();
 for(int j=0;j<int(legal.size());++j)actions[k*2048+j]=legal[j].bits;
}
extern "C" __global__ void stream_destroy(unsigned char*arena,int*constructed,int count){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=count)return;
 if(constructed[i]){reinterpret_cast<sts::BattleContext*>(arena+i*sizeof(sts::BattleContext))->~BattleContext();constructed[i]=0;}
}

extern "C" __global__ void stream_apply(unsigned char*arena,int*live,int*job_roots,float*score,unsigned*bits,int*meta,
 unsigned long long*policy_seeds,double*temperatures,unsigned long long*stats,int*alive,int*outcomes,double*values,
 unsigned*chosen,double*draws,int*root_boss,int*root_maximum,int*root_limits,unsigned long long*job_generation,unsigned long long*root_generation,int*root_done,int count,int base){
 int row=blockIdx.x*blockDim.x+threadIdx.x;if(row>=count)return;int i=live[base+row],root=job_roots[i];
 device_state::require(job_generation[i]==root_generation[root]);
 auto&s=*reinterpret_cast<sts::BattleContext*>(arena+i*sizeof(sts::BattleContext));auto*st=stats+i*POLICY_STATS;
 int na=meta[row*4],start=meta[row*4+2];device_state::require(meta[row*4+3]&&na>0&&na<=2048&&alive[i]&&s.outcome==sts::Outcome::UNDECIDED);
 int pick=0;draws[i]=-1.;
 if(na>1){
  auto random=sts::search::noslMix(policy_seeds[i]+0x9e3779b97f4a7c15ull*st[1]);
  double u=double(random>>11)*0x1.0p-53;draws[i]=u;
  auto*x=score+start;float high=x[0];for(int a=1;a<na;++a)high=high>x[a]?high:x[a];
  double temperature=temperatures[root];device_state::require(temperature>0&&isfinite(temperature));
  double sum=0;for(int a=0;a<na;++a)sum+=exp((double(x[a])-double(high))/temperature);
  device_state::require(sum>0&&isfinite(sum));double threshold=u*sum,acc=0;pick=na-1;
  for(int a=0;a<na;++a){acc+=exp((double(x[a])-double(high))/temperature);if(threshold<acc){pick=a;break;}}
  st[10]+=na;
 }
 chosen[i]=bits[start+pick];sts::search::Action(chosen[i]).execute(s);
 ++st[0];++st[na>1?1:2];++st[7];st[8]=st[8]>static_cast<unsigned long long>(na)?st[8]:na;
 stream_search::finish(s,st,alive[i],outcomes[i],values[i],root_boss[root],root_maximum[root],root_limits[root],root_done+root);
}


extern "C" __global__ void battle_step(unsigned char*arena,int*constructed,unsigned long long*epochs,unsigned long long*revisions,
 int*ids,unsigned long long*expected_epoch,unsigned long long*expected_revision,unsigned*bits,int count){
 int k=blockIdx.x*blockDim.x+threadIdx.x;if(k>=count)return;int i=ids[k];
 device_state::require(constructed[i]&&epochs[i]==expected_epoch[k]&&revisions[i]==expected_revision[k]);
 auto&s=*reinterpret_cast<sts::BattleContext*>(arena+i*sizeof(sts::BattleContext));
 device_state::require(s.outcome==sts::Outcome::UNDECIDED);
 device_state::require(battle_actions::legal(s,bits[k]));sts::search::Action(bits[k]).execute(s);++revisions[i];
}
extern "C" __global__ void battle_drop(unsigned char*arena,int*constructed,int*ids,int count){
 int k=blockIdx.x*blockDim.x+threadIdx.x;if(k>=count)return;int i=ids[k];
 device_state::require(constructed[i]);reinterpret_cast<sts::BattleContext*>(arena+i*sizeof(sts::BattleContext))->~BattleContext();constructed[i]=0;
}
extern "C" __global__ void battle_copy(unsigned char*source,int*source_constructed,unsigned long long*epochs,unsigned long long*revisions,
 int*source_ids,unsigned long long*expected_epoch,unsigned long long*expected_revision,unsigned char*roots,int*root_constructed,int*root_ids,int count){
 int k=blockIdx.x*blockDim.x+threadIdx.x;if(k>=count)return;int s=source_ids[k],r=root_ids[k];
 device_state::require(source_constructed[s]&&epochs[s]==expected_epoch[k]&&revisions[s]==expected_revision[k]);
 auto&original=*reinterpret_cast<sts::BattleContext*>(source+s*sizeof(sts::BattleContext));
 device_state::require(original.outcome==sts::Outcome::UNDECIDED);
 auto*address=roots+r*sizeof(sts::BattleContext);
 if(root_constructed[r])reinterpret_cast<sts::BattleContext*>(address)->~BattleContext();
 new(address)sts::BattleContext(original);root_constructed[r]=1;
}
extern "C" __global__ void battle_keys(unsigned char*arena,int*constructed,int*ids,unsigned long long*keys,int*counts,int count){
 int k=blockIdx.x*blockDim.x+threadIdx.x;if(k>=count)return;int i=ids[k];device_state::require(constructed[i]);
 auto&s=*reinterpret_cast<sts::BattleContext*>(arena+i*sizeof(sts::BattleContext));auto legal=device_state::legal_actions(s);
 device_state::require(legal.size()<=2048);counts[k]=legal.size();
 for(int a=0;a<int(legal.size());++a)keys[k*2048+a]=mirror_semantics::publicActionKey<mirror_semantics::StrongPublicHash>(s,legal[a]);
}

extern "C" __global__ void rules_layout(unsigned long long*x){if(threadIdx.x==0&&blockIdx.x==0){x[0]=sizeof(sts::BattleContext);x[1]=sizeof(sts::Action);}}


inline unsigned char* packed_address(unsigned char*table,int index){
 const auto address=reinterpret_cast<const unsigned long long*>(table)[index];
 device_state::require(address!=0 && address%alignof(sts::BattleContext)==0);
 return reinterpret_cast<unsigned char*>(address);
}
extern "C" __global__ void packed_layout(unsigned long long*out){
 if(blockIdx.x==0 && threadIdx.x==0){out[0]=1;out[1]=sizeof(sts::BattleContext);out[2]=sizeof(void*);}
}
extern "C" __global__ void packed_clear(unsigned char*arena,int*constructed,int*alive,int*root_ids,int count,int budget_cap){
 int k=blockIdx.x*blockDim.x+threadIdx.x;if(k>=count*budget_cap)return;
 int i=root_ids[k/budget_cap]*budget_cap+k%budget_cap;
 device_state::require(!alive[i]);
 if(constructed[i]){reinterpret_cast<sts::BattleContext*>(packed_address(arena,i))->~BattleContext();constructed[i]=0;}
}

// All first actions in a paired world start from the same hidden state.
#if defined(STS_FULL480_DECK) && !defined(STS_TRAINING_BATTLE)
extern "C" __global__ void packed_seed_worlds(unsigned char*roots,unsigned char*arena,int*root_ids,
 const int*budgets,const int*counts,const unsigned long long*words,int*constructed,int count,int cap){
 const int k=blockIdx.x*blockDim.x+threadIdx.x;
 if(k>=count*cap)return;
 const int root=root_ids[k/cap],j=k%cap,na=counts[root];
 if(j>=budgets[root]||j%na)return;
 const int i=root*cap+j;
 device_state::require(!constructed[i]);
 const auto& original=*reinterpret_cast<const sts::BattleContext*>(roots+root*sizeof(sts::BattleContext));
 auto& sample=*new(packed_address(arena,i))sts::BattleContext(original);
 sts::search::noslRedeterminize(sample,words[(root*cap+j/na)*5]);
 constructed[i]=1;
}
#endif
template<bool SharedWorld> inline void start_paired_branches(unsigned char*roots,unsigned char*arena,int*root_ids,unsigned long long*job_generation,
 unsigned long long*root_generation,unsigned long long*root_nonce,int*budgets,int*action_counts,unsigned*ordered_bits,
 unsigned long long*stats,int*constructed,int*alive,unsigned long long*world_seeds,unsigned long long*policy_seeds,unsigned*initial_bits,
 DECK_START int count,int budget_cap,int action_cap){
 int k=blockIdx.x*blockDim.x+threadIdx.x;if(k>=count*budget_cap)return;
 int r=root_ids[k/budget_cap],j=k%budget_cap,i=r*budget_cap+j;
 device_state::require(!alive[i]);
 if(j>=budgets[r])return;
 int na=action_counts[r];device_state::require(na>0&&na<=action_cap);
 auto&root=*reinterpret_cast<sts::BattleContext*>(roots+r*sizeof(sts::BattleContext));
 auto* dest=reinterpret_cast<sts::BattleContext*>(packed_address(arena,i));
 if constexpr(SharedWorld){
  const int lead=i-j%na;
  if(i==lead){device_state::require(constructed[i]);}
  else{
   device_state::require(!constructed[i] && constructed[lead]);
   const auto* sample=reinterpret_cast<const sts::BattleContext*>(packed_address(arena,lead));
   new(dest)sts::BattleContext(*sample);
  }
 }else{
  device_state::require(!constructed[i]);
  new(dest)sts::BattleContext(root);
 }
 auto&s=*dest;if(!SharedWorld || j%na)constructed[i]=1;alive[i]=1;
#ifdef STS_NORMAL_TURNS
#ifdef STS_POLICY_TURNS
 new (&s + 1) training_battle::PolicyTurn{};
#else
 new (&s + 1) training_battle::NormalTurn{};
#endif
#endif
 auto*st=stats+i*POLICY_STATS;for(int x=0;x<POLICY_STATS;++x)st[x]=0;
 job_generation[i]=root_generation[r];
#ifdef STS_FULL480_DECK
 const auto*world=paired_words+(r*budget_cap+j/na)*5;const auto seed=world[0];
 for(int k=0;k<4;++k)pcg[i*4+k]=world[1+k];prefix[i]=root_prefix[r];
 context_dirty[i]=0;if(context_roots[r])deck_chain::permanent_state(root,context_hash+i*sts::Deck::MAX_SIZE);
 world_seeds[i]=seed;policy_seeds[i]=seed^0x504F4C494359ull;initial_bits[i]=ordered_bits[r*action_cap+j%na];
 if constexpr(!SharedWorld)sts::search::noslRedeterminize(s,seed);
#else
 unsigned long long seed=sts::search::noslMix(sts::search::noslMix(root_nonce[r])+static_cast<unsigned long long>(j/na));
 world_seeds[i]=seed;policy_seeds[i]=sts::search::noslMix(seed^0x504149524544ull);initial_bits[i]=ordered_bits[r*action_cap+j%na];
 sts::search::smallRedeterminize(s,seed);
#endif
}

extern "C" __global__ void packed_start(unsigned char*roots,unsigned char*arena,int*root_ids,unsigned long long*job_generation,
 unsigned long long*root_generation,unsigned long long*root_nonce,int*budgets,int*action_counts,unsigned*ordered_bits,
 unsigned long long*stats,int*constructed,int*alive,unsigned long long*world_seeds,unsigned long long*policy_seeds,unsigned*initial_bits,
 DECK_START int count,int budget_cap,int action_cap){
 start_paired_branches<false>(roots,arena,root_ids,job_generation,root_generation,root_nonce,budgets,action_counts,ordered_bits,stats,constructed,alive,world_seeds,policy_seeds,initial_bits,
#ifdef STS_FULL480_DECK
 paired_words,pcg,prefix,root_prefix,context_hash,context_dirty,context_roots,
#endif
 count,budget_cap,action_cap);
}
#ifdef STS_FULL480_DECK
extern "C" __global__ void packed_start_siblings(unsigned char*roots,unsigned char*arena,int*root_ids,unsigned long long*job_generation,
 unsigned long long*root_generation,unsigned long long*root_nonce,int*budgets,int*action_counts,unsigned*ordered_bits,
 unsigned long long*stats,int*constructed,int*alive,unsigned long long*world_seeds,unsigned long long*policy_seeds,unsigned*initial_bits,
 DECK_START int count,int budget_cap,int action_cap){
 start_paired_branches<true>(roots,arena,root_ids,job_generation,root_generation,root_nonce,budgets,action_counts,ordered_bits,stats,constructed,alive,world_seeds,policy_seeds,initial_bits,
#ifdef STS_FULL480_DECK
 paired_words,pcg,prefix,root_prefix,context_hash,context_dirty,context_roots,
#endif
 count,budget_cap,action_cap);
}
#endif
extern "C" __global__ void packed_begin(unsigned char*arena,int*root_ids,int*budgets,unsigned*initial_bits,unsigned long long*stats,
 int*alive,int*outcomes,double*values,int*root_boss,int*root_maximum,int*root_limits,int*root_done,unsigned long long*ordered_semantic,int*action_counts,unsigned*root_executed,DECK_STEP int count,int budget_cap,int action_cap){
 int k=blockIdx.x*blockDim.x+threadIdx.x;if(k>=count*budget_cap)return;int r=root_ids[k/budget_cap],j=k%budget_cap;
 if(j>=budgets[r])return;int i=r*budget_cap+j;
 auto&s=*reinterpret_cast<sts::BattleContext*>(packed_address(arena,i));auto*st=stats+i*POLICY_STATS;
 unsigned bits=initial_bits[i];
#ifdef STS_FULL480_DECK
 if((bits>>29)==7)device_state::require(prefix[i]==split_target::mode && (bits&0xffff)<15);
 else if((bits>>29)>=5)device_state::require(sts::search::validAutoregressiveAction(sts::search::Action(bits),s,prefix[i]&split_target::hand_mask));
 else bits=battle_actions::resolve(s,bits,ordered_semantic[r*action_cap+j%action_counts[r]]);
#else
 bits=battle_actions::resolve(s,bits,ordered_semantic[r*action_cap+j%action_counts[r]]);
#endif
 root_executed[i]=bits;
#ifdef STS_FULL480_DECK
 if(deck_chain::execute(bits,s,prefix[i]))deck_chain::context_changed(s,i,r,context_hash,context_dirty,context_roots);
 else ++st[11];
 st[7]=1;
#else
 sts::search::Action(bits).execute(s);
#endif
 stream_search::finish(s,st,alive[i],outcomes[i],values[i],root_boss[r],root_maximum[r],root_limits[r],root_done+r DECK_HORIZON(r));
#ifdef STS_NORMAL_TURNS
 publish_branch_turn(s,prefix[i],alive[i]);
#endif
}

extern "C" __global__ void packed_snapshot(unsigned char*arena,int*constructed,int*selected,unsigned long long*words,int*meta,unsigned*actions,int count){
 int k=blockIdx.x*blockDim.x+threadIdx.x;if(k>=count)return;int i=selected[k];device_state::require(constructed[i]);
 auto&s=*reinterpret_cast<sts::BattleContext*>(packed_address(arena,i));
 device_state::Archive<false> a{words+k*8192,8192};a.field(s);auto legal=device_state::legal_actions(s);device_state::require(legal.size()<=2048);
 auto*m=meta+k*6;m[0]=a.at;m[1]=s.actionQueue.size;m[2]=int(a.max_vector);m[3]=int(s.inputState);m[4]=int(s.outcome);m[5]=legal.size();
 for(int j=0;j<int(legal.size());++j)actions[k*2048+j]=legal[j].bits;
}

extern "C" __global__ void packed_destroy(unsigned char*arena,int*constructed,int count){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=count)return;
 if(constructed[i]){reinterpret_cast<sts::BattleContext*>(packed_address(arena,i))->~BattleContext();constructed[i]=0;}
}


extern "C" __global__ void packed_apply(unsigned char*arena,int*live,int*job_roots,float*score,unsigned*bits,int*meta,
 unsigned long long*policy_seeds,double*temperatures,unsigned long long*stats,int*alive,int*outcomes,double*values,
 unsigned*chosen,double*draws,int*root_boss,int*root_maximum,int*root_limits,unsigned long long*job_generation,unsigned long long*root_generation,int*root_done,DECK_STEP int count,int base){
 int row=blockIdx.x*blockDim.x+threadIdx.x;if(row>=count)return;int i=live[base+row],root=job_roots[i];
 device_state::require(job_generation[i]==root_generation[root]);
 auto&s=*reinterpret_cast<sts::BattleContext*>(packed_address(arena,i));auto*st=stats+i*POLICY_STATS;
 int na=meta[row*4],start=meta[row*4+2];device_state::require(meta[row*4+3]&&na>0&&na<=2048&&alive[i]&&s.outcome==sts::Outcome::UNDECIDED);
 int pick=0;draws[i]=-1.;
 if(na>1){
#ifdef STS_FULL480_DECK
  double u=paired_pcg::uniform(pcg+i*4);draws[i]=u;
#else
  auto random=sts::search::noslMix(policy_seeds[i]+0x9e3779b97f4a7c15ull*st[1]);
  double u=double(random>>11)*0x1.0p-53;draws[i]=u;
#endif
  auto*x=score+start;float high=x[0];for(int a=1;a<na;++a)high=high>x[a]?high:x[a];
  double temperature=temperatures[root];device_state::require(temperature>0&&isfinite(temperature));
  double sum=0;for(int a=0;a<na;++a)sum+=exp((double(x[a])-double(high))/temperature);
  device_state::require(sum>0&&isfinite(sum));double threshold=u*sum,acc=0;pick=na-1;
  for(int a=0;a<na;++a){acc+=exp((double(x[a])-double(high))/temperature);if(threshold<acc){pick=a;break;}}
  st[10]+=na;
 }
 chosen[i]=bits[start+pick];
#ifdef STS_FULL480_DECK
 if(deck_chain::execute(chosen[i],s,prefix[i]))deck_chain::context_changed(s,i,root,context_hash,context_dirty,context_roots);
 else ++st[11];
#else
 sts::search::Action(chosen[i]).execute(s);
#endif
 ++st[0];++st[na>1?1:2];++st[7];st[8]=st[8]>static_cast<unsigned long long>(na)?st[8]:na;
 stream_search::finish(s,st,alive[i],outcomes[i],values[i],root_boss[root],root_maximum[root],root_limits[root],root_done+root DECK_HORIZON(root));
#ifdef STS_NORMAL_TURNS
 publish_branch_turn(s,prefix[i],alive[i]);
#endif
}





#ifdef STS_FULL480_DECK
__device__ inline int rule_action_group(const sts::BattleContext& state, unsigned bits) {
    const auto action = sts::search::Action(bits);
    const auto type = action.getActionType();
    int family = 0;
    int index = action.getSourceIdx();
    if ((bits >> 29) == 7) {
        index = bits & 0xffffu;
        if (index < 10 && index < state.cards.cardsInHand)
            family = int(state.cards.hand[index].id);
        else if (index >= 10 && index < 10 + state.potionCapacity)
            family = int(state.potions[index - 10]);
    } else if (type == sts::search::ActionType::CARD && index >= 0 && index < state.cards.cardsInHand) {
        family = int(state.cards.hand[index].id);
    } else if (type == sts::search::ActionType::POTION && index >= 0 && index < state.potionCapacity) {
        family = int(state.potions[index]);
    } else if (type == sts::search::ActionType::END_TURN && state.monsters.monsterCount > 0) {
        family = int(state.monsters.arr[0].id);
    }
    return int(bits >> 29) * 4096 + (family & 4095);
}
#define FRAME_DECK_ARGS ,pcg,prefix,context_hash,context_dirty,context_roots,root_stop_turn
#else
#define FRAME_DECK_ARGS
#endif
#define FRAME_PARAMS unsigned char*arena,int*live,int*job_roots,float*score,unsigned*bits,int*meta, \
 unsigned long long*policy_seeds,double*temperatures,unsigned long long*stats,int*alive,int*outcomes,double*values, \
 unsigned*chosen,double*draws,int*root_boss,int*root_maximum,int*root_limits,unsigned long long*job_generation,unsigned long long*root_generation,int*root_done,int*dispatch,int*summary,long long*control DECK_DYNAMIC
#define FRAME_ARGS arena, live, job_roots, score, bits, meta, \
    policy_seeds, temperatures, stats, alive, outcomes, values, \
    chosen, draws, root_boss, root_maximum, root_limits, job_generation, \
    root_generation, root_done, dispatch, summary, control FRAME_DECK_ARGS
enum class RulePhase { fused, select, prepare, apply, player, turn, resume };
#ifdef STS_DECISION_BATCH
#include "training/decision_events.h"
#include "training/decision_turn.h"
#include "training/decision_enemy.h"
namespace training_battle {
// Both workers refer to the same resident battle, chosen action and forced
// depth. A continuation owns the uncharged native event at the queue head.
enum class Pending { action, turnRules, valueEffects, playerRules };
struct DecisionWork {
    enum Counter { turnRows, generalRows, afterPlayer, consecutiveEnds, playerToTurn,
                   playerToGeneral, forcedInCold, nativePlayerToTurn, counters };
    int *data;
    int count;
    void record(Counter counter) { atomicAdd(data + counter, 1); }
    void submit(bool turn, int row, int step, Pending pending) {
        int queue = turn ? turnRows : generalRows;
        unsigned mask = __activemask();
        int lane = threadIdx.x & 31, leader = __ffs(mask) - 1;
        int base = 0;
        if (lane == leader) base = atomicAdd(data + queue, __popc(mask));
        int slot = __shfl_sync(mask, base, leader) + __popc(mask & ((1u << lane) - 1));
        device_state::require(slot < count);
        data[counters + queue * count + slot] = row * 16 + int(pending) * 4 + step;
    }
    int ticket(int queue, int worker) const {
        return worker < data[queue] ? data[counters + queue * count + worker] : -1;
    }
};

inline bool preparesChoice(unsigned bits) {
    const auto kind = sts::search::Action(bits).getActionType();
    using sts::search::ActionType;
    return (bits >> 29) != 7 && (kind == ActionType::POTION || kind == ActionType::SINGLE_CARD_SELECT ||
           kind == ActionType::MULTI_CARD_SELECT || kind == sts::search::kSelectStop);
}
}
#endif
template<RulePhase phase>
__device__ __forceinline__ void run_rule_frame(FRAME_PARAMS, int* rows) {
 if(!control[2]||control[3]||summary[2])return;const int count=dispatch[0],base=0;
 int row=blockIdx.x*blockDim.x+threadIdx.x;if(row>=count)return;
 int first=0;
 bool finishingTurn=false;
#ifdef STS_DECISION_BATCH
 using training_battle::Pending;
 training_battle::DecisionWork work{rows, count};
 Pending pending=Pending::action;
 if constexpr (phase == RulePhase::turn || phase == RulePhase::resume) {
    int ticket=work.ticket(phase==RulePhase::turn ? 0 : 1, row);
    if (ticket<0) return;
    first=ticket % 4;
    pending=Pending((ticket / 4) % 4);
    row=ticket / 16;
    finishingTurn=pending!=Pending::action;
 }
#endif
 int i=live[base+row],root=job_roots[i];
 device_state::require(job_generation[i]==root_generation[root]);
 auto&s=*reinterpret_cast<sts::BattleContext*>(packed_address(arena,i));auto*st=stats+i*POLICY_STATS;
 int na=meta[row*4],start=meta[row*4+2];
#ifdef STS_DECISION_BATCH
 if constexpr (phase==RulePhase::player) finishingTurn=training_battle::preparesChoice(chosen[i]);
#endif
 device_state::require(meta[row*4+3]&&na>0&&na<=2048&&alive[i]&&(s.outcome==sts::Outcome::UNDECIDED||finishingTurn));
 if constexpr (phase == RulePhase::fused || phase == RulePhase::select || phase == RulePhase::prepare) {
  int pick=0;draws[i]=-1.;
  if(na>1){
#ifdef STS_FULL480_DECK
   double u=paired_pcg::uniform(pcg+i*4);draws[i]=u;
#else
   auto random=sts::search::noslMix(policy_seeds[i]+0x9e3779b97f4a7c15ull*st[1]);
   double u=double(random>>11)*0x1.0p-53;draws[i]=u;
#endif
   auto*x=score+start;float high=x[0];for(int a=1;a<na;++a)high=high>x[a]?high:x[a];
   double temperature=temperatures[root];device_state::require(temperature>0&&isfinite(temperature));
   double sum=0;for(int a=0;a<na;++a)sum+=exp((double(x[a])-double(high))/temperature);
   device_state::require(sum>0&&isfinite(sum));double threshold=u*sum,acc=0;pick=na-1;
   for(int a=0;a<na;++a){acc+=exp((double(x[a])-double(high))/temperature);if(threshold<acc){pick=a;break;}}
   st[10]+=na;
  }
  chosen[i]=bits[start+pick];
 }
 if constexpr (phase == RulePhase::select || phase == RulePhase::prepare) {
#ifdef STS_FULL480_DECK
    rows[row] = rule_action_group(s, chosen[i]);
#ifdef STS_DECISION_BATCH
    if constexpr (phase == RulePhase::prepare) {
        if (training_battle::preparesChoice(chosen[i])) {
            auto action=sts::search::Action(chosen[i]);
            if (action.getActionType()==sts::search::kSelectStop)
                action=sts::search::Action(sts::search::ActionType::MULTI_CARD_SELECT,prefix[i]&split_target::hand_mask);
            training_battle::beginPolicyAction(action,s);
        }
    }
#endif
#endif
    return;
 }
 for(int step=first;;++step) {
#ifdef STS_FULL480_DECK
    bool changed;
#ifdef STS_DECISION_BATCH
    if constexpr (phase == RulePhase::player) {
        using namespace training_battle;
        using sts::search::ActionType;
        const sts::search::Action action(chosen[i]);
        if (action.getActionType()==ActionType::END_TURN) {
            work.submit(true,row,step,Pending::action);
            return;
        }
        changed=!deck_chain::select_source(chosen[i],prefix[i]);
        if (changed) {
            if (action.getActionType()==ActionType::CARD) {
                s.addToBotCard(sts::CardQueueItem(s.cards.hand[action.getSourceIdx()],action.getTargetIdx(),s.player.energy));
                s.inputState=sts::InputState::EXECUTING_ACTIONS;
            } else if (step) {
                work.record(DecisionWork::playerToGeneral);
                work.submit(false,row,step,Pending::action);
                return;
            }
            if (s.inputState==sts::InputState::EXECUTING_ACTIONS) {
                const auto stop=advancePlayerEvents(s);
                if (stop==PlayerStop::turn) {
                    work.record(DecisionWork::playerToTurn);
                    work.submit(true,row,step,Pending::turnRules);
                    return;
                }
                if (stop==PlayerStop::native) {
                    work.record(DecisionWork::playerToGeneral);
                    work.submit(false,row,step,Pending::playerRules);
                    return;
                }
            }
            prefix[i]&=split_target::mode;
        }
    } else if constexpr (phase == RulePhase::turn) {
        using namespace training_battle;
        if (step!=first || pending==Pending::action) {
            device_state::require(sts::search::Action(chosen[i]).getActionType()==sts::search::ActionType::END_TURN);
            if (!beginTurnDecision(s)) { work.submit(false,row,step,Pending::action); return; }
        }
        const TurnStop stop=advanceTurnDecision(s);
        if(stop!=TurnStop::settled) {
            work.submit(false,row,step,stop==TurnStop::valueEffects ? Pending::valueEffects : Pending::turnRules);
            return;
        }
        prefix[i]&=split_target::mode;
        changed=true;
    } else if constexpr (phase == RulePhase::resume) {
        if (step==first && pending==Pending::playerRules) {
            if (!training_battle::settleNativePlayer(s)) {
                work.record(training_battle::DecisionWork::nativePlayerToTurn);
                const auto stop=training_battle::advanceTurnDecision(s);
                training_battle::resumeTurnDecision(s,stop);
            }
            prefix[i]&=split_target::mode;
            changed=true;
        } else if(step==first && finishingTurn) {
            training_battle::resumeTurnDecision(s, pending==Pending::valueEffects ?
                training_battle::TurnStop::valueEffects : training_battle::TurnStop::rules);
            prefix[i]&=split_target::mode;
            changed=true;
        } else changed=deck_chain::execute(chosen[i],s,prefix[i]);
    } else
#endif
    changed=deck_chain::execute(chosen[i],s,prefix[i]);
    if(changed) deck_chain::context_changed(s,i,root,context_hash,context_dirty,context_roots);
    else { device_state::require(step==0); ++st[11]; }
#else
    sts::search::Action(chosen[i]).execute(s);
#endif
    ++st[0]; ++st[7];
    if(step==0) {
        ++st[na>1?1:2];
        st[8]=st[8]>static_cast<unsigned long long>(na)?st[8]:na;
    } else {
        ++st[2];
        const bool end=sts::search::Action(chosen[i]).getActionType()==sts::search::ActionType::END_TURN;
        atomicAdd(reinterpret_cast<unsigned long long*>(control+(end?31:29)),1ull);
    }
    stream_search::finish(s,st,alive[i],outcomes[i],values[i],root_boss[root],root_maximum[root],root_limits[root],root_done+root DECK_HORIZON(root));
#ifdef STS_FULL480_DECK
    if(!control[30] || step==3 || !alive[i] || context_dirty[i]) break;
    // Test the depth/turn budget before consuming even a forced target.
    const int group=split_target::pending(prefix[i]);
    using sts::search::ActionType;
    if(group>=0) {
        const int target=deck_chain::only_target(s);
        if(target<0)break;
        chosen[i]=sts::search::Action(group<10?ActionType::CARD:ActionType::POTION,group<10?group:group-10,target).bits;
    } else {
        if(!deck_chain::forced_end_turn(s))break;
#ifdef STS_DECISION_BATCH
        if constexpr (phase==RulePhase::player || phase==RulePhase::turn || phase==RulePhase::resume) {
            using training_battle::DecisionWork;
            const bool consecutive=sts::search::Action(chosen[i]).getActionType()==ActionType::END_TURN;
            work.record(consecutive ? DecisionWork::consecutiveEnds : DecisionWork::afterPlayer);
            if constexpr (phase==RulePhase::resume) work.record(DecisionWork::forcedInCold);
        }
#endif
        chosen[i]=sts::search::Action(ActionType::END_TURN).bits;
    }
    draws[i]=-1.;
#else
    break;
#endif
 }
#ifdef STS_NORMAL_TURNS
 publish_branch_turn(s,prefix[i],alive[i]);
#endif
}
extern "C" __global__ void packed_apply_dynamic(FRAME_PARAMS) {
    run_rule_frame<RulePhase::fused>(FRAME_ARGS, nullptr);
}
extern "C" __global__ void packed_select_dynamic(FRAME_PARAMS, int* groups) {
    run_rule_frame<RulePhase::select>(FRAME_ARGS, groups);
}
extern "C" __global__ void packed_apply_selected(FRAME_PARAMS) {
    run_rule_frame<RulePhase::apply>(FRAME_ARGS, nullptr);
}
#ifdef STS_READY_RULES
#include "training/ready_rules.cuh"
#endif
#ifdef STS_DECISION_BATCH
extern "C" __global__ void packed_select_events(FRAME_PARAMS, int* groups) {
    run_rule_frame<RulePhase::prepare>(FRAME_ARGS, groups);
}
extern "C" __global__ void packed_player_actions(FRAME_PARAMS, int* work) {
    run_rule_frame<RulePhase::player>(FRAME_ARGS, work);
}
extern "C" __global__ void packed_turn_actions(FRAME_PARAMS, int* work) {
    run_rule_frame<RulePhase::turn>(FRAME_ARGS, work);
}
extern "C" __global__ void packed_resume_turns(FRAME_PARAMS, int* work) {
    run_rule_frame<RulePhase::resume>(FRAME_ARGS, work);
}
#endif
#undef FRAME_PARAMS
#undef FRAME_ARGS
#undef FRAME_DECK_ARGS
extern "C" __global__ void chain_step_layout(unsigned long long* x) {
    if (!blockIdx.x && !threadIdx.x) {
        x[1] = sizeof(sts::BattleContext);
#if defined(STS_POLICY_TURNS)
        x[0] = 3;
        x[2] = sizeof(training_battle::PolicyTurn);
#elif defined(STS_NORMAL_TURNS)
        x[0] = 2;
        x[2] = sizeof(training_battle::NormalTurn);
#else
        x[0] = 1;
        x[2] = sizeof(long long);
#endif
    }
}
#endif

#ifndef STS_SEARCH_QUEUE_DIRECT_COPY
#error queue_overlay_missing
#endif
