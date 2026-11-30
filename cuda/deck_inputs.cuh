// Current model input consumer for the original prepare/features/pack pipeline.
#pragma once
#include "deck_schema.h"
#include "projected_buttons.h"
#include "compact-observation-device.h"
#include "split_targets.cuh"

namespace deck_input {
using namespace sts;
constexpr int TOKENS=121;
constexpr int RAW=compact_leaf::kFloatSize;
constexpr int CAT=compact_leaf::kCatSize;
constexpr int PS=compact_leaf::kPlayerStatus;
constexpr int MS=compact_leaf::kMonsterStatus;
constexpr int HAND=6+PS+24+1+30+5*MS;
constexpr int PICK=HAND+20+3*compact_leaf::kCardIds;

inline float scaled_cost(float cost){return (cost==-3.f?-2.f:cost)/ENERGY_SCALE;}
inline int physical(const int*chunks,int row,int slot){return chunks[row*16+slot/64]+slot%64;}



// For normal combat, selection metadata is empty even during the synthetic target step.
inline bool native_turn(const BattleContext& b,int prefix,bool value_only){
 return !value_only && b.inputState==InputState::PLAYER_NORMAL && !(prefix&split_target::hand_mask);
}

// Direct readers share the dense codec's accepted public vocabulary.
inline void validate_native_turn(const BattleContext& b){
 device_state::require(unsigned(b.cards.cardsInHand)<=compact_leaf::kHandSlots &&
                       unsigned(b.monsters.monsterCount)<=compact_leaf::kMaxMonsters &&
                       unsigned(b.potionCapacity)<=compact_leaf::kPotionSlots);
 for(int i=0;i<b.cards.cardsInHand;++i){
  const int id=int(b.cards.hand[i].getId());
  device_state::require(id>0 && id<compact_leaf::kCardIds);
 }
 for(int i=0;i<b.monsters.monsterCount;++i){
  const auto& m=b.monsters.arr[i];
  if(m.id!=MonsterId::INVALID){
   device_state::require(unsigned(m.id)<compact_leaf::kNativeMonsters &&
                         unsigned(m.moveHistory[0])<compact_leaf::kNativeMoves);
  }
 }
 for(int i=0;i<b.potionCapacity;++i)
  device_state::require(b.potions[i]!=Potion::INVALID && unsigned(b.potions[i])<compact_leaf::kNativePotions);
}
struct LocalActions {
 static constexpr bool write_frame_mask = true;
 inline unsigned set(int, unsigned bits) const {return bits;}
 inline void mask(int, unsigned) const {}
};

template<class Actions> inline void project_buttons(const BattleContext& b,const Actions& actions,int prefix,
                                                     unsigned* by_id,Slots<198>& mask,int& na,unsigned char* sourceTargets=nullptr){
 na=0; mask={};
 auto add=[&](const sts::search::Action& a,int id){
  device_state::require(id>=0&&id<198);
  const int nativeId=id;
  unsigned choice=a.bits;id=split_target::project(id,prefix,choice);
  if(id<0)return;
  if(sourceTargets && (choice>>29)==7){
   const int group=(nativeId-1)/6, target=(nativeId-1)%6;
   // Source IDs are multiples of six. The five other slots in each group
   // are free to keep the exact native handles for the next target decision.
   if(!mask.has(id))sourceTargets[group]=0;
   sourceTargets[group]|=static_cast<unsigned char>(1u<<target);
   by_id[nativeId]=a.bits;
  }
  if(mask.has(id)){device_state::require((choice>>29)==7&&by_id[id]==choice);return;}
  mask.add(id);by_id[id]=choice;++na;
 };
 using namespace sts::search;
 if(b.inputState==InputState::CARD_SELECT && actions.size() &&
    actions[0].getActionType()==ActionType::SINGLE_CARD_SELECT){
  // Native indices can be sparse. Match the first public slot exactly as
  // jointActionId does, materializing the choices only once per state.
  const auto choices=combatChoices(b);
  for(int k=0;k<int(actions.size());++k){
   const auto action=actions[k];
   if(action.getActionType()!=ActionType::SINGLE_CARD_SELECT){
    add(action,jointActionId(action,b)-kJointEnd);continue;
   }
   int slot=0;
   while(slot<int(choices.cards.size()) && choices.cards[slot].nativeIndex!=action.getSelectIdx())++slot;
   device_state::require(slot<int(choices.cards.size()));
   add(action,kJointPick-kJointEnd+slot);
  }
 }else{
  for(int k=0;k<int(actions.size());++k){
   const auto action=actions[k];
   add(action,jointActionId(action,b)-kJointEnd);
  }
 }
}
struct ObservationFromBattle {
 template<class Row> void operator()(const BattleContext& b, Row& row) const { compact_leaf::packInto<false>(b,row); }
};
template<bool compact_mask=false,bool direct=false,bool scalar_buttons=false,class Store=LocalActions,class Pack=ObservationFromBattle> inline void prepare_projected(const BattleContext&b,const unsigned* by_id,const Slots<198>& mask,int na,int i,int prefix,const unsigned long long*w,
 unsigned*bits,int*keys,int*source_rows,int*targets,int*ids,int*zones,int*monsters,
 int*meta,int*chunks,int*allocator,int action_capacity,int entity_capacity,
 float*raw,int*cat,int*legal,float*selected,int*remaining,bool value_only,unsigned*decision_slots=nullptr,Store store={},Pack pack={}){
 const int pending=split_target::pending(prefix);
 device_state::require(na>0&&na<=198);
 int start=atomicAdd(allocator,na);meta[i*4]=na;meta[i*4+1]=0;meta[i*4+2]=start;meta[i*4+3]=0;
 atomicMax(allocator+4,na);
 if(start>action_capacity-na){atomicOr(allocator+2,1);return;}
 if constexpr(!compact_mask)for(int id=0;id<198;++id)legal[i*198+id]=mask.has(id);
 static_assert(!scalar_buttons || (compact_mask && direct));
 Slots<TOKENS> action_queries;
 int a=0;
 for(int word=0;word<7;++word){
  unsigned candidates=mask.words[word];
  if constexpr(compact_mask && Store::write_frame_mask)legal[i*198+word]=int(candidates);
  while(candidates){
   const int id=32*word+__ffs(candidates)-1;
   candidates&=candidates-1;
   int at=start+a++;if(bits)bits[at]=store.set(id,by_id[id]);
   if constexpr(scalar_buttons) keys[at]=id;
   else for(int k=0;k<10;++k){keys[at*10+k]=k==0?id:-1;source_rows[at*10+k]=-1;}
   int source=-1,target=-1;
   if(pending>=0)source=10+id;
   else if(id>=1&&id<=90){int g=(id-1)/6,t=(id-1)%6;source=split_target::source(g);if(t<5)target=11+t;}
   else if(id>=91&&id<187)source=25+id-91;
   else if(id>=187&&id<197)source=1+id-187;
   if constexpr(scalar_buttons) {
    if(source>=0) action_queries.add(source);
    if(target>=0) action_queries.add(target);
   } else {source_rows[at*10]=source;targets[at]=target;}
  }
  store.mask(word,mask.words[word]);
 }
 // The original packer bypasses all neural inputs for a forced action.
 // Value-only consumers still require the complete observation and tokens.
 if(na==1&&!value_only){meta[i*4+3]=1;return;}
 struct Output {int*categorical;float*scalars;int selectionCount;};
 Output packed{cat+i*CAT,raw+i*RAW,0};
 const bool native=compact_mask && native_turn(b,prefix,value_only);
 if(native)validate_native_turn(b);
 else{
  for(int j=0;j<HAND+20;++j)packed.scalars[j]=0.f;
  for(int j=PICK;j<RAW;++j)packed.scalars[j]=0.f;
  for(int j=0;j<CAT;++j)packed.categorical[j]=0;
  pack(b,packed);
 }
 int needed=1;
 for(int j=0;j<b.cards.cardsInHand;++j)needed=max(needed,b.cards.hand[j].getUpgradeCount()+1);
 if(needed>upgrade_levels(w)[0]){
  // Bit 2 already prevents packing and apply; bit 64 identifies table growth.
  atomicMax(allocator+3,needed);atomicOr(allocator+2,66);return;
 }
 for(int j=0;j<10;++j)selected[i*10+j]=(prefix>>j)&1;
 remaining[i]=native?0:max(0,int(packed.scalars[PICK])-__popc(unsigned(prefix&split_target::hand_mask)));
 Slots<TOKENS> queried,present;
 queried.words[0]=1u|((prefix&split_target::hand_mask)<<1);
 present.words[0]=1u|(15u<<21);
 for(int j=0;j<b.cards.cardsInHand;++j)present.add(1+j);
 for(int j=0;j<b.monsters.monsterCount;++j){
  auto id=b.monsters.arr[j].id;
  if(id!=MonsterId::INVALID && int(id)!=0)present.add(11+j);
 }
 for(int j=0;j<b.potionCapacity;++j){int id=int(b.potions[j]);if(id!=0&&id!=1)present.add(16+j);}
 for(int j=0;j<packed.selectionCount;++j)present.add(25+j);
 if(pending>=0)present.add(25);
 if constexpr(scalar_buttons) {
  for(int word=0;word<(TOKENS+31)/32;++word) queried.words[word]|=action_queries.words[word];
 } else for(int j=0;j<na;++j){
  int src=source_rows[(start+j)*10],tgt=targets[start+j];
  if(src>=0)queried.add(src);
  if(tgt>=0)queried.add(tgt);
 }
 int ne=0;
 for(int k=0;k<(TOKENS+31)/32;++k)ne+=__popc(present.words[k]|queried.words[k]);
 meta[i*4+1]=ne;atomicMax(allocator+3,ne);
 if constexpr(direct){
  for(int j=0;j<4;++j){
   decision_slots[i*8+j]=present.words[j];
   decision_slots[i*8+j+4]=queried.words[j];
  }
  meta[i*4+3]=value_only?2:1;
  return;
 }
 for(int ch=0;ch<(ne+63)/64;++ch){
  int at=atomicAdd(allocator+1,64);chunks[i*16+ch]=at;
  if(at>entity_capacity-64){atomicOr(allocator+2,2);return;}
 }
 // IDs carry canonical logical slots; zones carry key presence. Queries are
 // derived independently, including legal PAD candidates and prefix members.
 int row=0;
 for(int k=0;k<(TOKENS+31)/32;++k){
  unsigned used=present.words[k]|queried.words[k];
  while(used){
   const int j=32*k+__ffs(used)-1;
   const int at=physical(chunks,i,row++);
   ids[at]=j;zones[at]=present.has(j);monsters[at]=queried.has(j);
   used&=used-1;
  }
 }
 meta[i*4+3]=1;
}

// These views feed the existing embedding directly. Only the three derived
// intent fields are shared inside the block; they require rule evaluation.
template<bool compact_mask=false,bool direct=false,bool scalar_buttons=false,class Actions,class Store=LocalActions> inline void prepare(const BattleContext&b,const Actions&actions,int i,int prefix,const unsigned long long*w,
 unsigned*bits,int*keys,int*source_rows,int*targets,int*ids,int*zones,int*monsters,
 int*meta,int*chunks,int*allocator,int action_capacity,int entity_capacity,
 float*raw,int*cat,int*legal,float*selected,int*remaining,bool value_only,unsigned*decision_slots=nullptr,Store store={}){
 unsigned by_id[198]; Slots<198> mask; int count;
 project_buttons(b,actions,prefix,by_id,mask,count);
 prepare_projected<compact_mask,direct,scalar_buttons>(b,by_id,mask,count,i,prefix,w,bits,keys,
     source_rows,targets,ids,zones,monsters,meta,chunks,allocator,action_capacity,entity_capacity,
     raw,cat,legal,selected,remaining,value_only,decision_slots,store);
}

struct IntentFields {int kind,damage,hits;};
inline IntentFields normal_intent(const BattleContext& b,int slot){
 if(slot>=b.monsters.monsterCount || b.monsters.arr[slot].id==MonsterId::INVALID)return {};
 const auto& m=b.monsters.arr[slot];
 const auto move=m.getMoveBaseDamage(b);
 const int base=max(0,move.damage);
 return {compact_leaf::intentCategory(m,base),m.getIntentDamage(b,base),base?int(move.attackCount):0};
}
struct NormalCategories {
 const BattleContext& b;
 const IntentFields* intent;
 int operator[](int k)const{
  if(k<10)return k<b.cards.cardsInHand?int(b.cards.hand[k].getId()):0;
  if(k<25){
   const int j=(k-10)%5;
   if(j>=b.monsters.monsterCount || b.monsters.arr[j].id==MonsterId::INVALID)return 0;
   if(k<15)return int(b.monsters.arr[j].id);
   return k<20?int(b.monsters.arr[j].moveHistory[0]):intent[j].kind;
  }
  if(k<30 && k-25<b.potionCapacity)return int(b.potions[k-25]);
  return 0;
 }
};
struct NormalScalars {
 const BattleContext& b;
 const IntentFields* intent;
 bool operator!()const{return false;}
 float operator[](int k)const{
  const auto& p=b.player;
  if(k<6){
   switch(k){case 0:return p.curHp;case 1:return p.maxHp;case 2:return p.block;
    case 3:return p.energy;case 4:return b.turn;default:return p.gold;}
  }
  if(k<6+PS)return compact_leaf::playerPowerObservation(p,PlayerStatus(k-5));
  if(k<6+PS+24){
   switch(k-6-PS){
    case 0:return p.happyFlowerCounter;
    case 1:return p.incenseBurnerCounter;
    case 2:return p.inkBottleCounter;
    case 3:return p.inserterCounter;
    case 4:return p.nunchakuCounter;
    case 5:return p.penNibCounter;
    case 6:return p.sundialCounter;
    case 7:return p.haveUsedNecronomiconThisTurn;
    case 8:return p.cardsPlayedThisTurn;
    case 9:return p.attacksPlayedThisTurn;
    case 10:return p.skillsPlayedThisTurn;
    case 11:return p.orangePelletsCardTypesPlayed.test(0);
    case 12:return p.orangePelletsCardTypesPlayed.test(1);
    case 13:return p.orangePelletsCardTypesPlayed.test(2);
    case 14:return p.combustHpLoss;
    case 15:return p.devaFormEnergyPerTurn;
    case 16:return p.echoFormCardsDoubled;
    case 17:return p.panacheCounter;
    case 18:return p.cardsDiscardedThisTurn;
    case 19:return p.timesDamagedThisCombat;
    case 20:return p.bombDamage(1);
    case 21:return p.bombDamage(2);
    case 22:return p.bombDamage(3);
    case 23:return p.lastAttackUnblockedDamage;
   }
  }
  constexpr int first_monster=6+PS+25;
  if(k==first_monster-1)return b.postEnemyTurnBoundary;
  if(k<first_monster+30){
   const int j=(k-first_monster)/6;
   if(j>=b.monsters.monsterCount || b.monsters.arr[j].id==MonsterId::INVALID)return 0;
   const auto& m=b.monsters.arr[j];
   switch((k-first_monster)%6){case 0:return !m.isDeadOrEscaped();case 1:return m.curHp;
    case 2:return m.maxHp;case 3:return m.block;case 4:return intent[j].damage;default:return intent[j].hits;}
  }
  if(k<HAND){
   const int at=k-first_monster-30,j=at/MS;
   if(j>=b.monsters.monsterCount || b.monsters.arr[j].id==MonsterId::INVALID)return 0;
   return compact_leaf::monsterStatusValue(b.monsters.arr[j],at%MS);
  }
  if(k<HAND+20){
   const int j=(k-HAND)/2;
   if(j>=b.cards.cardsInHand)return 0;
   const auto& card=b.cards.hand[j];
   return (k-HAND)%2?(card.freeToPlayOnce?0:card.costForTurn):card.getUpgradeCount();
  }
  if(k==RAW-4)return p.hasRelicRuntime(RelicId::CENTENNIAL_PUZZLE);
  if(k==RAW-3)return p.hasRelicRuntime(RelicId::LIZARD_TAIL);
  if(k==RAW-2)return b.postEnemyTurnBoundary?b.pocketwatchCardsAtBoundary:p.cardsPlayedThisTurn;
  if(k==RAW-1)return p.neowLamentRemaining;
  return 0;
 }
};
template<class Scalars> inline float relic_value(const unsigned long long*w,int id,float initial,Scalars s){
 if(!s)return initial;
 for(int k=0;k<LIVE_RELIC_COUNT;++k)if(live_relic_ids(w)[k]==id){
  int column=live_relic_counter_columns(w)[k],mod=live_relic_counter_moduli(w)[k],stop=live_relic_counter_stop_turns(w)[k];
  float v=column==-5?s[RAW-1]:column==-4?s[RAW-2]:column==-3?s[4]+1.f:column<0?s[PICK+197-column]:s[6+PS+column];
  if(mod)v=fmodf(v,float(mod));if(stop&&v>=stop)v=0.f;
  return column==-1||column==-2?v:v/COUNTER_SCALE;
 }
 return initial;
}
constexpr int RELIC_CACHE=65+LIVE_RELIC_COUNT;
static_assert(LIVE_RELIC_COUNT<=32);

template<class Scalars> inline bool same_root_relics(const unsigned long long*w,Scalars s,const int*ids,
                             const float*counts,const float*cache,int lane){
 const int n=int(cache[64]);
 if(n>LIVE_RELIC_COUNT)return false;
 bool changed=false;
 if(lane<n){
  const int j=int(cache[65+lane]);
  changed=__float_as_uint(relic_value(w,ids[j],counts[j],s))!=__float_as_uint(counts[j]);
 }
 return !__any_sync(0xffffffffu,changed);
}

template<class Scalars> inline float player_feature(const unsigned long long*w,Scalars s,const float*root,int prefix,int k){
 if(k<6){
  if(k<2)return fminf(s[k],HP_SCALE)/HP_SCALE;
  if(k==2)return s[2]/BLOCK_SCALE;if(k==3)return s[3]/ENERGY_SCALE;
  if(k==4)return (s[4]+1.f)/TURN_SCALE;return s[1]?s[0]/s[1]:0.f;
 }
 if(k<SCALAR_COMBAT_COUNTERS){int j=player_status_columns(w)[k-SCALAR_PLAYER_BUFFS];return j<0?0.f:s[6+j]/BUFF_SCALE;}
 if(k<SCALAR_POST_ENEMY_TURN_BOUNDARY){int j=k-SCALAR_COMBAT_COUNTERS;float v=s[6+PS+j];return binary_counters(w)[j]?float(v!=0):v/COUNTER_SCALE;}
 if(k==SCALAR_POST_ENEMY_TURN_BOUNDARY)return s[6+PS+24];
 if(k==SCALAR_ASCENSION)return root[67];
 if(k==SCALAR_GOLD)return s[5]/GOLD_SCALE;
 if(k==SCALAR_PICK_REMAINING)return float(max(0,int(s[PICK])-__popc(unsigned(prefix&split_target::hand_mask))))/PICK_SCALE;
 if(k==SCALAR_CAN_PICK_ZERO)return s[PICK+1];if(k==SCALAR_CAN_PICK_ANY)return s[PICK+2];
 if(k>=SCALAR_RUN_KEYS&&k<SCALAR_RUN_KEYS+3)return root[64+k-SCALAR_RUN_KEYS];
 if(k>=SCALAR_COMBAT_EXIT_ANCHOR&&k<SCALAR_EXTRA)return 0.f;
 int j=k-SCALAR_EXTRA;
 if(j==0)return fminf(s[1],HP_SCALE)/HP_SCALE-fminf(s[0],HP_SCALE)/HP_SCALE;
 if(j==1)return log1pf(fmaxf(0.f,s[4]+1.f))/4.f;
 float hp=s[1]?s[0]/s[1]:0.f;return 1.f/(1.f+expf(-12.f*(hp-.25f*float(j-1))));
}

inline float pile_value(const BattleContext&b,const unsigned long long*w,int slot,int dim){
 const auto&pile=slot==22?b.cards.drawPile:slot==23?b.cards.discardPile:b.cards.exhaustPile;
 float base=0.f,upgrade=0.f,magnitude=0.f;int count=0;
 for(const auto&item:pile){int id=card(w)[int(item.id)],up=item.getUpgradeCount();
  base+=pile_base(w)[id*64+dim];if(up>0)upgrade+=pile_upgrade(w)[id*64+dim];magnitude+=float(up)/UPGRADE_SCALE;count+=id!=0;
 }
 return ((base+upgrade)+magnitude*pile_magnitude(w)[dim])/float(max(1,count))+log1pf(float(count))*pile_count(w)[dim]+pile_bias(w)[dim];
}
struct PackedPiles {const float*counts;const float*upgraded;const float*sums;};
inline float pile_value(const PackedPiles&b,const unsigned long long*w,int slot,int dim){
 float base=0.f,upgrade=0.f,magnitude=0.f;int count=0;const int offset=(slot-22)*compact_leaf::kCardIds;
 for(int native=0;native<compact_leaf::kCardIds;++native){const int n=int(b.counts[offset+native]);if(!n)continue;const int id=card(w)[native];
  base+=float(n)*pile_base(w)[id*64+dim];upgrade+=b.upgraded[offset+native]*pile_upgrade(w)[id*64+dim];magnitude+=b.sums[offset+native]/UPGRADE_SCALE;count+=id?n:0;
 }
 return ((base+upgrade)+magnitude*pile_magnitude(w)[dim])/float(max(1,count))+log1pf(float(count))*pile_count(w)[dim]+pile_bias(w)[dim];
}
inline float hand_input(const unsigned long long*w,float role,int id,int level,float up,float cost,
                        int selected,int dim){
 const int levels=upgrade_levels(w)[0];device_state::require(level>=0&&level<levels);
 const float card_value=card_token(w)[(id*2+int(up>0))*64+dim]+up*card_magnitude(w)[dim];
#ifdef STS_NATIVE_PRINTED_CARDS
 const int index=id*2+int(level>0);
 const float dmg=id==int(sts::CardId::SEARING_BLOW) ? float(double(level)*(level+7.)*.5+12.) : damage(w)[index];
 const float blk=block(w)[index];
#else
 const float dmg=damage(w)[id*levels+level], blk=block(w)[id*levels+level];
#endif
#ifdef STS_TRANSPOSED_WEIGHTS
 const float*v=hand_weight(w)+dim;
 const float extra=hand_bias(w)[dim]+cost*v[0]+dmg/DMG_SCALE*v[64]+blk/BLOCK_SCALE*v[128]+float(selected)*v[192];
#else
 const float*v=hand_weight(w)+dim*4;
 const float extra=hand_bias(w)[dim]+cost*v[0]+dmg/DMG_SCALE*v[1]+blk/BLOCK_SCALE*v[2]+float(selected)*v[3];
#endif
 return role+(card_value+extra);
}
// warp_features requires every lane in a full warp to own the same token,
// with dim % 32 equal to the lane index. Scalar callers retain the default.
template<bool warp_features=false,class Piles,class Scalars,class Categories> inline float token(const Piles&b,const unsigned long long*w,Scalars s,Categories c,
 const float*root,const int*relic_ids,const float*relic_counts,int prefix,int slot,int dim){
 int role=slot==0?0:slot<=10?1:slot<=15?2:slot<=20?3:slot==21?4:slot<=24?slot-17:8;
 if(slot==25 && split_target::pending(prefix)>=0){role=9;slot=split_target::source(split_target::pending(prefix));}
 float value=roles(w)[role*64+dim];
 if(slot==0){
  float p=player_bias(w)[dim];
  if constexpr(warp_features){
   for(int base=0;base<SCALAR_WIDTH;base+=32){
    int lane=dim%32,k=base+lane;
    float feature=k<SCALAR_WIDTH?player_feature(w,s,root,prefix,k):0.f;
    unsigned nonzero=__ballot_sync(0xffffffffu,feature!=0.f);
    while(nonzero){
     const int j=__ffs(nonzero)-1;
     float x=__shfl_sync(0xffffffffu,feature,j);
#ifdef STS_TRANSPOSED_WEIGHTS
     p+=player_weight(w)[(base+j)*64+dim]*x;
#else
     p+=player_weight(w)[dim*SCALAR_WIDTH+base+j]*x;
#endif
     nonzero&=nonzero-1;
    }
   }
   // A sum that cancels to zero can inherit the sign of a skipped zero term.
   if(p==0.f){
    p=player_bias(w)[dim];
#ifdef STS_TRANSPOSED_WEIGHTS
    for(int k=0;k<SCALAR_WIDTH;++k)p+=player_weight(w)[k*64+dim]*player_feature(w,s,root,prefix,k);
#else
    for(int k=0;k<SCALAR_WIDTH;++k)p+=player_weight(w)[dim*SCALAR_WIDTH+k]*player_feature(w,s,root,prefix,k);
#endif
   }
  }else
#ifdef STS_TRANSPOSED_WEIGHTS
   for(int k=0;k<SCALAR_WIDTH;++k)p+=player_weight(w)[k*64+dim]*player_feature(w,s,root,prefix,k);
#else
   for(int k=0;k<SCALAR_WIDTH;++k)p+=player_weight(w)[dim*SCALAR_WIDTH+k]*player_feature(w,s,root,prefix,k);
#endif
  int turn=std::clamp(int(s[4]+1.f),0,31),reason_id=select_context(w)[c[30]];
  return value+((p+turn_bucket(w)[turn*64+dim])+reason(w)[reason_id*64+dim])+root[dim];
 }
 if((slot>=1&&slot<=10)||slot>=25){
  bool hand=slot<=10;int j=hand?slot-1:slot-25;
  int id=card(w)[c[(hand?0:31)+j]];float up=s[hand?HAND+2*j:PICK+4+j]/UPGRADE_SCALE;
  float cost=scaled_cost(s[hand?HAND+2*j+1:PICK+100+j]);
  if(hand)return hand_input(w,value,id,int(s[HAND+2*j]),up,cost,(prefix>>j)&1,dim);
  float card_value=card_token(w)[(id*2+int(up>0))*64+dim]+up*card_magnitude(w)[dim];
#ifdef STS_TRANSPOSED_WEIGHTS
  float extra=choice_bias(w)[dim]+cost*choice_weight(w)[dim]+float(c[127+j]>0&&id==0)*choice_weight(w)[64+dim];
#else
  float extra=choice_bias(w)[dim]+cost*choice_weight(w)[dim*2]+float(c[127+j]>0&&id==0)*choice_weight(w)[dim*2+1];
#endif
  return value+((card_value+extra)+zone(w)[c[223]*64+dim]);
 }
 if(slot<=15){
  int j=slot-11,mi=monster(w)[c[10+j]],move_id=move(w)[c[15+j]],intent=c[20+j];
  bool explosion=move_id==EXPLODER_MOVE;if(explosion)intent=0;
  float total=monster_bias(w)[dim]+monster_id_token(w)[mi*64+dim]+monster_move_token(w)[move_id*64+dim]+monster_intent_token(w)[intent*64+dim];
  const int m=6+PS+24+1+j*6;
  const float numeric[6]={s[m+0],fminf(s[m+1],HP_SCALE)/HP_SCALE,s[m+2]?s[m+1]/s[m+2]:0.f,s[m+3]/BLOCK_SCALE,explosion?0.f:s[m+4]/DMG_SCALE,explosion?0.f:s[m+5]/HITS_SCALE};
#ifdef STS_TRANSPOSED_WEIGHTS
  const float*weight=monster_weight(w)+dim;
  for(int k=0;k<6;++k)total+=numeric[k]*weight[k*64];
#else
  const float*weight=monster_weight(w)+dim*(6+MONSTER_BUFF_WIDTH);
  for(int k=0;k<6;++k)total+=numeric[k]*weight[k];
#endif
  float before_buffs=total;
  if constexpr(warp_features){
   for(int base=0;base<MONSTER_BUFF_WIDTH;base+=32){
    const int k=base+dim%32;
    const int at=k<MONSTER_BUFF_WIDTH?monster_status_columns(w)[k]:-1;
    const float v=at<0||s[m+0]<=0?0.f:s[6+PS+25+30+j*MS+at]/BUFF_SCALE;
    unsigned nonzero=__ballot_sync(0xffffffffu,v!=0.f);
    while(nonzero){
     const int index=__ffs(nonzero)-1;
#ifdef STS_TRANSPOSED_WEIGHTS
     total+=__shfl_sync(0xffffffffu,v,index)*weight[(6+base+index)*64];
#else
     total+=__shfl_sync(0xffffffffu,v,index)*weight[6+base+index];
#endif
     nonzero&=nonzero-1;
    }
   }
  }
  if(!warp_features || total==0.f){
   total=before_buffs;
#ifdef STS_TRANSPOSED_WEIGHTS
   for(int k=0;k<MONSTER_BUFF_WIDTH;++k){int at=monster_status_columns(w)[k];float v=(at<0||s[m+0]<=0)?0.f:s[6+PS+25+30+j*MS+at]/BUFF_SCALE;total+=v*weight[(6+k)*64];}
#else
   for(int k=0;k<MONSTER_BUFF_WIDTH;++k){int at=monster_status_columns(w)[k];float v=(at<0||s[m+0]<=0)?0.f:s[6+PS+25+30+j*MS+at]/BUFF_SCALE;total+=v*weight[6+k];}
#endif
  }
  return value+total;
 }
 if(slot<=20)return value+potion_token(w)[potion(w)[c[25+slot-16]]*64+dim];
 if(slot==21){
  float total=0.f;
  if constexpr(warp_features){
   const int lane=dim%32;
   for(int start=0;start<RELIC_WIDTH;start+=32){
    const int index=start+lane;
    const int own_id=index<RELIC_WIDTH?relic_ids[index]:0;
    unsigned occupied=__ballot_sync(0xffffffffu,own_id!=0);
    if(!occupied)continue;
    float own_value=0.f,own_count=0.f,own_log=0.f;
    if(own_id){
     own_value=relic_value(w,own_id,relic_counts[index],s);
     own_count=rintf(own_value*COUNTER_SCALE);
     own_log=copysignf(log1pf(fabsf(own_value)),own_value);
    }
    // Visit occupied indices in ascending order to preserve accumulation order.
    while(occupied){
     const int next=__ffs(occupied)-1;
     const int id=__shfl_sync(0xffffffffu,own_id,next);
     float x=__shfl_sync(0xffffffffu,own_value,next);
     float count=__shfl_sync(0xffffffffu,own_count,next);
     const float*g=relic_counter(w)+id*640+dim;
     float term=g[0]*x+g[64]*__shfl_sync(0xffffffffu,own_log,next);
     constexpr int periods[8]={2,3,4,5,6,7,8,10};
     for(int k=0;k<8;++k){float period=float(periods[k]);float rem=count-floorf(count/period)*period;term+=g[(k+2)*64]*rem/period;}
     total+=relic_identity(w)[id*64+dim]+term;
     occupied&=occupied-1;
    }
   }
  }else for(int j=0;j<RELIC_WIDTH;++j){int id=relic_ids[j];if(!id)continue;
   float x=relic_value(w,id,relic_counts[j],s),count=rintf(x*COUNTER_SCALE);
   const float*g=relic_counter(w)+id*640+dim;float term=g[0]*x+g[64]*copysignf(log1pf(fabsf(x)),x);
   constexpr int periods[8]={2,3,4,5,6,7,8,10};
   for(int k=0;k<8;++k){float period=float(periods[k]);float rem=count-floorf(count/period)*period;term+=g[(k+2)*64]*rem/period;}
   total+=relic_identity(w)[id*64+dim]+term;
  }
  return value+total;
 }
 return value+pile_value(b,w,slot,dim);
}
}
