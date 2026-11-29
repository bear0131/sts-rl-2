#pragma once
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
