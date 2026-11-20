#include "combat/BattleContext.h"

#include "sim/search/PlayoutEntities.h"
#include "game/GameContext.h"
#include "sim/search/Nosl.h"
#include "sim/search/CombatChoices.h"

#include <random>
#include <cmath>
#include "state_codec.h"
#include "bridge_common.h"
#define __noinline__ __attribute__((noinline))
#include "public_action.h"
#undef __noinline__

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
namespace py=pybind11;

py::dict search_entity_dict(const std::vector<sts::search::PlayoutEntity>&rows){
 int n=rows.size();py::array_t<int> ids(n),zones(n),monsters(n);py::array_t<float> numbers({n,16});
 for(int i=0;i<n;++i){ids.mutable_data()[i]=rows[i].id;zones.mutable_data()[i]=rows[i].zone;monsters.mutable_data()[i]=rows[i].monster;
  std::copy_n(rows[i].numbers.data(),16,numbers.mutable_data()+i*16);
 }
 py::dict d;d["ids"]=ids;d["zones"]=zones;d["monsters"]=monsters;d["numbers"]=numbers;return d;
}

struct CpuSearchState {
 sts::BattleContext state;
 explicit CpuSearchState(const sts::BattleContext&b):state(b){
#ifdef STS_ENABLE_RULE_TRACE
 state.atomicStepObserver={};
#endif
 }
 explicit CpuSearchState(py::array_t<unsigned long long,py::array::c_style> words){
  device_state::Archive<true> r{words.mutable_data(),int(words.size())};r.field(state);device_state::require(r.at==int(words.size()));
 }
 py::dict snapshot(){
  std::vector<unsigned long long> tmp(8192);
  device_state::Archive<false> w{tmp.data(),int(tmp.size())};w.field(state);
  py::array_t<unsigned long long> words(w.at);std::copy_n(tmp.data(),w.at,words.mutable_data());
  py::dict d;d["words"]=words;d["queue_size"]=state.actionQueue.size;d["max_vector"]=w.max_vector;
  // The original flex GPU vector grows beyond its 128-element inline storage.
  d["portable"]=w.portable;
  d["input_state"]=int(state.inputState);d["outcome"]=int(state.outcome);
  return d;
 }
 std::vector<unsigned> actions()const{
  std::vector<unsigned> out;for(auto a:device_state::legal_actions(state))out.push_back(a.bits);return out;
 }
 py::dict root_plan(unsigned long long nonce,int budget,double temperature,int depth,bool boss){
  if(state.outcome!=sts::Outcome::UNDECIDED||budget<=0||depth<0||depth>200||!std::isfinite(temperature)||temperature<=0)
   throw std::invalid_argument("invalid finite root plan");
  auto legal=device_state::legal_actions(state);if(legal.empty())throw std::logic_error("empty root");
  std::vector<unsigned> bits;std::vector<unsigned long long> semantic;std::vector<int> order;
  for(auto a:legal){bits.push_back(a.bits);semantic.push_back(mirror_semantics::publicActionKey<mirror_semantics::StrongPublicHash>(state,a));order.push_back(int(order.size()));}
  std::mt19937_64 shuffle(sts::search::noslMix(nonce^0x5045524dULL));std::shuffle(order.begin(),order.end(),shuffle);
  auto snap=snapshot();py::dict d;d["snapshot"]=snap;d["action_bits"]=bits;d["semantic"]=semantic;d["order"]=order;
  d["nonce"]=nonce;d["budget"]=budget;d["temperature"]=temperature;d["depth_limit"]=depth;d["boss"]=boss;d["max_hp"]=state.player.maxHp;
  d["eligible"]=py::cast<bool>(snap["portable"])&&(state.inputState==sts::InputState::PLAYER_NORMAL||state.inputState==sts::InputState::CARD_SELECT);
  return d;
 }
 void step(unsigned bits){
  auto a=device_state::legal_actions(state);
  device_state::require(std::any_of(a.begin(),a.end(),[&](auto x){return x.bits==bits;}));
  sts::search::Action(bits).execute(state);
 }
};
PYBIND11_MODULE(gpu_search_bridge,m){
 m.def("inventory",[](const sts::GameContext&gc){py::dict d;d["inventory"]=search_entity_dict(sts::search::playoutInventory(gc));d["master_deck_size"]=gc.deck.size();return d;});
 m.attr("state_schema")=2;
 m.attr("cpu_battle_bytes")=sizeof(sts::BattleContext);
 m.attr("arity")=py::make_tuple(device_state::arity<sts::BattleContext>(),device_state::arity<sts::Player>(),
    device_state::arity<sts::Monster>(),device_state::arity<sts::CardManager>(),device_state::arity<sts::CardSelectInfo>());
 py::class_<CpuSearchState>(m,"State")
 .def(py::init<const sts::BattleContext&>())
 .def(py::init<py::array_t<unsigned long long,py::array::c_style>>())
 .def("battle_copy",[](const CpuSearchState &source){return source.state;},
      "Return an independent native battle for whole-game continuation.")
 .def("root_plan",&CpuSearchState::root_plan)
 .def("snapshot",&CpuSearchState::snapshot).def("actions",&CpuSearchState::actions).def("step",&CpuSearchState::step);
}
