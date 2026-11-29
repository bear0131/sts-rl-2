#pragma once
namespace deck_input {
template<int Size> struct Slots {
 unsigned words[(Size+31)/32]{};
 void add(int i){words[i/32]|=1u<<(i%32);}
 bool has(int i)const{return (words[i/32]>>(i%32))&1u;}
};
struct ProjectedButtons {
 Slots<198> mask;
 unsigned by_id[198];
 int count;
};
}
