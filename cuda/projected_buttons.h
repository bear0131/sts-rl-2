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
 union {
     unsigned char sourceTargets[15];
     struct { unsigned char zone, count; } selection;
 };

 // A source choice changes only the policy prefix. All native target handles
 // were enumerated on this same battle page before source IDs were collapsed.
 void selectTargets(int group) {
     const unsigned targets = sourceTargets[group];
     mask = {};
     count = 0;
     for (int t = 0; t < 5; ++t) {
         if (!(targets & (1u << t))) continue;
         by_id[1 + t] = by_id[1 + 6 * group + t];
         mask.add(1 + t);
         ++count;
     }
 }
};
}
