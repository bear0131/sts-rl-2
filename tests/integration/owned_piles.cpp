#include "training/owned_piles.h"
#include "training/student_pile.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>
struct Card {
  int id = 0, uid = 0, cost = 0, up = 0;
  bool operator==(const Card &b) const {
    return id == b.id && uid == b.uid && cost == b.cost && up == b.up;
  }
};
using Zone = training_battle::Pile<Card>;
using Values = std::array<std::vector<Card>, 3>;
struct Battle {
  training_battle::CardPool<Card> store;
  Zone draw{store}, discard{store}, exhaust{store};
  Zone &zone(unsigned j) { return j == 0 ? draw : j == 1 ? discard : exhaust; }
};
std::vector<Card> values(const Zone &z) { return {z.begin(), z.end()}; }
void compare(Battle &b, const Values &expected) {
  for (int i = 0; i < 3; ++i)
    assert(values(b.zone(i)) == expected[i]);
}
template<bool load> struct PileSnapshot {
  static constexpr bool reading = load;
  std::vector<Card> words;
  void field(std::vector<Card>& pile) {
    if constexpr (load) pile = words;
    else words = pile;
  }
};
void checkStudentPile() {
  using Pile = training_battle::StudentPile<std::vector<Card>>;
  Pile pile;
  pile.push_back(Card{2});
  pile.push_back(Card{3});
  const Pile& read = pile;
  auto rev = pile.revision();
  assert(read.size() == 2 && read[0].id == 2 && read.back().id == 3);
  assert(read.end() - read.begin() == 2 && read.revision() == rev);
  PileSnapshot<false> saved;
  visit(saved, pile);
  assert(read.revision() == rev);
  Pile branch = pile;
  branch[0].up++;
  assert(branch.revision() && read[0].up == 0 && read.revision() == rev);
  std::reverse(pile.begin(), pile.end());
  assert(read.revision() > rev && read[0].id == 3);
  rev = read.revision();
  PileSnapshot<true> restored{saved.words};
  visit(restored, pile);
  assert(read.revision() > rev && read[0].id == 2);
  rev = read.revision();
  pile = branch;
  assert(read.revision() > rev && read[0].up == 1);
  rev = read.revision();
  pile.resize(read.size());
  assert(read.revision() == rev);
  pile.clear();
  assert(read.revision() > rev && read.empty());
}
int main() {
  checkStudentPile();
  unsigned moves = 0;
  for (int n : {0, 1, 13, 63, 64, 65, 127, 128, 129, 257}) {
    for (int seed = 0; seed < 16; ++seed) {
      Battle root, child, sibling;
      Values original, model, other;
      std::mt19937 rng(31 * n + seed);
      for (int i = 0; i < n; ++i) {
        int zone = (seed % 3) ? int(rng() % 3) : 0;
        Card c{int(rng() % 9), i / 2, i % 7, i % 3};
        root.zone(zone).push_back(c);
        original[zone].push_back(c);
      }
      for (int j = 0; j < 3; ++j) {
        child.zone(j) = root.zone(j);
        sibling.zone(j) = root.zone(j);
      }
      model = original;
      other = model;
      for (int iter = 0; iter < 250; ++iter) {
        int j = int(rng() % 3), k = (j + 1 + int(rng() % 2)) % 3;
        auto &z = child.zone(j);
        auto &v = model[j];
        int size = int(v.size()), pos = int(rng() % (size + 1));
        Card c{int(rng() % 13), int(rng() % 98), int(rng() % 7),
               int(rng() % 5)};
        switch (rng() % 12) {
        case 0:
          z.push_back(c);
          v.push_back(c);
          break;
        case 1:
          z.insert(z.begin() + pos, c);
          v.insert(v.begin() + pos, c);
          break;
        case 2:
          if (pos < size) {
            z.erase(z.begin() + pos);
            v.erase(v.begin() + pos);
          }
          break;
        case 3:
          if (size) {
            z.pop_back();
            v.pop_back();
          }
          break;
        case 4: {
          auto len = rng() % 176;
          z.resize(len);
          v.resize(len);
          break;
        }
        case 5:
          z.clear();
          v.clear();
          break;
        case 6:
          z = child.zone(k);
          v = model[k];
          break;
        case 7:
          if (size) {
            z.push_back(z[size / 2]);
            Card own = v[size / 2];
            v.push_back(own);
          }
          break;
        case 8:
          if (pos < size) {
            z[pos].cost = -7;
            v[pos].cost = -7;
          }
          break;
        case 9:
          std::reverse(z.begin(), z.end());
          std::reverse(v.begin(), v.end());
          break;
        case 10:
          if (size) {
            auto &held = z[0];
            auto before = held;
            child.zone(k).push_back(c);
            model[k].push_back(c);
            assert(held == before);
          }
          break;
        case 11:
          z = z;
          break;
        }
        ++moves;
        compare(child, model);
        compare(root, original);
        compare(sibling, other);
      }
    }
  }
  assert(moves == 40000);
  std::printf("%u edits matched independent vectors, root and sibling\n",
              moves);
}
