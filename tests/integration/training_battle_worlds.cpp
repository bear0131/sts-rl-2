#include "combat/BattleContext.h"
#include "sim/search/Action.h"
#include "sim/search/Nosl.h"
#include "state_codec.h"
#include <array>
#include <cassert>
#include <cstdio>
#include <fstream>
#include <vector>
namespace sts::search {
void noslRedeterminize(BattleContext &, std::uint64_t);
}
using namespace sts;
using Act = search::Action;
using Word = unsigned long long;
struct Counts {
  unsigned roots = 0, worlds = 0, branches = 0, steps = 0, terminals = 0,
           limits = 0;
};

void emit(const void *data, size_t bytes) {
  assert(std::fwrite(data, 1, bytes, stdout) == bytes);
}
// A real unupgraded Defend from rank 0. Include queue cursors and RNGs:
// they survive in the round-568 archive after the two queues have drained.
void check_defend(BattleContext &before, BattleContext &after) {
  assert(before.cards.hand[1].id == CardId::DEFEND_RED);
  assert(before.cards.hand[1].uniqueId == 6);
  assert(before.player.energy == 1 && after.player.energy == 0);
  assert(before.player.block == 0 && after.player.block == 5);
  assert(before.player.cardsPlayedThisTurn == 3 &&
         after.player.cardsPlayedThisTurn == 4);
  assert(before.player.skillsPlayedThisTurn == 2 &&
         after.player.skillsPlayedThisTurn == 3);
  assert(before.cards.cardsInHand == 4 && after.cards.cardsInHand == 3);
  assert(before.cards.discardPile.size() == 2 &&
         after.cards.discardPile.size() == 3);
  assert(after.cards.discardPile.back().uniqueId == 6);
  assert(before.curCardQueueItem.card.uniqueId == 11 &&
         after.curCardQueueItem.card.uniqueId == 6);
  assert(before.cardQueue.size == 0 && after.cardQueue.size == 0);
  assert(before.cardQueue.frontIdx == 2 && after.cardQueue.frontIdx == 3);
  assert(before.cardQueue.backIdx == 2 && after.cardQueue.backIdx == 3);
  assert(before.loopCount == 19 && after.loopCount == 23);
  assert(after.inputState == InputState::PLAYER_NORMAL &&
         after.outcome == Outcome::UNDECIDED);
  auto unchanged = [](BattleContext &b) {
    std::array<Word, 8192> data{};
    device_state::Archive<false> w{data.data(), int(data.size())};
    w.fields(b.aiRng, b.cardRandomRng, b.miscRng, b.monsterHpRng, b.potionRng,
             b.shuffleRng, b.monsters, b.actionQueue, b.cards.drawPile,
             b.cards.exhaustPile);
    return std::vector<Word>(data.begin(), data.begin() + w.at);
  };
  assert(unchanged(before) == unchanged(after));
}
int main(int argc, char **argv) {
  Counts count;
  unsigned defend_examples = 0;
  for (int f = 1; f < argc; ++f) {
    std::ifstream in(argv[f], std::ios::binary);
    auto read = [&](auto *value, size_t n = 1) {
      in.read(reinterpret_cast<char *>(value), n * sizeof(*value));
      assert(in);
    };
    unsigned roots;
    read(&roots);
    for (unsigned r = 0; r < roots; ++r) {
      unsigned n;
      read(&n);
      assert(n <= 8192);
      std::array<Word, 8192> words;
      read(words.data(), n);
      BattleContext root{};
      device_state::Archive<true> reader{words.data(), int(n)};
      reader.field(root);
      assert(unsigned(reader.at) == n);
      ++count.roots;
      for (unsigned draw = 0; draw < 4; ++draw) {
        auto world = root;
        auto seed = search::noslMix((std::uint64_t(f) << 40) +
                                    (std::uint64_t(r) << 8) + draw);
        search::noslRedeterminize(world, seed);
        ++count.worlds;
        auto initial = Act::enumerateCombatActions(world);
        for (size_t first = 0; first < initial.size(); ++first) {
          auto b = world;
          ++count.branches;
          for (unsigned depth = 0; depth < 32; ++depth) {
            const auto actions =
                depth ? Act::enumerateCombatActions(b) : initial;
            unsigned num = unsigned(actions.size());
            assert(num);
            emit(&num, sizeof num);
            for (const auto &a : actions)
              emit(&a.bits, sizeof a.bits);
            auto a =
                actions[depth ? search::noslMix(seed + depth) % num : first];
            a.execute(b);
            if (f == 1 && r == 7 && draw == 0 && depth == 0 && a.bits == 1) {
              check_defend(world, b);
              ++defend_examples;
            }
            ++count.steps;
            auto saved = b;
            device_state::Archive<false> writer{words.data(),
                                                int(words.size())};
            writer.field(saved);
            emit(&writer.at, sizeof writer.at);
            emit(words.data(), writer.at * sizeof(Word));
            emit(&b.loopCount, sizeof b.loopCount);
            if (b.outcome != Outcome::UNDECIDED) {
              ++count.terminals;
              break;
            }
            if (depth == 31)
              ++count.limits;
          }
        }
      }
    }
  }
  assert(defend_examples == 1);
  assert(count.roots == 393 && count.worlds == 1572 && count.branches == 8388 &&
         count.steps == 112329);
  std::fprintf(stderr,
               "%u roots, %u worlds, %u branches, %u steps, %u terminals, %u "
               "depth limits\n",
               count.roots, count.worlds, count.branches, count.steps,
               count.terminals, count.limits);
}
