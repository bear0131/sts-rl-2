#include "combat_teacher.h"
#include "student_vocabulary.h"
#include <ATen/ATen.h>
#include <numeric>
namespace sts::train {
at::Tensor CombatTeacher::bindStudentInputs(bool transposedWeights) {
    static_assert(int(sts::CardId::SEARING_BLOW) == 288);
    using namespace vocab;
    using at::Tensor;
    auto integer = at::TensorOptions().dtype(at::kInt).device(device);
    auto range = [&](int length) { return at::arange(length, integer); };
    auto ints = [&](const auto &array) {
        return at::tensor(c10::ArrayRef<int>(array, std::size(array)), integer);
    };
    auto mapMonster = std::vector<int>(66);
    std::iota(mapMonster.begin(), mapMonster.end(), 0);
    std::swap(mapMonster[23], mapMonster[37]);
    Tensor monster = at::tensor(mapMonster, integer);
    auto s = [&](const std::string &key) -> const Tensor & { return w("student.combat." + key); };
    auto pw = s("pile_projection.weight"), mw = s("monster_projection.weight");
    auto cards = s("card.weight").clone();
    cards[0].zero_();
    auto projected = at::linear(cards, s("summaries.card_projection.weight"));
    auto pile = pw.narrow(1, 0, 64);
    std::vector<float> damage(371 * 2), block(damage.size());
    for (const auto &c : printed) {
        damage[2 * c.id] = float(c.damage);
        damage[2 * c.id + 1] = float(c.upgradedDamage);
        block[2 * c.id] = float(c.block);
        block[2 * c.id + 1] = float(c.upgradedBlock);
    }
    auto f = cards.options();
    inputTables = {range(371),
                   monster,
                   range(197),
                   (range(44) - 1).clamp_min(0),
                   range(21),
                   ints(liveRelics),
                   ints(counterColumns),
                   ints(counterModuli),
                   ints(stopTurns),
                   ints(playerStatus),
                   ints(monsterStatus),
                   ints(binaryCounters),
                   at::tensor(damage, f),
                   at::tensor(block, f),
                   at::full({1}, 32768, integer),
                   transposedWeights ? s("player_projection.weight").transpose(0, 1) : s("player_projection.weight"),
                   s("player_projection.bias"),
                   s("turn_bucket.weight"),
                   s("choice_reason.weight"),
                   s("roles.weight"),
                   at::linear(cards, s("card_projection.weight").narrow(1, 0, 64), s("card_projection.bias")),
                   s("card_projection.weight").select(1, 64),
                   transposedWeights ? s("hand_context.weight").transpose(0, 1) : s("hand_context.weight"),
                   s("hand_context.bias"),
                   transposedWeights ? s("choice_context.weight").transpose(0, 1) : s("choice_context.weight"),
                   s("choice_context.bias"),
                   s("choice_zone.weight"),
                   s("potion.weight"),
                   at::linear(s("monster_id.weight"), mw.narrow(1, 0, 32)),
                   at::linear(s("monster_move.weight"), mw.narrow(1, 32, 32)),
                   at::linear(s("monster_intent.weight"), mw.narrow(1, 64, 16)),
                   transposedWeights ? mw.slice(1, 80).transpose(0, 1) : mw.slice(1, 80),
                   s("monster_projection.bias"),
                   at::linear(projected.select(1, 0), pile),
                   at::linear(projected.select(1, 1) - projected.select(1, 0), pile),
                   at::linear(s("summaries.upgrade_projection"), pile),
                   pw.select(1, 64),
                   s("pile_projection.bias"),
                   s("summaries.relic_identity.weight"),
                   s("summaries.relic_counter.weight")};
    std::vector<int64_t> addresses;
    for (auto &t : inputTables) {
        t = t.contiguous();
        addresses.push_back(reinterpret_cast<int64_t>(t.data_ptr()));
    }
    std::vector<float> counts(121, 1.f);
    for (int n = 1; n <= 10; ++n)
        for (int k = 1; k <= 10; ++k)
            counts[n * 11 + k] = counts[(n - 1) * 11 + k] + counts[(n - 1) * 11 + k - 1];
    completionCounts = at::tensor(counts, f);
    return at::tensor(addresses, integer.dtype(at::kLong));
}
} // namespace sts::train
