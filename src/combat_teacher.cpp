#include "combat_teacher.h"
#include <ATen/ATen.h>
#include <algorithm>
#include <cstddef>
#include <stdexcept>

namespace sts::train {
using at::Tensor;
namespace {
using I = std::int64_t;
template <class T> Tensor upload(const std::vector<T> &data, at::IntArrayRef shape, at::Device device) {
    auto type = c10::CppTypeToScalarType<T>::value;
    if (data.empty())
        return at::empty(shape, at::TensorOptions().dtype(type).device(device));
    return at::from_blob(const_cast<T *>(data.data()), shape, at::TensorOptions().dtype(type))
        .to(device, type, false, true);
}
Tensor embed(const Tensor &weights, const Tensor &ids) { return at::embedding(weights, ids); }
Tensor normalized(const Tensor &x, const Tensor &scale, const Tensor &bias) {
    return at::layer_norm(x, {x.size(-1)}, scale, bias, 1e-5);
}
struct QKV {
    Tensor q, k, v;
};
QKV project(const Tensor &x, const std::map<std::string, Tensor> &w, const std::string &p) {
    auto h = normalized(x, w.at(p + ".norm1.weight"), w.at(p + ".norm1.bias"));
    auto qkv = at::linear(h, w.at(p + ".qkv.weight"), w.at(p + ".qkv.bias"))
                   .reshape({x.size(0), x.size(1), 3, 4, x.size(2) / 4})
                   .permute({2, 0, 3, 1, 4});
    return {qkv[0], qkv[1], qkv[2]};
}
Tensor attend(const Tensor &x, const QKV &p, const Tensor &allowed, const std::map<std::string, Tensor> &w,
              const std::string &n) {
    auto h = at::scaled_dot_product_attention(p.q, p.k, p.v, allowed).transpose(1, 2).reshape_as(x);
    auto y = x + at::linear(h, w.at(n + ".mix.weight"), w.at(n + ".mix.bias"));
    h = normalized(y, w.at(n + ".norm2.weight"), w.at(n + ".norm2.bias"));
    h = at::relu(at::linear(h, w.at(n + ".ff1.weight"), w.at(n + ".ff1.bias")));
    return y + at::linear(h, w.at(n + ".ff2.weight"), w.at(n + ".ff2.bias"));
}
// Compact occupied positions stably into the leftmost columns. The original
// slot is retained by the token's positional embedding before this gather.
std::pair<Tensor, Tensor> pack(const Tensor &x, const Tensor &mask, I width) {
    auto positions = at::arange(mask.size(1), mask.options().dtype(at::kLong)).expand_as(mask);
    auto pick = (positions + mask.logical_not().to(at::kLong) * mask.size(1))
                    .argsort(I{1}, false)
                    .narrow(1, 0, width);
    return {x.gather(1, pick.unsqueeze(2).expand({-1, -1, x.size(2)})), mask.gather(1, pick)};
}
} // namespace
const Tensor &CombatTeacher::w(const std::string &s) const { return weights.at(s); }
Tensor CombatTeacher::linear(const Tensor &x, const std::string &n, bool bias) const {
    return at::linear(x, w(n + ".weight"), bias ? w(n + ".bias") : Tensor{});
}
Tensor CombatTeacher::cards(const Tensor &ids, const Tensor &up, const Tensor &misc) const {
    auto table = w("teacher.entities.card.weight").flatten(0, 1);
    auto c = embed(table, 2 * ids + up.gt(0).to(at::kLong));
    auto x = linear(at::cat({c, up.unsqueeze(2)}, 2), "teacher.entities.card_projection");
    return x + linear(misc.unsqueeze(2), "teacher.card_misc", false) +
           w("teacher.position.deck").narrow(0, 0, ids.size(1)) + w("teacher.roles.deck");
}
CombatTeacher::CombatTeacher(const Checkpoint &cp, const std::vector<CombatContext> &contexts, at::Device d)
    : device(d) {
    TORCH_CHECK(!contexts.empty(), "the combat prefix requires a root");
    for (const auto &v : cp.parameters) {
        if (v.dtype != "torch.FloatStorage")
            continue;
        weights.emplace(v.name,
                        at::from_blob(const_cast<unsigned char *>(v.data), v.shape, v.stride, at::kFloat)
                            .to(device, at::kFloat, false, true));
    }
    I n = contexts.size(), deck = 0, relic = 0, width = 0;
    for (auto &g : contexts) {
        deck = std::max<I>(deck, g.inventory.deckCount);
        relic = std::max<I>(relic, g.inventory.relicCount);
        width = std::max<I>(width, g.tokenCount());
    }
    std::vector<I> characters(n), bosses(n), ds(n * deck), rs(n * relic), rooms(n * 105);
    std::vector<float> run(n * 3), keys(n * 3), up(n * deck), misc(n * deck), fields(n * 105 * 12);
    for (I i = 0; i < n; ++i) {
        const auto &g = contexts[i];
        characters[i] = g.character;
        bosses[i] = g.boss;
        std::copy(g.run.begin(), g.run.end(), run.begin() + i * 3);
        std::copy(g.keys.begin(), g.keys.end(), keys.begin() + i * 3);
        for (int j = 0; j < g.inventory.deckCount; ++j) {
            ds[i * deck + j] = g.cards[j];
            up[i * deck + j] = g.upgrades[j];
            misc[i * deck + j] = g.inventory.misc[j] / 100.f;
        }
        for (int j = 0; j < g.inventory.relicCount; ++j)
            rs[i * relic + j] = g.inventory.relics[j];
        for (auto &t : g.map) {
            rooms[i * 105 + t.slot] = t.room;
            std::copy(t.features.begin(), t.features.end(), fields.begin() + (i * 105 + t.slot) * 12);
        }
    }
    deckIds = upload(ds, {n, deck}, d);
    deckUpgrades = upload(up, {n, deck}, d);
    deckMisc = upload(misc, {n, deck}, d);
    relics = upload(rs, {n, relic}, d);
    runKeys = upload(keys, {n, 3}, d);
    auto runToken =
        linear(upload(run, {n, 3}, d), "teacher.run_features") + w("teacher.categories.phase.weight")[1] +
        embed(w("teacher.categories.character.weight"), upload(characters, {n}, d)) +
        embed(w("teacher.categories.next_boss.weight"), upload(bosses, {n}, d)) + w("teacher.roles.run");
    auto rt = embed(w("teacher.entities.relic.weight"), relics);
    auto relicTokens = linear(at::cat({rt, at::zeros({n, relic, 1}, rt.options())}, 2),
                              "teacher.entities.relic_projection") +
                       w("teacher.position.relic").narrow(0, 0, relic) + w("teacher.roles.relic");
    auto room = upload(rooms, {n, 105}, d);
    auto mapTokens = linear(embed(w("teacher.room_embedding.weight"), room), "teacher.map_room", false) +
                     linear(upload(fields, {n, 105, 12}, d), "teacher.map_features", false) +
                     w("teacher.position.map_full") + w("teacher.roles.map_full");
    auto present = at::cat(
        {at::ones({n, 1}, room.options().dtype(at::kBool)), deckIds.ne(0), relics.ne(0), room.ne(0)}, 1);
    auto compact = pack(
        at::cat({runToken.unsqueeze(1), cards(deckIds, deckUpgrades, deckMisc), relicTokens, mapTokens}, 1),
        present, width);
    roots = encodePrefix(compact.first, compact.second, true);
}
PrefixBank CombatTeacher::encodePrefix(Tensor x, Tensor present, bool projectStudent) const {
    PrefixBank bank{x, present, {}, {}};
    auto allowed = present.unsqueeze(1).unsqueeze(1);
    for (int i = 0; i < 4; ++i) {
        const auto n = "teacher.layers." + std::to_string(i);
        auto p = project(x, weights, n);
        bank.teacher.emplace_back(p.k.contiguous(), p.v.contiguous());
        if (projectStudent && (i == 1 || i == 3)) {
            auto s = std::to_string(i / 2);
            bank.student.emplace_back(linear(p.k, "student.keys." + s, false).to(at::kHalf).contiguous(),
                                      linear(p.v, "student.values." + s, false).to(at::kHalf).contiguous());
        }
        if (i < 3)
            x = attend(x, p, allowed, weights, n);
    }
    return bank;
}
Tensor CombatTeacher::value(const PrefixBank &bank, const Tensor &owners, const Tensor &resources,
                            const Tensor &present, bool independent) const {
    auto staticMask = bank.present.index_select(0, owners);
    auto query = w("teacher.value_token").expand({owners.size(0), 1, -1});
    auto x = at::cat({resources, query}, 1);
    auto valid = at::cat({staticMask, present, at::ones({owners.size(0), 1}, present.options())}, 1);
    if (independent)
        x = at::cat({bank.tokens.index_select(0, owners), x}, 1);
    const I st = staticMask.size(1), r = resources.size(1);
    auto options = owners.options();
    auto tags = at::cat({at::zeros({st}, options), at::ones({r}, options), at::full({1}, 2, options)});
    auto qt = independent ? tags : tags.narrow(0, st, r + 1);
    auto mask =
        qt.unsqueeze(1).ge(tags.unsqueeze(0)).unsqueeze(0).unsqueeze(0) & valid.unsqueeze(1).unsqueeze(1);
    for (int i = 0; i < 4; ++i) {
        const auto n = "teacher.layers." + std::to_string(i);
        auto p = project(x, weights, n);
        if (!independent) {
            p.k = at::cat({bank.teacher[i].first.index_select(0, owners), p.k}, 2);
            p.v = at::cat({bank.teacher[i].second.index_select(0, owners), p.v}, 2);
        }
        x = attend(x, p, mask, weights, n);
    }
    return linear(at::gelu(linear(x.select(1, x.size(1) - 1), "teacher.value_head.0")),
                  "teacher.value_head.2")
        .flatten();
}
Tensor CombatTeacher::scoreExits(const ExitRow *rows, int count, bool independent) const {
    static_assert(sizeof(ExitRow) % 4 == 0 && sizeof(int) == 4);
    auto opt = at::TensorOptions().device(device);
    auto ptr = const_cast<ExitRow *>(rows);
    auto ints = at::from_blob(ptr, {count, I(sizeof(ExitRow) / 4)}, opt.dtype(at::kInt));
    auto floats = at::from_blob(ptr, {count, I(sizeof(ExitRow) / 4)}, opt.dtype(at::kFloat));
    auto column = [](std::size_t offset) { return I(offset / 4); };
    auto owner = ints.select(1, column(offsetof(ExitRow, owner))).to(at::kLong);
    auto hp = floats.narrow(1, column(offsetof(ExitRow, hp)), 2);
    auto ratio = at::where(hp.select(1, 1) > 0, hp.select(1, 0) / hp.select(1, 1).clamp_min(1e-8), 0);
    auto h = linear(at::cat({hp, ratio.unsqueeze(1)}, 1), "teacher.hp");
    auto gold = linear(floats.narrow(1, column(offsetof(ExitRow, gold)), 1), "teacher.gold");
    auto escape = ints.narrow(1, column(offsetof(ExitRow, escaped)), 1).to(at::kFloat);
    auto keys =
        linear(at::cat({runKeys.index_select(0, owner), 1 - escape, escape}, 1), "teacher.keys_and_exit");
    auto rid = relics.index_select(0, owner);
    auto counter = floats.narrow(1, column(offsetof(ExitRow, counters)), rid.size(1));
    auto relicVectors =
        linear(at::cat({embed(w("teacher.entities.relic.weight"), rid), counter.unsqueeze(2)}, 2),
               "teacher.entities.relic_projection") +
        w("teacher.counter_role") + w("teacher.position.relic").narrow(0, 0, rid.size(1));
    auto potion = ints.narrow(1, column(offsetof(ExitRow, potions)), 5).to(at::kLong);
    auto potionVectors =
        linear(embed(w("teacher.entities.potion.weight"), potion), "teacher.entities.potion_projection") +
        w("teacher.position.potion") + w("teacher.roles.potion");
    auto mask = at::cat(
        {at::ones({count, 3}, rid.options().dtype(at::kBool)), rid.ne(0) & counter.ne(0), potion.ne(0)}, 1);
    // Unoccupied slots are masked on device, preserving the published physical
    // counter/potion slot. The value query attends all and only the valid keys.
    auto resources = at::cat({at::stack({h, gold, keys}, 1), relicVectors, potionVectors}, 1);
    auto growth = ints.narrow(1, column(offsetof(ExitRow, misc)), deckIds.size(1)).to(at::kFloat) / 100;
    auto ids = deckIds.index_select(0, owner);
    auto changed = at::nonzero(((growth != deckMisc.index_select(0, owner)) & ids.ne(0)).any(1)).flatten();
    auto result = value(roots, owner, resources, mask, independent);
    if (changed.numel()) {
        auto origins = owner.index_select(0, changed);
        auto slots = ids.index_select(0, changed);
        auto fresh = cards(slots, deckUpgrades.index_select(0, origins), growth.index_select(0, changed));
        auto tokens = roots.tokens.index_select(0, origins);
        auto deck = tokens.narrow(1, 1, slots.size(1));
        deck.copy_(at::where(slots.ne(0).unsqueeze(2), fresh, deck));
        auto bank = encodePrefix(tokens, roots.present.index_select(0, origins), false);
        auto corrected =
            value(bank, at::arange(changed.size(0), owner.options()), resources.index_select(0, changed),
                  mask.index_select(0, changed), independent);
        result.index_copy_(0, changed, corrected);
    }
    return result;
}
} // namespace sts::train
