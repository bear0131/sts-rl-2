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
Tensor CombatTeacher::cardEntities(const Tensor &ids, const Tensor &up) const {
    auto table = w("teacher.entities.card.weight").flatten(0, 1);
    auto c = embed(table, 2 * ids + up.gt(0).to(at::kLong));
    return linear(at::cat({c * ids.ne(0).unsqueeze(2), up.unsqueeze(2)}, 2), "teacher.entities.card_projection");
}
Tensor CombatTeacher::cards(const Tensor &ids, const Tensor &up, const Tensor &misc) const {
    return cardEntities(ids,up) + linear(misc.unsqueeze(2), "teacher.card_misc", false) +
           w("teacher.position.deck").narrow(0, 0, ids.size(1)) + w("teacher.roles.deck");
}
CombatTeacher::CombatTeacher(const Checkpoint &cp, const std::vector<CombatContext> &contexts, at::Device d)
    : sharedHandSlot(cp.sharedHandSlot), device(d) {
    std::vector<I> verbs(UpperButtons);
    int verb = -1;
    for (int i = 0; i < UpperButtons; ++i) {
        bool shared = false;
        for (auto segment : {std::pair<int,int>{Drink,5}, {PickCard,96}, {MapNode,7}, {RewardGold,2},
                             {RewardRelic,3}, {RewardPotion,5}, {RewardCard,5}, {ChooseBossRelic,3},
                             {ShopCard,7}, {ShopRelic,3}, {ShopPotion,3}})
            shared |= i > segment.first && i < segment.first + segment.second;
        if (!shared) ++verb;
        verbs[i] = verb;
    }
    upperVerbs = upload(verbs, {UpperButtons}, d);
    std::vector<int64_t> ref;
    for (int id=0; id<198; ++id) {
        int verb=0,source=0,target=0;
        if (id>=1 && id<=5) { verb=6; target=id; }
        else if (id>=6 && id<=90) {
            source=1+(id-1)/6; verb=source<=10?1:2;
            target=(id-1)%6==5?0:1+(id-1)%6;
        } else if (id>=91 && id<187) { verb=3; source=16+id-91; }
        else if (id>=187 && id<197) { verb=4; source=1+id-187; }
        else if (id==197) verb=5;
        ref.insert(ref.end(),{verb,source,target});
    }
    references=upload(ref,{198,3},d);
    for (const auto &v : cp.parameters) {
        if (v.dtype != "torch.FloatStorage")
            continue;
        weights.emplace(v.name,
                        at::from_blob(const_cast<unsigned char *>(v.data), v.shape, v.stride, at::kFloat)
                            .to(device, at::kFloat, false, true));
    }
    if (contexts.empty()) return;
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
    roots = combatPrefix(upload(run,{n,3},d),upload(characters,{n},d),upload(bosses,{n},d),
                         deckIds,deckUpgrades,deckMisc,relics,upload(rooms,{n,105},d),
                         upload(fields,{n,105,12},d),width);
}
PrefixBank CombatTeacher::combatPrefix(const Tensor &run,const Tensor &characters,const Tensor &bosses,
                                       const Tensor &deck,const Tensor &up,const Tensor &misc,
                                       const Tensor &owned,const Tensor &room,const Tensor &fields,int width) const {
    auto runToken = linear(run,"teacher.run_features") + w("teacher.categories.phase.weight")[1] +
        embed(w("teacher.categories.character.weight"),characters) + embed(w("teacher.categories.next_boss.weight"),bosses) +
        w("teacher.roles.run");
    auto rt = embed(w("teacher.entities.relic.weight"), owned);
    auto relicTokens = linear(at::cat({rt, at::zeros({owned.size(0), owned.size(1), 1}, rt.options())}, 2),
                              "teacher.entities.relic_projection") +
                       w("teacher.position.relic").narrow(0, 0, owned.size(1)) + w("teacher.roles.relic");
    auto mapTokens = linear(embed(w("teacher.room_embedding.weight"), room), "teacher.map_room", false) +
                     linear(fields, "teacher.map_features", false) +
                     w("teacher.position.map_full") + w("teacher.roles.map_full");
    auto present = at::cat(
        {at::ones({room.size(0), 1}, room.options().dtype(at::kBool)), deck.ne(0), owned.ne(0), room.ne(0)}, 1);
    auto compact = pack(
        at::cat({runToken.unsqueeze(1), cards(deck, up, misc), relicTokens, mapTokens}, 1),
        present, width);
    return encodePrefix(compact.first, compact.second, true);
}
const Tensor &CombatTeacher::prepareStudentBank(int owners, int extraPrefixes) {
    const auto options = w("teacher.value_token").options();
    studentBank.tokens = at::zeros({owners, maxPrefix, w("teacher.value_token").size(-1)}, options);
    studentBank.present = at::zeros({owners, maxPrefix}, options.dtype(at::kBool));
    studentDeck = at::zeros({owners, sts::Deck::MAX_SIZE}, options.dtype(at::kLong));
    studentUp = at::zeros_like(studentDeck, options);
    studentLengths = at::zeros({owners + extraPrefixes}, options.dtype(at::kInt));
    studentBank.student.clear();
    for (int layer = 0; layer < 2; ++layer) {
        auto keys = at::zeros({owners + extraPrefixes, 4, maxPrefix, 16}, options.dtype(at::kHalf));
        studentBank.student.emplace_back(keys, at::zeros_like(keys));
    }
    if (roots.present.defined())
        updateStudentBank(at::arange(roots.present.size(0), studentDeck.options()), roots, deckIds, deckUpgrades);
    return studentLengths;
}
std::map<std::string, Tensor> CombatTeacher::packedStudentWeights() const {
    std::map<std::string, Tensor> out;
    const std::string prefix = "student.combat.";
    for (const auto &[name, t] : weights)
        if (name.starts_with(prefix)) out.emplace(name.substr(prefix.size()), t);
    auto get = [&](const char *name) { return out.at(name); };
    auto opt = get("norm.weight").options();
    TORCH_CHECK(get("norm.weight").scalar_type() == at::kFloat &&
                get("blocks.0.ff1.weight").sizes() == at::IntArrayRef({128, 64}) &&
                get("blocks.1.ff1.weight").sizes() == at::IntArrayRef({128, 64}),
                "packed student requires the archived FP32 64x128 two-block architecture");
    out["head.weight"] = at::cat({at::eye(64, opt), get("pointer_key.weight"),
        get("complete_head.source_query.weight"), get("complete_head.target_key.weight"),
        get("complete_head.subset.hand.weight")});
    out["head.bias"] = at::cat({at::zeros({64}, opt), get("pointer_key.bias"), at::zeros({128}, opt),
        get("complete_head.subset.hand.bias")});
    out["state.weight"] = at::cat({get("pointer_query.weight"), get("complete_head.global_query.weight"),
        get("complete_head.subset.state.weight"), get("end.weight"), get("value_head.0.weight")});
    out["state.bias"] = at::cat({get("pointer_query.bias"), at::zeros({64}, opt),
        get("complete_head.subset.state.bias"), get("end.bias"), get("value_head.0.bias")});
    out["completions"] = completionCounts;
    out["lengths"] = studentLengths;
    for (int layer = 0; layer < 2; ++layer) {
        out["keys" + std::to_string(layer)] = studentBank.student.at(layer).first;
        out["values" + std::to_string(layer)] = studentBank.student.at(layer).second;
    }
    return out;
}
Tensor CombatTeacher::updateVariantPrefix(const PrefixVariant *variant) {
    auto raw = at::from_blob(const_cast<PrefixVariant *>(variant), {1, I(sizeof(PrefixVariant) / sizeof(int))},
                             studentLengths.options());
    auto owner = raw.select(1, offsetof(PrefixVariant, owner) / 4).to(at::kLong);
    auto dest = raw.select(1, offsetof(PrefixVariant, destination) / 4).to(at::kLong);
    auto ids = studentDeck.index_select(0, owner);
    auto growth = raw.narrow(1, offsetof(PrefixVariant, misc) / 4, ids.size(1)).to(at::kFloat) / 100;
    auto tokens = studentBank.tokens.index_select(0, owner);
    auto deck = tokens.narrow(1, 1, ids.size(1));
    deck.copy_(at::where(ids.ne(0).unsqueeze(2), cards(ids, studentUp.index_select(0, owner), growth), deck));
    auto bank = encodePrefix(tokens, studentBank.present.index_select(0, owner), true);
    for (int layer = 0; layer < 2; ++layer) {
        studentBank.student[layer].first.index_copy_(0, dest, bank.student[layer].first);
        studentBank.student[layer].second.index_copy_(0, dest, bank.student[layer].second);
    }
    studentLengths.index_copy_(0, dest, studentLengths.index_select(0, owner));
    return dest;
}
void CombatTeacher::updateStudentBank(const Tensor &owners, const PrefixBank &fresh, const Tensor &deck,
                                      const Tensor &up) {
    const auto width = fresh.present.size(1);
    TORCH_CHECK(width <= maxPrefix && deck.size(1) <= sts::Deck::MAX_SIZE, "student prefix exceeds state contract");
    studentLengths.index_copy_(0, owners, fresh.present.sum(1, false, at::kInt));
    studentBank.present.index_fill_(0, owners, false);
    studentBank.present.narrow(1, 0, width).index_copy_(0, owners, fresh.present);
    studentBank.tokens.narrow(1, 0, width).index_copy_(0, owners, fresh.tokens);
    studentDeck.index_fill_(0, owners, 0);
    studentDeck.narrow(1, 0, deck.size(1)).index_copy_(0, owners, deck);
    studentUp.narrow(1, 0, up.size(1)).index_copy_(0, owners, up);
    for (size_t i = 0; i < studentBank.student.size(); ++i) {
        studentBank.student[i].first.narrow(2, 0, width).index_copy_(0, owners, fresh.student[i].first);
        studentBank.student[i].second.narrow(2, 0, width).index_copy_(0, owners, fresh.student[i].second);
    }
}
void CombatTeacher::enterRooms(const UpperRow *rows,const UpperShape &shape,int owners) {
    const I n=shape.count;
    auto opt=at::TensorOptions().device(device);
    auto *ptr=const_cast<UpperRow *>(rows);
    auto ints=at::from_blob(ptr,{n,I(sizeof(UpperRow)/4)},opt.dtype(at::kInt));
    auto floats=at::from_blob(ptr,{n,I(sizeof(UpperRow)/4)},opt.dtype(at::kFloat));
    auto ids=[&](std::size_t offset,int k){return ints.narrow(1,offset/4,k).to(at::kLong);};
    auto fs=[&](std::size_t offset,int k){return floats.narrow(1,offset/4,k);};
    auto slot=ids(offsetof(UpperRow,owner),1).flatten();
    // Copy only the owners that reached a new battle. Zero the old owner's
    // padding when the new room is narrower (including a reset after death).
    auto store=[&](Tensor &bank,const Tensor &fresh,int dim){
        auto sizes=fresh.sizes().vec();
        sizes[0]=owners;
        if(bank.defined())sizes[dim]=std::max(sizes[dim],bank.size(dim));
        if(!bank.defined()||bank.sizes().vec()!=sizes){
            auto expanded=at::zeros(sizes,fresh.options());
            if(bank.defined())expanded.narrow(0,0,bank.size(0)).narrow(dim,0,bank.size(dim)).copy_(bank);
            bank=std::move(expanded);
        }
        if(bank.size(dim)>fresh.size(dim))bank.narrow(dim,fresh.size(dim),bank.size(dim)-fresh.size(dim)).index_fill_(0,slot,0);
        bank.narrow(dim,0,fresh.size(dim)).index_copy_(0,slot,fresh);
    };
    auto deck=ids(offsetof(UpperRow,deck),shape.deck),rc=ids(offsetof(UpperRow,relic),shape.relic);
    auto up=fs(offsetof(UpperRow,upgrades),shape.deck),misc=fs(offsetof(UpperRow,misc),shape.deck);
    auto prefix=combatPrefix(fs(offsetof(UpperRow,run),3),ids(offsetof(UpperRow,character),1).flatten(),
        ids(offsetof(UpperRow,boss),1).flatten(),deck,up,misc,rc,ids(offsetof(UpperRow,mapRoom),105),
        fs(offsetof(UpperRow,map),1260).reshape({n,105,12}),shape.state);
    updateStudentBank(slot, prefix, deck, up);
    store(deckIds,deck,1);store(deckUpgrades,up,1);store(deckMisc,misc,1);store(relics,rc,1);
    store(runKeys,fs(offsetof(UpperRow,keys),3),1);
    store(roots.tokens,prefix.tokens,1);store(roots.present,prefix.present,1);
    auto cache=[&](auto &bank,const auto &fresh){
        bank.resize(fresh.size());
        for(std::size_t i=0;i<fresh.size();++i){
            store(bank[i].first,fresh[i].first,2);
            store(bank[i].second,fresh[i].second,2);
        }
    };
    cache(roots.teacher,prefix.teacher);
    cache(roots.student,prefix.student);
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
Tensor CombatTeacher::scoreStudent(const StudentRow *rows, const Tensor &features, const Tensor &present,
                                   StudentTile tile) const {
    const auto count = features.size(0);
    auto options = features.options().dtype(at::kInt);
    auto data = at::from_blob(const_cast<StudentRow *>(rows), {count, I(sizeof(StudentRow) / 4)}, options);
    auto owners = data.select(1, offsetof(StudentRow, owner) / 4).to(at::kLong);
    auto positions = data.narrow(1, offsetof(StudentRow, positions) / 4, studentSlots).to(at::kLong);
    auto legal = data.narrow(1, offsetof(StudentRow, legal) / 4, studentButtons).to(at::kBool);
    auto staticMask = studentBank.present.narrow(1, 0, tile.prefix).index_select(0, owners);
    auto allowed = at::cat({staticMask, present}, 1).unsqueeze(1).unsqueeze(1);
    PrefixBank refreshed;
    if (tile.changed) {
        auto ids = studentDeck.index_select(0, owners);
        auto growth = data.narrow(1, offsetof(StudentRow, misc) / 4, ids.size(1))
                          .to(at::kFloat) /
                      100;
        auto tokens = studentBank.tokens.narrow(1, 0, tile.prefix).index_select(0, owners);
        auto deck = tokens.narrow(1, 1, ids.size(1));
        deck.copy_(at::where(ids.ne(0).unsqueeze(2),
                             cards(ids, studentUp.index_select(0, owners), growth), deck));
        refreshed = encodePrefix(tokens, staticMask, true);
    }
    auto x = features;
    const std::string net = "student.combat.";
    for (std::size_t layer = 0; layer < studentBank.student.size(); ++layer) {
        auto name = net + "blocks." + std::to_string(layer);
        auto p = project(x, weights, name);
        auto pk = tile.changed ? refreshed.student[layer].first :
                                 studentBank.student[layer].first.narrow(2, 0, tile.prefix).index_select(0, owners);
        auto pv = tile.changed ? refreshed.student[layer].second :
                                 studentBank.student[layer].second.narrow(2, 0, tile.prefix).index_select(0, owners);
        p.k = at::cat({pk.to(p.k.scalar_type()), p.k}, 2);
        p.v = at::cat({pv.to(p.v.scalar_type()), p.v}, 2);
        x = attend(x, p, allowed, weights, name);
    }
    x = normalized(x, w(net + "norm.weight"), w(net + "norm.bias"));
    auto state = x.select(1, 0);
    auto pointer =
        (linear(x, net + "pointer_key") * linear(state, net + "pointer_query").unsqueeze(1)).sum(2) * .125;
    auto slots = pointer.gather(1, positions);
    auto logits = at::zeros({count, studentButtons}, x.options());
    logits.narrow(1, 0, 1).copy_(linear(state, net + "end"));
    logits.narrow(1, 1, 5).copy_(slots.narrow(1, 11, 5));
    logits.slice(1, 6, 91, 6).copy_(at::cat({slots.narrow(1, 1, 10), slots.narrow(1, 16, 5)}, 1));
    logits.narrow(1, 91, 96).copy_(slots.narrow(1, 25, 96));
    const std::string subset = net + "complete_head.subset.";
    auto hands = x.gather(1, positions.narrow(1, 1, 10).unsqueeze(2).expand({-1, -1, 64}));
    auto h = linear(hands, subset + "hand");
    auto prefix = data.select(1, offsetof(StudentRow, prefix) / 4).unsqueeze(1);
    auto selected = at::bitwise_and(at::bitwise_right_shift(prefix, at::arange(10, options)), 1);
    auto query = at::tanh(linear(state, subset + "state") +
                          linear((selected.unsqueeze(2) * h).sum(1), subset + "prefix", false));
    auto next = (query.unsqueeze(1) * linear(h, subset + "choice_key", false)).sum(2) * (1 / std::sqrt(32.));
    auto valid = legal.narrow(1, 187, 11);
    auto candidates = valid.narrow(1, 0, 10).to(at::kLong);
    auto later = candidates.flip({1}).cumsum(1).flip({1}) - candidates;
    auto capacity = (data.select(1, offsetof(StudentRow, remaining) / 4) - 1).clamp(0, 10).unsqueeze(1);
    auto completions = completionCounts.index_select(0, (later * 11 + capacity).flatten()).reshape_as(next);
    auto choices =
        at::cat({next + completions.log(), linear(query, subset + "stop")}, 1).masked_fill(~valid, -1e9);
    logits.narrow(1, 187, 11).copy_(choices - choices.logsumexp(1, true));
    return logits.masked_fill(~legal, -INFINITY);
}
CombatTeacher::Resources CombatTeacher::resourceTokens(const Tensor &owner, const Tensor &hp, const Tensor &goldInput,
                                                       const Tensor &flags, const Tensor &counter, const Tensor &potion,
                                                       const ExitShape *shape) const {
    auto ratio = at::where(hp.select(1, 1) > 0, hp.select(1, 0) / hp.select(1, 1).clamp_min(1e-8), 0);
    auto h = linear(at::cat({hp, ratio.unsqueeze(1)}, 1), "teacher.hp");
    auto gold = linear(goldInput, "teacher.gold");
    auto keys =
        linear(at::cat({runKeys.index_select(0, owner), flags}, 1), "teacher.keys_and_exit");
    auto rid = relics.index_select(0, owner);
    auto active = rid.ne(0) & counter.ne(0);
    auto positions = w("teacher.position.relic").narrow(0, 0, rid.size(1));
    auto counts = counter;
    if (shape) {
        auto ord = at::arange(rid.size(1), rid.options()).expand_as(rid);
        auto indices = (ord + active.logical_not().to(at::kLong) * rid.size(1)).argsort(I{1}, false).narrow(1, 0, shape->relics);
        positions = positions.index_select(0, indices.flatten()).reshape({rid.size(0), shape->relics, positions.size(1)});
        rid = rid.gather(1, indices);
        counts = counts.gather(1, indices);
        active = active.gather(1, indices);
    }
    auto relicVectors = linear(at::cat({embed(w("teacher.entities.relic.weight"), rid), counts.unsqueeze(2)}, 2),
                               "teacher.entities.relic_projection") + w("teacher.counter_role") + positions;
    auto potionVectors =
        linear(embed(w("teacher.entities.potion.weight"), potion), "teacher.entities.potion_projection") +
        w("teacher.position.potion") + w("teacher.roles.potion");
    auto mask = at::cat(
        {at::ones({owner.size(0), 3}, rid.options().dtype(at::kBool)), active, potion.ne(0)}, 1);
    // Unoccupied slots are masked on device, preserving the published physical
    // counter/potion slot. The value query attends all and only the valid keys.
    auto resources = at::cat({at::stack({h, gold, keys}, 1), relicVectors, potionVectors}, 1);
    if (shape) {
        auto compact = pack(resources, mask, shape->resources);
        return {compact.first, compact.second, potionVectors};
    }
    return {resources,mask,potionVectors};
}
Tensor CombatTeacher::scoreExits(const ExitRow *rows, int count, bool independent, const ExitShape *shape) const {
    static_assert(sizeof(ExitRow) % 4 == 0 && sizeof(int) == 4);
    auto opt = at::TensorOptions().device(device);
    auto ptr = const_cast<ExitRow *>(rows);
    auto ints = at::from_blob(ptr, {count, I(sizeof(ExitRow) / 4)}, opt.dtype(at::kInt));
    auto floats = at::from_blob(ptr, {count, I(sizeof(ExitRow) / 4)}, opt.dtype(at::kFloat));
    auto column = [](std::size_t offset) { return I(offset / 4); };
    auto owner = ints.select(1, column(offsetof(ExitRow, owner))).to(at::kLong);
    auto escape = ints.narrow(1, column(offsetof(ExitRow, escaped)), 1).to(at::kFloat);
    auto tokens = resourceTokens(owner, floats.narrow(1,column(offsetof(ExitRow,hp)),2),
                        floats.narrow(1,column(offsetof(ExitRow,gold)),1),at::cat({1-escape,escape},1),
                        floats.narrow(1,column(offsetof(ExitRow,counters)),relics.size(1)),
                        ints.narrow(1,column(offsetof(ExitRow,potions)),5).to(at::kLong), shape);
    auto &resources=tokens.vectors, &mask=tokens.present;
    if (shape && !shape->changed) return value(roots, owner, resources, mask, independent);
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
#include "live_teacher.inc"
#include "upper_teacher.inc"
} // namespace sts::train
