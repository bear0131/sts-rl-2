// The same four teacher layers and action head serve every upper screen.
// The room queue supplies widths in its existing dispatch receipt.
std::pair<Tensor, Tensor> CombatTeacher::scoreUpper(const UpperRow *rows, const UpperShape &shape) const {
    const I n = shape.count;
    auto opt = at::TensorOptions().device(device);
    auto i32 = at::from_blob(const_cast<UpperRow *>(rows), {n, I(sizeof(UpperRow) / 4)}, opt.dtype(at::kInt));
    auto f32 = at::from_blob(const_cast<UpperRow *>(rows), {n, I(sizeof(UpperRow) / 4)}, opt.dtype(at::kFloat));
    auto ids = [&](std::size_t offset, I k) { return i32.narrow(1, offset / 4, k).to(at::kLong); };
    auto floats = [&](std::size_t offset, I k) { return f32.narrow(1, offset / 4, k); };
#define UI(field, k) ids(offsetof(UpperRow, field), k)
#define UF(field, k) floats(offsetof(UpperRow, field), k)
    auto embedding = [&](const std::string &key, const Tensor &index) {
        return embed(w("teacher." + key + ".weight"), index);
    };
    auto position = [&](const std::string &role, I k) { return w("teacher.position." + role).narrow(0, 0, k); };
    auto projectRelic = [&](const Tensor &id, const Tensor &counter) {
        return linear(at::cat({embedding("entities.relic", id), counter.unsqueeze(2)}, 2),
                      "teacher.entities.relic_projection");
    };
    auto projectPotion = [&](const Tensor &id) {
        return linear(embedding("entities.potion", id), "teacher.entities.potion_projection");
    };
    auto phase = UI(phase, 1);
    auto run = linear(UF(run, 3), "teacher.run_features").unsqueeze(1) + embedding("categories.phase", phase) +
               embedding("categories.character", UI(character, 1)) +
               embedding("categories.next_boss", UI(boss, 1)) +
               linear(UF(menu, 11), "teacher.menu_features").unsqueeze(1) +
               embedding("categories.arg_step", UI(arg, 1)) + embedding("categories.select_zone", UI(zone, 1)) +
               embedding("categories.select_context", UI(context, 1)) +
               embedding("categories.event_id", UI(event, 1)) + w("teacher.roles.run");
    std::vector<Tensor> state{run}, visible{at::ones_like(phase, at::kBool)};
    const auto d = std::max(shape.deck, 1), r = std::max(shape.relic, 1);
    auto deck = UI(deck, d), relic = UI(relic, r), counter = UF(counters, r);
    state.push_back(cards(deck, UF(upgrades, d), UF(misc, d)));
    visible.push_back(deck.ne(0));
    state.push_back(projectRelic(relic, at::zeros_like(counter)) + position("relic", r) +
                    w("teacher.roles.relic"));
    visible.push_back(relic.ne(0));
    auto terrain = UI(mapRoom, 105), features = UF(map, 105 * 12).reshape({n, 105, 12});
    auto map = linear(embedding("room_embedding", terrain), "teacher.map_room", false) +
               linear(features, "teacher.map_features", false) + position("map_full", 105) +
               w("teacher.roles.map_full");
    state.push_back(map);
    visible.push_back(terrain.ne(0) | features.ne(0).any(2));
    // Preserve each object's public slot for action pointers. Masking controls
    // whether it also enters the state sequence.
    std::vector<std::pair<int, Tensor>> pointers;
    auto add = [&](int screen, const std::string &role, Tensor obj, Tensor present, int button) {
        obj = obj + position(role, obj.size(1)) + w("teacher.roles." + role);
        state.push_back(obj);
        visible.push_back(present & phase.eq(screen));
        if (button >= 0)
            pointers.emplace_back(button, obj * phase.eq(screen).unsqueeze(2));
    };
    if (shape.screens & (1 << 2)) {
        auto pr = UI(preview, 3);
        add(2, "map",
            linear(at::cat({embedding("room_embedding", pr), UF(previewX, 3).unsqueeze(2)}, 2),
                   "teacher.map_projection"),
            pr.ne(0), -1);
        auto choices = (map * features.select(2, 3).gt(.5).unsqueeze(2)).reshape({n, 15, 7, 256}).sum(1);
        pointers.emplace_back(MapNode, choices * phase.eq(2).unsqueeze(2));
    }
    if (shape.screens & (1 << 3)) {
        auto offer = UI(offer, 5), rr = UI(offeredRelic, 3), pp = UI(offeredPotion, 5);
        auto gold = UF(offeredGold, 2), key = UF(offeredKey, 2);
        add(3, "offer", cardEntities(offer, UF(offerUp, 5)), offer.ne(0), RewardCard);
        add(3, "reward_gold", linear(gold.unsqueeze(2), "teacher.reward_gold_projection"), gold.gt(0),
            RewardGold);
        add(3, "reward_relic", projectRelic(rr, at::zeros_like(rr, at::kFloat)), rr.ne(0), RewardRelic);
        add(3, "reward_potion", projectPotion(pp), pp.ne(0), RewardPotion);
        auto keyObject = linear(key, "teacher.reward_key_projection").unsqueeze(1) +
                         w("teacher.reward_key_position") + w("teacher.roles.reward_key");
        state.push_back(keyObject);
        visible.push_back(key.ne(0).any(1, true) & phase.eq(3));
        pointers.emplace_back(RewardKey, keyObject * phase.eq(3).unsqueeze(2));
    }
    if (shape.screens & (1 << 4)) {
        auto sel = UI(select, 96), previous = UI(selected, 3);
        add(4, "select",
            cardEntities(sel, UF(selectUp, 96)) +
                linear(UF(selectCost, 96).unsqueeze(2), "teacher.select_cost", false),
            sel.ne(0), PickCard);
        add(4, "selected", cardEntities(previous, UF(selectedUp, 3)), previous.ne(0), -1);
    }
    if (shape.screens & (1 << 6)) {
        auto bonus = UI(bonus, 4), options = UI(option, 10), ec = UI(eventCard, 10), er = UI(eventRelic, 10),
             ep = UI(eventPotion, 10);
        add(6, "neow",
            linear(at::cat({embedding("neow_bonus", bonus), embedding("neow_drawback", UI(drawback, 4)),
                            UF(neowFeatures, 8).reshape({n, 4, 2})},
                           2),
                   "teacher.neow_projection"),
            bonus.ne(0), NeowChoice);
        auto details = linear(
            at::cat({embedding("event_for_option", UI(event, 1).expand_as(options) * options.ne(0)),
                     embedding("event_option_embedding", options), UF(optionFeatures, 20).reshape({n, 10, 2})},
                    2),
            "teacher.event_option_projection");
        if (weights.count("teacher.event_kind_embedding.weight")) {
            details = details + embedding("event_kind_embedding", UI(kind, 10)) +
                      linear(UF(detail, 40).reshape({n, 10, 4}), "teacher.event_detail_projection") +
                      cardEntities(ec, UF(eventUp, 10)) * ec.ne(0).unsqueeze(2) +
                      projectRelic(er, at::zeros_like(er, at::kFloat)) * er.ne(0).unsqueeze(2) +
                      projectPotion(ep) * ep.ne(0).unsqueeze(2);
        }
        add(6, "event_option", details, options.ne(0), EventChoice);
    }
    if (shape.screens & (1 << 8)) {
        auto br = UI(bossRelic, 3);
        add(8, "boss_relic", projectRelic(br, at::zeros_like(br, at::kFloat)), br.ne(0), ChooseBossRelic);
    }
    if (shape.screens & (1 << 9)) {
        auto sc = UI(shopCard, 7), sr = UI(shopRelic, 3), sp = UI(shopPotion, 3);
        add(9, "shop_card",
            cardEntities(sc, UF(shopUp, 7)) +
                linear(UF(cardPrice, 7).unsqueeze(2), "teacher.card_price", false),
            sc.ne(0), ShopCard);
        add(9, "shop_relic",
            projectRelic(sr, at::zeros_like(sr, at::kFloat)) +
                linear(UF(relicPrice, 3).unsqueeze(2), "teacher.relic_price", false),
            sr.ne(0), ShopRelic);
        add(9, "shop_potion",
            projectPotion(sp) + linear(UF(potionPrice, 3).unsqueeze(2), "teacher.potion_price", false),
            sp.ne(0), ShopPotion);
    }
    auto [s, sm] = pack(at::cat(state, 1), at::cat(visible, 1), shape.state);
    auto belt = UI(potion, 5);
    auto potions = projectPotion(belt) + position("potion", 5) + w("teacher.roles.potion");
    pointers.emplace_back(Drink, potions);
    auto base = at::stack(
        {linear(UF(hp, 3), "teacher.hp"), linear(UF(gold, 1), "teacher.gold"),
         linear(at::cat({UF(keys, 3), at::zeros({n, 2}, f32.options())}, 1), "teacher.keys_and_exit")},
        1);
    auto resource = at::cat(
        {base, projectRelic(relic, counter) + position("relic", r) + w("teacher.counter_role"), potions}, 1);
    auto [resources, rm] =
        pack(resource, at::cat({at::ones({n, 3}, sm.options()), relic.ne(0) & counter.ne(0), belt.ne(0)}, 1),
             shape.resources);
    auto legal = UI(legal, 198).to(at::kBool);
    auto index = at::arange(198, deck.options()).expand({n, 198});
    auto buttons =
        (index + legal.logical_not().to(at::kLong) * 198).argsort(I{1}, false).narrow(1, 0, shape.actions);
    auto action = embedding(
        "verb", upperVerbs.index_select(0, buttons.clamp_max(UpperButtons - 1).flatten()).reshape_as(buttons));
    for (auto &[first, obj] : pointers) {
        auto slot = buttons - first;
        action = action + obj.gather(1, slot.clamp(0, obj.size(1) - 1).unsqueeze(2).expand({-1, -1, 256})) *
                              (slot.ge(0) & slot.lt(obj.size(1))).unsqueeze(2);
    }
    auto am = legal.gather(1, buttons);
    auto x = at::cat({s, resources, action, w("teacher.value_token").expand({n, 1, -1})}, 1);
    auto valid = at::cat({sm, rm, am, at::ones({n, 1}, sm.options())}, 1);
    auto tag = at::cat({at::zeros({s.size(1)}, deck.options()), at::ones({resources.size(1)}, deck.options()),
                        at::full({action.size(1)}, 2, deck.options()), at::full({1}, 3, deck.options())});
    auto common = (tag.unsqueeze(1) >= tag.unsqueeze(0)) & ~(tag.unsqueeze(1).eq(3) & tag.unsqueeze(0).eq(2));
    auto mask = common.unsqueeze(0).unsqueeze(0) & valid.unsqueeze(1).unsqueeze(1);
    for (int l = 0; l < 4; ++l) {
        auto name = "teacher.layers." + std::to_string(l);
        x = attend(x, project(x, weights, name), mask, weights, name);
    }
    auto encoded = x.narrow(1, s.size(1) + resources.size(1), action.size(1));
    auto logits = (weights.count("teacher.policy_head.weight")
                       ? linear(encoded, "teacher.policy_head")
                       : linear(at::relu(linear(encoded, "teacher.policy_head.0")), "teacher.policy_head.2"))
                      .squeeze(2);
    auto dense =
        at::full({n, 198}, -INFINITY, logits.options()).scatter(1, buttons, logits.masked_fill(~am, -INFINITY));
    auto value =
        linear(at::gelu(linear(x.select(1, x.size(1) - 1), "teacher.value_head.0")), "teacher.value_head.2")
            .flatten();
    return {dense.log_softmax(1), value};
#undef UI
#undef UF
}
