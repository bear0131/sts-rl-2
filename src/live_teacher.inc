// Trained combat policy and depth-cut value share the same board and resources.
std::pair<Tensor, Tensor> CombatTeacher::scoreLive(const TeacherRow *rows, int n, int piles, int picks,
                                                   int actions, bool changedDeck, bool independent) const {
    static_assert(sizeof(TeacherRow) % 4 == 0);
    auto opt = at::TensorOptions().device(device);
    auto ptr = const_cast<TeacherRow *>(rows);
    auto fi = at::from_blob(ptr, {n, I(sizeof(TeacherRow) / 4)}, opt.dtype(at::kInt));
    auto ff = at::from_blob(ptr, {n, I(sizeof(TeacherRow) / 4)}, opt.dtype(at::kFloat));
    auto integers = [&](I offset, I width) { return fi.narrow(1, offset / 4, width).to(at::kLong); };
    auto floats = [&](I offset, I width) { return ff.narrow(1, offset / 4, width); };
    auto gather = [](const Tensor &x, const Tensor &idx) {
        return x.gather(1, idx.unsqueeze(2).expand({-1, -1, x.size(2)}));
    };
    auto owner = integers(offsetof(TeacherRow, owner), 1).flatten();
    auto validWidth = [&](I offset, int width) {
        return at::arange(width, owner.options()).unsqueeze(0) < integers(offset, 1);
    };
    constexpr auto res = offsetof(TeacherRow, resources);
    auto resources = resourceTokens(owner, floats(res + offsetof(ExitRow, hp), 2),
                                    floats(res + offsetof(ExitRow, gold), 1), at::zeros({n, 2}, ff.options()),
                                    floats(res + offsetof(ExitRow, counters), relics.size(1)),
                                    integers(res + offsetof(ExitRow, potions), 5));
    auto categories = integers(offsetof(TeacherRow, category), 3);
    auto potionSlot = integers(offsetof(TeacherRow, potionSlot), 1);
    auto player = linear(floats(offsetof(TeacherRow, player), playerInputs), "teacher.player");
    const char *names[] = {"arg_step", "select_context", "select_zone"};
    for (int i = 0; i < 3; ++i)
        player = player +
                 embed(w(std::string("teacher.categories.") + names[i] + ".weight"), categories.select(1, i));
    player = player + embed(w("teacher.pending_potion.weight"), potionSlot.flatten());
    auto enemyId = integers(offsetof(TeacherRow, enemyId), 5);
    auto enemy = linear(at::cat({embed(w("teacher.enemy_ids.monster_id.weight"), enemyId),
                                 embed(w("teacher.enemy_ids.monster_move.weight"),
                                       integers(offsetof(TeacherRow, enemyMove), 5)),
                                 embed(w("teacher.enemy_ids.monster_intent_cat.weight"),
                                       integers(offsetof(TeacherRow, intent), 5)),
                                 floats(offsetof(TeacherRow, enemy), 5 * (6 + monsterBuffs))
                                     .reshape({n, 5, 6 + monsterBuffs})},
                                2),
                        "teacher.enemy") +
                 w("teacher.enemy_slot.weight");
    auto handId = integers(offsetof(TeacherRow, handId), 10);
    auto hand = cardEntities(handId, floats(offsetof(TeacherRow, handUp), 10));
    const auto &positions = w("teacher.hand_slot.weight");
    hand =
        hand + (sharedHandSlot ? positions.narrow(0, 0, 1) : positions) +
        linear(floats(offsetof(TeacherRow, handFeatures), 50).reshape({n, 10, 5}), "teacher.hand_features");
    auto group = integers(offsetof(TeacherRow, prefix), 1).floor_divide(1024).remainder(16);
    auto marker =
        gather(at::cat({hand, resources.potions}, 1), (group - 1).clamp_min(0)) + w("teacher.target_request");
    auto pickId = integers(offsetof(TeacherRow, pickId), picks);
    auto select =
        cardEntities(pickId, floats(offsetof(TeacherRow, pickUp), picks)) +
        linear(floats(offsetof(TeacherRow, pickCost), picks).unsqueeze(2), "teacher.select_cost", false) +
        w("teacher.roles.select");
    auto pileMask = validWidth(offsetof(TeacherRow, nPile), piles);
    auto pileId = integers(offsetof(TeacherRow, pileId), piles).masked_fill(~pileMask, 0);
    auto zones = integers(offsetof(TeacherRow, pileZone), piles).masked_fill(~pileMask, 0);
    auto quantities = floats(offsetof(TeacherRow, pileFields), piles * 3)
                          .reshape({n, piles, 3})
                          .masked_fill(~pileMask.unsqueeze(2), 0);
    auto pile = cardEntities(pileId, at::zeros_like(pileId, ff.options())) +
                embed(w("teacher.pile_zone.weight"), zones) + linear(quantities, "teacher.pile_counts");
    auto board = at::cat({player.unsqueeze(1), hand, enemy, marker, pile, select}, 1);
    auto only = at::ones({n, 1}, owner.options().dtype(at::kBool));
    auto boardMask = at::cat({only, handId.ne(0), enemyId.ne(0), group.gt(0), pileMask,
                              integers(offsetof(TeacherRow, pickPresent), picks).ne(0)},
                             1);
    auto legal = validWidth(offsetof(TeacherRow, nLegal), actions);
    auto ids = integers(offsetof(TeacherRow, ids), actions).masked_fill(~legal, 0);
    auto act = hand.narrow(1, 0, 0);
    if (actions) {
        auto refs = references.index_select(0, ids.flatten()).reshape({n, actions, 3});
        auto zero = at::zeros_like(hand.narrow(1, 0, 1));
        auto sources = at::cat({zero, hand, resources.potions, select}, 1);
        act = embed(w("teacher.combat_verb.weight"), refs.select(2, 0)) +
              gather(sources, refs.select(2, 1).clamp_max(sources.size(1) - 1)) +
              gather(at::cat({zero, enemy}, 1), refs.select(2, 2));
        auto search = floats(offsetof(TeacherRow, search), 2 * actions)
                          .reshape({n, actions, 2})
                          .masked_fill(~legal.unsqueeze(2), 0);
        act = act + linear(search, "teacher.search_features", false);
    }

    PrefixBank refreshed;
    const PrefixBank *bank = &roots;
    auto origins = owner;
    if (changedDeck) {
        auto growth = integers(res + offsetof(ExitRow, misc), deckIds.size(1)).to(at::kFloat) / 100;
        auto deck = deckIds.index_select(0, owner);
        auto tokens = roots.tokens.index_select(0, owner);
        auto current = tokens.narrow(1, 1, deck.size(1));
        current.copy_(at::where(deck.ne(0).unsqueeze(2),
                                cards(deck, deckUpgrades.index_select(0, owner), growth), current));
        refreshed = encodePrefix(tokens, roots.present.index_select(0, owner), false);
        bank = &refreshed;
        origins = at::arange(n, owner.options());
    }
    auto prefixMask = bank->present.index_select(0, origins);
    auto query = w("teacher.value_token").expand({n, 1, -1});
    auto x = at::cat({board, resources.vectors, act, query}, 1);
    auto valid = at::cat({prefixMask, boardMask, resources.present, legal, only}, 1);
    auto tags =
        at::cat({at::zeros({prefixMask.size(1)}, owner.options()), at::ones({board.size(1)}, owner.options()),
                 at::full({resources.present.size(1)}, 2, owner.options()),
                 at::full({actions}, 3, owner.options()), at::full({1}, 4, owner.options())});
    if (independent)
        x = at::cat({bank->tokens.index_select(0, origins), x}, 1);
    auto qt = tags.narrow(0, tags.size(0) - x.size(1), x.size(1)).unsqueeze(1);
    auto mask =
        (qt.ge(tags) & ~(qt.eq(4) & tags.eq(3))).unsqueeze(0).unsqueeze(0) & valid.unsqueeze(1).unsqueeze(1);
    for (int i = 0; i < 4; ++i) {
        const auto layer = "teacher.layers." + std::to_string(i);
        auto p = project(x, weights, layer);
        if (!independent) {
            p.k = at::cat({bank->teacher[i].first.index_select(0, origins), p.k}, 2);
            p.v = at::cat({bank->teacher[i].second.index_select(0, origins), p.v}, 2);
        }
        x = attend(x, p, mask, weights, layer);
    }
    auto value =
        linear(at::gelu(linear(x.select(1, x.size(1) - 1), "teacher.value_head.0")), "teacher.value_head.2")
            .flatten();
    if (!actions)
        return {Tensor{}, value};
    auto encoded = x.narrow(1, x.size(1) - 1 - actions, actions);
    auto logits = weights.count("teacher.policy_head.weight")
                      ? linear(encoded, "teacher.policy_head")
                      : linear(at::relu(linear(encoded, "teacher.policy_head.0")), "teacher.policy_head.2");
    auto dense = at::full({n, 199}, -INFINITY, ff.options());
    dense.scatter_(1, ids.masked_fill(~legal, 198), logits.squeeze(2));
    return {dense.narrow(1, 0, 198).log_softmax(1).contiguous(), value};
}
