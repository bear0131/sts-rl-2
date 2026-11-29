"""Lower closures left by the flat simulator to closed native battle instructions."""

import re

from training_battle import replace_once, write


def emit_closed_effects(game, program):
    queue = program / "combat/ActionQueue.h"
    header = replace_once(queue.read_text(), "training/program_effect.h", "training/native_effect.h")
    write(queue, replace_once(header, "training/instruction_queue.h", "training/native_effect_queue.h"))
    actions = program / "src/combat/Actions.cpp"
    source = actions.read_text()
    cases = []
    api = program / "combat/Actions.h"
    declarations = api.read_text()

    # Restore the captured values just before executing the original handler.
    for tag, name, encoded, restored in (
        (3850, "StealingAttackPlayer", "idx, damage, goldAmount",
         "const int idx = args[0], damage = args[1], goldAmount = args[2];"),
        (3851, "PoisonLoseHpAction", "target, amount", "const int target = args[0], amount = args[1];"),
        (3852, "SwordBoomerangAction", None, "const auto card = nativeEffectCard(args);"),
        (3853, "ResolveUnplayedCard", None, "const auto x = nativeQueueItem(args);"),
    ):
        pattern = (r"^(?:__noinline__ )?Action Actions::" + name + r"\(([^\n]*)\) \{\s*"
                   r"return \{\[[^]]*\]\s*\(BattleContext &bc\) \{(.*?)\n    \}(, false)?\};[^\n]*\n\}")
        match = re.search(pattern, source, re.M | re.S)
        if not match:
            raise ValueError(f"Missing captured effect {name}")
        signature, body, clears_after_victory = match.groups()
        clears = "false" if clears_after_victory else "true"
        if encoded:
            receipt = f"{{RuleOperands::make<{tag}>({encoded}), {clears}}}"
        elif name == "SwordBoomerangAction":
            receipt = f"nativeCardEffect<{tag}>(card, 0)"
        else:
            receipt = f"{{nativeQueueOperands<{tag}>(x), {clears}}}"
        source = replace_once(source, match[0], f"STS_NATIVE_FACTORY PendingInstruction Actions::{name}({signature}) "
                              f"{{ return {receipt}; }}")
        declarations = replace_once(declarations, f"static Action {name}(", f"static PendingInstruction {name}(")
        cases.append(f"case {tag}: {{ auto &bc = b; const auto *args = rule.args; {restored}\n{body}\nreturn; }}")
    write(api, declarations)

    # These call sites issue ordered effects from player and enemy mechanics. Keep the complete
    # bodies from the pinned source and fail generation on an unknown capture.
    inline = {
        "Player": [(3854, "increaseOrbSlots", "", "")],
        "Monster": [(3860, "buff<MS::STRENGTH>", "target, strength",
                     "const int target = rule.args[0], strength = rule.args[1];")],
        "MonsterSpecific": [(3855, "HEXAGHOST_ORB_MASK", "target", "const int target = rule.args[0];"),
                            (3856, "halfDead", "target", "const int target = rule.args[0];")],
        "BattleContext": [(3857, "buff<MS::STRENGTH>", "i, strength", "const int i = rule.args[0], strength = rule.args[1];"),
                          (3857, "buff<MS::STRENGTH>", "i, strength", "const int i = rule.args[0], strength = rule.args[1];"),
                          (3858, "obtainPotion", "randomPotion", "const auto randomPotion = static_cast<Potion>(rule.args[0]);"),
                          (3859, "Outcome::PLAYER_ESCAPE", "", "")],
    }
    for stem, expected in inline.items():
        artifact = program / f"src/combat/{stem}.cpp"
        code = (game / "src/combat/Monster.cpp" if stem == "Monster" else artifact).read_text()
        pattern = r"(addTo(?:Bot|Top))\(\s*\{\[([^]]*)\]\s*\(BattleContext &(\w+)\) \{(.*?)\n\s*\}\}\);"
        handlers = {}
        found = list(re.finditer(pattern, code, re.S))
        if len(found) != len(expected):
            raise ValueError(f"Unrecognized native battle callback in {stem}")
        for m, (tag, token, params, restore) in zip(found, expected):
            issuer, captures, battle, body = m.groups()
            if token not in body or captures not in (params, "=" if not params else params):
                raise ValueError(f"Invalid native event {tag}")
            # The old lambda was lexically inside Monster::takeTurn.
            body = body.replace("~HEXAGHOST_ORB_MASK", "~Monster::HEXAGHOST_ORB_MASK")
            handler = f"case {tag}: {{ auto &{battle} = b; {restore}\n{body.strip()}\nreturn; }}"
            if tag in handlers and handlers[tag] != handler:
                raise ValueError("Two different effects assigned one instruction")
            handlers[tag] = handler
            code = code.replace(m[0], f"{issuer}(PendingInstruction{{RuleOperands::make<{tag}>({params}), true}});", 1)
        cases.extend(handlers.values())
        write(artifact, code)

    for signature, construct in (
        ("std::vector<CardInstance> cards",
         "training_battle::PendingCards pending;\n    pending.reserve(cards.size());\n"
         "    for (const auto &card : cards) pending.push_back({card});\n"
         "    return Action(ProgramEffect(std::move(pending)));"),
        ("training_battle::PendingCards cards", "return Action(ProgramEffect(std::move(cards)));"),
    ):
        pattern = r"(Action Actions::MakeTempCardsInHand\(" + re.escape(signature) + r"\) \{).*?^\}"
        m = re.search(pattern, source, re.S | re.M)
        if not m or m[0].count("createTempCardInHand(bc,") != 1:
            raise ValueError("Unexpected generated card list constructor")
        source = replace_once(source, m[0], m[1] + "\n    " + construct + "\n}")

    source = replace_once(source, "if (kind == Kind::callback) { callback(b); return; }", """if (kind == Kind::cards) {
        for (const auto &entry : *cards) b.cards.createTempCardInHand(b, entry.card);
        return;
    }
    if (kind == Kind::empty) {
#ifdef __CUDACC_RTC__
        asm("trap;");
#else
        throw std::bad_function_call();
#endif
        return;
    }""")
    point = "void ProgramEffect::applyNumbered(const RuleOperands &rule, BattleContext &b) {\n    switch (rule.id) {"
    source = replace_once(source, point, point + "\n" + "\n".join(cases))
    write(actions, source)
