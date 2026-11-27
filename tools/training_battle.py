"""Compile complete queued factories to compact typed operands, keeping overflow and custom callbacks."""

import re
from pathlib import Path


def transform(source, *, numbered=False, instruction_specs=None):
    head = re.compile(
        r"^(?:__noinline__ )?Action Actions::(\w+)\(([^()\n]*)\)\s*\{([^\n]*)\n(.*?)^\}",
        re.M | re.S,
    )
    cases = []
    converted = []
    opening_rules = {}

    def factory(match):
        name, params, opening, body = match.groups()
        wrapper = re.fullmatch(
            r"\s*(?:(?://[^\n]*\n)\s*)*return \{\[(?:=)?\]\s*\(BattleContext\s*&\s*(\w+)\)\s*\{\n(.*?)\n    \}(,\s*false)?\};\s*",
            body,
            re.S,
        )
        if not wrapper:
            return match[0]
        ctx, logic, keep = wrapper.groups()
        operands = []
        locals = []
        for param in params.split(",") if params.strip() else []:
            param = param.strip()
            m = re.fullmatch(r"(\w+(?:::\w+)*)\s+(\w+)", param)
            if not m:
                return match[0]
            typ, var = m.groups()
            if typ == "DamageMatrix":
                vals = [f"arg[{len(operands) + i}]" for i in range(5)]
                locals.append("const DamageMatrix " + var + "{" + ",".join(vals) + "};")
                operands.extend(f"{var}[{i}]" for i in range(5))
            elif typ in (
                "int",
                "bool",
                "std::int16_t",
                "CardId",
                "Potion",
                "InputState",
                "Stance",
                "SelectOrigin",
                "MonsterMoveId",
                "CardType",
                "CardRarity",
                "PlayerStatus",
                "MonsterStatus",
                "CardSelectTask",
            ):
                locals.append(
                    f"const {typ} {var}=static_cast<{typ}>(arg[{len(operands)}]);"
                )
                operands.append(var)
            else:
                return match[0]
        if len(operands) > 8:
            return match[0]
        tag = len(cases) + 1
        # Nested lambdas and early returns remain scoped to the single effect and see the
        # same captures. Use the original class's scope for unqualified factory calls.
        helper = f"trainingEffect{tag}"
        cases.append((tag, helper, ctx, locals, logic))
        converted.append(name)
        if name in opening_rules:
            raise ValueError(f"Ambiguous effect factory {name}")
        opening_rules[name] = (helper, len(operands), not keep)
        call = ", ".join(operands)
        if instruction_specs is not None:
            instruction_specs[name] = (tag, call, not keep)
        operation = (f"RuleOperands::make<{tag}>" if numbered
                     else f"TrainingEffect::rule<&Actions::{helper}>")
        return (
            match[0][: match.start(4) - match.start()]
            + f"    return {{{operation}({call})"
            + (", false" if keep else "")
            + "};\n}"
        )

    rewritten = head.sub(factory, source)
    assert len(cases) >= 65, converted
    names = "\n".join(
        "    static void " + h + "(const int* arg,BattleContext& battle);"
        for _, h, *_ in cases
    )
    definitions = [
        f"void Actions::{helper}(const int* arg,BattleContext& {ctx}) {{\n"
        + "\n".join(locals)
        + "\n"
        + logic
        + "\n}"
        for _, helper, ctx, locals, logic in cases
    ]
    if not numbered and "Action OpeningAction::materialize()" in source:
        rewritten = portable_rules(rewritten, opening_rules)
    return rewritten + "\n" + "\n".join(definitions), names, converted


def portable_rules(source, rules):
    """Use the frozen opening descriptor for snapshots and dispatch its simple factories directly."""
    cases = re.findall(
        r"^        case (\w+): return Actions::(\w+)\((.*)\);$",
        source.split("Action OpeningAction::materialize()", 1)[1].split(
            "void OpeningAction::operator()", 1
        )[0],
        re.M,
    )
    execute, clear = [], []
    for kind, name, arguments in cases:
        if name not in rules:
            continue
        helper, arity, clears = rules[name]
        args = arguments.split(", ") if arguments else []
        if len(args) != arity:
            raise ValueError(f"Unexpected operands for portable effect {kind}")
        enter = f"case {kind}: {{"
        if args:
            enter += " const int args[] = {" + ", ".join(f"int({v})" for v in args) + "};"
        execute.append(enter + f" Actions::{helper}({'args' if args else 'nullptr'}, bc); return; }}")
        clear.append(f"case {kind}: return Action(pending, {'true' if clears else 'false'});")
    if not any("case AfterCardUsed:" in case for case in execute):
        raise ValueError("Missing portable after-card rule")
    source = replace_once(source, "    materialize().actFunc(bc);",
        "    switch (kind) {\n" + "\n".join(execute) +
        "\n    default: materialize().actFunc(bc); return;\n    }")
    original = "    return Action(pending, pending.materialize().clearOnCombatVictory);"
    return replace_once(source, original, "    switch (kind) {\n" + "\n".join(clear) +
        "\n    default:\n" + original + "\n    }")


def queue_header(source):
    start = source.index("    // Simple deque")
    return replace_once(
        source[:start], "namespace sts {", '#include "training/effect.h"\nnamespace sts {'
    ).replace("typedef std::function<void (BattleContext &)> ActionFunction;",
              "using ActionFunction = TrainingEffect;") + (
        '} // namespace sts\n#include "training/event_queue.h"\n#endif\n'
    )


def battle_driver(source):
    for variable in ("a", "action"):
        before = f"auto {variable} = std::move(actionQueue.popFront());"
        if before not in source:
            before = f"auto {variable} = actionQueue.popFront();"
        source = replace_once(source, before + f"\n            {variable}(*this);",
                              "actionQueue.runFront(*this);")
    source = replace_once(source, "auto item = cardQueue.popFront();\n            playCardQueueItem(item);",
                          "resolveNextCard();")
    source = replace_once(source, "playCardQueueItem(cardQueue.popFront());", "resolveNextCard();")
    return replace_once(source, "    curCardQueueItem = playItem;", """    curCardQueueItem = playItem;
    resolveCurrentCard();
}

void BattleContext::resolveNextCard() {
    curCardQueueItem = cardQueue.popFront();
    resolveCurrentCard();
}

void BattleContext::resolveCurrentCard() {""")


CARD_FIELDS = (
    "nextUniqueCardId cardsInHand knownDrawTop drawEvents hand limbo stasisCards "
    "drawPile discardPile exhaustPile handNormalityCount handPainCount strikeCount "
    "handBloodCardCount drawPileBloodCardCount discardPileBloodCardCount"
).split()


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Unexpected combat source around {old!r}")
    return source.replace(old, new)


def card_manager(source):
    source = replace_once(
        source, "namespace sts {", '#include "training/owned_piles.h"\nnamespace sts {'
    )
    source = replace_once(
        source,
        "        int nextUniqueCardId",
        "        training_battle::CardPool<CardInstance> storage;\n        int nextUniqueCardId",
    )
    for pile in ("drawPile", "discardPile", "exhaustPile"):
        source = replace_once(
            source,
            f"std::vector<CardInstance> {pile};",
            f"training_battle::Pile<CardInstance> {pile}{{storage}};",
        )
    copy_fields = "\n".join(
        f"            {field} = src.{field};" for field in CARD_FIELDS
    )
    constructors = (
        """
        CardManager() = default;
        CardManager(const CardManager& src) : CardManager() { *this = src; }
        CardManager& operator=(const CardManager& src) {
            if (this == &src) return *this;
            drawPile.clear();
            discardPile.clear();
            exhaustPile.clear();
"""
        + copy_fields
        + """
            return *this;
        }
"""
    )
    return replace_once(
        source, "        void init(", constructors + "        void init("
    )


def logical_codec(source):
    fields = ", ".join("cards." + field for field in CARD_FIELDS)
    extra = f"""
template<class A>void visit(A& a,sts::CardManager& cards) {{
    a.fields({fields});
}}
"""
    start = source.index("template<class A,class T>void visit(A&a,std::vector")
    end = source.index("template<class A,class K,class V>void visit", start)
    return (
        source[:end]
        + extra
        + source[start:end].replace("std::vector", "training_battle::Pile")
        + source[end:]
    )


def write(path, source):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source)


def overlay(source, output, queue, *, card_header=None, battle_source=None):
    headers = source / "include/combat"
    write(
        output / "combat/CardManager.h",
        card_manager((card_header or headers / "CardManager.h").read_text()),
    )
    write(output / "combat/ActionQueue.h", queue_header(queue))
    write(output / "src/combat/BattleContext.cpp",
          battle_driver((battle_source or source / "src/combat/BattleContext.cpp").read_text()))
    declaration = "        void playCardQueueItem(CardQueueItem);"
    write(output / "combat/BattleContext.h", replace_once(
        (headers / "BattleContext.h").read_text(), declaration,
        declaration + "\n        void resolveNextCard();\n        void resolveCurrentCard();"))
    body, declarations, factories = transform(
        (source / "src/combat/Actions.cpp").read_text()
    )
    write(output / "src/combat/Actions.cpp", body)
    write(
        output / "combat/Actions.h",
        replace_once(
            (headers / "Actions.h").read_text(),
            "    struct Actions {",
            "    struct Actions {\n" + declarations,
        ),
    )
    return factories


def small_world(source):
    return replace_once(
        source,
        "    auto draw=bc.cards.drawPile;",
        """
    training_battle::CardPool<CardInstance> storage;
    training_battle::Pile<CardInstance> draw(storage);
    draw = bc.cards.drawPile;""",
    )
