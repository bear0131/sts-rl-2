"""Emit native sampler factories whose caller receives the queued value directly."""

import re

from training_battle import replace_once, write
from training_rule_program import emit
from native_captured_effects import emit_closed_effects


# These IDs are independent of the order of factory definitions and of the
# sampled status list. Low positive IDs belong to the original numbered tape.
STATUS_BASE = {
    "BuffPlayer": 2048,
    "DebuffPlayer": 2304,
    "DecrementStatus": 2560,
    "RemoveStatus": 2816,
    "BuffEnemy": 3072,
    "DebuffEnemy": 3328,
    "DebuffAllEnemy": 3584,
}
CARD_TAG = {"MakeTempCardInHand": 3840, "MakeTempCardInDrawPile": 3841, "MakeTempCardInDiscard": 3842}
HEAL_MONSTER = 3843


def status_instructions(game, battle):
    headers = game / "include/combat"
    original = (headers / "BattleContext.h").read_text()
    sources = "\n".join(p.read_text() for directory in [headers, game / "src/combat", game / "src/game"]
                        for p in sorted(directory.iterdir()) if p.suffix in (".cpp", ".h"))
    calls = re.findall(r"Actions::(\w+)<\s*((?:PS|MS)::\w+)\s*>", re.sub(r"//[^\n]*|/\*.*?\*/", "", sources, flags=re.S))
    allowed = {name: {status for factory, status in calls if factory == name} for name in STATUS_BASE}
    # DebuffAllEnemy queues a DebuffEnemy<s> for each surviving target.
    allowed["DebuffEnemy"].update(allowed["DebuffAllEnemy"])
    helpers, cases = [], []
    for name, base in STATUS_BASE.items():
        pattern = (r"    template\s*<\s*(PlayerStatus|MonsterStatus) s>\s+Action Actions::" + name
                   + r"\(([^()]*)\) \{(.*?)\n    \}")
        canonical = re.search(pattern, original, re.S)
        generated = re.search(pattern, battle, re.S)
        if not canonical or not generated or not allowed[name]:
            raise ValueError(f"Missing native status rule {name}")
        typ, params, body = canonical.groups()
        effect = re.search(r"return \{\[=\]\s*\(BattleContext &bc\) \{\n(.*?)\n        \}\};\s*$", body, re.S)
        if not effect:
            raise ValueError(f"Unrecognized native status handler {name}")
        args = [p.strip().split() for p in params.split(",") if p.strip()]
        values = sorted(allowed[name])
        check = " || ".join(f"s == {v}" for v in values)
        operands = ", ".join(arg for _, arg in args)
        factory = (f"    template<{typ} s>\n    inline PendingInstruction Actions::{name}({params}) {{\n"
                   f'        static_assert({check}, "missing queued status handler");\n'
                   f"        return {{RuleOperands::make<{base} + int(s)>({operands}), true}};\n    }}")
        battle = replace_once(battle, generated[0], factory)
        locals_ = "\n".join(f"    const {kind} {arg} = args[{i}];" for i, (kind, arg) in enumerate(args))
        helpers.append(f"template<{typ} s> inline void native_{name}(const int *args, BattleContext &bc) {{\n"
                       + locals_ + "\n" + effect[1] + "\n}")
        cases.extend(f"    case {base} + int({v}): native_{name}<{v}>(rule.args, b); return;" for v in values)
    return battle, helpers, cases


def object_instructions(source):
    # Preserve the canonical game body, including target and RNG checks, as
    # the handler. Only captured data and its lifetime change.
    cases = []
    for name in (*CARD_TAG, "HealMonster"):
        pat = r"^(?:__noinline__ )?Action Actions::" + name + r"\(([^\n]*)\) \{\n(.*?)^\}"
        def replace(m):
            params, body = m.groups()
            prefix = f"STS_NATIVE_FACTORY PendingInstruction Actions::{name}({params}) {{\n"
            if name == "MakeTempCardInHand" and params.startswith("CardId "):
                if "return Actions::MakeTempCardInHand(c, amount);" not in body:
                    raise ValueError("temp card constructor changed")
                return prefix + body + "}"
            capture = re.search(r"return \{\[=\]\s*\(BattleContext &bc\) \{[^\n]*\n(.*?)\n    \}(, false)?\};", body, re.S)
            if not capture:
                raise ValueError(f"missing captured effect for {name}")
            if name == "HealMonster":
                tag = HEAL_MONSTER
                if not capture[2]:
                    raise ValueError("HealMonster must survive combat victory")
                issue = f"return {{RuleOperands::make<{tag}>(idx, amount), false}};"
                restore = "const int idx = rule.args[0], amount = rule.args[1];"
            else:
                if capture[2]:
                    raise ValueError(f"unexpected post-victory card effect {name}")
                tag = CARD_TAG[name]
                card = "card" if name == "MakeTempCardInHand" else "c"
                shuffle = ", shuffleInto" if name == "MakeTempCardInDrawPile" else ""
                issue = f"return nativeCardEffect<{tag}>({card}, amount{shuffle});"
                captured = "c_copy" if name == "MakeTempCardInDiscard" else card
                restore = f"const auto {captured} = nativeEffectCard(rule.args);\n        const int amount = rule.args[7];"
                if shuffle:
                    restore += "\n        const bool shuffleInto = (rule.args[6] & 16) != 0;"
            cases.append(f"    case {tag}: {{\n        auto &bc = b;\n        {restore}\n{capture[1]}\n        return;\n    }}")
            return prefix + "    " + issue + "\n}"
        source, count = re.subn(pat, replace, source, flags=re.S | re.M)
        if count != (2 if name == "MakeTempCardInHand" else 1):
            raise ValueError(f"native {name} overloads changed")
    return source, cases


def emit_observed_zones(game, program):
    # Only the native rollout owns these mutable page types. Their archive
    # visitors serialize the same game fields as the canonical simulator.
    header = (game / "include/combat/CardManager.h").read_text()
    header = replace_once(header, "namespace sts {", '#include "training/observed_zones.h"\nnamespace sts {')
    header = replace_once(header, "std::array<CardInstance, MAX_HAND_SIZE> hand;",
                          "training_battle::ObservedSlots<CardInstance, MAX_HAND_SIZE> hand;")
    for pile in ("drawPile", "discardPile", "exhaustPile"):
        pattern = rf"^(\s*)(std::vector<CardInstance>|fixed_list<CardInstance, MAX_GROUP_SIZE>) {pile};"
        header, count = re.subn(pattern, rf"\1training_battle::StudentPile<\2, training_battle::PileWrites> {pile};",
                                header, flags=re.M)
        if count not in (1, 2):
            raise ValueError(f"missing native card zone {pile}")
    write(program / "combat/CardManager.h", header)
    enemies = (game / "include/combat/MonsterGroup.h").read_text()
    enemies = replace_once(enemies, "namespace sts {", '#include "training/observed_zones.h"\nnamespace sts {')
    write(program / "combat/MonsterGroup.h", replace_once(enemies, "std::array<Monster, 5> arr;",
                                                           "training_battle::ObservedSlots<Monster, 5> arr;"))
    path = program / "combat/BattleContext.h"
    write(path, replace_once(path.read_text(), "std::array<Potion, 5> potions;",
                             "training_battle::ObservedSlots<Potion, 5> potions;"))


def emit_native_rules(game, program):
    emit(game, program, flat=True, plain=True)
    api = program / "combat/Actions.h"
    battle = program / "combat/BattleContext.h"
    actions = program / "src/combat/Actions.cpp"
    battle_src, status_helpers, cases = status_instructions(game, battle.read_text())
    for method, end in (("addToBot", "pushBack"), ("addToTop", "pushFront")):
        prototype = f"void {method}(const Action &a);"
        battle_src = replace_once(battle_src, prototype, prototype + f"\n        void {method}(PendingInstruction op) {{ actionQueue.{end}(op); }}")
    write(battle, battle_src)

    # Snapshot decoding already executes opening descriptors directly. Drop
    # the obsolete constructor so a value cannot implicitly become a callback.
    queue = program / "combat/ActionQueue.h"
    write(queue, replace_once(queue.read_text(), "        Action materialize() const;\n", ""))
    source = actions.read_text()
    constructor = re.search(r"^Action OpeningAction::materialize\(\) const \{.*?^\}\n", source, re.M | re.S)
    if not constructor:
        raise ValueError("missing original opening constructor")
    source, object_cases = object_instructions(replace_once(source, constructor[0], ""))
    producers = (program / "training_producers.h").read_text()
    plain = set(re.findall(r"static inline PendingInstruction emit_(\w+)\(", producers))
    plain = {name for name in plain if not name.startswith("opening_")}
    declarations = api.read_text()
    for name in sorted(plain | STATUS_BASE.keys() | CARD_TAG.keys() | {"HealMonster"}):
        before = f"static Action {name}("
        if declarations.count(before) != (2 if name == "MakeTempCardInHand" else 1):
            raise ValueError(f"missing native API declaration for {name}")
        declarations = declarations.replace(before, f"static PendingInstruction {name}(")
        if name in plain:
            source, changed = re.subn(r"^(?:__noinline__ )?Action Actions::" + name + r"\(",
                                      f"STS_NATIVE_FACTORY PendingInstruction Actions::{name}(", source, flags=re.M)
            if changed != 1:
                raise ValueError(f"missing numbered producer {name}")
    write(api, declarations)
    source = replace_once(source, '#include "combat/BattleContext.h"',
                          '#include "combat/BattleContext.h"\n#include "training/native_card_effect.h"')
    point = "void ProgramEffect::applyNumbered(const RuleOperands &rule, BattleContext &b) {\n    switch (rule.id) {"
    write(actions, replace_once(source, point, "\n".join(status_helpers) + "\n" + point + "\n" + "\n".join(cases + object_cases)))
    emit_closed_effects(game, program)
    emit_observed_zones(game, program)
