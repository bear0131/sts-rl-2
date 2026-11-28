"""Emit whole straight-line card programs and the native entry for a resumed player choice."""

from pathlib import Path
import re

from training_battle import replace_once, write
from training_rule_program import definition


def card_programs(source, factories, status_families):
    labels = re.compile(r"^        (?:case CardId::(\w+)|default):", re.M)
    enqueue = re.compile(r"addToBot\(\s*Actions::(\w+)(?:<((?:PS|MS)::\w+)>)?\((.*)\)\s*\)", re.S)
    # These expressions observe the card and the current battle. Producers
    # must be pure because the entire card is admitted before paying for it.
    reads = {
        "calculateCardDamage",
        "calculateCardDamageMatrix",
        "calculateCardBlock",
        "getUpgradeCount",
        "getStatus",
        "size",
        "int",
        "static_cast",
    }
    groups = []
    for method in ("useAttackCard", "useSkillCard"):
        body = re.sub(r"//[^\n]*", "", definition(source, "BattleContext::" + method))
        marks = list(labels.finditer(body))
        pending = []
        for mark, following in zip(marks, marks[1:]):
            pending.append(mark[1])
            case = body[mark.end() : following.start()].strip()
            if not case:
                continue
            names, pending = pending, []
            statements = [s.strip() for s in case.removeprefix("{").removesuffix("}").split(";") if s.strip()]
            if not statements or statements[-1] != "break":
                continue
            code = []
            count = 0
            for statement in statements[:-1]:
                call = enqueue.fullmatch(statement)
                if call:
                    name, status, args = call.groups()
                    if (status and name not in status_families) or (not status and name not in factories):
                        break
                    rhs = args
                    create = "decision_" + name + "<" + status + ">" if status else "emit_" + name
                    line = f"        out[{count}] = {create}({args});"
                    count += 1
                else:
                    local = re.fullmatch(r"const (?:auto|int) \w+\s*=\s*(.+)", statement, re.S)
                    if not local:
                        break
                    rhs, line = local[1], "        " + statement + ";"
                calls = re.findall(r"\b(\w+)(?:<[^<>]*>)?\s*\(", rhs)
                if set(calls) - reads or re.search(
                    r"\b(item|curCardQueueItem|cardsPlayedThisTurn|lastTargetedMonster)\b"
                    r"|\+\+|--|(?<![=<>!])=(?!=)|[{}]",
                    rhs,
                ):
                    break
                code.append(line)
            else:
                if 1 <= count <= 4:
                    groups.append(
                        "\n".join(f"    case CardId::{name}:" for name in names)
                        + " {\n"
                        + "\n".join(code)
                        + f"\n        return {count};\n    }}"
                    )
    if not all(
        any(f"case CardId::{card}:" in g for g in groups)
        for card in ("STRIKE_RED", "DEFEND_RED", "BASH", "TWIN_STRIKE")
    ):
        raise ValueError("Missing complete single- and multi-effect player card programs")
    return (
        """int BattleContext::decisionCardEffects(const CardInstance &c, int t, PendingInstruction *out) const {
    const bool up = c.isUpgraded();
    switch (c.getId()) {
"""
        + "\n".join(groups)
        + "\n    default: return 0;\n    }\n}\n"
    )


def status_producers(actions, families, tags):
    functions = []
    for name, values in families.items():
        signature = re.search(
            r"template\s*<\s*(MonsterStatus|PlayerStatus)(?:\s+s)?\s*>\s*static Action "
            + name
            + r"\(([^;]*)\);",
            actions,
        )
        if signature is None:
            raise ValueError(f"Missing status operands for {name}")
        typ, params = signature.groups()
        args = [p.partition("=")[0].split()[-1] for p in params.split(",") if p]
        cases = [
            f"    if constexpr (int(s) == {v}) return {{RuleOperands::make<{tags.index(f'{name}_{v}') + 1}>({', '.join(args)}), true}};"
            for v in values
        ]
        functions.append(
            f"template<{typ} s> inline PendingInstruction decision_{name}({params}) {{\n"
            + "\n".join(cases)
            + "\n    return {};\n}"
        )
    return "\n".join(functions)


def native_player_loop(source):
    loop = definition(source, "BattleContext::executeActions")
    loop = replace_once(
        loop, "void BattleContext::executeActions()", "bool BattleContext::settleNativePlayerEvents()"
    )
    loop = loop.replace("if (tryPlainPlayerCard()) return;", "if (tryPlainPlayerCard()) return true;")
    guard = "        if (++loopCount > 1000000"
    loop = replace_once(
        loop, guard, "        if (training_battle::atTurnEvent(*this)) return false;\n" + guard
    )
    start = loop.index("        if (monsterTurnIdx < monsters.monsterCount) {")
    end = loop.index("        if (player.hasRelic<R::UNCEASING_TOP>())", start)
    loop = loop[:start] + "        monsters.skipTurn.reset();\n" + loop[end:]
    return (
        loop.rsplit("}", 1)[0]
        + "    return true;\n}\n"
        + """
bool training_battle::settleNativePlayer(sts::BattleContext &b) {
#ifdef STS_ENABLE_RULE_TRACE
    if (b.atomicStepObserver) { b.executeActions(); return true; }
#endif
    return b.settleNativePlayerEvents();
}
"""
    )


def install_draw(game, program):
    path = Path("combat/CardManager.h")
    header = program / path
    source = (header if header.is_file() else game / "include" / path).read_text()
    decl = re.search(r"^\s*void draw\([^\n]*?\);", source, re.M)[0]
    write(header, replace_once(source, decl, decl + decl.replace("draw(", "drawDecisionCards(")))
    path = Path("src/combat/CardManager.cpp")
    output = program / path
    current = (output if output.is_file() else game / path).read_text()
    draw = definition((game / path).read_text(), "CardManager::draw")
    draw = replace_once(draw, "CardManager::draw(", "CardManager::drawDecisionCards(")
    draw, sites = re.subn(
        r"bc\.addToBot\(\s*OpeningAction::create\(",
        "bc.actionQueue.programBack(training_battle::decisionOpening(",
        draw,
    )
    if sites != 4 or "addToBot(" in draw:
        raise ValueError("Unrecognized on-draw effect in the player program")
    write(
        output, current + '\n#include "training_producers.h"\n#include "decision_status_producers.h"\n' + draw
    )


def install(game, program, factories, families, tags, openings):
    battle_path = Path("src/combat/BattleContext.cpp")
    original = (game / battle_path).read_text()
    generated = (program / battle_path).read_text()
    actions = (game / "include/combat/Actions.h").read_text()
    mapped = [f"    case OpeningAction::{op}: return emit_opening_{op}(a,b,c);" for op in sorted(openings)]
    deferred = {"PlayerBuff", "PlayerRemove", "TargetWeak", "TargetVulnerable", "TempDraw", "VoidEnergy"}
    mapped.extend(f"    case OpeningAction::{op}:" for op in sorted(deferred - openings))
    mapped.append("        return {{-1-int(kind), {a,b,c}}, true};")
    descriptors = (
        "namespace training_battle {\ninline PendingInstruction decisionOpening(OpeningAction::Kind kind,"
        " int a=0, int b=0, int c=0) {\n    switch (kind) {\n"
        + "\n".join(mapped)
        + "\n    default: assert(false); return {};\n    }\n}\n}\n"
    )
    write(
        program / "decision_status_producers.h",
        "#pragma once\n" + status_producers(actions, families, tags) + "\n" + descriptors,
    )
    producers = card_programs(original, factories, families)
    # Card-use relics and powers run in their original order. Admission checks
    # capacity and the two enemy hooks that install an opaque native callback.
    hooks = []
    for src, dst in (
        ("onUseCardRelics", "decisionRelics"),
        ("onUseAttackCard", "decisionAttackHooks"),
        ("onUseSkillCard", "decisionSkillHooks"),
    ):
        body = definition(original, "BattleContext::" + src).replace(
            "BattleContext::" + src + "(", "BattleContext::" + dst + "("
        )
        body = body.replace("onUseCardRelics();", "decisionRelics();")
        body = re.sub(
            r"addToBot\(\s*OpeningAction::create\(",
            "actionQueue.programBack(training_battle::decisionOpening(",
            body,
        )
        if src == "onUseSkillCard":
            marker = "    for (int i = 0; i < monsters.monsterCount; ++i)"
            if body.count(marker) != 1 or "m.hasStatus<MS::ENRAGE>()" not in body.split(marker)[1]:
                raise ValueError("Unrecognized skill-card enemy listener")
            body = body.split(marker)[0] + "}\n"
        if re.search(r"\baddTo(?:Bot|Top)\(", body):
            raise ValueError(f"Unbounded native callback in player hook {src}")
        hooks.append(body)
    for kind in re.findall(r"decisionOpening\(OpeningAction::(\w+)", "\n".join(hooks)):
        if kind not in openings | deferred:
            raise ValueError(f"Missing card-use instruction for {kind}")
    write(
        program / battle_path,
        generated
        + '\n#include "decision_status_producers.h"\n'
        + '#include "training/decision_player.h"\n'
        + producers
        + "\n"
        + "\n".join(hooks)
        + "\n"
        + native_player_loop(generated),
    )
    install_draw(game, program)
    header = program / "combat/BattleContext.h"
    marker = "void useCard(bool settleNow = false);"
    write(
        header,
        replace_once(
            header.read_text(),
            marker,
            marker
            + "\n        "
            + "\n        ".join(
                (
                    "int decisionCardEffects(const CardInstance &, int, PendingInstruction *) const;",
                    "void decisionAttackHooks();",
                    "void decisionSkillHooks();",
                    "void decisionRelics();",
                    "bool settleNativePlayerEvents();",
                )
            ),
        ),
    )
    path = Path("src/sim/search/Action.cpp")
    original = (game / path).read_text()
    begin = definition(original, "search::Action::execute").split("#endif", 1)[1].rsplit("}", 1)[0]
    for method in ("getActionType", "getSourceIdx", "getTargetIdx"):
        begin = begin.replace(method + "()", "action." + method + "()")
    begin = begin.replace("*this", "action").replace("return;", "return false;")
    begin = replace_once(begin, "    bc.executeActions();", "    return true;")
    write(
        program / path,
        original
        + "\nnamespace training_battle {\nusing namespace sts::search;\n"
        + "bool beginPolicyAction(const sts::search::Action &action, sts::BattleContext &bc) {"
        + begin
        + "}\n}\n",
    )
