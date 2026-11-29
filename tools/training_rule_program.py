"""Emit a separately compiled training rule program from the pinned simulator."""
from pathlib import Path
import json
import re

from training_battle import card_manager, logical_codec, replace_once, write

ROOT = Path(__file__).resolve().parents[1]


def definition(source, name):
    match = re.search(r"^(?:__noinline__ )?(?:void|static int) " + re.escape(name) +
                      r"\([^\n]*?\)(?: const)?\s*\{.*?^\}", source, re.M | re.S)
    if not match:
        raise ValueError(f"Missing rule definition {name}")
    return match.group().removeprefix("__noinline__ ")


def restrict_cases(body, kind, names):
    # Drop only outer labels. A shared body or C++ fallthrough from an
    # admitted label retains every original statement, in its original order.
    pattern = re.compile(r"^(        )case " + kind + r"::(\w+):", re.M)
    if len(pattern.findall(body)) < 10:
        raise ValueError("Missing outer family switch")
    return pattern.sub(lambda m: m[0] if m[2] in names else m[1], body)


def decision_enemy_moves(game, output):
    """Give the turn kernel its own native move bodies, with no call to the full monster switch."""
    path = Path("src/combat/MonsterSpecific.cpp")
    labels = re.compile(r"^        (?:case MMID::(\w+)|default):", re.M)
    switch = "    switch (moveHistory[0]) {"

    def split(body):
        marks = list(labels.finditer(body))
        return {mark[1]: body[mark.end():following.start()] for mark, following in zip(marks, marks[1:]) if mark[1]}

    native = split(re.sub(r"//[^\n]*", "", definition((game / path).read_text(), "Monster::takeTurn")))
    # Admit only complete sequences of native attacks, statuses, intent changes
    # and queued effects. Whole-body admission occurs before the first mutation.
    operation = re.compile(r"(?:attackPlayerHelper|addBlock|buff<MS::\w+>|rollMove|setMove|bc\.noOpRollMove|"
                           r"bc\.addTo(?:Bot|Top))\s*\([^;]*\)", re.S)
    names = set()
    for name, case in native.items():
        statements = [s.strip() for s in case.strip().removeprefix("{").removesuffix("}").split(";") if s.strip()]
        if len(statements) >= 2 and statements[-1] == "break" and all(operation.fullmatch(s) for s in statements[:-1]):
            names.add(name)
    if not {"ACID_SLIME_L_TACKLE", "ACID_SLIME_L_CORROSIVE_SPIT"} <= names:
        raise ValueError("Missing straight-line enemy attack programs")
    generated = (output / path).read_text()
    body = definition(generated, "Monster::takeTurn")
    cases = split(body)
    head = body[:body.index(switch)].replace("void Monster::takeTurn(", "bool Monster::takeDecisionTurn(")
    code = "".join(f"        case MMID::{name}:" + cases[name] for name in cases if name in names)
    write(output / path, generated + "\n" + head + switch + "\n" + code + "        default: return false;\n    }\n    return true;\n}\n")
    header = output / "combat/Monster.h"
    prototype = "void takeTurn(BattleContext &bc);"
    write(header, replace_once(header.read_text(), prototype, prototype + "\n        bool takeDecisionTurn(BattleContext &bc);"))


def emit(game, output, *, flat=False, plain=False, turns=False, track_piles=False, owned_piles=False,
         decision_batch=False):
    if owned_piles and (not flat or track_piles):
        raise ValueError("owned decision piles require flat rules with untracked card zones")
    if track_piles and not flat:
        raise ValueError("branch-owned pile inputs require the flat rule program")
    if turns and not flat:
        raise ValueError("direct turn settlement requires the complete flat engine")
    if plain and not flat:
        raise ValueError("plain player decisions require the complete flat engine")
    families = json.loads((ROOT / "cuda/training/rule_families.json").read_text())
    bodies = []
    decl = {}
    native = {}
    for owner, operations in (
        ("BattleContext", ("playCardQueueItem", "useCard", "useAttackCard", "useSkillCard", "usePowerCard",
                           "callEndOfTurnActions", "onTurnEnding", "afterMonsterTurns", "enterPostEnemyTurnBoundary")),
        ("Monster", ("takeTurn",)), ("MonsterGroup", ("doMonsterTurn",)),
    ):
        headers = game / "include/combat"
        header = (headers / (owner + ".h")).read_text()
        if owner == "BattleContext":
            header = replace_once(header, '#include "combat/CardSelectInfo.h"',
                                  '#include "combat/CardSelectInfo.h"\n#include "training/card_listeners.h"')
            header = replace_once(header, "std::vector<RelicId> onUseRelicOrder;", "CardUseRelics onUseRelicOrder;")
        source_name = "MonsterSpecific" if owner == "Monster" else owner
        source = (game / f"src/combat/{source_name}.cpp").read_text()
        if owner == "Monster" and not flat:
            bodies.append(definition(source, "getTriIdx").replace("getTriIdx", "trainingDifficulty"))
        for op in operations:
            alternate = "training" + op[0].upper() + op[1:]
            prototype = re.search(r"^        void " + op + r"\([^\n]*?\);", header, re.M)
            if not prototype:
                raise ValueError(f"Missing declaration {owner}::{op}")
            if not flat:
                header = replace_once(header, prototype[0], prototype[0] + "\n" + prototype[0].replace(op, alternate))
            body = definition(source, owner + "::" + op)
            original = body
            if flat and op == "enterPostEnemyTurnBoundary":
                # The full and staged executors share the native drain and
                # projection. Resuming a rare callback must not emit the
                # end-of-round powers a second time or start the next draw.
                for marker, name in (("    // Round-end powers can append", "drainPostEnemyTurnBoundary"),
                                     ("    if (outcome != Outcome::UNDECIDED || inputState != InputState::EXECUTING_ACTIONS)",
                                      "finishPostEnemyTurnBoundary")):
                    body = replace_once(body, marker, f"    {name}();\n}}\n\nvoid BattleContext::{name}() {{\n" + marker)
                    header = replace_once(header, prototype[0], prototype[0] + f"\n        void {name}();")
            if turns and op == "onTurnEnding":
                body = replace_once(body, "BattleContext::onTurnEnding()", "BattleContext::onTurnEnding(bool settleNow)")
                after_powers = "    player.applyEndOfTurnPowers(*this);"
                body = replace_once(body, after_powers, after_powers +
                                    "\n    if (settleNow && tryBeginEnemyTurn()) return;")
            if flat and op == "playCardQueueItem":
                body = replace_once(body, "playCardQueueItem(CardQueueItem playItem)",
                                    "playCardQueueItem(CardQueueItem playItem, bool settleNow)")
                body = replace_once(body, "            useCard();", "            useCard(settleNow);")
            if op == "useCard":
                if flat:
                    body = replace_once(body, "BattleContext::useCard() {", """BattleContext::useCard(bool settleNow) {
    PendingInstruction firstEffect;
    bool direct = false;
    const bool maySettle = settleNow && loopCount < 999998 && !cards.handPainCount &&
                           !player.hasStatus<PS::THOUSAND_CUTS>();
""")
                for kind, method, counter in (("ATTACK", "onUseAttackCard", "attacksPlayedThisTurn"),
                                               ("SKILL", "onUseSkillCard", "skillsPlayedThisTurn"),
                                               ("POWER", "onUsePowerCard", None),
                                               ("STATUS", "onUseStatusOrCurseCard", None)):
                    call = f"{method}();"
                    guarded = f"if (training_battle::hasCardListener<CardType::{kind}>(*this)) {call}"
                    if counter:
                        guarded += f"\n            else ++player.{counter};"
                    if flat and counter:
                        producer = "useAttackCard" if kind == "ATTACK" else "useSkillCard"
                        previous = producer + "();\n            " + call
                        replacement = (f"if (training_battle::hasCardListener<CardType::{kind}>(*this)) {{\n"
                                       f"                {producer}();\n                {call}\n"
                                       "            } else {\n"
                                       "                direct = maySettle && singleCardEffect(firstEffect);\n"
                                       f"                if (!direct) {producer}();\n"
                                       f"                ++player.{counter};\n            }}")
                        body = replace_once(body, previous, replacement)
                        continue
                    body = replace_once(body, call, guarded)
                body = replace_once(body, "    triggerOnOtherCardPlayed(c);",
                                    "    if (cards.handPainCount || player.hasStatus<PS::THOUSAND_CUTS>())\n"
                                    "        triggerOnOtherCardPlayed(c);")
                if flat:
                    enqueue = "    addToBot(OpeningAction::create(OpeningAction::AfterCardUsed));"
                    body = replace_once(body, enqueue,
                        "    auto quiet = direct ? training_battle::quietEffect(*this, firstEffect) : "
                        "training_battle::QuietEffect{};\n    if (!quiet.ready) " + enqueue.strip())
                    body = body[:-1] + """    if (direct) {
        ++loopCount;
        if (quiet.ready) {
            quiet.apply(*this);
            ++loopCount;
            onAfterUseCard();
        } else {
            // The pending after-card effect is already in its native position.
            // This effect may insert ahead of it, append behind it, or clear on victory.
            ProgramEffect effect(firstEffect.op);
            effect(*this);
        }
    }
}"""
            if flat:
                native.setdefault(source_name, []).append((original, body))
                continue
            if op in ("useAttackCard", "useSkillCard", "usePowerCard"):
                body = restrict_cases(body, "CardId", families["card"])
            if op == "takeTurn":
                body = restrict_cases(body, "MMID", families["enemy"]).replace("getTriIdx(", "trainingDifficulty(")
            bodies.append(body)
            decl[op] = alternate
        if flat and owner == "BattleContext":
            if turns:
                header = replace_once(header, "void onTurnEnding();",
                    "void onTurnEnding(bool settleNow = false);\n        bool tryBeginEnemyTurn();")
            header = replace_once(header, "void useCard();",
                                  "void useCard(bool settleNow = false);\n        bool singleCardEffect(PendingInstruction &);")
            header = replace_once(header, "void playCardQueueItem(CardQueueItem);",
                                  "void playCardQueueItem(CardQueueItem, bool settleNow = false);")
            if plain:
                header = replace_once(header, "bool singleCardEffect(PendingInstruction &);",
                    "bool singleCardEffect(PendingInstruction &);\n        bool tryPlainPlayerCard();\n"
                    "        bool plainCardOperands(const CardInstance &, int, PendingInstruction &) const;")
        write(output / f"combat/{owner}.h", header)
    for i, body in enumerate(bodies):
        for op, alternate in decl.items():
            body = re.sub(r"\b" + op + r"(?=\()", alternate, body)
        bodies[i] = body
    guards = []
    for group, enum in (("card", "CardId"), ("enemy", "MonsterMoveId")):
        cases = "\n".join(f"    case {enum}::{name}:" for name in families[group])
        guards.append(f"static bool admits_{group}({enum} id) {{\n    switch (id) {{\n"
                      + cases + "\n        return true;\n    default: return false;\n    }\n}")
    effects, producers, rules, openings, tags = emit_effects(game, output, families, flat, decision_batch)
    if flat:
        # All card IDs and enemy moves keep their native switch. Only the
        # representation and dispatch of the effects they produce change.
        write(output / "training_producers.h", "#pragma once\n" + producers)
        for name, methods in native.items():
            filename = f"src/combat/{name}.cpp"
            source = (game / filename).read_text()
            for original, body in methods:
                source = replace_once(source, original, lower_producers(body, rules, openings))
            source = replace_once(source, "using namespace sts;", 'using namespace sts;\n#include "training_producers.h"')
            if name == "BattleContext":
                source = flatten_queue(source)
                if turns:
                    source = replace_once(source, "            onTurnEnding();", "            onTurnEnding(true);")
                    source += '\n#include "training/end_turn.h"\n'
                source = replace_once(source, "            playCardQueueItem(item);",
                    """#ifdef STS_ENABLE_RULE_TRACE
            playCardQueueItem(item, !atomicStepObserver);
#else
            playCardQueueItem(item, true);
#endif""")
                source = replace_once(source, '#include "training/card_hooks.h"',
                                      '#include "training/card_hooks.h"\n#include "training/ordinary_card.h"')
                source += "\n" + single_card_effects((game / filename).read_text(), rules)
                if plain:
                    source += "\n" + single_card_effects((game / filename).read_text(),
                                                         {"AttackEnemy", "GainBlock"}, plain=True)
                    source += '\n#include "training/plain_turn.h"\n'
                    native_loop = definition(source, "BattleContext::executeActions")
                    source = replace_once(source, native_loop, replace_once(native_loop, "\n    while (true)\n",
                                          "\n    if (tryPlainPlayerCard()) return;\n    while (true)\n"))
            write(output / filename, source)
        # These are complete rule families in the native training module.
        player_file = Path("src/combat/Player.cpp")
        player = (game / player_file).read_text()
        for method in ("attacked", "damage", "loseHp"):
            player = replace_once(player, definition(player, "Player::" + method), "")
        write(output / player_file, player + '\n#include "training/player_hit.h"\n' + """
void sts::Player::damage(BattleContext &bc, int amount, bool selfDamage) {
    training_battle::applyPlayerHit<training_battle::Hit::damage>(*this, bc, amount, -1, selfDamage);
}
void sts::Player::attacked(BattleContext &bc, int enemy, int amount) {
    training_battle::applyPlayerHit<training_battle::Hit::attack>(*this, bc, amount, enemy, false);
}
void sts::Player::loseHp(BattleContext &bc, int amount, bool selfDamage) {
    training_battle::applyPlayerHit<training_battle::Hit::hpLoss>(*this, bc, amount, -1, selfDamage);
}
""")
        if turns:
            filename = "include/combat/CardManager.h"
            header = (game / filename).read_text()
            decl = re.search(r"^\s*void draw\([^\n]*?\);", header, re.M)[0]
            write(output / "combat/CardManager.h", replace_once(header, decl, decl + decl.replace("draw(", "drawWithTriggers(")))
            filename = "src/combat/CardManager.cpp"
            source = (game / filename).read_text()
            source = replace_once(source, "void CardManager::draw(BattleContext &bc, int amount)",
                                  "void CardManager::drawWithTriggers(BattleContext &bc, int amount)")
            write(output / filename, source + '\n#include "training/draw_phase.h"\n')
        if track_piles:
            path = output / "combat/CardManager.h"
            header = (path if turns else game / "include/combat/CardManager.h").read_text()
            header = replace_once(header, "namespace sts {",
                '#define STS_TRACK_PILES 1\n#include "training/student_pile.h"\nnamespace sts {')
            # Both the fixed-list and vector builds use the same mutation contract.
            for name in ("drawPile", "discardPile", "exhaustPile"):
                pattern = rf"^(\s*)(std::vector<CardInstance>|fixed_list<CardInstance, MAX_GROUP_SIZE>) {name};"
                header, count = re.subn(pattern, rf"\1training_battle::StudentPile<\2> {name};", header, flags=re.M)
                if count not in (1, 2):
                    raise ValueError(f"unexpected training storage for {name}")
            write(path, header)
        if owned_piles:
            header = output / "combat/CardManager.h"
            original = header if header.is_file() else game / "include/combat/CardManager.h"
            write(header, card_manager(original.read_text()))
            write(output / "decision_state_codec.h", logical_codec((ROOT / "cuda/native/include/state_codec.h").read_text()))
        actions = output / "src/combat/Actions.cpp"
        write(actions, actions.read_text() + '\n#include "training_producers.h"\n' +
              lower_producers(effects, rules, openings))
        if decision_batch:
            from training_decision_program import install
            install(game, output, rules, families["status_effects"], tags, openings)
        return
    program = ('#include "combat/BattleContext.h"\n#include "training/card_hooks.h"\n#include "game/Game.h"\n'
               '#ifndef __CUDACC_RTC__\n#include "game/GameContext.h"\n#endif\nusing namespace sts;\n' +
               producers + "\n\n".join(lower_producers(body, rules, openings) for body in bodies + guards + [effects]) + '\n#include "training/rule_program.h"\n')
    write(output / "training_program.cpp", program)


def flatten_queue(source):
    source = replace_once(source, '#include "training_producers.h"',
                          '#include "training_producers.h"\n#include "training/card_hooks.h"\n'
                          'namespace training_battle { bool runQueuedEffect(sts::BattleContext&); }')
    body = definition(source, "BattleContext::executeActions")
    start = body.index("        if (!actionQueue.isEmpty()) {")
    end = body.index("            continue;\n        }", start)
    effect = body[start:end]
    popped, n = re.subn(r"            auto a = (?:std::move\(actionQueue.popFront\(\)\)|actionQueue.popFront\(\));\n"
                        r"            a\(\*this\);",
                        "            actionQueue.runFront(*this);", effect)
    if n != 1:
        raise ValueError("Missing native queued effect")
    # The native outer loop already counted the first operation. Keep every
    # trace boundary, including interrupts and victory effects that survive a kill.
    guard = ("!actionQueue.isEmpty() && inputState == InputState::EXECUTING_ACTIONS &&\n"
             "                    outcome != Outcome::PLAYER_LOSS && outcome != Outcome::PLAYER_ESCAPE &&\n"
             "                    loopCount < 1000000 && monsters.monstersAlive >= 0 && turn <= 500")
    lines = popped.splitlines()[1:]
    inner = "\n".join("    " + line if not line.startswith("#") else line for line in lines)
    drained = ("        if (!actionQueue.isEmpty()) {\n            while (true) {\n" + inner +
               "\n                if (!(" + guard + ")) break;\n                ++loopCount;\n            }\n")
    source = replace_once(source, body, body[:start] + drained + body[end:])
    drain = definition(source, "BattleContext::drainPostEnemyTurnBoundary")
    replaced, count = re.subn(r"auto action = (?:std::move\(actionQueue.popFront\(\)\)|actionQueue.popFront\(\));\s*"
                              r"action\(\*this\);", "actionQueue.runFront(*this);", drain)
    if count != 1:
        raise ValueError("Missing post-enemy queued effect")
    return replace_once(source, drain, replaced)


def single_card_effects(source, rules, *, plain=False):
    """Lower a single enqueue directly from its native case, including aliases."""
    groups = []
    for method in ("useAttackCard", "useSkillCard"):
        body = definition(source, "BattleContext::" + method)
        body = re.sub(r"//[^\n]*", "", body)
        labels = list(re.finditer(r"^        (?:case CardId::(\w+)|default):", body, re.M))
        pending = []
        for index, label in enumerate(labels[:-1]):
            pending.append(label[1])
            statements = body[label.end():labels[index + 1].start()].strip()
            if not statements:
                continue
            effect = re.fullmatch(r"\{?\s*addToBot\(\s*Actions::(\w+)\(([^;{}]*)\)\s*\)\s*;"
                                  r"\s*break;\s*\}?", statements, re.S)
            if effect and effect[1] in rules:
                aliases = "\n".join("    case CardId::" + name + ":" for name in pending)
                groups.append(aliases + "\n        result = emit_" + effect[1] + "(" + effect[2] + "); return true;")
            pending = []
    if not any("STRIKE_RED:" in group for group in groups) or not any("DEFEND_RED:" in group for group in groups):
        raise ValueError("Missing ordinary card rules")
    start = ("bool BattleContext::plainCardOperands(const CardInstance &c, int t, PendingInstruction &result) const {"
             if plain else """bool BattleContext::singleCardEffect(PendingInstruction &result) {
    auto &item = curCardQueueItem;
    auto &c = item.card;
    const int t = item.target;""")
    return start + """
    const bool up = c.isUpgraded();
    switch (c.getId()) {
""" + "\n".join(groups) + """
    default: return false;
    }
}
"""


def lower_producers(source, rules, openings):
    # Rewrite only a direct native enqueue. The arguments are still evaluated
    # at the producer site, before any later listener, move or energy charge.
    def lower(match):
        method, factory = match.groups()
        if factory not in rules:
            return match[0]
        end = "pushFront" if method == "addToTop" else "pushBack"
        return f"actionQueue.{end}(emit_{factory}("

    source = re.sub(r"\b(addToTop|addToBot)\(\s*Actions::(\w+)\(", lower, source)

    def opening(match):
        method, name = match.groups()
        if name not in openings:
            return match[0]
        end = "pushFront" if method == "addToTop" else "pushBack"
        return f"actionQueue.{end}(emit_opening_{name}("

    return re.sub(r"\b(addToTop|addToBot)\(\s*OpeningAction::create\(OpeningAction::(\w+)\s*,?\s*", opening, source)


def instruction_producers(actions, specs, portable_rules):
    declarations = []
    flags = {}
    for name, (tag, operands, clears) in specs.items():
        # Include the native declaration's default argument values at call sites.
        prototype = re.search(r"static Action " + name + r"\(([^;]*)\);", actions)
        if not prototype:
            raise ValueError(f"Missing instruction producer {name}")
        flags[tag] = "true" if clears else "false"
        declarations.append(f"static inline PendingInstruction emit_{name}({prototype[1]}) {{ "
                            f"return {{RuleOperands::make<{tag}>({operands}), {flags[tag]}}}; }}")
    for name, (tag, _) in portable_rules.items():
        declarations.append(f"static inline PendingInstruction emit_opening_{name}(int a=0, int b=0, int c=0) {{ "
                            f"return {{{{-1-int(OpeningAction::{name}), {{a,b,c}}}}, {flags[tag]}}}; }}")
    return "\n".join(declarations) + "\n"


def status_effects(header, families, tags):
    # A status is a compile-time argument in the native rules. Keep it a
    # constant in the generated body so status-specific hooks retain their type.
    pattern = re.compile(
        r"    template\s*<\s*(PlayerStatus|MonsterStatus) s>\s+Action Actions::(\w+)\(([^()]*)\) \{"
        r"(.*?)return \{\[=\] \(BattleContext &bc\) \{\n(.*?)\n        \}\};\n    \}",
        re.S,
    )
    bodies, seen = [], set()

    def convert(m):
        typ, name, params, prefix, logic = m.groups()
        if name not in families:
            return m[0]
        seen.add(name)
        arguments = [arg.split()[-1] for arg in params.split(",") if arg]
        locals_ = "\n".join(f"    const {arg} = args[{i}];" for i, arg in enumerate(params.split(", ") if params else ()))
        options = ""
        for value in families[name]:
            tag = len(tags) + 1
            tags.append(f"{name}_{value}")
            options += (f"        if constexpr (int(s) == {value}) "
                        f"return {{RuleOperands::make<{tag}>({', '.join(arguments)})}};\n")
            bodies.append(f"static void statusRule{tag}(const int* args, BattleContext& bc) {{\n"
                          f"    constexpr {typ} s = static_cast<{typ}>({value});\n{locals_}\n{logic}\n}}")
        return m[0].replace(prefix + "return {", "\n" + options + prefix + "return {", 1)

    result = pattern.sub(convert, header)
    if seen != set(families):
        raise ValueError(f"Missing status factory definitions: {set(families) - seen}")
    return result, bodies


def pending_cards(actions, source):
    # The CUDA compatibility vector reserves 128 inline CardInstances. Capturing
    # that container by value exhausts the sampler stack in packed_begin.
    native = "MakeTempCardsInHand(std::vector<CardInstance> cards)"
    compact = "MakeTempCardsInHand(training_battle::PendingCards cards)"
    actions = replace_once(actions, '#include "combat/ActionQueue.h"',
                           '#include "combat/ActionQueue.h"\n#include "training/pending_cards.h"')
    actions = replace_once(actions, "static Action " + native + ";",
                           "static Action " + native + ";\n        static Action " + compact + ";")
    factory = re.search(r"^(?:__noinline__ )?Action Actions::" + re.escape(native) + r" \{.*?^\}",
                        source, re.M | re.S)
    if not factory:
        raise ValueError("Missing pending hand effect")
    overload = factory[0].replace(native, compact).replace("return {[=]", "return {[cards = std::move(cards)]")
    overload = replace_once(overload, "createTempCardInHand(bc, c)", "createTempCardInHand(bc, c.card)")
    source = replace_once(source, factory[0], factory[0] + "\n" + overload)
    source = replace_once(source, "std::vector<CardInstance> cards;",
                          "training_battle::PendingCards cards;")
    source = replace_once(source, "cards.push_back(c);", "cards.push_back({c});")
    source = replace_once(source, "Actions::MakeTempCardsInHand(cards)", "Actions::MakeTempCardsInHand(std::move(cards))")
    return actions, source


def direct_openings(source, header, specs):
    # The snapshot codec specifies both the effect order and the flags that
    # survive victory. Compile that switch into direct calls for every kind.
    body = source.split("Action OpeningAction::materialize() const {", 1)[1].split("\n}", 1)[0]
    factory = re.compile(r"return Actions::(\w+)(<[^>]+>)?\(([^;\n]*)\);")
    closure = re.compile(r"return \{(\[[^\]]*\]\(BattleContext &\w+\) \{.*?^        \})\};", re.M | re.S)
    # These descriptor factories capture a card object or a templated status.
    # Extract the concrete effect at build time, including overloaded forwarding
    # factories, so no runtime callable is needed to execute or inspect it.
    names = {name for name, _, _ in factory.findall(body) if name not in specs}
    declarations, helpers = [], []
    for name in sorted(names):
        pattern = (r"^(?:    template\s*(<[^\n]+>)\s*|(?:__noinline__ )?)"
                   r"Action Actions::" + name + r"\(([^\n]*)\) \{\n(.*?)^\s{0,4}\}$")
        found = list(re.finditer(pattern, header + "\n" + source, re.M | re.S))
        if not found:
            raise ValueError(f"Missing opening action {name}")
        for match in found:
            template, params, effect = match.groups()
            signature = (f"template{template} " if template else "") + f"static void opening_{name}(BattleContext &bc"
            signature += (", " + params if params else "") + ")"
            # Use the same closure body as the canonical factory. All these
            # factories use the default clear-on-victory flag.
            captured = re.fullmatch(r"(?:\s*//[^\n]*\n)*\s*return \{\[=\]\s*\(BattleContext &bc\) \{\n"
                                    r"(.*)\n\s*\}\};\s*", effect, re.S)
            if captured:
                logic = captured[1]
            elif f"return Actions::{name}(" in effect:
                logic = effect.replace(f"return Actions::{name}(", f"return opening_{name}(bc, ")
            else:
                raise ValueError(f"Untranslated opening factory {name}({params})")
            declarations.append(signature + ";")
            helpers.append(signature + " {\n" + logic.rstrip() + "\n}")
    def execute(match):
        name, template, args = match.groups()
        if name in specs:
            return f"return Actions::trainingEffect{specs[name][0]}(emit_{name}({args}).op.args, bc);"
        return f"return opening_{name}{template or ''}(bc{', ' if args else ''}{args});"
    def clear(match):
        name = match[1]
        clears = name not in specs or specs[name][2]
        return "return Action(pending, " + ("true" if clears else "false") + ");"
    execute_body = closure.sub(r"return \1(bc);", factory.sub(execute, body))
    execute_body = execute_body.replace("gpu_fail(__LINE__); return {};", "gpu_fail(__LINE__); return;")
    clear_body = closure.sub("return Action(pending, true);", factory.sub(clear, body))
    if "return {" in execute_body or "return {[" in clear_body:
        raise ValueError("untranslated opening descriptor")
    start = "void OpeningAction::operator()(BattleContext &bc) const {"
    source = replace_once(source, start, "\n".join(declarations + helpers) + "\n" + start)
    source = replace_once(source, "    materialize().actFunc(bc);", execute_body.strip("\n"))
    return replace_once(source, "    return Action(pending, pending.materialize().clearOnCombatVictory);",
                        clear_body.strip("\n"))


def emit_effects(game, output, families, flat=False, decision_batch=False):
    from training_battle import transform
    headers = game / "include/combat"
    actions = (headers / "Actions.h").read_text()
    queue = (headers / "ActionQueue.h").read_text()
    portable = re.search(r"    struct OpeningAction \{.*?^    \};", actions, re.S | re.M)[0]
    actions = replace_once(actions, portable, "")
    queue = replace_once(queue, "    typedef std::function<void (BattleContext &)> ActionFunction;",
                         "    struct Action;\n    class ProgramEffect;\n    using ActionFunction = ProgramEffect;\n" +
                         portable + '\n}\n#include "training/program_effect.h"\nnamespace sts {')
    # Keep the simulator's Action and OpeningAction ABI for snapshots. All
    # training queues, including arbitrarily long chains, use the rule tape.
    start = queue.index("    // Simple deque")
    queue = queue[:start] + '}\n#include "training/instruction_queue.h"\n#endif\n'
    write(output / "combat/ActionQueue.h", queue)
    source = (game / "src/combat/Actions.cpp").read_text()
    actions, source = pending_cards(actions, source)
    specs = {}
    generated, declarations, tags = transform(source, numbered=True, instruction_specs=specs)
    pos = generated.index("\nvoid Actions::trainingEffect1(")
    full, definitions = generated[:pos], generated[pos:]
    if flat:
        full = replace_once(full, "using namespace sts;", 'using namespace sts;\n#include "training_producers.h"')
        full = direct_openings(full, (headers / "BattleContext.h").read_text(), specs)
    base_count = len(tags)
    battle = output / "combat/BattleContext.h"
    updated, status_rules = status_effects(battle.read_text(), families["status_effects"], tags)
    write(battle, updated)
    write(output / "combat/Actions.h", replace_once(actions, "    struct Actions {",
                                                  "    struct Actions {\n" + declarations))
    cases = re.findall(r"^        case (\w+): return Actions::(\w+)\((.*)\);$",
                       source.split("Action OpeningAction::materialize()", 1)[1].split(
                           "void OpeningAction::operator()", 1)[0], re.M)
    portable_rules = {kind: (tags.index(name) + 1, arguments) for kind, name, arguments in cases if name in tags}
    producers = instruction_producers(actions, specs, portable_rules)
    hot = {i for i, name in enumerate(tags, 1) if name in families["effects"] or i > base_count}
    hot.update(i for i, _ in portable_rules.values())
    call = {i: (f"Actions::trainingEffect{i}" if i <= base_count else f"statusRule{i}") for i in range(1, len(tags) + 1)}
    turn_dispatch = ""
    if decision_batch:
        # These families cover discard -> monster -> draw, including queued
        # attacks and intent RNG. Less common effects remain at the queue head
        # for the complete executor. Use the original handlers and operands.
        turn_families = {
            "ClearCardQueue", "DiscardAtEndOfTurn", "DiscardAtEndOfTurnHelper", "RestoreRetainedCards",
            "UnnamedEndOfTurnAction", "EndTurnAction", "MonsterStartTurnAction", "DrawCards",
            "EmptyDeckShuffle", "AttackPlayer", "RollMove", "SetMonsterMove", "NoOpRollMove",
            "GainEnergy", "GainBlock", "MonsterGainBlock", "PlayerLoseHp", "DiscardNoTriggerCard",
            "HexaghostActivateOrb", "HexaghostDeactivateOrbs", "RecordStolenGold", "DamageAllEnemy",
            "DamageEnemy", "DamagePlayer", "ExhaustSpecificCardInHand", "CodexAction",
        }
        ids = {tags.index(name) + 1 for name in turn_families}
        ids.update(range(base_count + 1, len(tags) + 1))
        opening = [f"    case -1 - int(OpeningAction::{kind}): op = RuleOperands::make<{i}>({args}); break;"
                   for kind, (i, args) in portable_rules.items() if i in ids]
        numbered = [f"    case {i}: battle.actionQueue.consume(); {call[i]}(op.args, battle); return true;"
                    for i in sorted(ids)]
        turn_dispatch = """namespace training_battle {
bool advanceTurnEffect(BattleContext &battle) {
    auto op = battle.actionQueue.head();
    const int a = op.args[0], b = op.args[1], c = op.args[2];
    switch (op.id) {
""" + "\n".join(opening) + """
    default: break;
    }
    switch (op.id) {
""" + "\n".join(numbered) + """
    default: return false;
    }
}
} // namespace training_battle
"""
    # The uncommon numbered factory bodies stay in the complete translation
    # unit. Both dispatchers call the same definition for each admitted effect.
    helpers = re.split(r"(?=\nvoid Actions::trainingEffect\d+\()", definitions)
    hot_body = []
    for i, body in enumerate(helpers[1:], 1):
        if i in hot:
            hot_body.append(body)
        else:
            full += body
    if len(helpers) != base_count + 1:
        raise ValueError("Unexpected number of rule definitions")
    hot_body.extend(status_rules)
    if turn_dispatch:
        hot_body.append(turn_dispatch)
        player_status = {"BuffEnemy", "BuffPlayer", "DebuffPlayer", "DecrementStatus", "RemoveStatus"}
        cases = [f"    case {i}: battle.actionQueue.consumeProgramHead(); {call[i]}(op.args, battle); return true;"
                 for i, tag in enumerate(tags, 1) if i > base_count and tag.rsplit("_", 1)[0] in player_status]
        hot_body.append("namespace training_battle {\nbool consumeDecisionStatus(BattleContext &battle, RuleOperands op) {\n"
                        "    switch (op.id) {\n" + "\n".join(cases) + "\n    default: return false;\n    }\n}\n}\n")
    full += "\nnamespace training_battle { void applyHot(const sts::RuleOperands&, sts::BattleContext&); }\n"
    full += """void ProgramEffect::operator()(BattleContext &b) const {
    if (kind == Kind::callback) { callback(b); return; }
    if (kind == Kind::opening) { opening(b); return; }
    applyNumbered(rule, b);
}
void ProgramEffect::applyNumbered(const RuleOperands &rule, BattleContext &b) {
    switch (rule.id) {
""" + "\n".join(f"    case {i}: {call[i]}(rule.args,b); return;" for i in call if i not in hot) + """
    default: training_battle::applyHot(rule,b); return;
    }
}
"""
    write(output / "src/combat/Actions.cpp", full)
    hot_body.append("namespace training_battle {\nvoid applyHot(const RuleOperands &op, BattleContext &b) {\n"
                    "    switch(op.id) {\n" + "\n".join(f"    case {i}: {call[i]}(op.args,b); return;" for i in sorted(hot)) +
                    "\n    default: assert(false); return;\n    }\n}")
    # Acquire operands before removing the queue head. The handler can append
    # at either end, consume RNG, or stop at another decision.
    hot_body.append("""
template<void (*apply)(const int *, BattleContext &)>
static bool consumeEffect(BattleContext &battle, RuleOperands op) {
    ++battle.loopCount;
    battle.actionQueue.consume();
    apply(op.args, battle);
    return true;
}
static bool runQueuedEffect(BattleContext &battle) {
    auto op = battle.actionQueue.head();
    if (op.id >= 0) {
        switch (op.id) {
""" + "\n".join(f"        case {i}: return consumeEffect<{call[i]}>(battle, op);"
                for i in sorted(hot)) + """
        default: return false;
        }
    }
    const int a = op.args[0], b = op.args[1], c = op.args[2];
    switch (static_cast<OpeningAction::Kind>(-1 - op.id)) {
""" + "\n".join(f"    case OpeningAction::{kind}: return consumeEffect<{call[i]}>("
                f"battle, RuleOperands::make<{i}>({args}));"
                for kind, (i, args) in portable_rules.items()) + """
    default: return false;
    }
}
} // namespace training_battle
""")
    dispatch = "\n".join(hot_body)
    if flat:
        dispatch = replace_once(dispatch, "    ++battle.loopCount;\n", "")
        dispatch = replace_once(dispatch, "static bool runQueuedEffect(", "bool runQueuedEffect(")
    return dispatch, producers, set(tags[:base_count]), set(portable_rules), tags
