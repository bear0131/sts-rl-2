"""Replace the simulator's owning battle and its execution loop in the native module."""
import re

from training_battle import replace_once, write
from training_rule_program import definition


def direct_card_program(source, header, producer):
    """Issue the leading instruction from the actual card body. Its tail stays in FIFO order."""
    old = definition(source, "BattleContext::" + producer)
    signature = f"void BattleContext::{producer}()"
    new = replace_once(old, signature, signature[:-1] + "PendingInstruction *first)")
    # A card can also push to the front, execute a callback, or mutate a zone
    # while issuing effects. Only programs made entirely of bottom enqueues can
    # move the first instruction out of the queue before paying for the card.
    labels = list(re.finditer(r"^        (?:case CardId::\w+|default):", new, re.M))
    enqueue = r"(?:actionQueue\.pushBack|addToBot)\([^;{}]+\);"
    program = re.compile(r"\s*\{?\s*(" + enqueue + r")(?:\s*" + enqueue + r")*\s*break;\s*\}?\s*")
    for left, right in reversed(list(zip(labels, labels[1:]))):
        body = new[left.end():right.start()]
        # Blank comments without changing offsets into the generated source.
        masked = re.sub(r"//[^\n]*|/\*.*?\*/", lambda m: " " * len(m[0]), body, flags=re.S)
        matched = program.fullmatch(masked)
        if not matched or not matched[1].startswith("actionQueue.pushBack(emit_"):
            continue
        pos = left.end() + matched.start(1)
        new = new[:pos] + "issueFirst" + new[pos + len("actionQueue.pushBack"):]
    if "issueFirst(" not in new:
        raise ValueError(f"No ordered card programs found in {producer}")
    new = replace_once(new, "    switch (c.getId()) {", """    auto issueFirst = [&](PendingInstruction op) {
        if (first) *first = op;
        else actionQueue.pushBack(op);
    };
    switch (c.getId()) {""")
    header = replace_once(header, f"void {producer}();", f"void {producer}(PendingInstruction *first = nullptr);")
    source = replace_once(source, old, new)
    source = replace_once(source, f"direct = maySettle && singleCardEffect(firstEffect);\n                if (!direct) {producer}();",
                          f"{producer}(maySettle ? &firstEffect : nullptr);")
    return source, header


def emit_battle_state(program):
    header = program / "combat/BattleContext.h"
    source = header.read_text()
    begin = source.index("    struct BattleContext {")
    methods = source.index("// BEGIN HEAVENLY PUNISHMENT", begin)
    # The rule API and boundary codec retain their source-level game names.
    # The owning class, default copy constructor and old runner are absent.
    source = source[:begin] + """}
#include "training/native_battle_state.h"
namespace sts {
    struct BattleContext : BattleControl {
#include "training/native_battle_members.inc"
        void resolveDecision();
        void settleTurnEnd();
""" + source[methods:]
    source = replace_once(source, "        BattleContext() = default;", "")
    source = replace_once(source, "        BattleContext(const BattleContext &rhs) = default;", "")
    declarations = source
    impl = program / "src/combat/BattleContext.cpp"
    source = impl.read_text()
    body = re.search(r"^(?:__noinline__ )?void BattleContext::executeActions\(\) \{.*?^\}", source, re.M | re.S)
    if not body:
        raise ValueError("native battle loop entry missing")
    source = replace_once(source, body[0], '#include "training/native_battle_machine.inc"')
    for producer in ("useAttackCard", "useSkillCard"):
        source, declarations = direct_card_program(source, declarations, producer)
    source = replace_once(source, "PendingInstruction firstEffect;\n    bool direct = false;", "PendingInstruction firstEffect{};")
    source = replace_once(source, "auto quiet = direct ?", "const bool direct = firstEffect.op.id != 0;\n    auto quiet = direct && actionQueue.isEmpty() ?")
    source = replace_once(source, "ProgramEffect effect(firstEffect.op);\n            effect(*this);", "firstEffect.actFunc(*this);")
    extra = re.search(r"^bool BattleContext::singleCardEffect\(PendingInstruction &result\) \{.*?^\}\n", source, re.M | re.S)
    if not extra:
        raise ValueError("native card program changed")
    write(impl, replace_once(source, extra[0], ""))
    write(header, replace_once(declarations, "        bool singleCardEffect(PendingInstruction &);\n", ""))
