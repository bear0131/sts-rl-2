"""Replace the simulator's owning battle and its execution loop in the native module."""
import re

from training_battle import replace_once, write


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
""" + source[methods:]
    source = replace_once(source, "        BattleContext() = default;", "")
    source = replace_once(source, "        BattleContext(const BattleContext &rhs) = default;", "")
    write(header, source)
    impl = program / "src/combat/BattleContext.cpp"
    source = impl.read_text()
    body = re.search(r"^(?:__noinline__ )?void BattleContext::executeActions\(\) \{.*?^\}", source, re.M | re.S)
    if not body:
        raise ValueError("native battle loop entry missing")
    write(impl, replace_once(source, body[0], '#include "training/native_battle_machine.inc"'))
