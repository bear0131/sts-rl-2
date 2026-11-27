"""Emit a separately compiled training rule program from the pinned simulator."""
from pathlib import Path
import json
import re

from training_battle import replace_once, write

ROOT = Path(__file__).resolve().parents[1]


def definition(source, name):
    match = re.search(r"^(?:__noinline__ )?(?:void|static int) " + re.escape(name) +
                      r"\([^\n]*?\)\s*\{.*?^\}", source, re.M | re.S)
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


def emit(game, output):
    families = json.loads((ROOT / "cuda/training/rule_families.json").read_text())
    bodies = []
    decl = {}
    for owner, operations in (
        ("BattleContext", ("playCardQueueItem", "useCard", "useAttackCard", "useSkillCard", "usePowerCard")),
        ("Monster", ("takeTurn",)), ("MonsterGroup", ("doMonsterTurn",)),
    ):
        headers = game / "include/combat"
        header = (headers / (owner + ".h")).read_text()
        source_name = "MonsterSpecific" if owner == "Monster" else owner
        source = (game / f"src/combat/{source_name}.cpp").read_text()
        if owner == "Monster":
            bodies.append(definition(source, "getTriIdx").replace("getTriIdx", "trainingDifficulty"))
        for op in operations:
            alternate = "training" + op[0].upper() + op[1:]
            prototype = re.search(r"^        void " + op + r"\([^\n]*?\);", header, re.M)
            if not prototype:
                raise ValueError(f"Missing declaration {owner}::{op}")
            header = replace_once(header, prototype[0], prototype[0] + "\n" + prototype[0].replace(op, alternate))
            body = definition(source, owner + "::" + op)
            if op in ("useAttackCard", "useSkillCard", "usePowerCard"):
                body = restrict_cases(body, "CardId", families["card"])
            if op == "takeTurn":
                body = restrict_cases(body, "MMID", families["enemy"]).replace("getTriIdx(", "trainingDifficulty(")
            bodies.append(body)
            decl[op] = alternate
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
    program = ('#include "combat/BattleContext.h"\n#include "game/Game.h"\n'
               '#include "game/GameContext.h"\nusing namespace sts;\n' +
               "\n\n".join(bodies + guards) + '\n#include "training/rule_program.h"\n')
    write(output / "training_program.cpp", program)
