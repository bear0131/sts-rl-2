"""Build the split rule program and compare every possible fallback cut with the saved GPU outcomes."""
import argparse
import gzip
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from training_battle import replace_once
from training_rule_program import decision_enemy_moves, emit


PROBE = """
#include <array>
#include <limits>
extern int cut, committed, completed, unsupported;
extern std::array<long long, 11> phases;
struct MeasuredRules : training_battle::Program {
    bool accepts(training_battle::Phase phase, BattleContext &b) {
        if (committed == cut) return false;
        if (!Program::accepts(phase, b)) return false;
        if (phase != training_battle::Phase::effect) record(phase);
        return true;
    }
    bool effect(BattleContext &b) {
        if (!Program::effect(b)) return false;
        record(training_battle::Phase::effect);
        return true;
    }
    void record(training_battle::Phase phase) {
        if (cut == std::numeric_limits<int>::max()) ++phases.at(int(phase));
        ++committed;
    }
};
bool runTrainingRules(sts::BattleContext &b) {
    MeasuredRules program;
    const bool done = training_battle::advance(b, program);
    if (cut == std::numeric_limits<int>::max()) ++(done ? completed : unsupported);
    return done;
}
"""


def build(directory, flat=False, plain=False, turns=False, track_piles=False, owned_piles=False):
    game = directory / "game"
    for name in ("src", "include"):
        shutil.copytree(ROOT / "game" / name, game / name)
    # The project declares its regression executables at configure time, even
    # when building just sts_game. Keep the generated project self-contained.
    for name in ("game/vendor", "src", "tests", "cuda", "tools"):
        shutil.copytree(ROOT / name, directory / name)
    shutil.copy(ROOT / "CMakeLists.txt", directory)
    generated = directory / "program"
    emit(game, generated, flat=flat, plain=plain, turns=turns, track_piles=track_piles,
         owned_piles=owned_piles, decision_batch=flat)
    if owned_piles:
        shutil.copyfile(generated / "decision_state_codec.h", game / "include/state_codec.h")
    if flat:
        decision_enemy_moves(game, generated)
    shutil.copytree(generated / "combat", game / "include/combat", dirs_exist_ok=True)
    shutil.copytree(generated / "src", game / "src", dirs_exist_ok=True)
    shutil.copytree(ROOT / "cuda/training", game / "include/training")
    if flat:
        shutil.copy(generated / "training_producers.h", game / "include")
        shutil.copy(generated / "decision_status_producers.h", game / "include")
    tape = game / "include/training/instruction_queue.h"
    source = replace_once(tape.read_text(), "namespace sts {", "extern void countInstruction(int);\nnamespace sts {")
    for method, counter in (("append<true>(a)", 0), ("append<false>(a)", 0),
                            ("emit<true>(entry)", 1), ("emit<false>(entry)", 1)):
        source = replace_once(source, "{ " + method + "; }", f"{{ countInstruction({counter}); {method}; }}")
    tape.write_text(replace_once(source, "        auto *larger = new PendingInstruction",
                                 "        countInstruction(2);\n        auto *larger = new PendingInstruction"))
    battle = game / "src/combat/BattleContext.cpp"
    if turns:
        turn_header = game / "include/training/end_turn.h"
        draw_header = game / "include/training/draw_phase.h"
        for file, name, needle in [(turn_header, "countTurnBoundary", "    cards.resetAttributesAtEndOfTurn();"),
                                   (draw_header, "countPlainDraw", "    bc.applyPowersToHand();")]:
            code = replace_once(file.read_text(), "#pragma once", f"#pragma once\nextern void {name}();")
            file.write_text(replace_once(code, needle, f"    {name}();\n" + needle))
    if flat:
        source = replace_once(battle.read_text(), "using namespace sts;",
                              "using namespace sts;\nextern void countCardPath(int);\n"
                              "extern void checkNativePlayerTurn(sts::BattleContext &);\n"
                              "extern void recordEndTurnEffect(int);\n"
                              "extern void recordEndTurnBoundary(sts::BattleContext &);")
        next_iteration = "        if (++loopCount > 1000000 || monsters.monstersAlive < 0 || turn > 500) {"
        from training_rule_program import definition
        native = definition(source, "BattleContext::executeActions")
        measured = replace_once(native, next_iteration, "        checkNativePlayerTurn(*this);\n" + next_iteration)
        queue_dispatch = "actionQueue.runFront(*this);"
        measured = replace_once(measured, queue_dispatch,
                                "recordEndTurnEffect(actionQueue.head().id);\n                " + queue_dispatch)
        source = replace_once(source, native, measured)
        drain = definition(source, "BattleContext::drainPostEnemyTurnBoundary")
        drain_step = "        if (++loopCount > 1000000)"
        source = replace_once(source, drain, replace_once(drain, drain_step,
                              "        recordEndTurnBoundary(*this);\n" + drain_step))
        code = "    if (direct) {\n        ++loopCount;"
        battle.write_text(replace_once(source, code,
            "    countCardPath(!direct ? 0 : !quiet.ready ? 1 : quiet.target < 0 ? 2 : 3);\n" + code))
        if plain:
            source = replace_once(battle.read_text(), "extern void countCardPath(int);",
                                  "extern void countCardPath(int);\nextern void countPlainDecision();")
            battle.write_text(replace_once(source, "if (tryPlainPlayerCard()) return;",
                "if (tryPlainPlayerCard()) { countPlainDecision(); return; }"))
    else:
        source = replace_once(battle.read_text(), "using namespace sts;",
                              "using namespace sts;\nextern bool runTrainingRules(sts::BattleContext&);")
        battle.write_text(replace_once(source, "    g_debug_bc = this;\n\n    while (true)",
                                       "    g_debug_bc = this;\n    if (runTrainingRules(*this)) return;\n\n    while (true)"))
    target = directory / "build"
    subprocess.run(["cmake", "-S", directory, "-B", target, "-DCMAKE_BUILD_TYPE=Release"], check=True)
    subprocess.run(["cmake", "--build", target, "--target", "sts_game", "--parallel", "8"], check=True)
    if not flat:
        with (generated / "training_program.cpp").open("a") as f:
            f.write(PROBE)
    exe = directory / "check-program"
    subprocess.run(["c++", "-std=c++17", "-O2", "-I" + str(game / "include"), "-I" + str(game / "vendor"),
                    "-I" + str(ROOT / "cuda"), "-I" + str(ROOT / "cuda/native/include"),
                    Path(__file__).with_name("training_program_corpus.cpp"),
                    *(["-DSTS_FLAT_RULES=1"] if flat else [generated / "training_program.cpp"]),
                    *(["-DSTS_PLAIN_DECISION=1"] if plain else []),
                    *(["-DSTS_DIRECT_TURNS=1"] if turns else []),
                    target / "libsts_game.a", "-o", exe], check=True)
    return exe


def check(directory, inputs, flat=False, groups=None, plain=False, turns=False, track_piles=False, owned_piles=False):
    exe = build(directory, flat, plain, turns, track_piles, owned_piles)
    if not inputs:
        subprocess.run([exe, "--self-test"], check=True)
    for path in inputs:
        print(path, flush=True)
        with gzip.open(path, "rb") as data, subprocess.Popen([exe, *([groups] if groups else [])], stdin=subprocess.PIPE) as proc:
            try:
                shutil.copyfileobj(data, proc.stdin)
                proc.stdin.close()
            except BrokenPipeError:
                pass
            if proc.wait():
                raise RuntimeError(f"corpus failed: {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpora", type=Path, nargs="*", help="optional archived frames; without frames run the built-in regression cases")
    parser.add_argument("--flat", action="store_true", help="check the single rule loop at decision boundaries")
    parser.add_argument("--track-piles", action="store_true", help="verify the simulator that reports writes to the student's piles")
    parser.add_argument("--plain", action="store_true", help="allow ordinary cards to finish the complete decision")
    parser.add_argument("--turns", action="store_true", help="check direct end-turn and draw phases")
    parser.add_argument("--owned-piles", action="store_true", help="use one private card store per battle")
    parser.add_argument("--card-groups", type=Path, help="write one path-class byte per verified frame")
    args = parser.parse_args()
    if args.card_groups and (len(args.corpora) != 1 or not args.flat or args.plain):
        parser.error("--card-groups needs --flat and one input corpus")
    with tempfile.TemporaryDirectory() as temp:
        check(Path(temp), args.corpora, args.flat, args.card_groups, args.plain, args.turns, args.track_piles, args.owned_piles)
