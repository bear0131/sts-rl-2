"""Compile the complete engine and independent training rules as SM120 device objects."""
import argparse
import ctypes as c
import json
from pathlib import Path
import re
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from build_cuda import compile_nvrtc, queued_search_overlay, search_rule_overlay, sha
from training_battle import replace_once, small_world, write
from training_rule_program import decision_enemy_moves, emit


def link(library, objects, output, lto, gpu_architecture="sm_120"):
    lib = c.CDLL(str(library))
    fn = lambda name: getattr(lib, "__nvJitLink" + name + "_13_2")
    handle = c.c_void_p()
    flags = [("-arch=" + gpu_architecture).encode()] + ([b"-lto", b"-fma=0"] if lto else [])
    options = (c.c_char_p * len(flags))(*flags)
    def check(code):
        if code:
            size = c.c_size_t()
            fn("GetErrorLogSize")(handle, c.byref(size))
            buf = c.create_string_buffer(max(1, size.value))
            fn("GetErrorLog")(handle, buf)
            raise RuntimeError(f"device link {code}: {buf.value.decode()}")
    check(fn("Create")(c.byref(handle), len(options), options))
    try:
        for obj in objects:
            check(fn("AddFile")(handle, 3 if lto else 1, str(obj).encode()))
        check(fn("Complete")(handle))
        size = c.c_size_t()
        check(fn("GetLinkedCubinSize")(handle, c.byref(size)))
        buf = c.create_string_buffer(size.value)
        check(fn("GetLinkedCubin")(handle, buf))
        output.write_bytes(buf.raw)
    finally:
        fn("Destroy")(c.byref(handle))


def corpus_entry(game, cuda, boundaries, phases):
    begin = (game / "src/sim/search/Action.cpp").read_text().split(
        "void search::Action::execute(BattleContext &bc) const {", 1)[1].split("\n}", 1)[0]
    begin = begin.split("#endif", 1)[1]
    begin = begin.replace("*this", "a").replace("getActionType()", "a.getActionType()").replace(
        "getSourceIdx()", "a.getSourceIdx()").replace("getTargetIdx()", "a.getTargetIdx()").replace("return;", "return false;")
    begin = replace_once(begin, "    bc.executeActions();", "    return true;")
    full = (cuda / "rules_entry.cu").read_text().split("#ifdef STS_TRAINING_BATTLE", 1)[0]
    full += ('\n#include "native/include/state_codec.h"\n#include "sim/search/CombatChoices.h"\n#include "split_targets.cuh"\nusing sts::search::ActionType;\n'
             'static bool beginNative(const sts::search::Action &a, sts::BattleContext &bc) {' + begin +
             '\n}\n#include "training_program_gpu.cuh"\n')
    if phases:
        full += '#include "training_phase_gpu.cuh"\n'
    if boundaries:
        full += '#include "training_boundary_gpu.cuh"\n'
    return full


def separate_battle_columns(header):
    """Give every branch its own objects in contiguous, per-component arrays."""
    fields = (
        ("CardSelectInfo", "cardSelectInfo"), ("ActionQueue<50>", "actionQueue"),
        ("CardQueue", "cardQueue"), ("Player", "player"), ("MonsterGroup", "monsters"),
        ("CardManager", "cards"), ("CardUseRelics", "onUseRelicOrder"),
        ("std::vector<RelicId>", "onEndTurnRelicOrder"), ("std::vector<RelicId>", "onPostDrawRelicOrder"),
    )
    start = "    struct BattleContext {"
    control, members_begin = header.split(start, 1)
    marker = "// BEGIN HEAVENLY PUNISHMENT"
    declarations, functions = members_begin.split(marker, 1)
    # The established logical save visits the original nonstatic fields in
    # declaration order. Only their storage changes in the column layout.
    schema = []
    for line in declarations.splitlines():
        entry = line.partition("//")[0].strip()
        if not entry or re.search(r"\bstatic\b", entry):
            continue
        if entry.startswith("#"):
            schema.append(entry)
            continue
        member = re.fullmatch(r".+?\s+(\w+)\s*(?:=\s*[^;]+)?;", entry)
        if member is None:
            raise ValueError(f"unknown native battle field declaration: {entry}")
        schema.append(f"            archive.field(battle.{member[1]});")
    visit = "\n".join(schema)
    for kind, name in fields:
        declarations = replace_once(declarations, f"        {kind} {name};", "")
    references = "\n".join(f"        {kind} &{name};" for kind, name in fields)
    header = (control + "    struct BattleControl {" + declarations + "    };\n\n" +
              "    struct BattleContext : BattleControl {\n" + references + "\n\n" + marker + functions)
    constructor = ", ".join(f"{kind} &p_{name}" for kind, name in fields)
    members = ", ".join(f"{name}(p_{name})" for _, name in fields)
    destroy = "\n".join(f"            dropColumn({name});" for _, name in reversed(fields))
    total = " + ".join(f"alignedBytes<{kind}>()" for kind, _ in fields)
    columns = "\n".join(f"            auto &p_{name} = constructColumn<{kind}>(next, lane, count);"
                        for kind, name in fields)
    args = ", ".join(f"p_{name}" for _, name in fields)
    copy = "\n".join(f"            target.{name} = source.{name};" for _, name in fields)
    methods = f"""        BattleContext({constructor}) : {members} {{}}
        BattleContext(const BattleContext &) = delete;
        BattleContext &operator=(const BattleContext &) = delete;
        template<class Archive> friend void visit(Archive &archive, BattleContext &battle) {{
{visit}
        }}
        template<class T> static unsigned alignedBytes() {{
            static_assert(alignof(T) <= 16, "unexpected column alignment");
            return (sizeof(T) + 15u) & ~15u;
        }}
        template<class T> static T &constructColumn(unsigned char *&next, int lane, int count) {{
            T *start = reinterpret_cast<T *>(next);
            next += static_cast<unsigned long long>(count) * alignedBytes<T>();
            return *new (start + lane) T{{}};
        }}
        template<class T> static void dropColumn(T &value) {{ value.~T(); }}
        static unsigned columnBytes() {{ return alignedBytes<BattleContext>() + {total}; }}
        static void constructAt(BattleContext *states, int lane, int count) {{
            auto *next = reinterpret_cast<unsigned char *>(states) +
                         static_cast<unsigned long long>(count) * alignedBytes<BattleContext>();
{columns}
            new (states + lane) BattleContext({args});
        }}
        static void cloneAt(BattleContext *states, int lane, int count, const BattleContext &source) {{
            constructAt(states, lane, count);
            auto &target = states[lane];
            static_cast<BattleControl &>(target) = static_cast<const BattleControl &>(source);
{copy}
        }}
        ~BattleContext() {{
{destroy}
        }}"""
    return replace_once(header, "        BattleContext() = default;\n        BattleContext(const BattleContext &rhs) = default;",
                        methods)


def build(inputs, out, nvrtc, jitlink, reference, lto, boundaries=False, sampler=None, flat=False, plain=False,
          turns=False, successors_only=False, phases=False, track_piles=False, live_observations=False,
          columns=False, compact_containers=False, gpu_architecture="sm_120", scalar_buttons=False,
          frame_selections=False, normal_turns=False, decision_batch=False, owned_piles=False, policy_turns=False,
          ready_rules=False):
    if ready_rules and not (flat and plain and sampler == "rules"):
        raise ValueError("branch publication requires --flat --plain --sampler rules")
    if policy_turns and (not normal_turns or not plain or decision_batch):
        raise ValueError("policy turns use the flat plain rules and their normal-turn observer")
    if owned_piles and (reference or not flat or not sampler):
        raise ValueError("owned decision piles require a flat sampler rules/observer pair")
    if decision_batch and not (flat and plain and sampler == "rules"):
        raise ValueError("decision batches require --flat --plain --sampler rules")
    if scalar_buttons and (not flat or sampler != "observer"):
        raise ValueError("scalar buttons require --flat --sampler observer")
    if frame_selections and not scalar_buttons:
        raise ValueError("frame selection vectors require the scalar branch observer")
    if normal_turns and (not flat or not sampler or (sampler == "observer" and not scalar_buttons)):
        raise ValueError("normal turn records require flat sampler rules or a scalar branch observer")
    if compact_containers and not flat:
        raise ValueError("compact containers require the flat training battle")
    if columns and (not flat or sampler or successors_only or live_observations):
        raise ValueError("component columns require a standalone flat comparison")
    if live_observations and (not flat or sampler or successors_only or phases or boundaries):
        raise ValueError("the live observation reader uses the standalone flat battle layout")
    if phases and (not flat or sampler or successors_only):
        raise ValueError("phase queues require the flat corpus engine")
    if track_piles and not flat:
        raise ValueError("--track-piles requires --flat")
    if plain and not flat:
        raise ValueError("--plain requires --flat")
    if flat and reference:
        raise ValueError("flat and reference select different rule implementations")
    if sampler and (sampler not in ("rules", "observer") or boundaries or reference):
        raise ValueError("sampler modules require independent rules without corpus probes")
    if successors_only and (not flat or sampler or boundaries):
        raise ValueError("standalone successor writers require a flat corpus build")
    cuda = ROOT / "cuda"
    for name, expected in json.loads((cuda / "inputs.json").read_text()).items():
        if sha(inputs / name) != expected:
            raise ValueError(f"wrong CUDA input: {name}")
    flex = inputs / "dependency-snapshot/deviceflex141"
    compact = inputs / "dependency-snapshot/devicecompact141"
    generated = flex / "generated"
    deck = inputs / "deck"
    continuation = deck / "continuation-simulator"
    out.mkdir(parents=True, exist_ok=True)
    game = out / "game"
    for name in ("include", "src"):
        shutil.copytree(generated / name, game / name, dirs_exist_ok=True)
        shutil.copytree(continuation / name, game / name, dirs_exist_ok=True)
    overlay = search_rule_overlay(continuation, out / "base")
    shutil.copy(overlay / "src/combat/BattleContext.cpp", game / "src/combat")
    program = out / "program"
    if sampler == "rules":
        # The sampler entry requires the production queue's alias-safe copy on growth.
        queued_search_overlay(game, overlay)
        shutil.copy(overlay / "src/combat/BattleContext.cpp", game / "src/combat")
        shutil.copy(overlay / "include/combat/ActionQueue.h", game / "include/combat")
    if not reference:
        emit(game, program, flat=flat, plain=plain, turns=turns, track_piles=track_piles,
             owned_piles=owned_piles, decision_batch=decision_batch)
    if owned_piles and sampler == "rules":
        write(program / "small_redeterminize.cuh", small_world((generated / "small_redeterminize.cuh").read_text()))
    if decision_batch:
        decision_enemy_moves(game, program)
    if columns:
        header = program / "combat/BattleContext.h"
        write(header, separate_battle_columns(header.read_text()))
    if plain and (not sampler or (policy_turns and sampler == "rules")):
        # Expose the same remaining rules to a separate kernel. A declined row
        # must not repeat admission when it enters the wide-dispatch comparison.
        header = program / "combat/BattleContext.h"
        write(header, replace_once(header.read_text(), "bool tryPlainPlayerCard();",
              "bool tryPlainPlayerCard();\n        void executeRemainingRules();"))
        battle = program / "src/combat/BattleContext.cpp"
        source = replace_once(battle.read_text(), "    if (tryPlainPlayerCard()) return;",
              "    if (tryPlainPlayerCard()) return;\n    executeRemainingRules();\n}"
              "\n__noinline__ void BattleContext::executeRemainingRules() {")
        write(battle, source)
    if compact_containers:
        from training_container_storage import install
        install(program, game, flex)
    dirs = [program, game, game / "include", flex, generated, generated / "include",
            compact, cuda, deck, Path(__file__).parent]
    flags = ["-I" + str(p) for p in dirs] + ["--std=c++17", "--gpu-architecture=" + gpu_architecture,
             "--device-as-default-execution-space", "--fmad=false", "--generate-line-info",
             "--diag-suppress=177", "-DSTS_FULL480_DECK=1"]
    if not reference and not flat:
        flags += ["--relocatable-device-code=true", "-DSTS_TRAINING_BATTLE=1"]
    if flat:
        flags.extend(["-DSTS_TRAINING_BATTLE=1", "-DSTS_FLAT_RULES=1"])
    if plain:
        flags.append("-DSTS_PLAIN_DECISION=1")
    if columns:
        flags.append("-DSTS_CORPUS_COLUMNS=1")
    if scalar_buttons:
        flags.append("-DSTS_SCALAR_BUTTONS=1")
    if frame_selections:
        flags.append("-DSTS_FRAME_SELECTIONS=1")
    if normal_turns:
        flags.append("-DSTS_NORMAL_TURNS=1")
    if policy_turns:
        flags.append("-DSTS_POLICY_TURNS=1")
    if ready_rules:
        flags.append("-DSTS_READY_RULES=1")
    if decision_batch:
        flags.append("-DSTS_DECISION_BATCH=1")
    if lto:
        flags.append("--dlink-time-opt")
    if sampler:
        battle = game / "src/combat/BattleContext.cpp"
        needle = "__noinline__ void BattleContext::executeActions() {"
        if not flat:
            write(battle, replace_once(battle.read_text(), needle,
                  "extern bool advanceKnown(sts::BattleContext &);\n" + needle +
                  "\n    if (advanceKnown(*this)) return;"))
        codec = "training_state_codec.h" if sampler == "rules" else "state_codec.h"
        logical = "decision_state_codec.h" if owned_piles else "native/include/state_codec.h"
        full = replace_once((cuda / (sampler + "_entry.cu")).read_text(), '#include "' + codec + '"',
                            '#include "' + logical + '"')
        if compact_containers and sampler == "observer":
            full += '\n#include "training_container_regression.cuh"\n'
    elif successors_only:
        full = (cuda / "rules_entry.cu").read_text().split("#ifdef STS_TRAINING_BATTLE", 1)[0]
        full += '\n#include "training_successor_gpu.cuh"\n'
    elif live_observations:
        full = (cuda / "rules_entry.cu").read_text().split("#ifdef STS_TRAINING_BATTLE", 1)[0]
        full += '\n#include "training/live_observations.cuh"\n'
    else:
        full = corpus_entry(game, cuda, boundaries, phases)
    complete = out / "complete.cu"
    write(complete, full)
    lib = c.CDLL(str(nvrtc))
    if reference or flat:
        binary = out / ("flat.cubin" if flat else "reference.cubin")
        if lto:
            compile_nvrtc(lib, complete, flags, out / "complete.ltoir", lto=True)
            link(jitlink, [out / "complete.ltoir"], binary, True, gpu_architecture)
            return
        compile_nvrtc(lib, complete, flags, binary)
        return
    fast = out / "advance.cu"
    if sampler:
        write(fast, '#include "device_std.h"\n#include "training_program.cpp"\n'
              'bool advanceKnown(sts::BattleContext &b) { training_battle::Program rules; '
              'return training_battle::advance(b,rules); }\n')
    else:
        write(fast, '#include "device_std.h"\n#include "training_program.cpp"\n'
              'extern "C" __global__ void corpus_advance(sts::BattleContext *b, int *status, int n) {\n'
              '    const int i = blockIdx.x * blockDim.x + threadIdx.x;\n'
              '    if (i >= n || !status[i]) return;\n'
              '    training_battle::Program program;\n'
              '    if (training_battle::advance(b[i], program)) status[i] = 0;\n}\n')
    if boundaries:
        with fast.open("a") as f:
            f.write("bool advanceProgram(sts::BattleContext& b) { training_battle::Program rules; "
                    "return training_battle::advance(b, rules); }\n")
    suffix = ".ltoir" if lto else ".o"
    for src in (fast, complete):
        print(f"compiling {src.name}", flush=True)
        compile_nvrtc(lib, src, flags, src.with_suffix(suffix), lto=lto)
    link(jitlink, [fast.with_suffix(suffix), complete.with_suffix(suffix)], out / "program.cubin", lto, gpu_architecture)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "out", "nvrtc", "jitlink"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--reference", action="store_true")
    parser.add_argument("--lto", action="store_true")
    parser.add_argument("--boundaries", action="store_true")
    parser.add_argument("--phases", action="store_true", help="build per-phase search branch queues")
    parser.add_argument("--columns", action="store_true", help="store each battle component in its own array of independent branch states")
    parser.add_argument("--live-observations", action="store_true", help="read the public state of resident real combat slots")
    parser.add_argument("--successors-only", action="store_true",
                        help="compile the independent common and exceptional successor writers for paired replay")
    parser.add_argument("--flat", action="store_true", help="settle the complete move in one rule loop")
    parser.add_argument("--track-piles", action="store_true", help="publish pile mutations to the student in the same branch")
    parser.add_argument("--plain", action="store_true", help="settle qualifying player decisions outside the full rule loop")
    parser.add_argument("--turns", action="store_true", help="settle ordinary turn boundaries and draws directly")
    parser.add_argument("--sampler", choices=["rules", "observer"], help="build a complete sampling module")
    parser.add_argument("--scalar-buttons", action="store_true",
                        help="emit one policy button per legal choice in resident search branches")
    parser.add_argument("--compact-containers", action="store_true",
                        help="short inline GPU vectors with owned storage on overflow")
    parser.add_argument("--gpu-architecture", default="sm_120", help="native GPU target for the compiler and linker")
    parser.add_argument("--frame-selections", action="store_true",
                        help="keep long selection lists in the packed frame and 26 common entity vectors per branch")
    parser.add_argument("--normal-turns", action="store_true",
                        help="publish the next normal combat decision in the branch that settled its rules")
    parser.add_argument("--decision-batch", action="store_true",
                        help="advance common branch decisions separately from pending rule continuations")
    parser.add_argument("--policy-turns", action="store_true",
                        help="maintain policy sources from one settled player action to the next")
    parser.add_argument("--owned-piles", action="store_true",
                        help="use one private card store per battle in both sampler modules")
    parser.add_argument("--ready-rules", action="store_true",
                        help="expose each settled search branch to a concurrent consumer")
    opts = parser.parse_args()
    build(opts.inputs.resolve(), opts.out.resolve(), opts.nvrtc, opts.jitlink, opts.reference, opts.lto,
          opts.boundaries, opts.sampler, opts.flat, opts.plain, opts.turns, opts.successors_only,
          phases=opts.phases, track_piles=opts.track_piles, live_observations=opts.live_observations,
          columns=opts.columns, compact_containers=opts.compact_containers, gpu_architecture=opts.gpu_architecture,
          scalar_buttons=opts.scalar_buttons, frame_selections=opts.frame_selections, normal_turns=opts.normal_turns,
          decision_batch=opts.decision_batch, owned_piles=opts.owned_piles, policy_turns=opts.policy_turns,
          ready_rules=opts.ready_rules)
