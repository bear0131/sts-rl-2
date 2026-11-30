"""Instrument the native sampler to check every reused card, potion and monster vector on device."""
import argparse
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GROUPS = ("hand", "monster", "potion", "draw", "discard", "exhaust")


def instrument(overlay):
    rel = Path("training/student_dispatch.cuh")
    src = (ROOT / "cuda" / rel).read_text()
    anchor = "struct SelectionObservation {"
    name = "training_battle::PageVectors<StudentPageInputs> carried"
    if src.count(anchor) != 1 or src.count(name) != 1:
        raise ValueError("missing ordinary native student input producer")
    header = Path(__file__).with_name("checked_zone_vectors.cuh").read_text()
    candidate = src.replace(anchor, header + "\n" + anchor).replace(name, "CheckedZoneVectors carried")
    out = overlay / rel
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text(candidate)


def add_counts(search):
    marker = "    return result;"
    if search.count(marker) != 1:
        raise ValueError("missing completed sampler window")
    code = """
    CUdeviceptr zoneCounters;
    size_t zoneBytes;
    check(cuModuleGetGlobal(&zoneCounters, &zoneBytes, live.handle, "_ZN16student_dispatch11zoneMatchesE"),
          "locate test-only reuse counters");
    require(zoneBytes == 6 * sizeof(unsigned), "unexpected entity reuse counter layout");
    const auto zoneHits = readback<unsigned>(zoneCounters, 6);
    for (auto hits : zoneHits) require(hits > 0, "entity family has no audited reuse");
    std::cout << "verified_zone_vectors";
    for (auto hits : zoneHits) std::cout << ' ' << hits;
    std::cout << std::endl;
"""
    return search.replace(marker, code + marker)


def check(log):
    text = log.read_text()
    for group in GROUPS:
        if f"zone_vector_matches={group}" not in text:
            raise ValueError(f"no verified cache hit for {group}")
    counts = re.findall(r"^verified_zone_vectors((?: [0-9]+){6})$", text, re.MULTILINE)
    if not counts or any(int(n) < 1 for line in counts for n in line.split()):
        raise ValueError("missing verified reuse counts")
    if "remaining_tape_entries=0" not in text:
        raise ValueError("fixed decisions did not finish")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--overlay", type=Path)
    task.add_argument("--log", type=Path)
    args = parser.parse_args()
    instrument(args.overlay) if args.overlay is not None else check(args.log)
