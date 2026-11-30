"""Build test sources varying only the launch width of the native effect kernel."""
import argparse
from pathlib import Path
from build_fixed_student_benchmark import replace_once


def instrument(source, out):
    out.mkdir(exist_ok=True)
    text = (source / "student_search.inc").read_text()
    marker = "    auto runRules ="
    text = replace_once(text, marker, '''    auto *settingWidth = std::getenv("STS_EFFECT_WIDTH");
    require(settingWidth != nullptr, "missing benchmark effect block size");
    std::string width(settingWidth);
    require(width == "2" || width == "8" || width == "32", "unknown benchmark effect block size");
    const int effectThreads = std::stoi(width);
''' + marker)
    grid = '"rollout_continue_effects", (physicalPages + 31) / 32, 32,'
    text = replace_once(text, grid,
                        '"rollout_continue_effects", (physicalPages + effectThreads - 1) / effectThreads, effectThreads,')
    (out / "student_search.inc").write_text(text)
    (out / "branch_packet.cpp").write_text((source / "branch_packet.cpp").read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    instrument(args.source, args.out)
