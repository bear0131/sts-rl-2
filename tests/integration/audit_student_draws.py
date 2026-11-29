"""Compile fixed-action audit kernels and compare the same RNG draws across samplers."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import tempfile


def read(path):
    rows, scores = {}, {}
    for line in path.read_text().splitlines():
        fields = line.split()
        if fields[:1] == ["draw_audit"]:
            address, wanted, actual = map(int, fields[1:4])
            if address in rows:
                raise ValueError(f"duplicate draw {address}")
            rows[address] = (wanted, actual, *map(float, fields[4:]))
        elif fields[:1] == ["draw_score"]:
            address, key = map(int, fields[1:3])
            group = scores.setdefault(address, {})
            if key in group:
                raise ValueError(f"duplicate action {key} for draw {address}")
            group[key] = float(fields[3])
    if rows.keys() != scores.keys():
        raise ValueError("incomplete audit output")
    return rows, scores


def compile_probe(args):
    here = Path(__file__).resolve().parent
    source = args.source.read_text()
    if args.selected is None:
        source = "#define STS_AUDIT_DRAWS\n" + source
    else:
        selected = sorted(read(args.selected)[0])
        values = ",".join(map(str, selected)) or "0"
        helpers = f"""#define STS_REFERENCE_AUDIT
__constant__ unsigned long long addresses[] = {{{values}}};
__device__ bool selectedDraw(unsigned long long key) {{
    int lo = 0, hi = {len(selected)};
    while (lo < hi) {{
        int mid = lo + (hi - lo) / 2;
        if (addresses[mid] < key) lo = mid + 1;
        else hi = mid;
    }}
    return lo < {len(selected)} && addresses[lo] == key;
}}
"""
        hook = "    } else {\n        __shared__ int chosen;"
        if source.count(hook) != 1:
            raise ValueError("expected the dense reference fixed_student_choices source")
        site = '#include "rollout/paired_pcg.cuh"'
        source = source.replace(site, site + "\n" + helpers + '\n#include "student_draw_audit.cuh"')
        source = source.replace(hook, """    } else {
        if (!threadIdx.x)
            auditDraw(static_cast<unsigned long long>(entry - tape), int(*entry) - 1, buttons,
                      reinterpret_cast<const unsigned long long *>(leaf), x,
                      [](int k) { return k; }, [&](int k) { return legal[k] != 0; });
        __syncthreads();
        __shared__ int chosen;""")
    with tempfile.TemporaryDirectory() as tmp:
        unit = Path(tmp) / "audit.cu"
        unit.write_text(source)
        subprocess.run([args.compiler, unit, args.output, args.arch, args.cuda, here], check=True)


def compare(candidate, reference):
    cand, scores = read(candidate)
    ctrl, original = read(reference)
    if cand.keys() != ctrl.keys():
        raise ValueError("different sets of divergent draws")
    max_prob = max_cdf = max_logit = max_crossing = 0.0
    for i, (want, picked, u, low, high) in cand.items():
        ref_want, ref_pick, ref_u, left, right = ctrl[i]
        if want != ref_want or want != ref_pick or picked == want or u != ref_u or not left <= u <= right:
            raise ValueError(f"reference pick or RNG mismatch for draw {i}")
        keys = sorted(scores[i])
        if set(keys) != set(original[i]):
            raise ValueError(f"legal action set differs for draw {i}")
        probs = []
        for logits in [scores[i], original[i]]:
            top = max(logits.values())
            v = [math.exp(logits[k] - top) for k in keys]
            probs.append([x / sum(v) for x in v])
        delta = [a - b for a, b in zip(*probs)]
        max_prob = max(max_prob, *(abs(d) for d in delta))
        max_cdf = max(max_cdf, *(abs(sum(delta[:j+1])) for j in range(len(keys))))
        max_logit = max(max_logit, *(abs(scores[i][k] - original[i][k]) for k in keys))
        max_crossing = max(max_crossing, low-u, u-high)
    return dict(divergent_draws=len(cand), max_abs_probability=max_prob, max_abs_logit=max_logit,
                max_abs_cdf=max_cdf, max_rng_distance_outside_recorded_bin=max_crossing)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("compile")
    for arg in ["compiler", "cuda", "source", "output"]:
        build.add_argument(arg, type=Path)
    build.add_argument("--arch", default="sm_120")
    build.add_argument("--selected", type=Path)
    analyze = sub.add_parser("compare")
    for arg in ["candidate", "reference"]:
        analyze.add_argument(arg, type=Path)
    args = parser.parse_args()
    if args.command == "compile":
        compile_probe(args)
    else:
        print(json.dumps(compare(args.candidate, args.reference)))
