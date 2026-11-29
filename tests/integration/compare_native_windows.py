"""Compare two native sampler windows produced from the same boundary and model."""
import argparse
import filecmp
import json
from pathlib import Path

import numpy as np


def compare(reference, candidate):
    schema = json.loads((reference / "schema.json").read_bytes())
    if schema != json.loads((candidate / "schema.json").read_bytes()):
        raise ValueError("trajectory schemas or workloads differ")
    report = {}
    for kind, stride in (("observations", "observation_bytes"), ("targets", "target_bytes")):
        fields = schema[kind]
        dtype = np.dtype({
            "names": list(fields),
            "formats": [(spec[0], tuple(spec[2])) if spec[2] else spec[0] for spec in fields.values()],
            "offsets": [spec[1] for spec in fields.values()],
            "itemsize": schema[stride],
        })
        left, right = [np.memmap(path / (kind + ".bin"), dtype=dtype, mode="r")
                       for path in (reference, candidate)]
        if left.shape != right.shape:
            raise ValueError(f"{kind} row counts differ")
        changes = {}
        for name in fields:
            a, b = left[name], right[name]
            changed = a != b
            if np.issubdtype(a.dtype, np.floating):
                changed &= ~(np.isnan(a) & np.isnan(b))
            n = int(changed.sum())
            if n:
                delta = np.abs(a[changed].astype(np.float64) - b[changed].astype(np.float64))
                changes[name] = {"elements": n, "max_abs": float(delta.max())}
        report[kind] = {"fields": len(fields), "changed": changes}
    report["boundary_equal"] = filecmp.cmp(reference / "next-state.stsbat",
                                           candidate / "next-state.stsbat", shallow=False)
    report["episode_starts_equal"] = filecmp.cmp(reference / "tail-starts.bin",
                                                 candidate / "tail-starts.bin", shallow=False)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    result = compare(args.reference, args.candidate)
    print(json.dumps(result, ensure_ascii=False))
    raise SystemExit(int(not (result["boundary_equal"] and result["episode_starts_equal"]) or
                         any(result[kind]["changed"] for kind in ("observations", "targets"))))
