"""Compile the deployed FP32 entity student's CUDA kernels for the native sampler."""
import argparse
import json
from pathlib import Path
import sys
import tempfile


def build(output, prefix_capacity, architecture=None):
    import triton
    from triton.compiler import ASTSource
    from triton.runtime import driver
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from sts2.search import combo_kernels as kernels

    target = driver.active.get_current_target()
    active = f"sm_{target.arch}"
    if architecture is not None and active != architecture:
        raise ValueError(f"expected {architecture}, build GPU is {active}")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "packed-student"
        stage.mkdir()
        manifest = {}

        def emit(name, fn, pointers, constants, warps):
            names = fn.arg_names
            runtime = [key for key in names if key not in constants]
            types = pointers.split()
            if len(runtime) != len(types):
                raise ValueError(f"{name}: {runtime} does not match {types}")
            signature = {key: "*" + dtype for key, dtype in zip(runtime, types)}
            signature.update({key: "constexpr" for key in constants})
            signature = {key: signature[key] for key in names}
            src = ASTSource(fn, signature, constexprs=constants)
            kernel = triton.compile(src, target=target, options={"num_warps": warps, "num_stages": 1})
            (stage / (name + ".cubin")).write_bytes(kernel.asm["cubin"])
            manifest[name] = {"symbol": kernel.name, "args": runtime, "threads": 32 * warps,
                              "shared": kernel.metadata.shared}
            if getattr(kernel.metadata, "global_scratch_size", 0) or getattr(kernel.metadata, "profile_scratch_size", 0):
                raise ValueError(f"{name} needs an external scratch allocation")

        emit("input", kernels.input_tokens, "fp32 i64 i64 fp32 fp32 fp32 fp32 fp32 i32",
             {"ENCODED": True, "BRANCH_OFFSETS": True, "FRAME_SELECTIONS": True}, 4)
        emit("qkv", kernels.qkv_project, "fp32 fp32 fp32 fp32 fp32 fp32 i32", {"EPS": 1e-5}, 4)
        for layer in (0, 1):
            for bucket in range(3):
                emit(f"attention{layer}_{bucket}", kernels.attend_bucket,
                     "fp32 i1 i64 i64 i64 i32 fp32 i32 fp16 fp16 i32 i32 i32",
                     {"SECOND": bool(layer), "BUCKET": bucket, "CAPACITY": prefix_capacity}, 1)
            emit(f"mix{layer}", kernels.mix_feed, "fp32 fp32 i64 fp32 fp32 fp32 fp32 fp32 fp32 fp32 fp32 fp32 i32",
                 {"SECOND": bool(layer), "EPS": 1e-5}, 4)
        emit("head", kernels.final_head, "fp32 fp32 fp32 fp32 fp32 i32 fp32",
             {"EPS": 1e-5, "WIDTH": 288, "SPLIT_POLICY_ONLY": True}, 4)
        emit("state", kernels.deck_global, "fp32 i64 i32 i32 fp32 fp32 fp32 i32", {"SPLIT_POLICY_ONLY": True}, 4)
        emit("subset", kernels.deck_subset,
             "fp32 i64 i32 i32 fp32 i32 fp32 i32 fp32 fp32 fp32 fp32 fp32 fp32 fp32 fp32 i32 i32",
             {"SPLIT_POLICY_ONLY": True, "LEGAL_STRIDE": 7}, 4)
        emit("actions", kernels.deck_actions, "i32 i32 i32 i32 i64 fp32 fp32 fp32 i32 fp32 i32 i32",
             {"SPLIT_TARGETS": True, "POLICY_ONLY": True, "LEGAL_STRIDE": 7, "BUTTON_STRIDE": 1}, 4)
        with (stage / "launch.txt").open("w") as file:
            print("packed-student-v1", prefix_capacity, file=file)
            for name, spec in manifest.items():
                print(name, spec["symbol"], spec["threads"], spec["shared"], len(spec["args"]), file=file)
        (stage / "arguments.json").write_text(json.dumps(manifest, indent=2) + "\n")
        (stage / "target.json").write_text(json.dumps({"architecture": active, "prefix_capacity": prefix_capacity}) + "\n")
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--prefix-capacity", type=int, default=410)
    args = parser.parse_args()
    build(args.output.resolve(), args.prefix_capacity)
