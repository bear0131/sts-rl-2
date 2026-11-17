"""Replay a qualified full480 word-archive on one NVIDIA device (SM120)."""
import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path

import torch

RULE_SHA256 = "b56b79a81260af08b32579d65e316ae399441cd9a8dc5afc8a037f1666d4f32b"


def replay(cubin, fixture):
    with cubin.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != RULE_SHA256:
            raise ValueError("wrong rule cubin")
    spec = json.loads(fixture.read_text())
    states = spec["states"]
    if len(states) != len(spec["actions"]) + 1 or not 0 < len(states[0]["words"]) <= 8192:
        raise ValueError("invalid replay geometry")
    torch.cuda.init()
    anchor = torch.zeros(1, device="cuda")
    lib = ct.CDLL("libcuda.so.1")
    ptr = ct.c_void_p

    def check(code, where):
        if code:
            raise RuntimeError(f"CUDA driver error {code} in {where}")

    for limit, size in [(0, 65536), (2, 512 * 1024 * 1024)]:
        check(lib.cuCtxSetLimit(limit, ct.c_size_t(size)), "cuCtxSetLimit")
    handle = ptr()
    check(lib.cuModuleLoad(ct.byref(handle), str(cubin).encode()), "load")
    stream = ptr(torch.cuda.current_stream().cuda_stream)

    def launch(name, *arguments):
        func = ptr()
        check(lib.cuModuleGetFunction(ct.byref(func), handle, name.encode()), name)
        args = [ptr(x.data_ptr()) if torch.is_tensor(x) else ct.c_int(x) for x in arguments]
        pointers = (ptr * len(args))(*(ct.cast(ct.byref(x), ptr) for x in args))
        check(lib.cuLaunchKernel(func, 1, 1, 1, 1, 1, 1, 0, stream, pointers, None), name)
        torch.cuda.synchronize()

    def zeros(n, dtype=torch.int32):
        return torch.zeros(n, device=anchor.device, dtype=dtype)

    constructed, index = zeros(1), zeros(1)
    try:
        layout = zeros(2, torch.int64)
        launch("rules_layout", layout)
        if layout.tolist() != [16864, 112]:
            raise ValueError("incompatible rule ABI")
        arena = zeros(16864, torch.uint8)
        words = zeros(8192, torch.uint64)
        initial = states[0]["words"]
        words[:len(initial)] = torch.tensor(initial, dtype=torch.uint64)
        length = torch.tensor([len(initial)], device="cuda", dtype=torch.int32)
        launch("stream_load", arena, constructed, index, words, length, 1)
        epoch, revision = zeros(1, torch.int64), zeros(1, torch.int64)
        meta, actions = zeros(6), zeros(2048, torch.uint32)
        for i, expected in enumerate(states):
            launch("stream_snapshot", arena, constructed, index, words, meta, actions, 1)
            size, pending, _, _, _, count = meta.tolist()
            if not 0 <= size <= 8192 or not 0 <= count <= 2048:
                raise ValueError("invalid device response")
            if (words[:size].cpu().tolist() != expected["words"] or pending != expected["queue"]
                    or actions[:count].cpu().tolist() != expected["legal"]):
                raise ValueError(f"GPU diverged at decision {i}")
            if i < len(spec["actions"]):
                bits = torch.tensor([spec["actions"][i]], device="cuda", dtype=torch.uint32)
                launch("battle_step", arena, constructed, epoch, revision, index, epoch, revision.clone(), bits, 1)
        launch("stream_destroy", arena, constructed, 1)
    finally:
        check(lib.cuModuleUnload(handle), "unload")
    return {"decisions": len(states), "actions": len(spec["actions"]), "device": torch.cuda.get_device_name()}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cubin", type=Path)
    p.add_argument("fixture", type=Path)
    args = p.parse_args()
    print(json.dumps(replay(args.cubin, args.fixture)))
