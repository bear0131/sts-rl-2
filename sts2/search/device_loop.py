"""CUDA conditional replay for a captured search frame and its device status."""
import ctypes
import hashlib
import json

import torch


def load_library(directory):
    if not hasattr(torch.cuda.CUDAGraph, "raw_cuda_graph"):
        return None
    path = directory / "libsts_device_loop.so"
    try:
        receipt = json.loads((directory / "build.json").read_text())
    except FileNotFoundError:
        return None
    expected = receipt["files"].get(path.name)
    if expected is None:
        return None
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"CUDA library checksum mismatch for {path.name}")
    lib = ctypes.CDLL(str(path))
    ptr = ctypes.c_void_p
    lib.make_loop.argtypes = (ctypes.POINTER(ptr), ptr, ptr, ctypes.c_int)
    lib.run_loop.argtypes = (ptr, ptr)
    lib.release_loop.argtypes = (ptr,)
    lib.release_loop.restype = None
    lib.loop_error.argtypes = (ctypes.c_int,)
    lib.loop_error.restype = ctypes.c_char_p
    return lib


class DeviceLoop:
    def __init__(self, lib, graph, status, floor):
        self.lib = lib
        self.pointer = ctypes.c_void_p()
        self._check(lib.make_loop(ctypes.byref(self.pointer), graph.raw_cuda_graph(), status.data_ptr(), floor))

    def _check(self, code):
        if code:
            raise RuntimeError(self.lib.loop_error(code).decode())

    def run(self):
        self._check(self.lib.run_loop(self.pointer, torch.cuda.current_stream().cuda_stream))

    def close(self):
        self.lib.release_loop(self.pointer)
        self.pointer = None
