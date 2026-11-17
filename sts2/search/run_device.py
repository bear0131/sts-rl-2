"""Original CUDA driver setup, explicitly owned by the sampling worker."""

from pathlib import Path
import ctypes, hashlib, importlib.util, os, sys, sysconfig
import torch


def artifact_directory():
    return Path(
        os.environ.get("STS_FULL480_ARTIFACT_DIR", Path(__file__).resolve().parent)
    )


P = artifact_directory()
ptr = ctypes.c_void_p
u32 = ctypes.c_uint
module = None
_context_anchor = None


class _Driver:
    handle = None

    def __getattr__(self, name):
        if self.handle is None:
            self.handle = ctypes.CDLL(
                "nvcuda.dll" if os.name == "nt" else "libcuda.so.1"
            )
        return getattr(self.handle, name)


lib = _Driver()


def check(code, where):
    if code:
        raise RuntimeError((where, code))


def initialize():
    global _context_anchor
    if _context_anchor is not None:
        return
    torch.cuda.init()
    _context_anchor = torch.zeros(1, device="cuda")
    lib.cuModuleLoad.argtypes = [ctypes.POINTER(ptr), ctypes.c_char_p]
    lib.cuModuleGetFunction.argtypes = [ctypes.POINTER(ptr), ptr, ctypes.c_char_p]
    lib.cuLaunchKernel.argtypes = [
        ptr,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        ptr,
        ctypes.POINTER(ptr),
        ptr,
    ]
    lib.cuModuleUnload.argtypes = [ptr]
    lib.cuCtxSynchronize.argtypes = []
    lib.cuCtxSetLimit.argtypes = [ctypes.c_int, ctypes.c_size_t]
    check(lib.cuCtxSetLimit(0, 65536), "stack limit")
    check(lib.cuCtxSetLimit(2, 512 * 1024 * 1024), "device heap limit")


def cpu_bridge():
    import gpu_search_bridge

    if gpu_search_bridge.state_schema != 2:
        raise ValueError("unsupported state codec")
    return gpu_search_bridge
