"""Original CUDA driver setup, explicitly owned by the sampling worker."""

from pathlib import Path
from contextlib import contextmanager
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
_stack_before_search = None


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

def _stack_limit():
    value = ctypes.c_size_t()
    check(lib.cuCtxGetLimit(ctypes.byref(value), 0), "read stack limit")
    return value.value


@contextmanager
def optimizer_stack(device):
    """Give the optimizer the device stack that was in use before native search."""
    device = torch.device(device)
    if device.type != "cuda" or _stack_before_search is None:
        yield 0
        return
    with torch.cuda.device(device):
        if _context_anchor.device.index != torch.cuda.current_device():
            yield 0
            return
        search_limit = _stack_limit()
        if search_limit <= _stack_before_search:
            yield 0
            return
        torch.cuda.synchronize()
        before = torch.cuda.mem_get_info()[0]
        check(lib.cuCtxSetLimit(0, _stack_before_search), "restore optimizer stack")
        try:
            yield torch.cuda.mem_get_info()[0] - before
        finally:
            original_error = sys.exc_info()[1]
            # The next search can need several GiB outside the torch allocator.
            try:
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                check(lib.cuCtxSetLimit(0, search_limit), "restore native search stack")
            except RuntimeError as error:
                if original_error is None:
                    raise
                original_error.add_note(f"restoring the native search stack also failed: {error}")


def initialize():
    global _context_anchor, _stack_before_search
    if _context_anchor is not None:
        return
    torch.cuda.init()
    anchor = torch.zeros(1, device="cuda")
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
    lib.cuCtxGetLimit.argtypes = [ctypes.POINTER(ctypes.c_size_t), ctypes.c_int]
    lib.cuCtxSetLimit.argtypes = [ctypes.c_int, ctypes.c_size_t]
    # A search-free PPO phase can leave most of the device in torch's idle cache.
    # The driver allocates the native search stack outside that allocator.
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    previous_stack = _stack_limit()
    check(lib.cuCtxSetLimit(0, 65536), "stack limit")
    try:
        check(lib.cuCtxSetLimit(2, 512 * 1024 * 1024), "device heap limit")
    except RuntimeError as error:
        restore = lib.cuCtxSetLimit(0, previous_stack)
        if restore:
            error.add_note(f"restoring the previous stack also failed: {restore}")
        raise
    _stack_before_search = previous_stack
    _context_anchor = anchor


def cpu_bridge():
    import gpu_search_bridge

    if gpu_search_bridge.state_schema != 2:
        raise ValueError("unsupported state codec")
    return gpu_search_bridge
