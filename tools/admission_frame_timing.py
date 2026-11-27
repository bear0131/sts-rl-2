"""Instrument the native search graph in separate passes, grouped by executed frame size."""
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import globaltimer


@triton.jit
def stamp(CLOCK, INDEX: tl.constexpr):
    tl.store(CLOCK + INDEX, globaltimer())


@triton.jit
def account(CLOCK, OUT, DISPATCH, STATUS, SUMMARY):
    end = globaltimer()
    size = tl.load(DISPATCH)
    if (size > 0) & (tl.load(STATUS + 2) != 0) & (tl.load(SUMMARY + 2) == 0):
        bucket = ((size > 32).to(tl.int32) + (size > 256).to(tl.int32)
                  + (size > 2048).to(tl.int32) + (size > 8192).to(tl.int32)
                  + (size > 16384).to(tl.int32))
        base = OUT + bucket * 7
        tl.store(base, tl.load(base) + 1)
        tl.store(base + 1, tl.load(base + 1) + size)
        for k in tl.static_range(4):
            ns = tl.load(CLOCK + k + 1) - tl.load(CLOCK + k)
            tl.store(base + 2 + k, tl.load(base + 2 + k) + ns)
        tl.store(base + 6, tl.load(base + 6) + end - tl.load(CLOCK + 4))


@contextmanager
def frame_timing(pool):
    f = pool.frame_pipeline
    clock = torch.zeros(5, device='cuda', dtype=torch.int64)
    bins = torch.zeros((6, 7), device='cuda', dtype=torch.int64)
    prepare, apply, launch, score = f.prepare_frame, f.apply_frame, pool.launch, f.model.execute
    def timed_prepare():
        stamp[(1,)](clock, 0)
        return prepare()
    def timed_score(*args, **kwargs):
        stamp[(1,)](clock, 1)
        return score(*args, **kwargs)
    def timed_apply():
        stamp[(1,)](clock, 2)
        result = apply()
        account[(1,)](clock, bins, f.buffers['dispatch'], pool.step_status, f.buffers['summary'])
        return result
    def timed_launch(name, *args, **kwargs):
        if name not in ('packed_apply_selected', 'packed_apply_dynamic'):
            return launch(name, *args, **kwargs)
        stamp[(1,)](clock, 3)
        result = launch(name, *args, **kwargs)
        stamp[(1,)](clock, 4)
        return result
    f.release()
    with ExitStack() as stack:
        stack.enter_context(patch.object(f, 'prepare_frame', timed_prepare))
        stack.enter_context(patch.object(f.model, 'execute', timed_score))
        stack.enter_context(patch.object(f, 'apply_frame', timed_apply))
        stack.enter_context(patch.object(pool, 'launch', timed_launch))
        try:
            yield bins
        finally:
            f.release()
