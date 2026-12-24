"""Audit a noncompiled FP32 diagnostic run. Does not change model tensors.

The ATen check covers PyTorch operations on the current thread. It cannot
inspect arithmetic inside native kernels. The companion release preparation
pins the varlen Triton source and disables packed low-precision kernels.
"""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
import os

import torch
from torch.utils._python_dispatch import TorchDispatchMode


def check_math():
    if (torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32
            or torch.get_float32_matmul_precision() != "highest"):
        raise RuntimeError("TF32 or reduced precision matmul enabled")
    if torch.is_autocast_enabled("cuda") or torch.is_autocast_enabled("cpu"):
        raise RuntimeError("Autocast enabled in strict FP32")


def setup():
    """Call at process entry, after setting overrides before CUDA initialization."""
    required = {"NVIDIA_TF32_OVERRIDE": "0", "TRITON_F32_DEFAULT": "ieee", "STS2_MUON_TF32": "0"}
    if not all(os.environ.get(k) == v for k, v in required.items()):
        raise ValueError("Set NVIDIA_TF32_OVERRIDE=0 TRITON_F32_DEFAULT=ieee STS2_MUON_TF32=0 before launch")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    check_math()


def check(value, where):
    """Fail even if low-precision storage is immediately converted back to float."""
    if isinstance(value, torch.Tensor):
        dt = value.dtype
        if dt.is_floating_point and dt not in (torch.float32, torch.float64):
            raise RuntimeError(f"{where}: observed {dt} tensor with shape {tuple(value.shape)}")
        if dt.is_complex:
            raise RuntimeError(f"{where}: unexpected complex tensor {dt}")
    elif isinstance(value, (tuple, list)):
        for item in value:
            check(item, where)
    elif isinstance(value, dict):
        for item in value.values():
            check(item, where)


def verify_modules(*models):
    check_math()
    count = 0
    for model in models:
        if model is None:
            continue
        for name, sub in model.named_modules():
            if getattr(sub, "use_bf16_gemm", False):
                raise RuntimeError(f"BF16 GEMM enabled in {name}")
        for name, param in model.named_parameters():
            check(param, name)
            check(param.grad, name)
            count += param.numel()
        for name, buf in model.named_buffers():
            check(buf, name)
    return count


def verify_training_state(models, optimizers):
    """Check master weights, gradients and optimizer tensors at timing boundaries.

    Double-precision scalar statistics are permissible outside trainable state.
    """
    def state(item):
        if isinstance(item, torch.Tensor):
            if item.is_complex() or (item.is_floating_point() and item.dtype != torch.float32):
                raise RuntimeError(f"Expected FP32 training state, got {item.dtype}")
        elif isinstance(item, (tuple, list, dict)):
            for entry in item.values() if isinstance(item, dict) else item:
                state(entry)

    verify_modules(*models)
    for model in models:
        if model is not None:
            for param in model.parameters():
                state(param)
                state(param.grad)
    for optimizer in optimizers:
        if optimizer is not None:
            state(optimizer.state)


@contextmanager
def no_autocast():
    """Guard the context entry since dispatch can temporarily mask autocast."""
    context = torch.amp.autocast
    enter = context.__enter__

    def checked_enter(self):
        if self._enabled:
            raise RuntimeError(f"unexpected autocast for {self.device}")
        return enter(self)

    context.__enter__ = checked_enter
    try:
        yield
    finally:
        context.__enter__ = enter


class Audit(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.counts = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if torch.is_autocast_enabled("cuda") or torch.is_autocast_enabled("cpu"):
            raise RuntimeError(f"unexpected autocast at {func}")
        check(args, func)
        if kwargs:
            check(kwargs, func)
        result = func(*args, **(kwargs or {}))
        check(result, func)
        self.counts[func] += 1
        return result

    def report(self):
        check_math()
        return {str(k): v for k, v in self.counts.items()}


class ModelCoverage:
    """Trace each observed L0, trunk and prediction/decision head boundary."""

    def __init__(self, model):
        self.counts = Counter()
        self.handles = []
        names = [name for name, mod in model.named_modules() if type(mod).__name__ == "MultiScaleFourierResProj"]
        if len(names) != 11 or len(model.blocks) != 8:
            raise ValueError("Expected 11 numeric projections and 8 transformer layers")
        selected = set(names)
        selected.update(name + "." + field for name in names
                        for field in ("fc13", "fc2", "lin_path", "fourier_fc1", "fourier_fc2"))
        selected.update(f"blocks.{i}.{key}" for i in range(8) for key in ("qkv", "proj", "w13", "w2"))
        # HLGaussHead.forward_logits is invoked directly. A hook on the
        # parent module never runs, so cover the two called layers instead.
        selected.update(("pred91_head", "value_head.fc1", "value_head.fc2",
                         "combat_prior_head", "upper_policy_head"))
        for name in sorted(selected):
            module = model.get_submodule(name)
            self.handles.append(module.register_forward_hook(self.hook(name)))

    def hook(self, name):
        def observe(_, args, output):
            check(args, name)
            check(output, name)
            mode = "grad" if torch.is_grad_enabled() else "inference"
            if isinstance(output, torch.Tensor):
                if output.is_floating_point() and output.dtype != torch.float32:
                    raise RuntimeError(f"{name}: expected FP32 activations, got {output.dtype}")
                if output.requires_grad:
                    output.register_hook(backward)
            self.counts[mode + "/" + name] += 1

        def backward(gradient):
            if gradient.dtype != torch.float32:
                raise RuntimeError(f"{name}: expected FP32 gradients")
            self.counts["backward/" + name] += 1

        return observe
