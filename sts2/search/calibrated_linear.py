"""Replay cuBLASLt plans calibrated on the full GPU before MPS partitioning."""

import collections
import ctypes as c
import json
import os
import torch


class FrozenLinear:
    def __init__(self, r, side, mode="use", activation=0):
        self.mode = mode
        self.native = torch.nn.functional.linear
        self.counts = collections.Counter()
        self.missing_shapes = collections.Counter() if os.getenv("STS2_PROFILE_LINEAR_MISSES") == "1" else None
        self.owners = {}
        self.activation = activation
        self.path = r / f"wide-side{side}-plans-{activation}.json"
        if activation in (1, 2):
            self.native = lambda x, w, b: torch.ops.aten._addmm_activation.default(
                b, x, w.t(), use_gelu=activation == 1
            )
        elif activation == 3:
            self.native = lambda x, w, b: torch.addmm(b, x, w.t())
        self.plans = {} if mode == "learn" else json.loads(self.path.read_text())
        if mode == "use":
            other = 1 - side
            for extra in [
                r / f"wide-side{other}-plans-{activation}.json",
                r / f"block-upper-plans-{activation}.json",
            ]:
                for k, v in json.loads(extra.read_text()).items():
                    if v and (not self.plans.get(k)):
                        self.plans[k] = v
        self.lib = c.CDLL(str(r / "activated_plan_owner.so"))
        self.P = c.c_void_p
        self.I = c.c_int
        self.S = c.c_size_t
        (P, I, S) = (self.P, self.I, self.S)
        self.lib.plan_bytes.restype = S
        self.size = self.lib.plan_bytes()
        self.ws = 32 * 1024**2
        self.lib.get_plans.argtypes = [I, I, I, P, P, c.POINTER(I), S, I]
        self.lib.open_plan.argtypes = [I, I, I, P, P, S, c.POINTER(P), I]
        self.lib.apply_plan.argtypes = [P, P, P, P, P, S, P]
        self.lib.close_plan.argtypes = [P]
        self.lib.close_plan.restype = None

    def make(self, m, n, k, bias, plan):
        if len(plan) != self.size:
            raise ValueError("cuBLASLt algorithm size differs from the calibrated plan")
        obj = self.P()
        rc = self.lib.open_plan(
            m,
            n,
            k,
            bias.data_ptr() if bias is not None else None,
            c.create_string_buffer(plan),
            self.ws,
            c.byref(obj),
            self.activation if self.activation <= 2 else 0,
        )
        return None if rc else obj

    def apply(self, obj, x, w, b, fused):
        shape = (*x.shape[:-1], w.shape[0])
        y = torch.empty(shape, device=x.device, dtype=x.dtype)
        scratch = torch.empty(self.ws, device=x.device, dtype=torch.uint8)
        rc = self.lib.apply_plan(
            obj,
            x.data_ptr(),
            w.data_ptr(),
            y.data_ptr(),
            scratch.data_ptr(),
            scratch.numel(),
            torch.cuda.current_stream().cuda_stream,
        )
        if rc:
            raise RuntimeError(("apply frozen linear", rc, shape))
        if b is not None and (not fused):
            y.add_(b)
        return y

    def learn(self, key, x, w, b, y, m, n, k):
        storage = 1 + sum(
            ((sz - 1) * stride for (sz, stride) in zip(x.shape, x.stride()))
        )
        src = torch.randn(
            storage, generator=torch.Generator().manual_seed(5081 + m + n + k)
        ).to(x.device)
        x2 = src.as_strided(x.shape, x.stride())
        ref = self.native(x2, w, b)
        for fused in (
            [True]
            if self.activation in (1, 2)
            else [True, False]
            if b is not None
            else [False]
        ):
            bias = b if fused else None
            buf = c.create_string_buffer(self.size * 32)
            count = self.I()
            if self.lib.get_plans(
                m,
                n,
                k,
                bias.data_ptr() if bias is not None else None,
                buf,
                c.byref(count),
                self.ws,
                self.activation if self.activation <= 2 else 0,
            ):
                continue
            for i in range(count.value):
                plan = buf.raw[i * self.size : (i + 1) * self.size]
                obj = self.make(m, n, k, bias, plan)
                if obj is None:
                    continue
                try:
                    if torch.equal(
                        self.apply(obj, x.contiguous(), w.contiguous(), b, fused), y
                    ) and torch.equal(
                        self.apply(obj, x2.contiguous(), w.contiguous(), b, fused), ref
                    ):
                        self.plans[key] = [fused, plan.hex()]
                        return
                finally:
                    self.lib.close_plan(obj)
        self.plans[key] = None

    def __call__(self, input, weight, bias=None):
        (x, w, b) = (input, weight, bias)
        if (
            not x.is_cuda
            or x.dtype != torch.float32
            or w.dtype != torch.float32
            or (x.ndim < 2)
            or (w.ndim != 2)
            or (x.shape[-1] != w.shape[1])
            or (b is not None and (not b.is_contiguous() or b.dtype != x.dtype))
        ):
            self.counts[
                "unsupported-"
                + str((x.dtype, w.dtype, x.ndim, w.ndim, x.is_cuda, b is not None))
            ] += 1
            return self.native(x, w, b)
        k = w.shape[1]
        n = w.shape[0]
        m = x.numel() // k
        if (
            m <= 1
            or not n
            or (m * k + n * k + m * n) * 4 > 512 * 1024**2
            or (
                (
                    1
                    + sum(
                        ((z - 1) * stride for (z, stride) in zip(x.shape, x.stride()))
                    )
                )
                * 4
                > 512 * 1024**2
            )
        ):
            self.counts["outside_size"] += 1
            return self.native(x, w, b)
        key = (
            str((tuple(x.shape), tuple(x.stride()), tuple(w.stride())))
            + ","
            + ",".join(
                map(
                    str,
                    (
                        m,
                        n,
                        k,
                        x.ndim,
                        int(b is not None),
                        min(x.data_ptr() & -x.data_ptr(), 256),
                        min(w.data_ptr() & -w.data_ptr(), 256),
                    ),
                )
            )
        )
        if self.mode == "learn":
            y = self.native(x, w, b)
            if key not in self.plans and (not torch.cuda.is_current_stream_capturing()):
                self.learn(key, x, w, b, y, m, n, k)
            return y
        plan = self.plans.get(key)
        if not plan:
            self.counts["missing"] += 1
            if self.missing_shapes is not None:
                self.missing_shapes[key, torch.cuda.is_current_stream_capturing()] += 1
            return self.native(x, w, b)
        (fused, hexplan) = plan
        idx = (key, b.data_ptr() if b is not None and fused else 0)
        if idx not in self.owners:
            self.owners[idx] = self.make(
                m, n, k, b if fused else None, bytes.fromhex(hexplan)
            )
        obj = self.owners[idx]
        if obj is None:
            self.counts["rejected"] += 1
            return self.native(x, w, b)
        self.counts["fixed"] += 1
        return self.apply(obj, x.contiguous(), w.contiguous(), b, fused)

    def missing_plan_rows(self):
        if self.missing_shapes is None:
            return []
        return [
            dict(key=key, graph_capture=capture, listed=key in self.plans, calls=calls)
            for (key, capture), calls in sorted(self.missing_shapes.items())
        ]

    def close(self):
        torch.cuda.synchronize()
        for v in self.owners.values():
            if v is not None:
                self.lib.close_plan(v)
        if self.mode == "learn":
            self.path.write_text(json.dumps(self.plans))
        return dict(
            counts=dict(self.counts),
            known=len(self.plans),
            selected=sum((x is not None for x in self.plans.values())),
        )
