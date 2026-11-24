"""FP32 Newton–Schulz with the native Muon checkpoint and momentum format."""

import torch
from torch.optim._muon import _adjust_lr

from sts2.search.precision import full_precision


class Float32Muon(torch.optim.Muon):
    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for param in group["params"]:
                grad = param.grad
                if grad is None:
                    continue
                if grad.dtype != torch.float32 or grad.ndim != 2 or grad.is_sparse:
                    raise ValueError("FP32 Muon requires dense float32 matrix gradients")
                state = self.state[param]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(grad)
                buf = state["momentum_buffer"]
                beta = group["momentum"]
                buf.lerp_(grad, 1 - beta)
                direction = grad.lerp(buf, beta) if group["nesterov"] else buf
                with full_precision(grad.device):
                    # Use a new tensor for normalization so even plain momentum is preserved.
                    x = direction.T if param.size(0) > param.size(1) else direction
                    x = x / x.norm().clamp_min(group["eps"])
                    a, b, c = group["ns_coefficients"]
                    for _ in range(group["ns_steps"]):
                        gram = x @ x.T
                        polynomial = torch.addmm(gram, gram, gram, beta=b, alpha=c)
                        x = torch.addmm(x, polynomial, x, beta=a)
                    update = x.T if param.size(0) > param.size(1) else x
                lr = group["lr"]
                param.mul_(1 - lr * group["weight_decay"])
                param.add_(update, alpha=-_adjust_lr(lr, group["adjust_lr_fn"], param.shape))
        return loss
