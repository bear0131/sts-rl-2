"""Synchronous FP16 scaling for the shared-critic joint learner.

Gradients are already reduced in FP32. Check them together for both optimizer
partitions. An overflow retries the same macro before either optimizer or EMA.
"""
from dataclasses import asdict, dataclass


@dataclass
class JointScale:
    scale: float = 64.0
    good: int = 0
    retries: int = 0

    def state_dict(self):
        return asdict(self)

    def restore(self, state):
        new = JointScale(**state)
        if (new.state_dict() != state or new.scale not in {2.0 ** i for i in range(-4, 11)}
                or type(new.good) is not int or not 0 <= new.good < 2000
                or type(new.retries) is not int or new.retries < 0):
            raise ValueError("Invalid saved FP16 scaling state")
        self.scale, self.good, self.retries = new.scale, new.good, new.retries

    def observe(self, overflow):
        if overflow:
            if self.scale <= 1 / 16:
                raise FloatingPointError("Nonfinite joint gradients at minimum scale")
            self.scale /= 2
            self.good = 0
            self.retries += 1
            return False
        self.good += 1
        if self.good == 2000:
            self.scale = min(1024.0, self.scale * 2)
            self.good = 0
        return True

    def backward(self, loss):
        import torch
        if loss.dtype != torch.float32 or loss.numel() != 1:
            raise RuntimeError("Expected scalar FP32 joint loss")
        (loss * self.scale).backward()

    def resume(self, checkpoint, world_size):
        import torch.distributed as dist
        saved = checkpoint.get("joint_fp16_scale")
        if world_size > 1:
            states = [None] * world_size
            dist.all_gather_object(states, saved)
            if not all(s == saved for s in states):
                raise ValueError("Ranks disagree on FP16 scale")
        if saved is None:
            if checkpoint["round"] != 11043:
                raise ValueError("Only the original R11043 migration may lack scale data")
        else:
            self.restore(saved)
        print(f"[joint-fp16] resumed R{checkpoint['round']} scale={self.scale} "
              f"good={self.good} retries={self.retries}", flush=True)

    def unscale_and_check(self, model, device, world_size):
        import torch
        import torch.distributed as dist
        grads = [p.grad.detach() for p in model.parameters() if p.grad is not None]
        if not grads or any(g.dtype != torch.float32 for g in grads):
            raise RuntimeError("Expected FP32 master gradients")
        found = torch.zeros((), device=device, dtype=torch.float32)
        inv = torch.full((), 1.0 / self.scale, device=device, dtype=torch.float32)
        torch._amp_foreach_non_finite_check_and_unscale_(grads, found, inv)
        # AMP checks the input. Below unit scale the multiply may overflow too.
        if self.scale < 1:
            torch._amp_foreach_non_finite_check_and_unscale_(grads, found, torch.ones_like(inv))
        if world_size > 1:
            dist.all_reduce(found, op=dist.ReduceOp.MAX)
        accepted = self.observe(bool(found.item()))
        if not accepted:
            print(f"[joint-fp16] retrying same macro at scale={self.scale}", flush=True)
        return accepted
