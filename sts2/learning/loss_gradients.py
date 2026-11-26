"""Read actor and critic gradients on one real teacher update without modifying .grad."""

import math

import torch


class LossGradients:
    def __init__(self, teacher):
        self.names, self.parameters = zip(*((n, p) for n, p in teacher.named_parameters() if p.requires_grad))
        self.sizes = [p.numel() for p in self.parameters]
        self.total = torch.zeros(2, sum(self.sizes), device=self.parameters[0].device)

    def accumulate(self, policy, weighted_value):
        for objective, flat in zip((policy, weighted_value), self.total):
            if not objective.requires_grad:  # A forced anchor has constant policy logits.
                continue
            gradients = torch.autograd.grad(objective, self.parameters, allow_unused=True, retain_graph=True)
            for target, grad in zip(flat.split(self.sizes), gradients):
                if grad is not None:
                    target.add_(grad.detach().reshape(-1))

    @torch.no_grad()
    def after_adam(self, adam, exchange, clip_factor):
        # Read the actual second moment after the step. Attribution is linear with
        # this denominator and the observed joint clipping factor held fixed.
        gradients = self.total
        if exchange is not None:
            mean, _ = exchange.ring.average(gradients.flatten().cpu().contiguous())
            gradients = mean.reshape_as(gradients).to(gradients.device)
        group, = adam.param_groups
        beta1, beta2 = group["betas"]
        totals = {}
        for name, p, (policy, value) in zip(self.names, self.parameters, gradients.split(self.sizes, dim=1)):
            state = adam.state.get(p)
            if not state or p.grad is None:
                continue
            step = int(state["step"])
            scale = state["exp_avg_sq"].reshape(-1).sqrt().div_(math.sqrt(1 - beta2**step))
            scale.add_(group["eps"]).reciprocal_().mul_(-group["lr"] / (1 - beta1**step))
            actual = state["exp_avg"].reshape(-1) * scale
            scale.mul_((1 - beta1) * clip_factor)
            dp, dv = policy * scale, value * scale
            sums = torch.stack((policy @ policy, value @ value, policy @ value,
                                dp @ dp, dv @ dv, dp @ dv, actual @ actual,
                                dp @ actual, dv @ actual)).double()
            module = name.partition(".")[0]
            module = module if module in ("layers", "policy_head", "value_head") else "inputs"
            for key in (module, "teacher"):
                if key not in totals:
                    totals[key] = sums.clone()
                else:
                    totals[key].add_(sums)
        result = {}
        for key, sums in totals.items():
            pp, vv, pv, aa, bb, ab, step_sq, a_step, b_step = sums.tolist()
            result[key] = dict(policy_l2=math.sqrt(pp), value_l2=math.sqrt(vv),
                               cosine=pv / math.sqrt(pp * vv) if pp and vv else None,
                               policy_step_l2=math.sqrt(aa), value_step_l2=math.sqrt(bb),
                               step_cosine=ab / math.sqrt(aa * bb) if aa and bb else None,
                               adam_step_l2=math.sqrt(step_sq),
                               policy_step_projection=a_step / step_sq if step_sq else None,
                               value_step_projection=b_step / step_sq if step_sq else None)
        return result
