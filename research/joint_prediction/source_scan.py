"""Single-step task removal with original optimizer state and the same data."""
from __future__ import annotations
import torch
from .step_scan import StepScan, capture_rng, restore_rng, flat


class SourceScan(StepScan):
    """Before each measured update, evaluate alternative current gradients.

    Keep the accumulated moments. Excluded terms contribute zero gradients
    (rather than None); history and weight decay therefore remain active.
    Every alternative and a full-gradient replay start from the very same
    parameters and moment tensors. Only the reference joint update persists.
    """
    def groups_for(self, splits):
        if self.baseline:
            self.virtual = False
            yield from super().groups_for(splits)
            return
        if len(splits)!=8:
            raise ValueError("8 groups expected")
        import hashlib, numpy as np
        h=hashlib.sha256()
        for j in range(3):
            for sp in splits:
                h.update(np.asarray([len(sp[j]), *sp[j]], dtype="<i8").tobytes())
        if self.hashes[self.ep] != h.hexdigest():
            raise RuntimeError("Data split mismatch")
        self.emit(dict(kind="split", scale=self.scale, epoch=self.ep, rank0_hash=h.hexdigest(),groups=len(splits)))
        for self.i in range(len(splits)):
            self.old = flat(self.ps)
            self.old_views = self.old.split(self.sizes)
            self.start_rng = capture_rng(self.rng)
            do = not self.ep and self.i < 7
            if do:
                self.gradcache = {}
                self.present = {}
                states = self.states()
                copies = [x.detach().clone() for x in states]
                variants = ["momentum", "rl", "prediction", "no_policy", "no_value", "full_repeat"]
                if self.scale == 1:
                    variants[3:3] = ["no_ex", "no_cf"]
                self.reset_visit(self.i+1, "next", "unchanged")
                yield self.j, splits[self.j]
                for variant in variants:
                    self.reset_visit(self.i, "virtual", variant)
                    yield self.j, splits[self.j]
                    self.reset_visit(self.i+1, "next", variant)
                    yield self.j, splits[self.j]
                    self.assign(self.old)
                    if list(map(id, self.states())) != list(map(id, states)):
                        raise RuntimeError("State keys or tensor identities changed")
                    with torch.no_grad():
                        torch._foreach_copy_(states, copies)
                    if not torch.equal(flat(self.ps),self.old):
                        raise RuntimeError("Model restore failed")
                    if any(not torch.equal(x,y) for x,y in zip(states,copies)):
                        raise RuntimeError("Optimizer restore failed")
            self.reset_visit(self.i,"real","all")
            yield self.j,splits[self.j]
            if do:
                post = [x.clone() for x in states]
                self.reset_visit(self.i+1,"next","all")
                yield self.j,splits[self.j]
                if any(not torch.equal(a,b) for a,b in zip(post,self.states())):
                    raise RuntimeError("Evaluation mutated optimizer")
                if not torch.equal(flat(self.ps), self.after):
                    raise RuntimeError("Read-only pass mutated weights")
            self.prev=self.delta
            restore_rng(self.rng,self.end_rng)

    def states(self):
        all_states = [x for o in self.opts for group in o.param_groups
                      for p in group["params"] for x in o.state[p].values()]
        if not all(torch.is_tensor(x) for x in all_states):
            raise RuntimeError("Unsupported optimizer state")
        return all_states

    def reset_visit(self,j,mode,mask):
        self.mode, self.mask, self.j = mode, mask, j
        self.real = mode=="real"
        self.virtual = mode=="virtual"
        self.regrad=False
        self.alpha=float(mode=="next" and mask!="unchanged")
        restore_rng(self.rng,self.start_rng)
        self.values=torch.zeros(5,device=self.device,dtype=torch.float64)
        self.diag=torch.zeros((2,7,4),device=self.device,dtype=torch.float64)

    def denoms(self,g,n,*values):
        return values

    def loss(self,total,policy=None,value=None,executed=None,cf=None):
        if not self.virtual or self.mask=="full_repeat":
            return super().loss(total,policy,value,executed,cf)
        # Preserve the set of parameters with non-None gradients.
        ids = {"momentum":(), "rl":(0,1), "prediction":(2,3),
               "no_policy":(1,2,3), "no_value":(0,2,3),
               "no_ex":(0,1,3), "no_cf":(0,1,2)}[self.mask]
        chosen=total*0.
        for k,x in enumerate((policy,value,executed,cf,total)):
            if x is not None:
                self.values[k] += x.detach().double()
                if k in ids:
                    chosen=chosen+x
        if chosen.requires_grad:
            chosen.backward()

    @torch.no_grad()
    def finish(self,grad_norm=None):
        self.aux={}
        if self.virtual:
            self.gradcache[self.mask]=self.native_grad
            self.present[self.mask]=[p.grad is not None for p in self.ps]
            d=flat(self.ps)-self.old
            self.aux={"grad_norm":float(grad_norm),"update_l2":float(torch.linalg.vector_norm(d))}
            if self.mask=="full_repeat":
                self.virtual_delta=d
        if self.real and not self.baseline and self.ep==0 and self.i<7:
            actual=flat(self.ps)-self.old
            self.aux={"numerical_delta_error":float(torch.linalg.vector_norm(actual-self.virtual_delta)/
                                                   torch.linalg.vector_norm(actual).clamp_min(1e-9))}
            grad=self.gradcache
            if not all(x==[p.grad is not None for p in self.ps] for x in self.present.values()):
                raise RuntimeError("Gradient presence changed")
            if torch.count_nonzero(grad["momentum"]).item():
                raise RuntimeError("Nonzero fresh gradient in history-only update")
            def check(x):
                den=torch.linalg.vector_norm(self.native_grad).clamp_min(1e-9)
                return float(torch.linalg.vector_norm(x)/den)
            errs=[check(grad["full_repeat"]-self.native_grad),
                  check(grad["rl"]+grad["prediction"]-self.native_grad),
                  check(grad["no_policy"]+grad["no_value"]-grad["prediction"]-self.native_grad)]
            if "no_cf" in grad:
                errs.append(check(grad["no_ex"]+grad["no_cf"]-grad["rl"]-self.native_grad))
            self.aux["grad_identities_relative_error"]=errs
            if max(errs) > .05:
                raise RuntimeError(f"Task gradient reconstruction failed {errs}")
            self.gradcache.clear()
        super().finish(grad_norm)

    def emit(self,rec):
        if rec.get("kind") in ("real","virtual"):
            rec.update(self.aux)
        super().emit(rec)
