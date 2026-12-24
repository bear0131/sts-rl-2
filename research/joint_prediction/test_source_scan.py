import importlib
import os
from pathlib import Path
import sys
import unittest
import numpy as np
import json
from tempfile import TemporaryDirectory

try:
    import torch
except ImportError:
    torch = None


class TestTaskRemoval(unittest.TestCase):
    @unittest.skipUnless(os.getenv("JOINT_RELEASE"),"External learner")
    def test_patch(self):
        import prepare_source_scan as p
        raw=(Path(os.environ["JOINT_RELEASE"])/p.TRAINER).read_bytes().decode()
        c=p.patch(raw)
        self.assertEqual(c.count("if not _scan.virtual:"),1)
        self.assertLess(c.index("if not _scan.virtual:"),c.index("_scan.before_clip()"))

    @unittest.skipUnless(torch,"PyTorch required")
    def test_each_loss_mask_gradient(self):
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
        try:
            Scan=importlib.import_module("joint_prediction.source_scan").SourceScan
        finally:
            sys.path.pop(0)
        scan=Scan.__new__(Scan)
        scan.virtual=True
        scan.regrad=False
        for name,want in {"momentum":[0,0,0,0],"rl":[1,1,0,0],"prediction":[0,0,1,1],
                          "no_policy":[0,1,1,1],"no_value":[1,0,1,1],
                          "no_ex":[1,1,0,1],"no_cf":[1,1,1,0],"full_repeat":[1,1,1,1]}.items():
            scan.mask=name
            scan.values=torch.zeros(5,dtype=torch.float64)
            terms=[torch.tensor(float(i),requires_grad=True) for i in range(4)]
            scan.loss(sum(terms),*terms)
            self.assertTrue(all(t.grad is not None for t in terms))
            self.assertEqual([t.grad.item() for t in terms],want)
        p=torch.tensor(3.,requires_grad=True)
        scan.mask="prediction"
        scan.loss(p,policy=p)
        self.assertEqual(p.grad.item(),0.)

    @unittest.skipUnless(torch,"PyTorch required")
    def test_only_reference_persists(self):
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
        try:
            Scan = importlib.import_module("joint_prediction.source_scan").SourceScan
        finally:
            sys.path.pop(0)
        torch.manual_seed(2026)
        model=torch.nn.Module()
        model.blocks=torch.nn.Linear(2,2)
        model.pred91_head=torch.nn.Linear(2,1)
        model.pred91_head.res_fc13=torch.nn.Linear(2,2)
        w=model.blocks.weight
        fc=model.pred91_head.res_fc13.weight
        a=torch.optim.AdamW([x for x in model.parameters() if x is not w and x is not fc],lr=.003)
        b=torch.optim.SGD([w,fc],lr=.005,momentum=.92)
        opt=(a,b)
        def terms(g):
            z=model.blocks(torch.tensor([.2,g/8.]))
            y=model.pred91_head(model.pred91_head.res_fc13(z))
            return z.sum()*.1,z.square().sum(),(y-.2).square().sum(),y.sum()*.3
        sum(terms(0)).backward()
        for o in opt:o.step()
        rng=np.random.default_rng(1)
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/"scan.jsonl"
            s=Scan(model,a,b,rng,p,{})
            for ep in s.epochs(2):
                splits=[([int(i)],[],[]) for i in rng.permutation(8)]
                for _,(u,_,_) in s.groups_for(splits):
                    for o in opt:o.zero_grad(set_to_none=True)
                    t=terms(u[0])
                    s.loss(sum(t),*t)
                    if not s.real and not s.virtual:
                        s.finish()
                        continue
                    s.before_clip()
                    for o in opt:o.step()
                    s.finish(0.)
            rec=[json.loads(v) for v in p.read_text().splitlines()]
            self.assertEqual(sum(v["kind"]=="real" for v in rec),48)
            self.assertEqual(sum(v["kind"]=="virtual" for v in rec),7*(8+6+6))
            self.assertEqual(max(v.get("numerical_delta_error",0) for v in rec),0.)
            self.assertEqual(int(next(iter(a.state.values()))["step"]),17)
            self.assertTrue(all(v["j"]==v["i"]+1 for v in rec if v["kind"]=="next"))
            from analyze_source_scan import summarize
            report=summarize(rec,1.)
            self.assertLess(report["max_gradient_error"],.001)
            self.assertEqual(report["masks"]["all"]["mean_loss_change"],
                             report["masks"]["full_repeat"]["mean_loss_change"])
            with self.assertRaises(ValueError):
                summarize([r for r in rec if r.get("mask")!="no_policy"],1.)
