"""Disposable scan regression. Also set JOINT_RELEASE to validate the real source."""
import ast
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import prepare_step_scan as build

try:
    import torch
    from step_scan import StepScan, visits, part, pick, TERMS, GRID
except ImportError:
    torch = None


class TestBuild(unittest.TestCase):
    def test_reject(self):
        with self.assertRaises(ValueError):
            build.patch("#wrong")

    @unittest.skipUnless(os.getenv("JOINT_RELEASE"), "External learner")
    def test_patch(self):
        src = (Path(os.environ["JOINT_RELEASE"])/build.TRAINER).read_bytes().decode()
        patched = build.patch(src)
        ast.parse(patched)
        self.assertEqual(patched.count("_scan.finish(gn_tot)"), 1)
        self.assertIn("if not _scan.real:\n                m_gpu = _scan_metrics\n                _scan.finish()\n                continue", patched)
        self.assertLess(patched.index("finished without training checkpoint"), patched.index("rolling.save(r,"))
        self.assertEqual(patched.count("_scan.loss("), 3)


@unittest.skipUnless(torch, "PyTorch required for live group test")
class TestProbe(unittest.TestCase):
    def test_visits(self):
        for scale in [1, .5, .25]:
            for ep in (0, 1):
                for i in range(8):
                    exam = list(visits(scale, ep, i, 8))
                    self.assertEqual(exam[0], (i, "real", 0, "all"))
                    self.assertEqual(sum(m=="real" for _,m,_,_ in exam), 1)
                    self.assertEqual(any(m=="next" for _,m,_,_ in exam), ep==0 and i<7)
                    self.assertTrue(all(j==i+1 for j,m,_,_ in exam if m=="next"))
                    if scale == 1:
                        self.assertEqual(set(GRID), {a for j,m,a,k in exam if m=="same" and k=="all"})

    def test_masks(self):
        self.assertEqual(part("pred91_head.res_fc13.weight", True), "fc13")
        for k in ["fc13", "out", "block_muon", "other"]:
            self.assertNotEqual(pick(k, "head"), pick(k, "rest"))
            self.assertTrue(pick(k, "all"))

    def test_replay(self):
        torch.manual_seed(422)
        class Net(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.blocks = torch.nn.Linear(2,2)
                self.pred91_head = torch.nn.Linear(2,1)
                self.pred91_head.res_fc13 = torch.nn.Linear(2,2)
        model = Net()
        mu_params = [model.blocks.weight, model.pred91_head.res_fc13.weight]
        adam_params = [p for p in model.parameters() if not any(p is q for q in mu_params)]
        a = torch.optim.AdamW(adam_params, lr=2e-3)
        b = torch.optim.SGD(mu_params, lr=1e-2, momentum=.95)
        def terms(j):
            v = model.blocks(torch.tensor([1.,float(j)]))
            u = model.pred91_head(model.pred91_head.res_fc13(v)).sum()
            return (v.sum()*.01, v.square().sum(), (u-.8)**2, (u+.2)**2)
        def zero():
            a.zero_grad(set_to_none=True)
            b.zero_grad(set_to_none=True)
        zero()
        sum(terms(0)).backward()
        a.step()
        b.step()
        rng = np.random.default_rng(575)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"scan.jsonl"
            s = StepScan(model, a, b, rng, path, {})
            for ep in s.epochs(2):
                splits = [([int(i)], [], []) for i in rng.permutation(2)]
                for j, (u, _, _) in s.groups_for(splits):
                    zero()
                    t = terms(u[0])
                    s.loss(sum(t), *t)
                    if not s.real:
                        s.finish()
                        continue
                    s.before_clip()
                    a.step()
                    b.step()
                    s.finish(1.)
            rows = [json.loads(x) for x in path.read_text().splitlines()]
            self.assertEqual(rows[-1]["kind"], "done")
            first = [r for r in rows if r["kind"]=="real" and r["epoch"]==r["i"]==0]
            self.assertEqual(len(first), 3)
            self.assertEqual(first[0]["loss"], first[-1]["loss"])
            for r in first:
                ref = sum(g[0] for g in first[0]["geometry"].values())**.5
                d = sum(g[0] for g in r["geometry"].values())**.5
                self.assertAlmostEqual(d/ref, r["scale"], places=4)
            self.assertTrue(all(r.get("relative_reconstruction_error",0) < 1e-5 for r in rows))
            for r in rows:
                if r["kind"] == "real":
                    replay = [z for z in rows if z["kind"]=="same" and z["alpha"]==0 and z["mask"]=="all"
                              and z["scale"]==r["scale"] and z["i"]==r["i"] and z["epoch"]==r["epoch"]]
                    self.assertEqual(replay[0]["loss"], r["loss"])
            self.assertEqual(int(next(iter(a.state.values()))["step"]), 5)

if __name__ == "__main__":
    unittest.main()
