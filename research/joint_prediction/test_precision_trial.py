import ast
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import prepare_precision_trial as trial

try:
    import torch
    import fp32_guard as guard
except ImportError:
    torch = None


@unittest.skipUnless(torch, "PyTorch required")
class PrecisionGuardTests(unittest.TestCase):
    def test_fail_on_input_output_and_disabled_path(self):
        high = torch.tensor([2.5, 2.75])
        low = high.bfloat16()
        enter = torch.amp.autocast.__enter__
        with guard.no_autocast(), guard.Audit() as probe:
            self.assertTrue(torch.equal(high + high, high * 2))
            with self.assertRaisesRegex(RuntimeError, "bfloat16"):
                low.float()
            with self.assertRaisesRegex(RuntimeError, "float16"):
                high.half().float()
            with self.assertRaisesRegex(RuntimeError, "autocast"):
                with torch.autocast("cpu"):
                    high + high
            with torch.autocast("cpu", enabled=False):
                self.assertTrue(torch.equal(high, high.clone()))
        self.assertIs(enter, torch.amp.autocast.__enter__)
        self.assertTrue(probe.counts)
        with self.assertRaises(RuntimeError):
            guard.check(dict(buf=[high, low]), "history")

    def test_setup_guards_and_buffers(self):
        with patch.dict(os.environ, {"STS2_MUON_TF32": "1"}):
            with self.assertRaises(ValueError):
                guard.setup()
        layer = torch.nn.Linear(10, 2)
        with patch.object(guard, "check_math"):
            self.assertEqual(guard.verify_modules(layer), 22)
            layer.use_bf16_gemm = True
            with self.assertRaisesRegex(RuntimeError, "GEMM"):
                guard.verify_modules(layer)
            layer.use_bf16_gemm = False
            layer.register_buffer("mistake", torch.zeros(5, dtype=torch.float16))
            with self.assertRaisesRegex(RuntimeError, "mistake"):
                guard.verify_modules(layer)


@unittest.skipUnless(os.getenv("JOINT_RELEASE"), "External learner source")
class ReleaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        src = Path(os.environ["JOINT_RELEASE"])
        cls.code = {key: (src / key).read_bytes().decode() for key in trial.PIN}
        cls.trainer = (src / trial.TRAINER).read_bytes().decode()

    def test_paths(self):
        self.assertEqual(trial.generate("reference", self.code, self.trainer), {})
        numeric = trial.generate("numeric", self.code, self.trainer)
        self.assertEqual(set(numeric), {trial.NUMERIC})
        self.assertNotIn("self.fc13(feats.to(torch.bfloat16))", numeric[trial.NUMERIC])
        self.assertIn("return merged.to(torch.bfloat16)", numeric[trial.NUMERIC])
        self.assertIn("use_bf16_gemm = bool(joint_mode)", numeric[trial.NUMERIC])
        strict = trial.generate("strict", self.code, self.trainer)
        self.assertIn("use_bf16 = False", strict[trial.TRAINER])
        self.assertIn("_fp32_guard.no_autocast(), _fp32_guard.Audit()", strict[trial.TRAINER])
        self.assertIn("use_bf16_gemm = False", strict[trial.NUMERIC])
        self.assertNotIn("use_bf16_gemm = bool(joint_mode)", strict[trial.NUMERIC])
        self.assertNotIn("tl.bfloat16", strict[trial.ATTN])
        self.assertNotIn('"tf32"', strict[trial.ATTN])
        self.assertNotIn("np.float16", strict[trial.ROLLOUT] + strict[trial.PPO])
        self.assertIn("muon_tf32 = False", strict[trial.PPO])
        dots = [node for node in ast.walk(ast.parse(strict[trial.ATTN])) if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute) and node.func.attr == "dot"]
        self.assertGreaterEqual(len(dots), 18)
        for node in dots:
            self.assertTrue(any(kw.arg == "input_precision" and isinstance(kw.value, ast.Name)
                                and kw.value.id == "DOT_PREC" for kw in node.keywords))

    def test_reject_drift(self):
        with self.assertRaises(ValueError):
            trial.generate("strict", dict(self.code, **{trial.ATTN: self.code[trial.ATTN] + "\n"}), self.trainer)
        with self.assertRaises(ValueError):
            trial.generate("strict", self.code, self.trainer.replace("for r in range", "for other in range"))
        with self.assertRaises(ValueError):
            trial.generate("wrong", self.code, self.trainer)


if __name__ == "__main__":
    unittest.main()
