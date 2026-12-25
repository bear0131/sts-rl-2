import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch = None

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "research/joint_prediction"))
try:
    from joint_loss_scale import JointScale
    from prepare_joint_fp16 import generate
    from joint_half_rms import port
finally:
    sys.path.pop(0)


class ScaleTest(unittest.TestCase):
    def test_retry_is_not_an_update(self):
        scale = JointScale(good=1999)
        self.assertFalse(scale.observe(True))
        self.assertEqual(scale.state_dict(), dict(scale=32, good=0, retries=1))
        for _ in range(1999):
            self.assertTrue(scale.observe(False))
        copy = JointScale()
        copy.restore(scale.state_dict())
        self.assertTrue(copy.observe(False))
        self.assertEqual(copy.state_dict(), dict(scale=64, good=0, retries=1))

    def test_bounds_and_bad_state(self):
        scale = JointScale(1024, 1999)
        scale.observe(False)
        self.assertEqual(scale.scale, 1024)
        with self.assertRaises(FloatingPointError):
            JointScale(1/16).observe(True)
        for bad in ({"scale": 64}, dict(scale=3, good=0, retries=0),
                    dict(scale=64, good=2000, retries=0), dict(scale=64, good=0, retries=-1)):
            with self.assertRaises(ValueError):
                scale.restore(bad)
        with self.assertRaises(ValueError):
            port(b"wrong ABI")


@unittest.skipUnless(torch, "PyTorch required")
class ScaledGradientTest(unittest.TestCase):
    def test_two_losses_and_peer_overflow(self):
        layer = torch.nn.Linear(1, 1)
        scale = JointScale()
        for n in (2, 3):
            scale.backward((layer.weight * n + layer.bias).sum())
        self.assertTrue(scale.unscale_and_check(layer, "cpu", 1))
        self.assertEqual(layer.weight.grad.item(), 5.0)
        self.assertEqual(layer.bias.grad.item(), 2.0)
        layer.zero_grad(set_to_none=True)
        scale.backward(layer.weight.sum())
        with patch("torch.distributed.all_reduce", side_effect=lambda flag, op: flag.fill_(1)):
            self.assertFalse(scale.unscale_and_check(layer, "cpu", 4))
        self.assertEqual(scale.state_dict(), dict(scale=32, good=0, retries=1))
        self.assertIsNone(layer.bias.grad)

    def test_finite_before_inverse_scale(self):
        layer = torch.nn.Linear(1, 1)
        scale = JointScale(scale=0.5)
        layer.weight.grad = torch.full_like(layer.weight, torch.finfo(torch.float32).max)
        self.assertFalse(scale.unscale_and_check(layer, "cpu", 1))
        self.assertEqual(scale.scale, 0.25)
        with self.assertRaises(RuntimeError):
            scale.backward(layer.weight.sum().half())

    def test_only_pinned_migration_may_reset_scale(self):
        scale = JointScale()
        with self.assertRaises(ValueError):
            scale.resume({"round": 11044}, 1)
        ck = {"round": 11044, "joint_fp16_scale": JointScale(128, 35, 3).state_dict()}
        with patch("builtins.print"):
            scale.resume(ck, 1)
        self.assertEqual(scale.state_dict(), ck["joint_fp16_scale"])
        with patch("torch.distributed.all_gather_object",
                   side_effect=lambda out, state: out.__setitem__(0, state)):
            with self.assertRaisesRegex(ValueError, "Ranks disagree"):
                scale.resume(ck, 4)


@unittest.skipUnless(os.environ.get("JOINT_RELEASE"), "needs original joint release")
class ReleaseTest(unittest.TestCase):
    def test_precision_boundaries_and_order(self):
        root = Path(os.environ["JOINT_RELEASE"]) / "sts2/v2"
        scripts = {p.name: generate(p.name, p.read_bytes().decode())
                   for p in root.glob("*.py") if b"bfloat16" in p.read_bytes()}
        self.assertEqual(len(scripts), 29)
        self.assertFalse(any("bfloat16" in s for s in scripts.values()))
        self.assertFalse(any("in (torch.float16)" in s for s in scripts.values()))
        numeric = scripts["pred91_addon.py"]
        self.assertIn("_m.use_bf16_gemm = False", numeric)
        self.assertIn("return merged\n", numeric)
        self.assertIn("_use_fp32_res = not joint_mode", numeric)
        self.assertIn("warp384_half.so", scripts["rms_native.py"])
        self.assertIn("tl.float16", scripts["gate_mm.py"])
        s = scripts["wmt_stage2.py"]
        self.assertIn("_p91_head_fn(_all_pre.float())", s)
        self.assertEqual(s.count("_joint_scale.backward("), 6)
        self.assertEqual(s.count('"joint_fp16_scale": _joint_scale.state_dict()'), 3)
        self.assertIn("_joint_scale.resume(ck, world_size)", s)
        body = s[s.index("_before = m_gpu.copy()"):]
        keys = ["opt_adam.zero_grad", "_joint_scale.backward(total_c_loss)",
                "_sync_modules_grads(", "_joint_scale.unscale_and_check",
                "m_gpu = _before.copy()", "_partition_grad_l2(", "opt_muon.step(",
                "teacher_ema.update(teacher)", "n_steps += 1"]
        pos = [body.index(k) for k in keys]
        self.assertEqual(pos, sorted(pos))
        self.assertNotRegex(body[:pos[4]], r"m_gpu\[.+\] \+=")


if __name__ == "__main__":
    unittest.main()
