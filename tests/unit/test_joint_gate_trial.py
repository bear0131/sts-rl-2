"""Reproduce the exact sources measured on all four cards, without a GPU."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "research" / "joint_prediction"))
import prepare_gate_trial as gate


class GateTrial(unittest.TestCase):
    def test_refuse_unpinned_or_in_place_build(self):
        with self.assertRaises(ValueError):
            gate.specialize("wrong source", fp32=True)
        with tempfile.TemporaryDirectory() as root:
            base = Path(root)
            for dst in (base, base / "inside"):
                with self.assertRaises(ValueError):
                    gate.build(base, dst)

    @unittest.skipUnless(os.getenv("JOINT_RELEASE"), "Requires the deployed gate source")
    def test_measured_artifacts(self):
        src = Path(os.environ["JOINT_RELEASE"])
        expected = {
            "gate_b16.py": "8574ef7b0cf7231c09c91f724199729ef6eb43c0fc4b9ab7ad7b8c67680494c8",
            "gate_f32.py": "4be011b02915ba6394072f74908a00c49d5550bbf35fba5980c62879719fe25a",
            "gate_f32s.py": "ee390f72c90ab98779187577ce86c5ddcac4b05da9ec139ed2630027b7010f7a",
        }
        with tempfile.TemporaryDirectory() as root:
            dst = Path(root) / "gate"
            gate.build(src, dst)
            self.assertEqual({f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                              for f in dst.iterdir()}, expected)
            with self.assertRaises(ValueError):
                gate.build(src, dst)
            for name in ("gate_f32.py", "gate_f32s.py"):
                code = (dst / name).read_text(encoding="utf8")
                self.assertEqual(code.count('input_precision="ieee"'), 2)
                self.assertNotIn("float16", code)
                self.assertNotIn("custom_op", code)
                self.assertIn("def backward(", code)
            tiled = (dst / "gate_f32s.py").read_text(encoding="utf8")
            self.assertEqual(tiled.count("triton.cdiv(m, 32) * 18"), 2)
            self.assertEqual(tiled.count(", 32, 64, 16,"), 2)
