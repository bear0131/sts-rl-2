"""Workload, data and release checks for the isolated frozen experiment."""
import ast
from copy import deepcopy
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "research" / "joint_prediction"))
import frozen_timing as frozen
import prepare_precision_trial as trial


def trace(joint=True, fp32=True):
    data, meta = [], []
    identity = dict(run="/scratch/probe", anchor=frozen.R10002_SHA,
                    variant="timed" if fp32 else "reference", compile_train=joint, compile_infer=joint)
    compiled = ["_compiled_train_varlen_combat_blocks"] if joint else []
    for rank in range(4):
        meta.append(dict(identity=identity.copy(), rank=rank, passes=6, unchanged=True, parameters=48, updates=0))
        rows = []
        for i in range(6):
            wall = 100 if i == 0 else (10 if i % 4 == rank else 7)
            rows.append(dict(identity=identity.copy(), compiled_keys=compiled, rank=rank, batch=i, rows=131072, batches=16, updates=0,
                             combat=50000, upper=15000, exit=536, valid=1, cf=2,
                             roll=2.0, back=wall-2, wall=wall, dynamo_graphs=11, grad_norm=0.5, cache_misses=0,
                             captured_ops=99, kv_dtype="torch.float32", packed_dtype="torch.float32",
                             graphs={"joint_graph_hits": 256 - i, "joint_graph_fallbacks": i,
                                     "joint_steps": 256}))
        data.append(rows)
    return data, meta


class FrozenTimingTests(unittest.TestCase):
    def test_rank_maxima_and_warmup(self):
        data, meta = trace()
        result = frozen.summarize(data, meta, joint=True, fp32=True)
        self.assertEqual(result["cold_s"], 100)
        self.assertEqual(result["hot_s"], [10] * 5)
        self.assertEqual(result["env_steps_per_second"], 262144 / 10)
        self.assertEqual(result["game_actions"], 65000 * 4 * 5)
        self.assertEqual(result["gradient_batches"], 80)
        self.assertEqual(result["optimizer_updates"], 0)
        self.assertFalse(result["new_graphs_after_warmup"])
        self.assertFalse(result["last_four_graph_changes"])
        self.assertEqual(result["joint_hits"], 5060)
        self.assertEqual(result["joint_fallbacks"], 60)
        for row in data[2][1:]:
            row["cache_misses"] += 2
        again = frozen.summarize(data, meta, joint=True, fp32=True)
        self.assertTrue(again["new_graphs_after_warmup"])
        self.assertFalse(again["last_four_graph_changes"])
        self.assertEqual(again["last_four_env_steps_per_second"], 262144 / 10)
        data[0][-1]["dynamo_graphs"] += 1
        self.assertTrue(frozen.summarize(data, meta, joint=True, fp32=True)["new_graphs_after_warmup"])

    def test_dtype_check_is_specific_to_joint_replay(self):
        data, meta = trace(fp32=False)
        for rank in data:
            for row in rank:
                row.update(kv_dtype="torch.bfloat16", packed_dtype="torch.bfloat16")
        frozen.summarize(data, meta, joint=True, fp32=False)
        with self.assertRaises(ValueError):
            frozen.summarize(data, meta, joint=True, fp32=True)
        data, meta = trace(joint=False)
        for rank in data:
            for row in rank:
                row.pop("kv_dtype")
                row.pop("packed_dtype")
        frozen.summarize(data, meta, joint=False, fp32=True)

    def test_mixed_receipts_and_inactive_learner_fail(self):
        data, meta = trace()
        for record in (data[1][2], meta[3]):
            for key in ("run", "anchor", "variant"):
                identity = record["identity"]
                old, identity[key] = identity[key], "different"
                with self.assertRaises(ValueError):
                    frozen.summarize(data, meta, joint=True, fp32=True)
                identity[key] = old
        data[2][3]["compiled_keys"] = []
        with self.assertRaises(ValueError):
            frozen.summarize(data, meta, joint=True, fp32=True)
        data, meta = trace()
        for row in data[2]:
            row["graphs"].update(joint_graph_hits=2, joint_graph_fallbacks=254)
        with self.assertRaises(ValueError):
            frozen.summarize(data, meta, joint=True, fp32=True)

    def test_missing_freeze_receipt_fails(self):
        data, meta = trace()
        for receipts in ([], meta[:-1], meta[:3] + meta[:1]):
            with self.assertRaises(ValueError):
                frozen.summarize(data, receipts)
        for key, value in [("unchanged", False), ("updates", 1), ("passes", 5)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                bad = deepcopy(meta)
                bad[2][key] = value
                frozen.summarize(data, bad)

    def test_malformed_or_uncompiled_work_fails(self):
        for key, value in [("batch", 1), ("upper", 0), ("rows", 2), ("updates", 1),
                           ("wall", float("nan")), ("back", 0), ("cf", 0),
                           ("dynamo_graphs", 0), ("grad_norm", float("inf")),
                           ("graphs", {"joint_graph_hits": 0, "joint_steps": 256, "joint_graph_fallbacks": 256}),
                           ("graphs", {"joint_graph_hits": 255, "joint_steps": 256, "joint_graph_fallbacks": 0}),
                           ("kv_dtype", "torch.bfloat16"), ("packed_dtype", "torch.bfloat16")]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                data, meta = trace()
                data[3][4][key] = value
                frozen.summarize(data, meta, joint=True, fp32=True)
        data, meta = trace()
        data[1].reverse()
        with self.assertRaises(ValueError):
            frozen.summarize(data, meta)


@unittest.skipUnless(os.getenv("JOINT_RELEASE"), "Requires a pinned joint learner release")
class ProbeBuildTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(os.environ["JOINT_RELEASE"])

    def build(self, mode, frozen_mode):
        def fixture(source, dest):
            for key in {*trial.PIN, *frozen.GRAPH_PINS, trial.TRAINER}:
                out = dest / key
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes((source / key).read_bytes())
        with tempfile.TemporaryDirectory() as folder, patch.object(trial, "prepare_lr", fixture):
            dst = Path(folder) / "probe"
            trial.build(self.root, dst, mode, frozen=frozen_mode)
            return {k: (dst / k).read_bytes().decode() for k in (*frozen.GRAPH_PINS, trial.TRAINER)}

    def test_no_update_calls_in_all_frozen_variants(self):
        for mode, run in (("timed", "eager"), ("timed", "infer"), ("timed", "joint"),
                          ("reference", "joint"), ("numeric", "joint")):
            with self.subTest(mode=mode, run=run):
                code = self.build(mode, run)
                trainer = code.pop(trial.TRAINER)
                calls = [ast.unparse(n.func) for n in ast.walk(ast.parse(trainer)) if isinstance(n, ast.Call)]
                self.assertNotIn("teacher_ema.update", calls)
                self.assertNotIn("rolling.save", calls)
                self.assertFalse(any(k.endswith(".step") for k in calls))
                self.assertIn("ppo_update_teacher_stage2", calls)
                self.assertIn("torch.equal", calls)
                self.assertIn("torch.cuda.synchronize", calls)
                self.assertIn("start_round + 6", trainer)
                self.assertIn(f"_compile_learner = {run == 'joint'}", trainer)
                self.assertIn(f"_joint_probe = {run != 'eager'}", trainer)
                release = trainer.index("pbank.release_gpu_cache()")
                for field in ("_kv_dtype", "_packed_dtype"):
                    self.assertLess(trainer.index(field + " = str("), release)
                    self.assertIn(field[1:] + "=" + field, trainer[release:])
                for key, contents in code.items():
                    if mode == "timed" and run in ("infer", "joint"):
                        self.assertNotIn("torch.bfloat16", contents)
                    else:
                        self.assertEqual(contents, (self.root / key).read_bytes().decode())

    def test_refuse_wrong_release_or_audited_mode(self):
        sources = {k: (self.root / k).read_bytes().decode() for k in frozen.GRAPH_PINS}
        sources[next(iter(sources))] += "\n"
        with self.assertRaises(ValueError):
            frozen.fp32_graph_sources(sources)
        with self.assertRaises(ValueError):
            self.build("strict", "joint")
