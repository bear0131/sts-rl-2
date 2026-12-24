"""Run locally with unittest. Pass JOINT_RELEASE to also test the real resume contract."""
from pathlib import Path
from types import SimpleNamespace
import ast
import copy
import hashlib
import os
import unittest

import prepare_lr_trial as trial


def check_previous(args, old):
    # Isolate the exact validation block inserted into restore_joint.
    context = dict(args=args, old=copy.deepcopy(old), config=vars(args))
    exec("if True:\n" + trial.FLOOR_CHECK, context)
    return context["old"]


class TestMigration(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(pred_sub_mode="joint_pred91", resume_dir="anchor",
                                    resume_round=10002, lr_warmup_rounds=20,
                                    lr_decay_rounds=480, lr_decay_start_round=1920,
                                    joint_min_lr_from=7/11, min_lr_ratio=3.5/11)
        self.old = dict(min_lr_ratio=7/11, seed=22)

    def test_exact_floor(self):
        self.assertEqual(check_previous(self.args, self.old), dict(min_lr_ratio=3.5/11, seed=22))
        self.assertEqual(self.old["min_lr_ratio"], 7/11)
        self.args.joint_min_lr_from = None
        self.assertEqual(check_previous(self.args, self.old), self.old)

    def test_reject(self):
        for key, value in (("resume_dir", ""), ("resume_round", 2399), ("pred_sub_mode", "pred91"),
                           ("min_lr_ratio", 0), ("min_lr_ratio", float("nan")), ("min_lr_ratio", 1.0),
                           ("lr_decay_rounds", 0), ("joint_min_lr_from", 0.9)):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                check_previous(SimpleNamespace(**(vars(self.args) | {key: value})), self.old)

    def test_unique_anchor(self):
        self.assertEqual(trial.insert_once("ab", "b", "!"), "a!b")
        for s in ("aa", "bb"):
            with self.assertRaises(ValueError):
                trial.insert_once(s, "b", "!")

    @unittest.skipUnless(os.environ.get("JOINT_RELEASE"), "needs the pinned research release")
    def test_deployed_restore(self):
        src = Path(os.environ["JOINT_RELEASE"])
        for name, digest in trial.HASHES.items():
            self.assertEqual(hashlib.sha256((src / name).read_bytes()).hexdigest(), digest)
        trainer = trial.insert_once((src/trial.TRAINER).read_text(encoding="utf-8"),
                                    '    ap.add_argument("--min-lr-ratio",', trial.CLI)
        ast.parse(trainer)
        code = trial.insert_once((src/trial.RESTORE).read_text(encoding="utf-8"),
                                 "    if old != config:\n", trial.FLOOR_CHECK)
        scope = {}
        exec(compile(code, trial.RESTORE, "exec"), scope)
        restore = scope["restore_joint"]
        self.args.seed = 22
        self.args.pred91_cf_rate = 1.0
        self.args.pred91_coef = 0.034
        collector = SimpleNamespace(rng=SimpleNamespace(bit_generator=SimpleNamespace(state=3)))
        saved = scope["joint_state"](self.args, collector, [12])
        saved["settings"]["min_lr_ratio"] = self.old["min_lr_ratio"]
        orig = copy.deepcopy(saved)
        collector.rng.bit_generator.state = 4
        self.assertEqual(restore(self.args, collector, saved), [12])
        self.assertEqual(collector.rng.bit_generator.state, 3)
        self.assertEqual(saved, orig)
        new = scope["joint_state"](self.args, collector, [13])
        self.assertEqual(new["settings"]["min_lr_ratio"], 3.5/11)
        for key, value in (("seed", 23), ("pred91_coef", 0.4), ("joint_min_lr_from", None)):
            bad = SimpleNamespace(**(vars(self.args) | {key: value}))
            with self.assertRaises(ValueError):
                restore(bad, collector, saved)
        self.args.joint_min_lr_from = None
        self.assertEqual(restore(self.args, collector, new), [13])


if __name__ == "__main__":
    unittest.main()
