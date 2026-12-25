"""Check actual training counts and prevent unrelated changes to the joint comparison."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "research/joint_prediction"))
try:
    from macro_window import MacroWindow
finally:
    sys.path.pop(0)


def reference():
    return """launcher --num-envs=256 --horizon=256 --ppo-epochs=2 --ppo-row-rate=1.0
        --batch-warmup-rounds=0 --initial-full-rounds=0 --macro-batch=8192 --micro-batch=2560
        --combat-micro-batch=2304 --rollout-graphs=joint --ent-start=0.012 --ent-end=0.012
        --log-floor-start=0.0 --log-floor-end=0.0 --seed=2026122201 --env-seed=698000000001
        --eval-seed=900000000001 --mid-start-frac=0.0 --pred-sub-mode=joint_pred91
        --pred91-cf-weight=1.0 --pred91-cf-rate=1.0 --pred91-coef=0.034 --eval-games=256
        --eval-every=240 --pred91-eval-every=240 --pred91-eval-rounds= --ref-kl-coef=0.0
        --lr-teacher=0.00011 --lr-decay-start-round=1920 --lr-decay-rounds=480
        --min-lr-ratio=0.1590909090909091 --rounds=16000 --out-dir=a
        --resume-dir=old --resume-round=11043 --unrelated-flag""".split()


def ledger(n, updates):
    return dict(round=11760+n, global_timesteps=2705326080+n*262144, full_rows=262144,
                mid_rows=0, nodes=0, n_steps=updates, ema_updates=188160+n*updates,
                joint_precision="fp32_inputs_fp16_trunk_fp32_heads", joint_scale_retries=2+(n>10),
                joint_scale=512., lr=1.75e-5, muon_lr=3.50e-5, ent_coef=.012, ep_tr=0,
                ep_hw=1, ep_n=2, pred91_valid_n=6, pred91_cf_valid_n=3, n_combat_rows=200000,
                n_upper_rows=55000, n_exit_rows=7144, approx_kl=.002, grad_norm=.3,
                pred91_loss=.09, pred91_cf_loss=.06)


class MacroWindowTests(unittest.TestCase):
    def setUp(self):
        self.window = MacroWindow(11760, 2705326080, 188160, 2)

    def test_bad_anchors(self):
        for args in ((11760, 2705326080, 188159, 0), (11760, 2705326079, 188160, 0),
                     (11761, 2705588224, 188176, 0), (11760, 2705326080, 188160, -1)):
            with self.assertRaises(ValueError):
                MacroWindow(*args)

    def check(self, candidate, trial, out):
        self.window.check_command(reference(), candidate, trial=trial, resume="fork",
                                  original_out="a", out=out)

    def test_allow_only_planned_changes(self):
        a = " ".join(reference()).replace("=old", "=fork").replace("11043", "11760")
        b = a.replace("out-dir=a", "out-dir=b").replace("8192", "16384").replace("16000", "12000")
        self.check(a.split(), False, "a")
        self.check(b.split(), True, "b")
        for changed in (b.replace("2304", "2112"), b.replace("0.034", "0.04"),
                        b.replace("=2 ", "=3 "), b.replace(" --unrelated-flag", ""),
                        b + " --new-option", b + " --macro-batch=16384"):
            with self.assertRaises(ValueError):
                self.check(changed.split(), True, "b")
        for overlap in ("a", "a/subfolder", "b/../a"):
            with self.assertRaises(ValueError):
                self.check(b.replace("out-dir=b", "out-dir="+overlap).split(), True, overlap)

    def test_equal_steps_different_update_counts(self):
        for updates in (8, 16):
            rows = [ledger(i, updates) for i in range(1, 241)]
            rows[12]["ep_n"] += 20
            result = self.window.summarize(rows, trial=updates == 8)
            self.assertEqual(result["games"], 500)
            self.assertAlmostEqual(result["heart_rate"], .48)
            self.assertEqual(result["env_steps"], 62914560)
            self.assertEqual(result["actions"], 61200000)
            self.assertEqual(result["updates"], updates*240)
            self.assertEqual(result["retries"], 1)
            self.assertEqual(result["counterfactual_valid_rank0"], 720)
            self.assertIsNone(result["simulator_transitions"])

    def test_incomplete_or_incompatible_ledger(self):
        rows = [ledger(1, 8), ledger(2, 8)]
        with self.assertRaises(ValueError):
            self.window.summarize(rows, trial=True)
        self.window.summarize(rows, trial=True, partial=True)
        for key, value in (("round", 11761), ("n_steps", 16), ("ema_updates", 188192),
                           ("mid_rows", 1), ("nodes", 5), ("n_exit_rows", 7143),
                           ("joint_scale_retries", 0), ("pred91_cf_valid_n", 0),
                           ("ep_tr", 1), ("lr", 1e-4), ("joint_precision", "bf16"),
                           ("pred91_loss", float("nan"))):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.window.summarize([rows[0], dict(rows[1], **{key: value})],
                                      trial=True, partial=True)
