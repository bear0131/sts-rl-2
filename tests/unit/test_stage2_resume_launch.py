"""CPU-only admission tests. Synthetic rank files, no workers or training."""
import argparse
import ast
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from sts2.v2 import stage2_launch as launch
from sts2.v2 import resume_preflight as gate


def write(path, value):
    path.write_text(json.dumps(value))


class Stage2LaunchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trainer = gate.Trainer(launch.SOURCE)

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.tokens = ["--out-dir", str(self.root / "out"), "--resume-dir", str(self.root),
                       "--rounds", "572", "--lr-teacher", ".00023", "--muon-lr", ".00092",
                       "--ent-start", ".005", "--ent-end", ".005", "--log-floor-start", "0",
                       "--shaping-max-drop", ".03", "--resume-round", "480"]
        self.flags = ["--nproc-per-node", "4", "--", *self.tokens]
        self.args = self.trainer.parse(self.tokens)
        env = {"STS2_PARENT_SOURCE": str(launch.SOURCE), "STS2_PARENT_HISTORY": str(self.root / "rounds.jsonl"),
               "STS2_PARENT_CONFIG": str(self.root / "parent.json"), "WORLD_SIZE": "4", "OMP_NUM_THREADS": "1"}
        self.enter(patch.dict(os.environ, env, clear=True))
        write(Path(env["STS2_PARENT_CONFIG"]), {"first_round": 1, "last_round": 572, "argv": self.tokens})
        write(self.root / "latest_committed.json", {"round": 480, "world_size": 4})
        ann, step = self.trainer.restore(self.args, {}, 481, False)
        ann.reset_scales(0., .6967802427155247, 1.)
        row = dict(zip(("shaping_a1","shaping_a2","shaping_a3","shaping_fl","shaping_key"), gate.scales(ann)))
        row.update(round=480, lr=.00023, ent_coef=.005, combat_ent_coef=.005)
        write(Path(env["STS2_PARENT_HISTORY"]), row)
        ann.observe_eval(0., frozen_a2_rate=1., frozen_a3_rate=1.)
        ann.step_round(step)
        ck = {"round":480, "world_size":4, "obs_version":1, "mcfg":{"d_model":384}, "critic_mcfg":None,
              "teacher":{"w":1}, "env_replay":{"slots":1024},
              "adv_norm_version": "l1_ema_vstd_v1",
              "critic_target_version": "gmac_sr_v1",
              "adv_scale_ema": {"decay": 0.8, "eps": 1e-6, "raw": {"upper": 0.003, "combat": 0.001}, "steps": {"upper": 10, "combat": 10}},
              "critic":None, "reward_annealer":ann.state_dict(), "opt_critic_adam":None, "opt_critic_muon":None,
              "opt_adam":{"param_groups":[{"lr":.00023,"weight_decay":wd} for wd in (.0001,0.)]},
              "opt_muon":{"param_groups":[{"lr":.00092,"weight_decay":.01} for _ in range(3)]}}
        for rank in range(4):
            path = self.root / f"rank{rank}" / "stage2_r480.pt"
            path.parent.mkdir()
            write(path, ck)
        # Exercise the production path resolution, compaction, cross-rank checks
        # and schedules. Only torch deserialization is substituted.
        self.loads = []
        class Torch:
            def load(inner, path, **kwargs):
                self.assertEqual(kwargs, {"map_location":"cpu", "weights_only":True, "mmap":True})
                self.loads.append(path.parent.name)
                return gate.read(path)
        self.enter(patch.dict(sys.modules, {"torch": Torch()}))
        self.spawn = self.enter(patch.object(launch.subprocess, "run"))
        self.enter(contextlib.redirect_stderr(io.StringIO()))
        self.enter(contextlib.redirect_stdout(io.StringIO()))

    def enter(self, cm):
        value = cm.__enter__()
        self.addCleanup(cm.__exit__, None, None, None)
        return value

    def test_lr_jump_blocks_before_torchrun(self):
        report = self.root/"report.json"
        result=launch.main(["--report",str(report),*self.flags,"--lr-teacher",".00014","--muon-lr",".00056"])
        self.assertEqual(result,1)
        self.assertEqual(self.loads, ["rank0","rank1","rank2","rank3"])
        self.assertEqual(gate.read(report)["candidate"][0]["values"]["adam"], [.00014]*2)
        self.spawn.assert_not_called()
        self.assertFalse((self.root/"out").exists())

    def test_reward_change_requires_last_applied_start(self):
        args = self.tokens + ["--shaping-max-drop", ".015"]
        policy = {"changes":{"shaping_max_drop":[.03,.015]}, "curves":{"reward":.001}}
        path = self.root/"policy.json"
        os.environ["STS2_RESUME_POLICY"] = str(path)
        write(path, policy)
        self.assertEqual(launch.main(["--check-only","--nproc-per-node","4","--",*args]),1)
        init = "0,.6967802427155247,1"
        policy["changes"].update(shaping_init_at_round=[0,481],shaping_init_scales=["", init])
        write(path, policy)
        args += ["--shaping-init-at-round","481","--shaping-init-scales",init]
        self.assertEqual(launch.main(["--check-only","--nproc-per-node","4","--",*args]),0)
        self.spawn.assert_not_called()

    def test_receipt_pins_round_and_binds_workers_to_approved_inputs(self):
        # Parent argv also used implicit latest in this case.
        tokens = self.tokens[:-2]
        write(self.root/"parent.json", {"first_round":1,"last_round":572,"argv":tokens})
        args = argparse.Namespace(**self.trainer.parse(tokens))
        receipts = []
        def worker(cmd, env):
            self.assertEqual(cmd[cmd.index("--module")+2:], tokens)
            receipt = Path(env[launch.RECEIPT])
            receipts.append(receipt)
            write(self.root/"latest_committed.json", {"world_size":4,"round":495})
            with patch.dict(os.environ, {launch.RECEIPT:str(receipt)}):
                self.assertEqual(launch.admit_worker(args),480)
                with self.assertRaisesRegex(ValueError,"mismatched"):
                    launch.admit_worker(argparse.Namespace(**dict(vars(args), muon_lr=.00056)))
                with (self.root/"rank3/stage2_r480.pt").open("a") as f:
                    f.write(" ")
                with self.assertRaisesRegex(ValueError,"mismatched"):
                    launch.admit_worker(args)
            return subprocess.CompletedProcess(cmd, 0)
        self.spawn.side_effect = worker
        self.assertEqual(launch.main(["--nproc-per-node","4","--",*tokens]),0)
        self.assertEqual(len(self.loads),4)
        self.assertFalse(receipts[0].exists())

    def test_missing_or_divergent_shard_prevents_worker_creation(self):
        p = self.root/"rank3/stage2_r480.pt"
        ck=gate.read(p)
        ck["opt_muon"]["param_groups"][1]["lr"] = .0001
        write(p, ck)
        self.assertEqual(launch.main(self.flags),2)
        p.unlink()
        self.assertEqual(launch.main(self.flags),2)
        self.spawn.assert_not_called()

    def test_direct_worker_cannot_skip_the_gate(self):
        args = argparse.Namespace(**self.args)
        self.assertEqual(launch.admit_worker(args),480)
        with self.assertRaisesRegex(ValueError,"BLOCK"):
            launch.admit_worker(argparse.Namespace(**dict(self.args,lr_teacher=.00014)))
        del os.environ["STS2_PARENT_CONFIG"]
        with self.assertRaisesRegex(ValueError,"STS2_PARENT_CONFIG"):
            launch.admit_worker(args)
        with self.assertRaisesRegex(ValueError,"pin one round"):
            launch.admit_worker(argparse.Namespace(**dict(self.args,resume_round=0)))

    def test_trainer_calls_gate_before_ddp_and_output_creation(self):
        # Check placement in the runnable entry point even on a host without the native extension.
        main = next(n for n in ast.parse(launch.SOURCE.read_text()).body if getattr(n,"name","") == "main")
        calls = {ast.unparse(n.func):n.lineno for n in ast.walk(main) if isinstance(n,ast.Call)
                 and ast.unparse(n.func) in {"admit_worker","_init_ddp"}}
        self.assertLess(calls["admit_worker"], calls["_init_ddp"])
        mkdir = min(n.lineno for n in ast.walk(main) if isinstance(n,ast.Call) and ast.unparse(n.func)=="os.makedirs")
        self.assertLess(calls["admit_worker"],mkdir)

    def test_missing_teacher_or_env_replay_on_single_rank_blocks_before_torchrun(self):
        p = self.root / "rank3/stage2_r480.pt"
        orig = gate.read(p)
        for field in ("teacher", "env_replay"):
            bad = dict(orig)
            bad.pop(field)
            write(p, bad)
            self.assertEqual(launch.main(self.flags), 2)
        self.spawn.assert_not_called()

    def test_decorator_on_contract_definition_is_rejected(self):
        src = launch.SOURCE.read_text()
        dec_src = src.replace("def scheduled_stage2_lr_scale(", "@eval('lambda f: f')\ndef scheduled_stage2_lr_scale(", 1)
        fake = self.root / "decorated_trainer.py"
        fake.write_text(dec_src)
        with self.assertRaisesRegex(ValueError, "decorator"):
            gate.Trainer(fake)

    def test_missing_adv_scale_ema_or_unapproved_l2_to_l1_migration_blocks(self):
        # 1a. Explicitly empty Stage-1 recalib EMA state_dict is valid and passes
        for rank in range(4):
            p = self.root / f"rank{rank}" / "stage2_r480.pt"
            st1 = gate.read(p)
            st1["adv_scale_ema"] = {"decay": 0.8, "eps": 1e-6, "raw": {}, "steps": {}}
            write(p, st1)
        self.assertEqual(launch.main(["--check-only", *self.flags]), 0)
        # 1b. Damaged partial EMA (mismatched raw/steps keys) blocks
        for rank in range(4):
            p = self.root / f"rank{rank}" / "stage2_r480.pt"
            bad = gate.read(p)
            bad["adv_scale_ema"] = {"decay": 0.8, "eps": 1e-6, "raw": {"combat": 0.002}, "steps": {"combat": 2, "upper": 4}}
            write(p, bad)
        self.assertEqual(launch.main(self.flags), 1)
        # 1c. Damaged l1_ema_vstd_v1 checkpoint missing adv_scale_ema blocks
        for rank in range(4):
            p = self.root / f"rank{rank}" / "stage2_r480.pt"
            bad = gate.read(p)
            bad.pop("adv_scale_ema", None)
            write(p, bad)
        self.assertEqual(launch.main(self.flags), 1)
        # 1d. Migration l1_ema_v1 -> l1_ema_vstd_v1 requires explicit policy approval AND valid adv_scale_ema
        for rank in range(4):
            p = self.root / f"rank{rank}" / "stage2_r480.pt"
            v1 = gate.read(p)
            v1["adv_norm_version"] = "l1_ema_v1"
            v1["adv_scale_ema"] = {"decay": 0.8, "eps": 1e-6, "raw": {"upper": 0.003, "combat": 0.001}, "steps": {"upper": 10, "combat": 10}}
            write(p, v1)
        self.assertEqual(launch.main(self.flags), 1)
        pol_vstd = self.root / "v1_to_vstd_policy.json"
        write(pol_vstd, {"changes": {"trainer.adv_norm_version": ["l1_ema_v1", "l1_ema_vstd_v1"]}})
        with patch.dict(os.environ, {"STS2_RESUME_POLICY": str(pol_vstd)}):
            self.assertEqual(launch.main(["--check-only", *self.flags]), 0)
        # Missing adv_scale_ema during l1_ema_v1 -> l1_ema_vstd_v1 migration must still block even with policy!
        for rank in range(4):
            p = self.root / f"rank{rank}" / "stage2_r480.pt"
            v1_bad = gate.read(p)
            v1_bad.pop("adv_scale_ema", None)
            write(p, v1_bad)
        with patch.dict(os.environ, {"STS2_RESUME_POLICY": str(pol_vstd)}):
            self.assertEqual(launch.main(["--check-only", *self.flags]), 1)
        # 2. Legacy l2_batch_v0 checkpoint resumed under l1_ema_vstd_v1 blocks without explicit policy approval
        for rank in range(4):
            p = self.root / f"rank{rank}" / "stage2_r480.pt"
            leg = gate.read(p)
            leg.pop("adv_norm_version", None)
            write(p, leg)
        self.assertEqual(launch.main(self.flags), 1)
        pol = self.root / "l2_to_vstd_policy.json"
        write(pol, {"changes": {"trainer.adv_norm_version": ["l2_batch_v0", "l1_ema_vstd_v1"]}})
        with patch.dict(os.environ, {"STS2_RESUME_POLICY": str(pol)}):
            self.assertEqual(launch.main(["--check-only", *self.flags]), 0)

    def test_unapproved_scalar_to_gmac_critic_target_migration_blocks(self):
        for rank in range(4):
            p = self.root / f"rank{rank}" / "stage2_r480.pt"
            leg = gate.read(p)
            leg.pop("critic_target_version", None)
            write(p, leg)
        self.assertEqual(launch.main(self.flags), 1)
        pol = self.root / "scalar_to_gmac_policy.json"
        write(pol, {"changes": {"trainer.critic_target_version": ["scalar_gae_v0", "gmac_sr_v1"]}})
        with patch.dict(os.environ, {"STS2_RESUME_POLICY": str(pol)}):
            self.assertEqual(launch.main(["--check-only", *self.flags]), 0)
