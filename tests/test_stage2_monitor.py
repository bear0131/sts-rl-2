from pathlib import Path
import json
import subprocess
import tempfile
import unittest
from unittest.mock import patch
from tools.stage2_monitor import project, read_remote


class Stage2MonitorTest(unittest.TestCase):
    def test_resume_replaces_abandoned_round_and_accepts_new_telemetry(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "pure"
            run.mkdir()
            ref = dict(run_id=run.name, label="北京", ascension=20)
            base = dict(round=1, col_s=18, upd_s=37, n_steps=12, ep_n=9, ep_fl=12,
                        ep_a1=0, ep_a2=0, ep_a3=0, ep_hw=0, ep_tr=0)
            history = dict(args=dict(out_dir=str(run), num_envs=4, horizon=8, w_max=0),
                           world_size=4, rounds=[base], evals=[])
            fresh = dict(base, round=2, col_s=36.205, ep_n=10, ep_reward_sum=1.23456,
                         ep_steps_sum=100, ep_keys_sum=21, n_upper_rows=30, n_combat_rows=89,
                         n_exit_rows=9, beh_card_opp=5, beh_card_skipped=2, beh_camp_both_opp=0,
                         beh_camp_both_smith=0, cuda_peak_alloc_mb_max=1024)
            old = "[R002] col=18.0s upd=37.0s (12st) | ep=9 fl=12 a1=0 a2=0 a3=0 hw=0 tr=0"
            new = ("[R002] col=36.2s upd=37.0s (12st) | ep=10 fl=12 rew=0.1235 future=42"
                   " a3=0 a1=0 a2=0 hw=0 tr=0 | prof: col(pref=2.7)")
            (run/"train.log").write_text("\n".join([old, old.replace("R002","R003"),
                                                "resumed -> start_round=2", new]))
            (run/"history.json").write_text(json.dumps(history))
            rows = [dict(base, round=2), dict(base, round=3), fresh]
            (run/"rounds.jsonl").write_bytes(b"".join(json.dumps(r).encode()+b"\n" for r in rows)+b'{"round":')
            data = read_remote(run)
            self.assertEqual(data["tail"], [new])
            self.assertEqual(data["journal"], [fresh])
            def verify(rows):
                self.assertEqual(len(rows), 2)
                self.assertNotIn("v2/mean_return", rows[0])
                row = rows[1]
                self.assertEqual(row["v2/completed_total"], 19)
                self.assertAlmostEqual(row["v2/mean_return"], 0.123456)
                self.assertEqual(row["v2/stage2_c_pref_s"], 2.7)
                self.assertEqual(row["v2/game_actions"]+row["v2/exit_anchors"], 128)
                self.assertEqual(row["v2/card_skipped_rate"], 0.4)
                self.assertIsNone(row["v2/camp_both_smith_rate"])
                self.assertEqual(row["v2/mean_keys"], 2.1)
                self.assertEqual(row["v2/peak_vram_gb"], 2**30 / 1e9)
            verify(project(ref, data)["rows"])
            console = project(ref, dict(data, journal=[]))["rows"][1]
            self.assertEqual(console["v2/mean_return"], 0.1235)
            history["rounds"].append(fresh)
            (run/"history.json").write_text(json.dumps(history))
            verify(project(ref, read_remote(run))["rows"])
            (run / "ckpt_r0007.pt").touch()
            self.assertEqual(read_remote(run)["saved"], 7)
            self.assertEqual(read_remote(run, rolling_latest=True)["saved"], 0)
            (run / "generation").mkdir()
            (run / "generation/latest_committed.json").write_text('{"round":12,"world_size":4}')
            (run / "latest").symlink_to("generation")
            self.assertEqual(read_remote(run, rolling_latest=True)["saved"], 12)

    def test_reused_output_name_before_and_after_first_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run, proc = root / "same-directory", root / "rank0"
            run.mkdir()
            proc.mkdir()
            banner = "[Wave-WMT Stage2 v2 From-Scratch | world=4 obs_v23 pflt=228]"
            line = ("[R001] col=34.0s upd=46.7s (12st) | ep=12 fl=3.1 a1=0 a2=0 a3=0 hw=0 tr=0"
                    " | ev(u/c/e)=0/0/0 ent(u/c)=1/1 kl=0 clp=0 gn=85.36 lr=6e-5 shp=1")
            (run / "train.log").write_text(banner + "\n" + line)
            argv = ["python", "-m", "sts2.v2.wmt_stage2", "--out-dir", str(run), "--num-envs", "768",
                    "--horizon", "384", "--w-max", "0"]
            (proc / "cmdline").write_bytes("\0".join(argv).encode())
            (proc / "environ").write_bytes(b"RANK=0\0WORLD_SIZE=4\0")
            ref = dict(run_id="fresh", source_run_id=run.name, label="new", obs_version=23, ascension=20)
            inode = run.stat().st_ino
            with patch.object(Path, "glob", return_value=[proc]):
                early = read_remote(str(run), inode)
                joined = argv[:3] + ["=".join(argv[i:i+2]) for i in range(3, len(argv), 2)]
                (proc / "cmdline").write_bytes("\0".join(joined).encode())
                self.assertEqual(read_remote(str(run), inode)["history"], early["history"])
                history = dict(early["history"], rounds=[dict(round=1, col_s=34, upd_s=46.7, n_steps=12,
                               ep_n=12, ep_fl=3.1, ep_a1=0, ep_a2=0, ep_a3=0, ep_hw=0, ep_tr=0)])
                (run / "history.json").write_text(json.dumps(history))
                full = read_remote(str(run), inode)
                with self.assertRaisesRegex(ValueError, "replaced"):
                    read_remote(str(run), inode + 1)
            for data in (early, full):
                state = project(ref, data)
                self.assertEqual((state["iteration_steps"], len(state["rows"])), (1179648, 1))
                self.assertEqual(state["rows"][0]["training_source"], "fresh")
            self.assertEqual(full["tail"], [])
            self.assertEqual(full["active"], [0])

    def test_archived_line_does_not_hide_missing_current_training_return(self):
        dashboard = (Path(__file__).resolve().parents[1] / "tools/v2_monitor_dashboard.js").read_text(encoding="utf8")
        setup = """
const assert = require('node:assert/strict');
const specs = [];
const legend = {textContent:'', prepend(node){this.textContent=node.textContent}};
const svg = {style:{removeProperty(){}}, parentElement:{dataset:{}}, previousElementSibling:legend, replaceChildren(){}};
const document = {getElementById:()=>svg, createElement:()=>({})};
let draws = 0;
function plot(){ draws++; legend.textContent='recorded'; }
"""
        scenario = """
const spec = specs.find(s=>s[1][0]==='v2/mean_return');
const current = {rows:[{'v2/stage2':1}]};
plot(2,[current],spec);
assert.equal(draws,0); assert.match(legend.textContent,/没有训练回报记录/);
plot(2,[current,{rows:[{'v2/mean_return':0.25}]}],spec);
assert.equal(draws,1); assert.match(legend.textContent,/没有训练回报记录/);
current.rows[0]['v2/mean_return']=0;
plot(2,[current],spec); assert.equal(draws,2); assert.equal(legend.textContent,'recorded');
"""
        subprocess.run(["node"], input=(setup + dashboard + scenario).encode(), check=True)

    def test_snapshot_and_newer_log_round_own_their_denominators(self):
        ref = {"run_id": "pure", "label": "四卡纯 PPO", "ascension": 20}
        point = dict(round=1, col_s=18, upd_s=32, n_steps=12, ep_n=100, ep_fl=20,
                     ep_a1=80, ep_a2=13, ep_a3=2, ep_hw=1, ep_tr=3)
        history = dict(args=dict(out_dir="/runs/pure", w_max=0, num_envs=768, horizon=384),
                       world_size=4, rounds=[point], evals=[dict(round=1, no_search=dict(
                           games=256, act1_clears=64, act2_clears=8, act3_clears=2, heart_wins=0,
                           avg_floor=18, avg_reward=0.12))])
        line = ("[R002] col=15.0s upd=25.5s (12st) | ep=0 fl=0.0 a1=0 a2=0 a3=0 hw=0 tr=0"
                " | ev(u/c/e)=0.1/0.2/0.3 ent(u/c)=0.4/0.5 kl=0.004 clp=0.03 gn=1.01 lr=2.5e-4")
        data = dict(history=history, tail=[line], active=[0, 2], saved=1)
        first, second = project(ref, data)["rows"]
        self.assertEqual(first["v2/act1_clear_rate"], 0.8)
        self.assertEqual(first["v2/eval_act1_clears_rate"], 0.25)
        self.assertNotIn("v2/mean_return", first)
        self.assertEqual(second["global_timesteps"], 2359296)
        self.assertIsNone(second["training_win_rate"])
        self.assertNotIn("v2/eval_games", second)
        point["ep_reward_sum"] = 18.25
        data["tail"] = [line + " ep_reward_sum=0.0"]
        recorded = project(ref, data)["rows"]
        self.assertEqual(recorded[0]["v2/mean_return"], 18.25 / 100)
        self.assertNotIn("v2/mean_return", recorded[1])
        data["tail"] = [line.replace("ep=0", "ep=3") + " ep_reward_sum=1.5 | prof: time=2"]
        self.assertEqual(project(ref, data)["rows"][1]["v2/mean_return"], 0.5)
        with self.assertRaisesRegex(ValueError, "observation version"):
            project(dict(ref, obs_version=23), data)
        history.update(obs_version=23)
        history["evals"][0].update(a2_ema=0.50, a3_ema=0.02, hw_ema=0.0, shaping_scale=0.75)
        point["shaping_scale"] = 1.0
        data["tail"] = [line.replace("ep=0", "ep=3") + " shp=0.75 shp_s=0.25/1.00/1.00 ep_reward_sum=1.5 | prof: time=2"]
        first, second = project(dict(ref, obs_version=23), data)["rows"]
        self.assertEqual(first["v2/stage2_shaping_scale"], 1.0)
        self.assertEqual(first["v2/eval_a2_ema"], 0.50)
        self.assertEqual(first["v2/eval_a3_ema"], 0.02)
        self.assertEqual(first["v2/eval_hw_ema"], 0.0)
        self.assertEqual(second["v2/stage2_shaping_scale"], 0.75)
        self.assertEqual((second["v2/stage2_shaping_a1"], second["v2/stage2_shaping_a2"], second["v2/stage2_shaping_a3"]),
                         (0.25, 1.0, 1.0))
        self.assertEqual(second["v2/mean_return"], 0.5)
        self.assertNotIn("v2/eval_hw_ema", second)
        history["args"].update(lr_teacher=0.001, muon_lr=0.002, no_muon=False)
        point.update(lr=0.0005, flat_s=1.375)
        data["profiles"] = [line.replace("R002","R001").replace("ep=0","ep=100")
                            .replace("15.0s","18.0s").replace("25.5s","32.0s")
                            + " | prof: col(pref=2.6 u=3.9) upd(flat=1.4 c=22.3 opt=0.0)"]
        first, second = project(ref, data)["rows"]
        self.assertEqual((first["v2/stage2_c_pref_s"], first["v2/stage2_flat_s"], first["v2/stage2_opt_s"]),
                         (2.6, 1.375, 0.0))
        self.assertEqual(first["v2/stage2_muon_lr"], 0.001)
        self.assertNotIn("v2/stage2_muon_lr", second)
        self.assertEqual(second["v2/completed_total"], 103)
        data["profiles"] = [data["profiles"][0].replace("ep=100", "ep=90")]
        self.assertNotIn("v2/stage2_c_pref_s", project(ref, data)["rows"][0])
        self.assertEqual(project(ref, data)["ranks"][1]["alive"], False)
        data["tail"] = [line.replace("002", "003")]
        with self.assertRaisesRegex(ValueError, "Missing"):
            project(ref, data)
        history["args"]["w_max"] = 4
        with self.assertRaisesRegex(ValueError, "pure PPO"):
            project(ref, data)

    def test_forked_run_starting_after_round_one_sets_branch_origin_and_checks_contiguity(self):
        ref = {"run_id": "v35b_fork", "label": "Fork", "ascension": 20}
        steps = 4 * 1024 * 512
        j1 = {
            "round": 481, "global_timesteps": 481 * steps, "col_s": 19.0, "upd_s": 31.0, "n_steps": 8,
            "ep_n": 3200, "ep_fl": 44.3, "ep_a1": 3000, "ep_a2": 2400, "ep_a3": 850, "ep_hw": 120, "ep_tr": 0,
            "ev_u": 0.72, "ev_c": 0.93, "ev_e": 0.72, "ent_u": 0.09, "ent_c": 0.33,
            "approx_kl": 0.0013, "clip_frac": 0.01, "grad_norm": 0.38, "lr": 1.4e-4, "val_bias": 0.003,
        }
        j2 = dict(j1, round=482, global_timesteps=482 * steps)
        data = {
            "name": "v35b_fork", "world": 4, "active": [0, 1, 2, 3], "saved": 0, "committed": 0,
            "history": {"world_size": 4, "args": {"out_dir": "/tmp/v35b_fork", "w_max": 0, "num_envs": 1024, "horizon": 512}, "rounds": [], "evals": []},
            "journal": [j1, j2], "tail": [], "profiles": [], "devices": {},
        }
        out = project(ref, data)
        self.assertEqual(out["branch_round"], 480)
        self.assertEqual(out["branch_step"], 480 * steps)
        self.assertEqual([r["rollout_round"] for r in out["rows"]], [481, 482])
        self.assertEqual(out["ranks"][0]["reported_round"], 482)
        # Gaps after the fork start round must still raise
        data["journal"] = [j1, dict(j2, round=483, global_timesteps=483 * steps)]
        with self.assertRaisesRegex(ValueError, "Missing"):
            project(ref, data)

    def test_explicit_muon_lr_works_before_history_and_overrides_stale_args(self):
        ref = {"run_id": "v35e_fork", "label": "Fork", "ascension": 20}
        steps = 4 * 1024 * 512
        j1 = {
            "round": 481, "global_timesteps": 481 * steps, "col_s": 19.0, "upd_s": 31.0, "n_steps": 8,
            "ep_n": 3200, "ep_fl": 44.3, "ep_a1": 3000, "ep_a2": 2400, "ep_a3": 850, "ep_hw": 120, "ep_tr": 0,
            "ev_u": 0.72, "ev_c": 0.93, "ev_e": 0.72, "ent_u": 0.09, "ent_c": 0.33,
            "approx_kl": 0.0029, "clip_frac": 0.02, "grad_norm": 0.78, "lr": 2.3e-4, "muon_lr": 9.2e-4,
        }
        # Case 1: forked run before history.json exists (args lacks no_muon/lr_teacher/muon_lr)
        data = {
            "name": "v35e_fork", "world": 4, "active": [0, 1, 2, 3], "saved": 0, "committed": 0,
            "history": {"world_size": 4, "args": {"out_dir": "/tmp/v35e_fork", "w_max": 0, "num_envs": 1024, "horizon": 512}, "rounds": [], "evals": []},
            "journal": [j1], "tail": [], "profiles": [], "devices": {},
        }
        out = project(ref, data)
        self.assertAlmostEqual(out["rows"][0]["v2/stage2_muon_lr"], 9.2e-4)
        # Case 2: explicit muon_lr overrides stale R1 history.json args ratio (0.0011/0.00028 != 4.0)
        data["history"]["args"].update(no_muon=False, lr_teacher=0.00028, muon_lr=0.0011)
        out2 = project(ref, data)
        self.assertAlmostEqual(out2["rows"][0]["v2/stage2_muon_lr"], 9.2e-4)
        # Case 3: explicit muon_lr == 0.0 (--no-muon) omits v2/stage2_muon_lr even if stale args exist
        data["journal"] = [dict(j1, muon_lr=0.0)]
        out3 = project(ref, data)
        self.assertNotIn("v2/stage2_muon_lr", out3["rows"][0])

    def test_console_round_parses_v37_shared_gn_symlog_ev_and_ascale(self):
        from tools.stage2_monitor import console_round
        line = (
            "[R330] col=18.9s upd=28.2s (16st) | ep=4121 fl=33.9 rew=0.0141 a1=3549 a2=1867 a3=30 hw=2 tr=0 | "
            "ev(u/c/e)=0.42/0.53/0.41 ev_s(u/c/e)=0.73/0.91/0.75 ent(u/c)=0.44/0.68 kl=0.0033 clp=0.03 "
            "kl_uc=0.0017/0.0038 clp_uc=0.02/0.03 ascale=0.0035/0.0009 astd=0.0110/0.0082 "
            "gn=6.94(a=1.00/m=6.87,gc=0.06) lr=1.5e-04 shp=1.00 shp_s=1.00/1.00/1.00 | "
            "mid(ep=1853[769/812/272] hw=3 row=14.9% pg=15.0% pool=4096/4096/14)"
        )
        pt = console_round(line)
        self.assertAlmostEqual(pt["grad_norm"], 6.94)
        self.assertAlmostEqual(pt["ev_u"], 0.42)
        self.assertAlmostEqual(pt["ev_sym_u"], 0.73)
        self.assertAlmostEqual(pt["ev_sym_c"], 0.91)
        self.assertAlmostEqual(pt["ev_sym_e"], 0.75)
        self.assertAlmostEqual(pt["u_adv_scale"], 0.0035)
        self.assertAlmostEqual(pt["c_adv_scale"], 0.0009)
        self.assertAlmostEqual(pt["u_adv_std"], 0.0110)
        self.assertAlmostEqual(pt["c_adv_std"], 0.0082)

    def test_console_round_parses_v38_gmac_dist_metrics(self):
        from tools.stage2_monitor import console_round
        line = (
            "[R015] col=14.1s upd=21.9s (16st) | ep=3910 fl=12.4 rew=0.0028 a1=412 a2=12 a3=0 hw=0 tr=0 | "
            "ev(u/c/e)=0.61/0.72/0.64 ev_s(u/c/e)=0.76/0.89/0.78 dm=0.0014 hwm=0.41/0.38 midm=0.00/0.02 "
            "ent(u/c)=0.35/0.66 kl=0.0031 clp=0.02 kl_uc=0.0018/0.0035 clp_uc=0.01/0.02 "
            "ascale=0.0019/0.0007 astd=0.0024/0.0011 gn=1.82(a=0.42/m=1.77,gc=0.00) "
            "lr=1.6e-04 shp=1.00 shp_s=1.00/1.00/1.00 | mid(ep=210[210/0/0] hw=0 row=8.2% pg=8.1% pool=120/0/0)"
        )
        pt = console_round(line)
        self.assertAlmostEqual(pt["dist_mean_mae"], 0.0014)
        self.assertAlmostEqual(pt["hw_row_tgt_hw"], 0.41)
        self.assertAlmostEqual(pt["hw_row_pred_hw"], 0.38)
        self.assertAlmostEqual(pt["hw_row_tgt_mid"], 0.00)
        self.assertAlmostEqual(pt["hw_row_pred_mid"], 0.02)
        self.assertAlmostEqual(pt["grad_norm"], 1.82)
        self.assertEqual(pt["mid_ep_hw"], 0)
        self.assertEqual(pt["total_ep_hw"], 0)
        self.assertEqual(pt["pool_a2"], 120)
        line_hw = line.replace("hw=0 tr=0", "hw=1 tr=0").replace("mid(ep=210[210/0/0] hw=0", "mid(ep=210[100/80/30] hw=2").replace("m=1.77,gc=0.00)", "m=1.77,mmax=2.41,gc=0.00)")
        pt_hw = console_round(line_hw)
        self.assertEqual(pt_hw["mid_ep_hw"], 2)
        self.assertEqual(pt_hw["total_ep_hw"], 3)
        self.assertAlmostEqual(pt_hw["max_muon_grad_norm_step"], 2.41)

    def test_read_remote_backfills_history_gap_from_rounds_jsonl(self):
        import json, tempfile
        from pathlib import Path
        from tools.stage2_monitor import read_remote

        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "gap_run"
            run.mkdir()
            steps = 4 * 256 * 256
            def mk(rn):
                return {
                    "round": rn, "global_timesteps": rn * steps, "col_s": 2.0, "upd_s": 6.0, "n_steps": 16,
                    "ep_n": 200, "ep_fl": 44.0, "ep_a1": 180, "ep_a2": 140, "ep_a3": 80, "ep_hw": 20, "ep_tr": 0,
                    "ev_u": 0.85, "ev_c": 0.97, "ev_e": 0.85, "ent_u": 0.11, "ent_c": 0.62,
                    "approx_kl": 0.005, "clip_frac": 0.03, "grad_norm": 0.30, "lr": 7e-5, "val_bias": 0.0,
                }
            # history.json has a gap at round 2 (e.g., resumed from external checkpoint dir)
            (run / "history.json").write_text(json.dumps({
                "world_size": 4,
                "args": {"out_dir": str(run), "w_max": 0, "num_envs": 256, "horizon": 256},
                "rounds": [mk(1), mk(3)],
                "evals": [],
            }))
            (run / "rounds.jsonl").write_text("\n".join(json.dumps(mk(r)) for r in (1, 2, 3, 4)) + "\n")
            (run / "train.log").write_text("")
            raw = read_remote(str(run))
            projected = project({"run_id": "gap_run", "label": "Gap", "ascension": 20}, raw)
            self.assertEqual([r["rollout_round"] for r in projected["rows"]], [1, 2, 3, 4])

    def test_gmac_legacy_vs_calibrated_separation_and_thresholds(self):
        from tools.stage2_monitor import console_round, project
        from tools.token_monitor import dashboard_html

        steps = 4 * 256 * 256
        base_r = {
            "col_s": 1.8, "upd_s": 5.8, "n_steps": 16,
            "ep_n": 200, "ep_fl": 46.0, "ep_a1": 190, "ep_a2": 150, "ep_a3": 100, "ep_hw": 57, "ep_tr": 0,
            "ev_u": 0.85, "ev_c": 0.97, "ev_e": 0.85, "ent_u": 0.10, "ent_c": 0.60,
            "approx_kl": 0.005, "clip_frac": 0.03, "grad_norm": 0.30, "lr": 7e-5, "val_bias": 0.0,
            "reward_preset": "ad_ladder_v1",
        }
        # Legacy run: reproduces exact R5683/R5684 global threshold shift without splicing into dist_cal_*
        legacy_raw = {
            "active": [0, 1, 2, 3], "saved": 2, "devices": {},
            "history": {
                "world_size": 4,
                "args": {"out_dir": "/tmp/legacy_run", "w_max": 0, "num_envs": 256, "horizon": 256, "reward_preset": "ad_ladder_v1"},
                "rounds": [
                    {**base_r, "round": 1, "global_timesteps": steps, "terminal_mix": 0.591556,
                     "hw_row_cnt": 157178, "hw_row_frac": 0.5996,
                     "hw_row_tgt_hw": 0.42, "hw_row_pred_hw": 0.41, "hw_row_tgt_mid": 0.05, "hw_row_pred_mid": 0.06},
                    {**base_r, "round": 2, "global_timesteps": 2 * steps, "terminal_mix": 0.591973,
                     "hw_row_cnt": 185920, "hw_row_frac": 0.7092,
                     "hw_row_tgt_hw": 0.39, "hw_row_pred_hw": 0.38, "hw_row_tgt_mid": 0.04, "hw_row_pred_mid": 0.05},
                ],
                "evals": [],
            },
            "tail": [],
        }
        leg_proj = project({"run_id": "legacy_run", "label": "Legacy", "ascension": 20}, legacy_raw)
        r1, r2 = leg_proj["rows"]
        self.assertAlmostEqual(r1["v2/stage2_legacy_hw_thr"], 5.01349136, places=5)
        self.assertAlmostEqual(r2["v2/stage2_legacy_hw_thr"], 5.01163988, places=5)
        self.assertEqual(r1["v2/stage2_hw_row_cnt"], 157178)
        self.assertEqual(r1["v2/stage2_dist_rows"], steps)
        self.assertNotIn("v2/stage2_dist_cal_hw_row_frac", r1)

        # Calibrated run: emits dist_cal_* only and NEVER writes legacy hw_row_* keys
        cal_raw = {
            "active": [0, 1, 2, 3], "saved": 1, "devices": {},
            "history": {
                "world_size": 4,
                "args": {"out_dir": "/tmp/cal_run", "w_max": 0, "num_envs": 256, "horizon": 256, "reward_preset": "ad_ladder_v1"},
                "rounds": [
                    {**base_r, "round": 1, "global_timesteps": steps,
                     "dist_cal_version": 2, "dist_cal_rows": steps, "dist_cal_hw_row_cnt": 80000,
                     "dist_cal_hw_row_frac": 80000 / steps,
                     "dist_cal_hw_row_tgt_hw": 0.52, "dist_cal_hw_row_pred_hw": 0.50,
                     "dist_cal_hw_row_tgt_mid": 0.01, "dist_cal_hw_row_pred_mid": 0.02,
                     "dist_cal_hw_thr_mean": 4.21, "dist_cal_mid_lo_mean": 1.65,
                     "dist_cal_hw_thr_a1": 6.10, "dist_cal_hw_thr_a3": 3.95, "dist_cal_hw_thr_a4": 3.22},
                ],
                "evals": [],
            },
            "tail": [],
        }
        cal_proj = project({"run_id": "cal_run", "label": "Cal", "ascension": 20}, cal_raw)
        c1 = cal_proj["rows"][0]
        self.assertEqual(c1["v2/stage2_dist_cal_hw_row_cnt"], 80000)
        self.assertEqual(c1["v2/stage2_dist_cal_rows"], steps)
        self.assertAlmostEqual(c1["v2/stage2_dist_cal_hw_thr_mean"], 4.21)
        self.assertAlmostEqual(c1["v2/stage2_dist_cal_hw_thr_a4"], 3.22)
        self.assertNotIn("v2/stage2_hw_row_frac", c1)
        self.assertNotIn("v2/stage2_legacy_hw_thr", c1)

        # Console parser supports calibrated tags cleanly
        pt_cal = console_round(
            "[R015] col=1.7s upd=5.7s (16st) | ep=200 fl=46.0 rew=4.1000 a1=190 a2=150 a3=100 hw=55 tr=0 | "
            "ev(u/c/e)=0.85/0.97/0.85 ev_s(u/c/e)=0.85/0.97/0.85 dm=0.0003 "
            "hwm_cal=0.52/0.50 midm_cal=0.01/0.02 cal_sel=80000/262144 cal_thr=4.21/1.65 "
            "ent(u/c)=0.10/0.60 kl=0.0050 clp=0.03 gn=0.30 lr=7.0e-05 shp=1.00"
        )
        self.assertEqual(pt_cal["dist_cal_version"], 2)
        self.assertEqual(pt_cal["dist_cal_hw_row_cnt"], 80000)
        self.assertEqual(pt_cal["dist_cal_rows"], 262144)
        self.assertAlmostEqual(pt_cal["dist_cal_hw_thr_mean"], 4.21)
        self.assertAlmostEqual(pt_cal["dist_cal_mid_lo_mean"], 1.65)
        self.assertNotIn("hw_row_tgt_hw", pt_cal)

        # Dashboard HTML compiles with separated calibrated & legacy specs and hover details
        tpl = Path(__file__).resolve().parents[1] / "runs/local/training-metrics-site/.sites-checkout/templates/training.html"
        if tpl.is_file():
            rendered = dashboard_html(tpl.read_text())
            self.assertIn("旧口径全局阈值 · 仅入选行条件均值", rendered)
            self.assertIn("已按幕次/剩余奖励校准 · 仅入选行条件均值", rendered)
            self.assertIn("旧口径入选 ", rendered)
            self.assertIn("已校准入选 ", rendered)
            self.assertIn("冻结评测 (EMA) · 各幕通关率与碎心率", rendered)

    def test_read_remote_without_history_json_parses_log_evals_and_ckpts(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "ironclad_v50_pred91_cf"
            run.mkdir()
            (run / "launch.sh").write_text(
                "exec python -m sts2.v2.wmt_stage2 --num-envs 512 --horizon 128 --w-max 0\n"
            )
            (run / "ckpt_r120.pt").write_bytes(b"")
            (run / "ckpt_r240.pt").write_bytes(b"")
            r1 = {
                "round": 1, "global_timesteps": 262144, "col_s": 2.5, "upd_s": 7.5, "n_steps": 64,
                "ep_n": 100, "ep_fl": 28.5, "ep_reward_mean": 1.05, "ep_a1": 80, "ep_a2": 10, "ep_a3": 0,
                "ep_hw": 0, "ep_tr": 0, "grad_norm": 7.5, "adam_grad_norm": 6.4, "muon_grad_norm": 3.8,
                "grad_clip_frac": 1.0, "pred91_loss": 0.8, "pred91_blk_acc": 0.0, "pred91_hp_acc": 0.8,
                "pred91_cf_loss": 0.7, "pred91_cf_blk_acc": 100.0, "pred91_cf_thp_acc": None,
            }
            r2 = dict(r1, round=2, global_timesteps=524288, n_steps=64,
                      pred91_blk_acc=62.4534, pred91_hp_acc=29.7653, pred91_cf_blk_acc=63.6171,
                      pred91_cf_thp_acc=25.8075, pred91_cf_ep0_blk_acc=1.0, pred91_cf_ep0_thp_acc=75.0)
            (run / "rounds.jsonl").write_text(json.dumps(r1) + "\n" + json.dumps(r2) + "\n")
            (run / "train.log").write_text(
                "[Wave-WMT Stage2 v2 From-Scratch | world=4 obs_v23 pflt=228 meta=20]\n"
                "  >>> [EVAL R2 NO-SEARCH] A1=219/256 (85.5%) A2=21 A3=0 HW=0 fl=28.64 p50=33 rew=1.0341 (6.6s)\n"
                "  >>> [EVAL R2 EMA(128) ] A1=220/256 (85.9%) A2=13 A3=0 HW=0 fl=28.58 p50=33 rew=1.0264 (dfl=-0.06 drew=-0.0077, 6.1s)\n"
            )
            raw = read_remote(str(run))
            self.assertEqual(raw["saved"], 240)
            proj = project({"run_id": "autoresearch_ironclad_v50_pred91_cf", "source_run_id": "ironclad_v50_pred91_cf", "label": "v50", "ascension": 20}, raw)
            self.assertEqual(len(proj["rows"]), 2)
            row2 = proj["rows"][1]
            self.assertEqual(row2["v2/optimizer_updates_total"], 128)
            self.assertEqual(row2["v2/eval_games"], 256)
            self.assertAlmostEqual(row2["v2/eval_act2_clears_rate"], 21 / 256)
            self.assertEqual(row2["v2/eval_ema_games"], 256)
            self.assertAlmostEqual(row2["v2/eval_ema_act2_clears_rate"], 13 / 256)
            self.assertAlmostEqual(row2["v2/eval_ema_floor"], 28.58)
            self.assertAlmostEqual(row2["v2/stage2_grad_clip_frac"], 1.0)
            # The journal uses percentage points even for a rate below one percent.
            row1 = proj["rows"][0]
            self.assertEqual(row1["v2/stage2_pred91_blk_acc"], 0.0)
            self.assertAlmostEqual(row1["v2/stage2_pred91_hp_acc"], 0.008)
            self.assertEqual(row1["v2/stage2_pred91_cf_blk_acc"], 1.0)
            self.assertIsNone(row1.get("v2/stage2_pred91_cf_thp_acc"))
            self.assertNotIn("v2/stage2_pred91_cf_ep0_blk_acc", row1)
            self.assertAlmostEqual(row2["v2/stage2_pred91_loss"], 0.8)
            for key, ratio in (("blk_acc", 0.624534), ("hp_acc", 0.297653),
                               ("cf_blk_acc", 0.636171), ("cf_thp_acc", 0.258075),
                               ("cf_ep0_blk_acc", 0.01), ("cf_ep0_thp_acc", 0.75)):
                self.assertAlmostEqual(row2["v2/stage2_pred91_" + key], ratio)

            # On the first joint eval the trainer writes just the eval index.
            index = {k: v for k, v in raw["history"].items() if k != "rounds"}
            index["evals"][0]["no_search_ema"]["avg_floor"] = 28.578125
            (run / "history.json").write_text(json.dumps(index))
            reloaded = read_remote(run)
            rows = project(dict(run_id="new_name", source_run_id=run.name, label="joint", ascension=20),
                           reloaded)["rows"]
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[1]["v2/eval_ema_floor"], 28.578125)
            self.assertEqual(rows[1]["global_timesteps"], 524288)
            self.assertAlmostEqual(rows[1]["v2/stage2_pred91_cf_loss"], 0.7)
            self.assertAlmostEqual(rows[1]["v2/stage2_pred91_cf_blk_acc"], 0.636171)
