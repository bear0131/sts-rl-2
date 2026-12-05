from pathlib import Path
import subprocess
import unittest
from tools.stage2_monitor import project


class Stage2MonitorTest(unittest.TestCase):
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
        self.assertEqual(project(ref, data)["ranks"][1]["alive"], False)
        data["tail"] = [line.replace("002", "003")]
        with self.assertRaisesRegex(ValueError, "Missing"):
            project(ref, data)
        history["args"]["w_max"] = 4
        with self.assertRaisesRegex(ValueError, "pure PPO"):
            project(ref, data)
