"""Regression tests for monitor card/relic artwork catalog and env-step X axis."""
from pathlib import Path
import json
import re
import subprocess
import unittest
from urllib.parse import unquote

from tools.monitor_catalog import CATALOG_VERSION, build_inventory_catalog
from tools.report_monitor_publisher import sanitize_public_payload
from tools.token_monitor import dashboard_html


ROOT = Path(__file__).resolve().parents[1]


class MonitorCatalogAndStepAxisTest(unittest.TestCase):
    def test_catalog_builds_chinese_names_and_safe_svg_and_preserves_real_png(self):
        real_png = "/trajectory-assets/" + "a" * 64 + ".png"
        rows = [
            {
                "deck": [["Strike_R", 0], ["Perfected Strike", 1], ["Blood for Blood", 0], ["AscendersBane", 0], ["Ghostly", 0], ["UnknownCustomCard", 0]],
                "relics": ["Burning Blood", "Art Of War", "Captains Wheel", "Lees Waffle", "Nloths Gift", "MysteryRelic"],
            }
        ]
        existing = {
            "cards": {"Strike_R": {"name": "打击", "image": real_png}},
            "relics": {"Burning Blood": {"name": "燃烧之血", "image": real_png}},
        }
        cat = build_inventory_catalog(rows, existing, preserve_real_assets=True)
        self.assertEqual(cat["catalog_version"], CATALOG_VERSION)
        self.assertEqual(cat["cards"]["Strike_R"]["image"], real_png)
        self.assertEqual(cat["relics"]["Burning Blood"]["image"], real_png)
        # Default public publisher mode must NOT retain /trajectory-assets/*.png (which 404 on the public Site)
        pub_cat = build_inventory_catalog(rows, existing)
        self.assertTrue(pub_cat["cards"]["Strike_R"]["image"].startswith("data:image/svg+xml;charset=utf-8,"))
        self.assertTrue(pub_cat["relics"]["Burning Blood"]["image"].startswith("data:image/svg+xml;charset=utf-8,"))
        self.assertEqual(cat["cards"]["Perfected Strike"]["name"], "完美打击")
        self.assertEqual(cat["cards"]["Blood for Blood"]["name"], "以血还血")
        self.assertEqual(cat["cards"]["AscendersBane"]["name"], "进阶之灾")
        self.assertEqual(cat["cards"]["Ghostly"]["name"], "灵体")
        self.assertEqual(cat["cards"]["UnknownCustomCard"]["name"], "UnknownCustomCard")
        self.assertEqual(cat["relics"]["Art Of War"]["name"], "孙子兵法")
        self.assertEqual(cat["relics"]["Captains Wheel"]["name"], "船长舵轮")
        self.assertEqual(cat["relics"]["Lees Waffle"]["name"], "李氏华夫饼")
        self.assertEqual(cat["relics"]["Nloths Gift"]["name"], "恩洛斯的礼物")
        self.assertEqual(cat["relics"]["MysteryRelic"]["name"], "MysteryRelic")

        # Generated images must be valid inline SVG data URIs and survive public sanitization untouched.
        for kind in ("cards", "relics"):
            for entry in cat[kind].values():
                img = entry["image"]
                self.assertTrue(
                    img == real_png or img.startswith("data:image/svg+xml;charset=utf-8,"),
                    f"Unexpected image for {entry}: {img[:80]}",
                )
                if img.startswith("data:image/svg+xml;charset=utf-8,"):
                    decoded = unquote(img.split(",", 1)[1])
                    self.assertIn("<svg ", decoded)
                    self.assertNotIn("<script", decoded.lower())
        self.assertEqual(sanitize_public_payload(cat), cat)

    def test_inventory_js_accepts_safe_svg_and_rejects_malicious_svg(self):
        inv_js = (ROOT / "tools/monitor_web/inventory.js").read_text(encoding="utf-8")
        # Extract only helper + tile override section before DOM header manipulation
        prefix = inv_js[: inv_js.index("function restoreDeckFilters()")]
        script = f"""
const assert = require('node:assert/strict');
const escapeHTML = v => String(v ?? '').replace(/[&<>"']/g, c => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[c]));
let data = {{
  catalog: {{
    cards: {{
      'Strike_R': {{ name: '打击', kind: 'attack', image: 'data:image/svg+xml;charset=utf-8,%3Csvg%20xmlns%3D%22http%3A//www.w3.org/2000/svg%22%3E%3C/svg%3E' }},
      'Evil': {{ name: 'Card#Evil', image: 'data:image/svg+xml;charset=utf-8,%3Csvg%3E%3Cscript%3Ealert(1)%3C/script%3E%3C/svg%3E' }},
      'Real': {{ name: '痛击', image: '/trajectory-assets/{"b"*64}.png' }},
    }},
    relics: {{
      'Burning Blood': {{ name: '燃烧之血', tier: 'starter', image: 'data:image/svg+xml;charset=utf-8,%3Csvg%3E%3Ccircle/%3E%3C/svg%3E' }},
    }}
  }}
}};
function item(kind, id) {{ return data.catalog?.[kind]?.[id] || {{ name: id, image: null }}; }}
let tile = () => '';
{prefix}
const okCard = tile('cards', 'Strike_R', 1, 2);
assert.match(okCard, /<img src="data:image\\/svg\\+xml;charset=utf-8,/);
assert.match(okCard, /打击/);
assert.match(okCard, /\\+1/);
assert.match(okCard, /×2/);

const realCard = tile('cards', 'Real', 0, 1);
assert.match(realCard, /<img src="\\/trajectory-assets\\/b{{64}}\\.png"/);

const evilCard = tile('cards', 'Evil', 0, 1);
assert.doesNotMatch(evilCard, /<img /);
assert.match(evilCard, /class="placeholder"/);
assert.doesNotMatch(evilCard, /Card#/);

const okRelic = tile('relics', 'Burning Blood');
assert.match(okRelic, /<img src="data:image\\/svg\\+xml;charset=utf-8,/);
assert.match(okRelic, /燃烧之血/);
"""
        subprocess.run(["node"], input=script.encode("utf-8"), check=True)

    def test_env_step_axis_helpers_window_and_tooltip_matching(self):
        run_order = (ROOT / "tools/monitor_web/run_order.js").read_text(encoding="utf-8")
        script = f"""
const assert = require('node:assert/strict');
const selectionKey = 'test';
const localStorage = {{ getItem: () => null, setItem() {{}} }};
let axisVal = 'steps';
const $ = id => id === 'axis' ? {{ value: axisVal }} : null;
const finite = v => typeof v === 'number' && Number.isFinite(v);
const chartRound = (run, row, rel) => row.rollout_round - (rel ? (run.branch_round || 0) : 0);
const comparisonContext = {{ run_id: 'v25b' }};
const isSelected = () => true;
{run_order}

assert.equal(chartAxisMode(), 'steps');
assert.equal(formatEnvSteps(0, 1e8), '0');
assert.equal(formatEnvSteps(500000, 0), '500k');
assert.equal(formatEnvSteps(500000, 2e6), '0.5M');
assert.equal(formatEnvSteps(356515840, 4e8), '357M');
assert.equal(formatEnvSteps(1415577600, 1.4e9), '1.4B');
assert.equal(formatEnvSteps(1415577600, 0), '1.42B');
// Billion-step narrow recent window must keep all 5 ticks distinct
const narrowFirst = 4000 * 262144, narrowLast = 4029 * 262144;
const narrowTicks = Array.from({{ length: 5 }}, (_, i) => formatEnvSteps(narrowFirst + (narrowLast - narrowFirst) * i / 4, narrowLast - narrowFirst));
assert.equal(new Set(narrowTicks).size, 5, JSON.stringify(narrowTicks));

// Resumed run with changed iteration_steps preserves branch_step offset
assert.equal(chartXValue({{ branch_step: 800, branch_round: 100, iteration_steps: 20 }}, {{ rollout_round: 101 }}, 'steps'), 820);
// Window skips rows with missing steps instead of returning null
assert.deepEqual(comparisonWindow({{ rows: [{{ global_timesteps: 10 }}, {{}}] }}, 'steps', 30), [10, 10]);

const v25b = {{
  run_id: 'v25b',
  iteration_steps: 262144,
  rows: Array.from({{ length: 100 }}, (_, i) => ({{ rollout_round: i + 1, global_timesteps: (i + 1) * 262144, v: i }})),
}};
const v22 = {{
  run_id: 'v22',
  iteration_steps: 1179648,
  rows: Array.from({{ length: 30 }}, (_, i) => ({{ rollout_round: i + 1, global_timesteps: (i + 1) * 1179648, v: i }})),
}};
const shortStopped = {{
  run_id: 'v25',
  iteration_steps: 262144,
  rows: Array.from({{ length: 5 }}, (_, i) => ({{ rollout_round: i + 1, global_timesteps: (i + 1) * 262144, v: i }})),
}};
const winSteps = comparisonWindow(v25b, 'steps', 30);
assert.deepEqual(winSteps, [71 * 262144, 100 * 262144]);
const winRounds = comparisonWindow(v25b, false, 30);
assert.deepEqual(winRounds, [71, 100]);

const setV25b = {{ rows: v25b.rows, x: r => chartXValue(v25b, r, 'steps') }};
const setV22 = {{ rows: v22.rows, x: r => chartXValue(v22, r, 'steps') }};
const setShort = {{ rows: shortStopped.rows, x: r => chartXValue(shortStopped, r, 'steps') }};
const target = 20 * 1179648; // 23.59M steps
const hitV25b = nearestRowAtX(setV25b, target, 35e6, true, ['v']);
const hitV22 = nearestRowAtX(setV22, target, 35e6, true, ['v']);
const missShort = nearestRowAtX(setShort, target, 35e6, true, ['v']);
assert.equal(hitV25b.rollout_round, 90); // 90 * 262144 = 23,592,960 exact match
assert.equal(hitV22.rollout_round, 20);
assert.equal(missShort, undefined);
// Stopped short run is never reused far outside its own coverage even with a huge chart span
assert.equal(nearestRowAtX({{ rows: [{{ x: 20, v: 1 }}, {{ x: 30, v: 2 }}], x: r => r.x }}, 100, 3000, true, ['v']), undefined);

// Sparse metric matching skips unmeasured rows and hits nearby measured eval checkpoints
const sparseWithUnmeasured = {{
  rows: [
    {{ rollout_round: 10, global_timesteps: 10 * 1179648, ev: 0.1 }},
    {{ rollout_round: 19, global_timesteps: 19 * 1179648 }},
    {{ rollout_round: 20, global_timesteps: 20 * 1179648, ev: 0.25 }},
    {{ rollout_round: 30, global_timesteps: 30 * 1179648, ev: 0.35 }},
  ],
  x: r => r.global_timesteps,
}};
const evalHit = nearestRowAtX(sparseWithUnmeasured, 80 * 262144, 35e6, true, ['ev']); // 20.97M -> hits R20 (23.59M), skips unmeasured R19
assert.equal(evalHit.rollout_round, 20);
assert.equal(evalHit.ev, 0.25);
"""
        subprocess.run(["node"], input=script.encode("utf-8"), check=True)

    def test_dashboard_html_injects_steps_option_and_is_idempotent(self):
        tpl = ROOT / "runs/local/training-metrics-site/.sites-checkout/templates/training.html"
        if not tpl.is_file():
            self.skipTest("local sites template checkout not present")
        html1 = dashboard_html(tpl.read_text(encoding="utf-8"))
        html2 = dashboard_html(html1)
        self.assertEqual(html1, html2)
        self.assertIn('<option value="steps">总训练环境步</option>', html1)
        self.assertIn("if(bySteps)rows=rows.filter(r=>finite(x(r)));", html1)
        self.assertIn("nearestRowAtX(run,closest.x,xmax-xmin,bySteps,keys)", html1)


if __name__ == "__main__":
    unittest.main()
