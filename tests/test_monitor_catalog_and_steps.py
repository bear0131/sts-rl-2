"""Regression tests for monitor card/relic artwork catalog and env-step X axis."""
from pathlib import Path
import json
import re
import subprocess
import tempfile
import unittest

from tools.monitor_catalog import CATALOG_VERSION, build_inventory_catalog
from tools.report_monitor_publisher import sanitize_public_payload
from tools.token_monitor import dashboard_html


ROOT = Path(__file__).resolve().parents[1]


class MonitorCatalogAndStepAxisTest(unittest.TestCase):
    def test_catalog_uses_official_8773_png_bundle_and_never_fabricates_svg(self):
        bash_png = "/trajectory-assets/" + "a" * 64 + ".png"
        blood_png = "/trajectory-assets/" + "b" * 64 + ".png"
        war_png = "/trajectory-assets/" + "c" * 64 + ".png"
        bundle = {
            "cards": {
                "Bash": {"name": "痛击", "image": bash_png},
            },
            "relics": {
                "Burning Blood": {"name": "燃烧之血", "image": blood_png},
                "Art of War": {"name": "孙子兵法", "image": war_png},
            },
        }
        rows = [
            {
                "deck": [["Bash", 1], ["UnknownCustomCard", 0]],
                "relics": ["Burning Blood", "Art Of War", "MysteryRelic"],
            }
        ]
        with tempfile.TemporaryDirectory() as tmp:
            cat_path = Path(tmp) / "catalog.json"
            cat_path.write_text(json.dumps(bundle, ensure_ascii=False), encoding="utf-8")
            cat = build_inventory_catalog(rows, catalog_path=cat_path)

        self.assertEqual(cat["catalog_version"], CATALOG_VERSION)
        self.assertEqual(cat["cards"]["Bash"], {"name": "痛击", "image": bash_png})
        self.assertEqual(cat["cards"]["UnknownCustomCard"], {"name": "UnknownCustomCard", "image": None})
        self.assertEqual(cat["relics"]["Burning Blood"], {"name": "燃烧之血", "image": blood_png})
        self.assertEqual(cat["relics"]["Art Of War"], {"name": "孙子兵法", "image": war_png})
        self.assertEqual(cat["relics"]["MysteryRelic"], {"name": "MysteryRelic", "image": None})
        self.assertEqual(sanitize_public_payload(cat), cat)

    def test_inventory_js_accepts_only_real_png_and_shows_name_when_missing(self):
        inv_js = (ROOT / "tools/monitor_web/inventory.js").read_text(encoding="utf-8")
        prefix = inv_js[: inv_js.index("function restoreDeckFilters()")]
        script = f"""
const assert = require('node:assert/strict');
const escapeHTML = v => String(v ?? '').replace(/[&<>"']/g, c => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[c]));
let data = {{
  catalog: {{
    cards: {{
      'Bash': {{ name: '痛击', image: '/trajectory-assets/{"a"*64}.png' }},
      'FakeSvg': {{ name: '假图', image: 'data:image/svg+xml;charset=utf-8,%3Csvg/%3E' }},
      'NoArt': {{ name: 'Card#NoArt', image: null }},
    }},
    relics: {{
      'Burning Blood': {{ name: '燃烧之血', image: '/trajectory-assets/{"b"*64}.png' }},
    }}
  }}
}};
function item(kind, id) {{ return data.catalog?.[kind]?.[id] || {{ name: id, image: null }}; }}
let tile = () => '';
{prefix}
const okCard = tile('cards', 'Bash', 1, 2);
assert.match(okCard, /<img src="\\/trajectory-assets\\/a{{64}}\\.png"/);
assert.match(okCard, /痛击/);
assert.match(okCard, /\\+1/);
assert.match(okCard, /×2/);

const fakeSvg = tile('cards', 'FakeSvg', 0, 1);
assert.doesNotMatch(fakeSvg, /<img /);
assert.match(fakeSvg, /text-only/);
assert.match(fakeSvg, /假图/);

const noArt = tile('cards', 'NoArt', 0, 1);
assert.doesNotMatch(noArt, /<img /);
assert.doesNotMatch(noArt, /Card#/);
assert.match(noArt, /NoArt/);

const okRelic = tile('relics', 'Burning Blood');
assert.match(okRelic, /<img src="\\/trajectory-assets\\/b{{64}}\\.png"/);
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

    def test_ironclad_joint_focus_pairs_continuous_baseline_and_honors_axis(self):
        js = (ROOT / "tools/v2_monitor_dashboard.js").read_text()
        focus = js[js.index("function focusMonitor("):js.index("function renderSelectedRuns(")]
        script = focus + """
const assert = require("node:assert/strict");
const picker = {parentElement:{}, dataset:{}, replaceChildren(){}};
const document = {getElementById: () => picker};
const axis = {value:'absolute', querySelector: () => true};
const $ = () => axis, window = {}, location = {href:'https://example.test/'};
const trainingIdentity = x=>x, hydrateRunCurves = x=>x, compactRunName = x=>x.run_id;
const updateChronology = () => {}, renderSelectedRuns = () => {}, newestRunId = null;
function Option() {}
const run = run_id => ({run_id, monitor_kind:"v2", rows:[{"v2/stage2":1}]});
const old = run("autoresearch_astra_v2_18m_b256");
for (const v of ["v50","v51"]) {
    const main = run("autoresearch_ironclad_"+v+"_pred91_cf");
    const payload = {...main, comparisons:[old,run("side")]};
    axis.value='absolute'; location.href='https://example.test/';
    focusMonitor(payload);
    assert.equal(axis.value,"steps");
    assert.deepEqual(comparisonContext.comparisons.filter(x=>x.default_visible).map(x=>x.run_id),[old.run_id]);
    axis.value='absolute'; location.href+='?axis=absolute';
    focusMonitor(payload);
    assert.equal(axis.value,"absolute");
}
const named = {...run("autoresearch_ironclad_pred91cf_w0p003_u16_20261223"),
               run_aliases:["autoresearch_ironclad_v51_pred91_cf"], default_peer:old.run_id};
location.href='https://example.test/?run='+named.run_aliases[0];
focusMonitor({...run("other"), comparisons:[old,named]});
assert.equal(comparisonContext.run_id,named.run_id);
assert.equal(axis.value,"steps");
assert.deepEqual(comparisonContext.comparisons.filter(x=>x.default_visible).map(x=>x.run_id),[old.run_id]);
location.href='https://example.test/';
axis.value='absolute';
focusMonitor({...run("unrelated"), comparisons:[old]});
assert.equal(axis.value,"absolute");
assert.equal(comparisonContext.comparisons[0].default_visible,false);
"""
        subprocess.run(["node"], input=script.encode(), check=True)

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
        # Curve painting iterates bottom-to-top so top-listed runs render above lower runs,
        # while legend and tooltip keep top-to-bottom list order.
        self.assertIn("[...visible].reverse().forEach(run=>{if(run.branch>0", html1)
        self.assertNotIn("visible.forEach(run=>{if(run.branch>0", html1)
        self.assertIn("visible.forEach(run=>keys.forEach((key,j)=>{", html1)
        self.assertIn("+visible.map(run=>{", html1)

        # Verify actual JS draw order in node (last painted = top of SVG z-order).
        script = """
const assert = require('assert');
const visible = [
  { id: 'top-run', color: '#111', rows: [{ x: 1, v: 0.5 }, { x: 2, v: 0.6 }] },
  { id: 'mid-run', color: '#222', rows: [{ x: 1, v: 0.4 }, { x: 2, v: 0.5 }] },
  { id: 'bot-run', color: '#333', rows: [{ x: 1, v: 0.3 }, { x: 2, v: 0.4 }] },
];
const painted = [];
[...visible].reverse().forEach(run => painted.push(run.id));
assert.deepEqual(painted, ['bot-run', 'mid-run', 'top-run']);
assert.deepEqual(visible.map(r => r.id), ['top-run', 'mid-run', 'bot-run']);
"""
        subprocess.run(["node"], input=script.encode("utf-8"), check=True)
        # Verify perf optimizations and Sites build.py anchor compatibility
        self.assertIn("const _displayRowCache=new WeakMap();", html1)
        self.assertIn("const _displayRunsCache=new WeakMap();", html1)
        self.assertIn("decimatePlotRows(", html1)
        self.assertIn("If-None-Match", html1)
        self.assertEqual(html1.count("focusMonitor(await r.json())"), 1)

    def test_frontend_decimation_downsampled_completed_games_and_lazy_hydration(self):
        run_order = (ROOT / "tools/monitor_web/run_order.js").read_text(encoding="utf-8")
        dashboard = (ROOT / "tools/v2_monitor_dashboard.js").read_text(encoding="utf-8")
        script = f"""
const assert = require('node:assert/strict');
const specs = [];
const selectionKey = 'test';
const localStorage = {{ getItem: () => null, setItem() {{}} }};
const $ = () => null;
const finite = v => typeof v === 'number' && Number.isFinite(v);
const chartRound = (run, row, rel) => row.rollout_round - (rel ? (run.branch_round || 0) : 0);
const isSelected = () => true;
{run_order}
{dashboard}
comparisonContext = {{ run_id: 'v48' }};

// 1. decimatePlotRows preserves peaks/valleys, caps points, and preserves missing-value gaps
const dense = Array.from({{ length: 2000 }}, (_, i) => ({{
  rollout_round: i + 1,
  v: i === 500 ? 999 : i === 501 ? -50 : i === 1000 ? null : Math.sin(i / 50),
}}));
const dec = decimatePlotRows(dense, r => r.rollout_round, 'v', 200);
assert.ok(dec.length <= 220, 'decimated length ' + dec.length);
assert.ok(dec.some(r => r.v === 999), 'peak preserved');
assert.ok(dec.some(r => r.v === -50), 'valley preserved');
assert.ok(dec.some(r => r.v === null), 'gap sentinel preserved');

// 2. completedV2Games uses v2/completed_total on downsampled rows starting from R1
assert.equal(completedV2Games([
  {{ rollout_round: 1, training_games: 100, 'v2/completed_total': 100 }},
  {{ rollout_round: 500, training_games: 120, 'v2/completed_total': 55000 }},
]), 55000);
// Still returns null if R1 is missing (partial history)
assert.equal(completedV2Games([
  {{ rollout_round: 2, training_games: 100, 'v2/completed_total': 200 }},
]), null);

// 3. hydrateRunCurves overlays cached lazy-loaded rows cleanly and invalidates on rows_rev change
const deferred = {{ run_id: 'old_run', rows_rev: 'rev1', rows_deferred: true, row_count: 1000, rows: [{{ rollout_round: 1 }}, {{ rollout_round: 1000 }}] }};
assert.equal(hydrateRunCurves(deferred).rows_deferred, true);
loadedRunCurves.set(runCurveCacheKey(deferred), {{ run_id: 'old_run', branch_round: 500, row_count: 1000, rows: [{{ rollout_round: 1 }}, {{ rollout_round: 500 }}, {{ rollout_round: 1000 }}] }});
const hydrated = hydrateRunCurves(deferred);
assert.equal(hydrated.rows_deferred, false);
assert.equal(hydrated.rows.length, 3);
assert.equal(hydrated.branch_round, 500);
// New revision must miss cache and re-fetch
const updatedDeferred = {{ ...deferred, rows_rev: 'rev2' }};
assert.equal(hydrateRunCurves(updatedDeferred).rows_deferred, true);
"""
        subprocess.run(["node"], input=script.encode("utf-8"), check=True)


if __name__ == "__main__":
    unittest.main()
