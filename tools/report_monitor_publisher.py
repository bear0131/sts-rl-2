"""Collect, sanitize, publish, and preview live STS-RL training monitor snapshots.

Designed to run on any host that can read training logs (such as bigfish-us),
independent of 8773, and feed a read-only same-origin report-site monitor UI.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone, timedelta
import gzip
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import inspect
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.monitor_catalog import build_inventory_catalog
from tools.stage2_inventories import inventory_means, read_checkpoint_inventories
from tools.stage2_monitor import project, read_remote
from tools.token_monitor import dashboard_html

BJT = timezone(timedelta(hours=8))

DEFAULT_SITE = "https://sts-rl-2-agy-reports.bear0131188746.chatgpt.site"
DEFAULT_KEY_FILE = Path.home() / ".config/sts-agy-reports/writer"
DEFAULT_BJ4_SSH_CONFIG = Path.home() / ".ssh/agy-bj4.conf"

# Strict public sanitization rules (mirrors tools/agy_session_reports.py boundaries)
_SENSITIVE_RE = re.compile(
    r"(?i)-----BEGIN [^-]*PRIVATE KEY|(?:authorization|cookie)\s*:|"
    r"(?:password|passwd|api[_-]?key|access[_-]?token|secret|密码|密钥)\s*[:=：]|"
    r"(?:https?|ssh)://[^\s/]+@|[?&](?:token|key|signature|sig)=|"
    r"(?:gh[pousr]_|github_pat_|sk-|AKIA|ASIA|ya29\.|Bearer\s+)[A-Za-z0-9._-]{12,}"
)
_IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_ABS_PATH_RE = re.compile(r"(?:/root|/home|/Users|/opt|/etc|/var|/tmp)/[^\s'\",;)}\]]+")
_SSH_CMD_RE = re.compile(r"(?i)\b(?:ssh(?:pass)?|scp|sftp)\s+[^\n]*(?:@|\s-[piF]\s)")

# Default Beijing Stage 2 runs (v31 live primary + v30/v29/v28/v27/v26/v25b/v25/v24/v23/v22 historical comparisons)
DEFAULT_BEIJING_RUNS = (
    {
        "run_id": "stage2_ddp4_v31_600m_512h_16st_uregfix_ppo",
        "directory": "/root/autodl-tmp/sts-rl-2-v23/runs/stage2_ddp4_v31_600m_512h_16st_uregfix_ppo",
        "label": "北京 v31 600M 16步/轮+512长视野+上层正则修复",
        "short_name": "北京 v31 16st",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/autodl-tmp/sts-rl-2-v23/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "stage2_ddp4_v30_600m_512h_2048e_slotgrp_cmap_ppo",
        "directory": "/root/autodl-tmp/sts-rl-2-v23/runs/stage2_ddp4_v30_600m_512h_2048e_slotgrp_cmap_ppo",
        "label": "北京 v30 600M 64步/轮(停R230)",
        "short_name": "北京 v30(停)",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/autodl-tmp/sts-rl-2-v23/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "stage2_ddp4_v29_600m_slotgrp_cmap_2048e_ppo",
        "directory": "/root/autodl-tmp/sts-rl-2-v23/runs/stage2_ddp4_v29_600m_slotgrp_cmap_2048e_ppo",
        "label": "北京 v29 600M H=128(停R240)",
        "short_name": "北京 v29(停)",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/autodl-tmp/sts-rl-2-v23/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "stage2_ddp4_v28_600m_shared128_pema_ppo",
        "directory": "/root/autodl-tmp/sts-rl-2-v23/runs/stage2_ddp4_v28_600m_shared128_pema_ppo",
        "label": "北京 v28 600M 共享128线+PEMA",
        "short_name": "北京 v28 600M",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/autodl-tmp/sts-rl-2-v23/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "stage2_ddp4_v27_600m_decoupled_linear_ppo",
        "directory": "/root/autodl-tmp/sts-rl-2-v23/runs/stage2_ddp4_v27_600m_decoupled_linear_ppo",
        "label": "北京 v27 600M 解耦(停R128)",
        "short_name": "北京 v27(停)",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/autodl-tmp/sts-rl-2-v23/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "stage2_ddp4_v26_600m_balanced_meta_ppo",
        "directory": "/root/autodl-tmp/sts-rl-2-v23/runs/stage2_ddp4_v26_600m_balanced_meta_ppo",
        "label": "北京 v26 600M 共享主干(停R126)",
        "short_name": "北京 v26(停)",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/autodl-tmp/sts-rl-2-v23/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "stage2_ddp4_v25b_high_density_ema_pure_ppo",
        "directory": "/root/autodl-tmp/sts-rl-2-v23/runs/stage2_ddp4_v25b_high_density_ema_pure_ppo",
        "label": "北京 v25b 高频稳态 EMA",
        "short_name": "北京 v25b 高频稳态",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/autodl-tmp/sts-rl-2-v23/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "stage2_ddp4_v25_high_density_ema_pure_ppo",
        "directory": "/root/autodl-tmp/sts-rl-2-v23/runs/stage2_ddp4_v25_high_density_ema_pure_ppo",
        "label": "北京 v25 高频(停R118)",
        "short_name": "北京 v25(停)",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/autodl-tmp/sts-rl-2-v23/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "stage2_ddp4_v24_hlgauss_pure_ppo",
        "directory": "/root/autodl-tmp/sts-rl-2-v23/runs/stage2_ddp4_v24_hlgauss_pure_ppo",
        "label": "北京 v24 HL-Gauss",
        "short_name": "北京 v24 HL-Gauss",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/autodl-tmp/sts-rl-2-v23/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "stage2_ddp4_v23_pure_ppo_24h",
        "directory": "/root/autodl-tmp/sts-rl-2-v23/runs/stage2_ddp4_v23_pure_ppo_24h",
        "label": "北京 v23 Softplus",
        "short_name": "北京 v23 Softplus",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/autodl-tmp/sts-rl-2-v23/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
    {
        "run_id": "stage2_ddp4_v2aligned_pure_ppo_24h",
        "directory": "/root/autodl-tmp/sts-rl-2-v22/runs/stage2_ddp4_v2aligned_pure_ppo_24h",
        "label": "北京 v22 四卡纯 PPO",
        "short_name": "北京 v22 纯 PPO",
        "ascension": 20,
        "python": "/root/miniconda3/bin/python",
        "native_dir": "/root/autodl-tmp/sts-rl-2-v22/build",
        "native_preload": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
    },
)


def _format_bjt(epoch_sec: float | None) -> str | None:
    if epoch_sec is None or epoch_sec <= 0:
        return None
    return datetime.fromtimestamp(float(epoch_sec), tz=BJT).strftime("%Y-%m-%dT%H:%M")


def sanitize_text(value: str) -> str:
    """Strip credentials, IPv4 addresses, SSH lines, and internal filesystem paths."""
    if _SENSITIVE_RE.search(value) or _SSH_CMD_RE.search(value):
        return "[redacted]"
    cleaned = _IPV4_RE.sub("[ip]", value)
    cleaned = _ABS_PATH_RE.sub("[path]", cleaned)
    return cleaned


def sanitize_public_payload(obj):
    """Recursively sanitize a monitor JSON object before public publication."""
    if isinstance(obj, str):
        return sanitize_text(obj)
    if isinstance(obj, list):
        return [sanitize_public_payload(item) for item in obj]
    if isinstance(obj, dict):
        out = {}
        for key, val in obj.items():
            # Never emit internal error strings, SSH config, or raw filesystem paths
            if key in ("poll_error", "ssh", "root", "directory", "native_dir", "native_preload", "python"):
                if key == "poll_error":
                    out[key] = None
                continue
            out[key] = sanitize_public_payload(val)
        return out
    return obj


def _ssh_base(host_alias: str, ssh_config: Path) -> list[str]:
    cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15"]
    if ssh_config and ssh_config.is_file():
        cmd.extend(["-F", str(ssh_config)])
    cmd.append(host_alias)
    return cmd


def _detect_start_epoch_remote(host_alias: str, ssh_config: Path, python_bin: str, directories: list[str]) -> dict[str, float | None]:
    """Read earliest training timestamp per run directory in a single SSH call."""
    script = (
        "import json, os\n"
        "from pathlib import Path\n"
        f"dirs = {directories!r}\n"
        "out = {}\n"
        "for d in dirs:\n"
        "    p = Path(d)\n"
        "    if not p.is_dir():\n"
        "        out[d] = None\n"
        "        continue\n"
        "    cands = []\n"
        "    for name in ('stage2_r010.pt', 'stage2_r020.pt', 'rounds.jsonl', 'train.log', 'history.json'):\n"
        "        f = p / name\n"
        "        if f.is_file():\n"
        "            st = f.stat()\n"
        "            cands.append(st.st_mtime)\n"
        "    out[d] = min(cands) if cands else p.stat().st_mtime\n"
        "print(json.dumps(out))\n"
    )
    proc = subprocess.run(
        [*_ssh_base(host_alias, ssh_config), python_bin, "-"],
        input=script.encode(),
        capture_output=True,
        timeout=25,
    )
    if proc.returncode != 0:
        return {}
    return json.loads(proc.stdout)


def fetch_beijing_run(
    run_spec: dict,
    *,
    host_alias: str = "BJ4-5090",
    ssh_config: Path = DEFAULT_BJ4_SSH_CONFIG,
    start_bjt: str | None = None,
) -> dict:
    """Fetch and project one Beijing Stage 2 run via tools.stage2_monitor."""
    src = inspect.getsource(read_remote)
    script = f"{src}\nimport json\nprint(json.dumps(read_remote({run_spec['directory']!r})))\n"
    proc = subprocess.run(
        [*_ssh_base(host_alias, ssh_config), run_spec["python"], "-"],
        input=script.encode(),
        capture_output=True,
        timeout=35,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Failed to read {run_spec['run_id']} from {host_alias}")
    raw = json.loads(proc.stdout)
    checked_at = time.time()
    ref = {
        "run_id": run_spec["run_id"],
        "label": run_spec["label"],
        "ascension": int(run_spec.get("ascension", 20)),
    }
    projected = project(ref, raw)
    alive_flags = [bool(r.get("alive")) for r in projected.get("ranks", [])]
    is_running = bool(alive_flags) and any(alive_flags)
    activity = {
        "state": "running" if is_running else "stopped",
        "source": "ranks" if is_running else "archive",
        "checked_at": checked_at,
    }
    projected["training_activity"] = activity
    projected["training_short_name"] = run_spec.get("short_name") or run_spec["label"]
    if start_bjt:
        projected["training_start_bjt"] = start_bjt
    projected["archived"] = not is_running
    projected["inventory_available"] = False
    return projected


def fetch_beijing_inventory(
    run_spec: dict,
    projected: dict,
    *,
    host_alias: str = "BJ4-5090",
    ssh_config: Path = DEFAULT_BJ4_SSH_CONFIG,
    max_rows: int = 128,
) -> dict | None:
    """Extract sanitized on-demand deck/relic inventory snapshot for the latest committed checkpoint."""
    ranks = projected.get("ranks") or []
    saved = min((int(r.get("saved_round") or 0) for r in ranks), default=0)
    if saved <= 0 or saved > len(projected.get("rows") or []):
        return None
    world = len(ranks)
    preload = f"export LD_PRELOAD={shlex.quote(run_spec['native_preload'])}\n" if run_spec.get("native_preload") else ""
    native_dir = shlex.quote(run_spec["native_dir"])
    src = inspect.getsource(read_checkpoint_inventories)
    script = (
        f"{preload}"
        "export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1\n"
        f"export PYTHONPATH={native_dir}\n"
        f"nice -n 15 {shlex.quote(run_spec['python'])} - <<'PY_INV'\n"
        f"{src}\n"
        "import gzip, json, sys\n"
        f"data = read_checkpoint_inventories({run_spec['directory']!r}, {saved}, {world})\n"
        "sys.stdout.buffer.write(gzip.compress(json.dumps(data, separators=(',', ':')).encode(), compresslevel=1))\n"
        "PY_INV\n"
    )
    proc = subprocess.run(
        [*_ssh_base(host_alias, ssh_config), "bash", "-se"],
        input=script.encode(),
        capture_output=True,
        timeout=90,
    )
    if proc.returncode != 0:
        return None
    data = json.loads(gzip.decompress(proc.stdout))
    all_rows = data["rows"]
    means = inventory_means(all_rows)
    if 0 < saved <= len(projected["rows"]) and projected["rows"][saved - 1]["rollout_round"] == saved:
        projected["rows"][saved - 1].update({"v2/inventory_" + k: v for k, v in means.items()})
    # Sort so highest-floor & live runs appear first, then cap row count for fast web loading
    sampled = sorted(
        all_rows,
        key=lambda r: (bool(r.get("terminal")), -(r.get("floor") or 0), r.get("rank", 0), r.get("slot", 0)),
    )[:max_rows]
    now = time.time()
    return sanitize_public_payload(
        {
            "schema_version": 2,
            "kind": "v2_training_inventories",
            "run_id": projected["run_id"],
            "label": f"A{projected['ascension']} · {projected['label']}",
            "rollout_round": saved,
            "global_step": projected["rows"][saved - 1]["global_timesteps"],
            "captured_at": data["captured_at"],
            "updated_at": now,
            "present_ranks": list(range(world)),
            "total_ranks": world,
            "complete": True,
            "last_complete_round": saved,
            "total_snapshot_slots": len(all_rows),
            "rows": sampled,
            "terminal_count": sum(1 for r in all_rows if r.get("terminal")),
            "checkpoint_snapshot": True,
            "stale": not any(bool(r.get("alive")) for r in ranks),
            "catalog": build_inventory_catalog(sampled, data.get("catalog")),
        }
    )


def select_default_run(runs: list[dict]) -> dict:
    """Pick latest-started running training; fall back to latest-started archived training."""
    if not runs:
        raise ValueError("No training runs available")

    def _sort_key(run: dict) -> tuple[int, str, int]:
        state = (run.get("training_activity") or {}).get("state")
        is_running = 1 if state == "running" else 0
        start = str(run.get("training_start_bjt") or "")
        rounds = len(run.get("rows") or [])
        return (is_running, start, rounds)

    return max(runs, key=_sort_key)


def build_public_bundle(
    runs: list[dict],
    inventories: dict[str, dict] | None = None,
) -> dict:
    """Assemble the top-level 8773-compatible curves payload from projected runs."""
    inventories = inventories or {}
    enriched = []
    for run in runs:
        copy = dict(run)
        copy["inventory_available"] = copy["run_id"] in inventories
        enriched.append(copy)
    primary = select_default_run(enriched)
    comparisons = [r for r in enriched if r["run_id"] != primary["run_id"]]
    # Order comparisons newest-started first
    comparisons.sort(key=lambda r: str(r.get("training_start_bjt") or ""), reverse=True)
    payload = dict(primary)
    payload["default_monitor_run"] = primary["run_id"]
    payload["comparisons"] = comparisons
    payload["updated_at"] = time.time()
    return sanitize_public_payload(payload)


def collect_live_bundle(
    *,
    host_alias: str = "BJ4-5090",
    ssh_config: Path = DEFAULT_BJ4_SSH_CONFIG,
    run_specs: tuple[dict, ...] = DEFAULT_BEIJING_RUNS,
    with_inventories: bool = False,
    max_inventory_rows: int = 128,
) -> tuple[dict, dict[str, dict]]:
    """Collect real runs (and optional latest-checkpoint inventories) from BJ4-5090."""
    starts = _detect_start_epoch_remote(
        host_alias,
        ssh_config,
        run_specs[0]["python"],
        [s["directory"] for s in run_specs],
    )
    projected_runs: list[dict] = []
    inventories: dict[str, dict] = {}
    for spec in run_specs:
        start_bjt = _format_bjt(starts.get(spec["directory"]))
        try:
            proj = fetch_beijing_run(
                spec,
                host_alias=host_alias,
                ssh_config=ssh_config,
                start_bjt=start_bjt,
            )
        except RuntimeError:
            continue
        if with_inventories:
            inv = fetch_beijing_inventory(
                spec,
                proj,
                host_alias=host_alias,
                ssh_config=ssh_config,
                max_rows=max_inventory_rows,
            )
            if inv is not None:
                inventories[proj["run_id"]] = inv
        projected_runs.append(proj)
    curves = build_public_bundle(projected_runs, inventories)
    return curves, inventories


def write_bundle_atomic(out_dir: Path, curves: dict, inventories: dict[str, dict]) -> None:
    """Atomically write curves.json, trajectories/<run_id>.json, and manifest.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    traj_dir = out_dir / "trajectories"
    traj_dir.mkdir(parents=True, exist_ok=True)

    def _atomic_write(path: Path, data: dict) -> None:
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        os.replace(tmp, path)

    for run_id, inv in inventories.items():
        _atomic_write(traj_dir / f"{run_id}.json", inv)
    _atomic_write(out_dir / "curves.json", curves)
    manifest = {
        "updated_at": curves.get("updated_at"),
        "default_monitor_run": curves.get("default_monitor_run"),
        "runs": [
            {
                "run_id": r["run_id"],
                "label": r.get("label"),
                "state": (r.get("training_activity") or {}).get("state"),
                "rounds": len(r.get("rows") or []),
                "inventory_available": bool(r.get("inventory_available")),
            }
            for r in [curves, *curves.get("comparisons", [])]
        ],
    }
    _atomic_write(out_dir / "manifest.json", manifest)


def publish_bundle_http(
    site_url: str,
    key_file: Path,
    curves: dict,
    inventories: dict[str, dict],
    timeout: int = 20,
) -> list[tuple[str, int]]:
    """Publish curves and per-run inventories via authenticated PUT requests."""
    token = key_file.read_text(encoding="utf-8").strip()
    base = site_url.rstrip("/")
    results: list[tuple[str, int]] = []

    def _put(path: str, data: dict) -> int:
        body = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        req = urllib.request.Request(
            base + path,
            data=body,
            method="PUT",
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json; charset=utf-8",
            },
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return int(resp.status)

    for run_id, inv in inventories.items():
        ep = f"/api/monitor/trajectories/{urllib.parse.quote(run_id, safe='')}"
        results.append((ep, _put(ep, inv)))
    results.append(("/api/monitor/curves", _put("/api/monitor/curves", curves)))
    return results


def _serve_local_preview(bundle_dir: Path, template_root: Path, port: int) -> None:
    """Serve live snapshots against the repo's monitor frontend for desktop/mobile QA."""
    ws_css = (ROOT / "tools/monitor_web/workspace.css").read_text(encoding="utf-8")
    inv_js = (ROOT / "tools/monitor_web/inventory.js").read_text(encoding="utf-8")
    tpl_train = (template_root / "templates/training.html").read_text(encoding="utf-8")
    tpl_traj = (template_root / "templates/trajectories.html").read_text(encoding="utf-8")
    rendered_index = dashboard_html(tpl_train).replace("<body>", '<body data-report-site="true">', 1)

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: bytes, mime: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", f"{mime}; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlsplit(self.path)
            query = urllib.parse.parse_qs(parsed.query)
            if parsed.path in ("/api/state", "/api/curves", "/api/monitor/curves"):
                p = bundle_dir / "curves.json"
                if not p.is_file():
                    self.send_error(404)
                    return
                self._send(200, p.read_bytes(), "application/json")
                return
            if parsed.path in ("/api/trajectories", "/api/monitor/trajectories"):
                run_id = (query.get("run") or [""])[0]
                if not re.fullmatch(r"[A-Za-z0-9._-]+", run_id):
                    self.send_error(400)
                    return
                p = bundle_dir / "trajectories" / f"{run_id}.json"
                if not p.is_file():
                    self.send_error(404)
                    return
                self._send(200, p.read_bytes(), "application/json")
                return
            if parsed.path in ("/", "/index.html", "/monitor"):
                self._send(200, rendered_index.encode("utf-8"), "text/html")
                return
            if parsed.path in ("/trajectories", "/trajectories.html"):
                run_id = (query.get("run") or [""])[0]
                back_keys = ("from", "run", "compare", "group", "range", "axis", "q", "y")
                back_q = {k: query[k][0] for k in back_keys if k in query}
                back_href = "/?" + urllib.parse.urlencode(back_q) if back_q else "/"
                data_url = "/api/trajectories?" + urllib.parse.urlencode({"run": run_id})
                page = (
                    tpl_traj.replace('href="/"', 'id="back-curves" href="' + escape(back_href, quote=True) + '"', 1)
                    .replace("'/api/trajectories'", json.dumps(data_url))
                    .replace('"/api/trajectories"', json.dumps(data_url))
                    .replace("</style>", f"</style><style>{ws_css}</style>", 1)
                    .replace("filter();notice(value);", "restoreDeckFilters();filter();notice(value);")
                    .replace("refresh();setInterval", "document.body.dataset.reportSite='true';\n" + inv_js + "\nrefresh();setInterval")
                )
                self._send(200, page.encode("utf-8"), "text/html")
                return
            self.send_error(404)

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as httpd:
        print(f"Report monitor preview: http://127.0.0.1:{httpd.server_port}/", flush=True)
        httpd.serve_forever()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Collect, sanitize, and publish STS-RL training monitor snapshots.")
    parser.add_argument("--host", default="BJ4-5090", help="SSH host alias for Beijing training server.")
    parser.add_argument("--ssh-config", type=Path, default=DEFAULT_BJ4_SSH_CONFIG)
    parser.add_argument("--write-dir", type=Path, default=None, help="Directory to write curves.json and trajectories/.")
    parser.add_argument("--publish-site", default=None, help="Report site base URL for authenticated PUT publishing.")
    parser.add_argument("--key-file", type=Path, default=DEFAULT_KEY_FILE)
    parser.add_argument("--with-inventories", action="store_true", help="Also collect latest-checkpoint deck/relic snapshots.")
    parser.add_argument("--max-inventory-rows", type=int, default=128)
    parser.add_argument("--interval", type=int, default=0, help="Repeat every N seconds (0 = single run).")
    parser.add_argument("--serve-dir", type=Path, default=None, help="Serve a local report-site preview from DIR.")
    parser.add_argument("--template-root", type=Path, default=None, help="Directory containing templates/ for --serve-dir.")
    parser.add_argument("--port", type=int, default=18774)
    args = parser.parse_args(argv)

    if args.serve_dir:
        if not args.template_root:
            parser.error("--template-root is required with --serve-dir")
        _serve_local_preview(args.serve_dir, args.template_root, args.port)
        return 0

    while True:
        curves, inventories = collect_live_bundle(
            host_alias=args.host,
            ssh_config=args.ssh_config,
            with_inventories=args.with_inventories,
            max_inventory_rows=args.max_inventory_rows,
        )
        if args.write_dir:
            write_bundle_atomic(args.write_dir, curves, inventories)
        if args.publish_site:
            statuses = publish_bundle_http(args.publish_site, args.key_file, curves, inventories)
            print("Published:", statuses, flush=True)
        summary = [
            f"{r['run_id']}:R{len(r.get('rows') or [])}({(r.get('training_activity') or {}).get('state')})"
            for r in [curves, *curves.get("comparisons", [])]
        ]
        print(f"default={curves['default_monitor_run']} | " + " | ".join(summary), flush=True)
        if args.interval <= 0:
            break
        time.sleep(args.interval)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
