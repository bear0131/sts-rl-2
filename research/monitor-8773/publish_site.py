"""Publish sanitized 8773 metrics from Bigfish to the public training Site."""
import argparse
from contextlib import contextmanager
import fcntl
import gzip
import hashlib
import json
import os
import subprocess
import sys
import time
import zlib
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools import report_monitor_publisher as monitor
from tools.monitor_catalog import CATALOG_VERSION, build_inventory_catalog

SITE = "https://sts-rl-2-training-metrics.bear0131188746.chatgpt.site"
ACCESS = Path.home() / ".config/sts-training-metrics/access.json"
STATE = Path("/var/lib/sts-training-metrics/snapshot")
HISTORY = STATE.parent / "history-cache"
HOST = "BJ4-5090"


@contextmanager
def cache_lock(*, exclusive: bool):
    lock_path = HISTORY.parent / ".history-cache.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def write_live_curves_atomic(out_dir: Path, curves: dict) -> bytes:
    """Atomically write curves.json + manifest.json without rewriting unchanged trajectories."""
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(curves, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    tmp = out_dir / "curves.json.tmp"
    tmp.write_bytes(raw)
    os.replace(tmp, out_dir / "curves.json")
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
    mtmp = out_dir / "manifest.json.tmp"
    mtmp.write_text(json.dumps(manifest, ensure_ascii=False, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    os.replace(mtmp, out_dir / "manifest.json")
    return raw

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None

def upload(endpoint, run_id, raw, access):
    req = urllib.request.Request(SITE + endpoint, data=gzip.compress(raw, compresslevel=3), method="PUT", headers={
        "Authorization": "Bearer " + access["writer"],
        "X-Monitor-Run": run_id,
        "Content-Type": "application/gzip",
        "User-Agent": "STS-RL-2-monitor/1.0",
    })
    with urllib.request.build_opener(NoRedirect).open(req, timeout=40) as res:
        if res.status != 204:
            raise RuntimeError(f"Unexpected upload response {res.status}")

def upload_inventories(inventories, access, *, force=False):
    # A local snapshot may exist after a failed PUT. Only acknowledge HTTP 204.
    path = HISTORY / "uploaded.json"
    receipts = json.loads(path.read_bytes()) if path.exists() else {}
    for rid, inv in inventories.items():
        raw = json.dumps(inv, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
        digest = hashlib.sha256(raw).hexdigest()
        if not force and receipts.get(rid) == digest:
            continue
        upload("/api/monitor/trajectories/" + rid, rid, raw, access)
        receipts[rid] = digest
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(receipts))
        tmp.replace(path)


def read_previous(root):
    if not (root / "curves.json").is_file():
        return {}, {}
    curves = json.loads((root / "curves.json").read_text())
    runs = [*curves.pop("comparisons", []), curves]
    curves.pop("history_catalog", None)
    curves.pop("default_monitor_run", None)
    inv = {}
    for run in runs:
        path = root / "trajectories" / (run["run_id"] + ".json")
        if run.get("inventory_available") and path.is_file():
            inv[run["run_id"]] = json.loads(path.read_text())
    return {run["run_id"]: run for run in runs}, inv

def refresh(*, live=False):
    specs = monitor.DEFAULT_BEIJING_RUNS
    with cache_lock(exclusive=False):
        root = HISTORY if (HISTORY / "curves.json").exists() else STATE
        previous, inventories = read_previous(root)
    if live and not previous:
        raise RuntimeError("Run --history first to seed the comparison cache")
    projected = []
    available = {}
    starts = {}
    missing_start_dirs = [
        s["directory"]
        for idx, s in enumerate(specs)
        if not previous.get(s["run_id"], {}).get("training_start_bjt")
        and (not live or idx == 0 or previous.get(s["run_id"], {}).get("training_activity", {}).get("state") == "running")
    ]
    if missing_start_dirs:
        starts = monitor._detect_start_epoch_remote(
            HOST, monitor.DEFAULT_BJ4_SSH_CONFIG, specs[0]["python"], missing_start_dirs
        )
    for idx, spec in enumerate(specs):
        rid = spec["run_id"]
        old = previous.get(rid, {})
        last_check = old.get("training_activity", {}).get("checked_at", 0)
        run = old
        running = old.get("training_activity", {}).get("state") == "running"
        due = not old.get("archived") or time.time() - last_check >= 600
        if idx == 0 or running or (not live and due):
            try:
                run = monitor.fetch_beijing_run(spec, host_alias=HOST, ssh_config=monitor.DEFAULT_BJ4_SSH_CONFIG,
                    start_bjt=old.get("training_start_bjt") or monitor._format_bjt(starts.get(spec["directory"])))
            except (RuntimeError, ValueError, OSError, EOFError, zlib.error, subprocess.TimeoutExpired) as error:
                if live and idx == 0:
                    # Do not re-stamp stale history as a successful live poll.
                    raise
                print(f"{rid}: collection failed ({type(error).__name__})", flush=True)
                if not old:
                    continue
                run = dict(old, archived=False, training_activity={"state":"unknown","source":"ranks","checked_at":last_check})
        if live and idx == 0 and not run.get("rows"):
            raise RuntimeError("No current training rows")
        if not run.get("rows"):
            continue
        inv = inventories.get(rid)
        saved = min((r.get("saved_round", 0) for r in run["ranks"]), default=0)
        if inv and inv["rollout_round"] > saved:
            inv = None
        inv_terminal_mismatch = bool(
            inv and inv.get("terminal_count", 0) != sum(1 for r in (inv.get("rows") or []) if r.get("terminal"))
        )
        if not live and saved and (not inv or inv["rollout_round"] != saved or inv_terminal_mismatch):
            try:
                current = monitor.fetch_beijing_inventory(spec, run, host_alias=HOST, ssh_config=monitor.DEFAULT_BJ4_SSH_CONFIG, max_rows=128)
                inv = current or inv
            except (RuntimeError, ValueError, OSError, subprocess.TimeoutExpired) as error:
                print(f"{rid}: inventory unavailable ({type(error).__name__})", flush=True)
        if inv:
            if not live and (inv.get("catalog") or {}).get("catalog_version") != CATALOG_VERSION:
                inv = monitor.sanitize_public_payload(
                    {**inv, "catalog": build_inventory_catalog(inv.get("rows") or [], inv.get("catalog"))}
                )
            available[rid] = inv
        if run is old:
            projected.append(run)
            continue
        # Keep checkpoint means and archive-only evaluations on matching rounds.
        # Old rows may include a stitched parent. Never copy its cumulative counts.
        cached = {r["rollout_round"]: r for r in old.get("rows", [])}
        for row in run["rows"]:
            before = cached.get(row["rollout_round"], {})
            if before.get("global_timesteps") != row.get("global_timesteps"):
                continue
            for key, value in before.items():
                if key.startswith("v2/inventory_") and row["rollout_round"] <= saved:
                    row.setdefault(key, value)
                if live and key.startswith("v2/eval_") and row.get(key) is None:
                    row[key] = value
        projected.append(run)
    if live:
        # The slow collector has already merged static archives and historical evals.
        known = {s["run_id"] for s in specs}
        projected.extend(run for rid, run in previous.items() if rid not in known)
        available.update({rid: inv for rid, inv in inventories.items() if rid not in known})
    else:
        projected = monitor.reconcile_live_and_archived(projected, monitor.load_archived_runs())
    projected = monitor.stitch_branch_lineage(projected, specs)
    catalog = monitor.load_history_catalog(available_runs=projected)
    curves = monitor.build_public_bundle(projected, available, history_catalog=catalog)
    return curves, available


def main():
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--existing", action="store_true", help="Force re-upload of the on-disk snapshot")
    modes.add_argument("--history", action="store_true", help="Refresh history and inventories without publishing curves")
    modes.add_argument("--live", action="store_true", help="Refresh current runs against cached history")
    args = parser.parse_args()
    start = time.monotonic()
    access = json.loads(ACCESS.read_text())
    if args.existing:
        with cache_lock(exclusive=False):
            _, state_invs = read_previous(STATE)
            _, hist_invs = read_previous(HISTORY) if (HISTORY / "curves.json").exists() else ({}, {})
            inventories = {**state_invs, **hist_invs}
        curves = json.loads((STATE / "curves.json").read_text())
        for rid, inv in inventories.items():
            if (inv.get("catalog") or {}).get("catalog_version") != CATALOG_VERSION:
                inventories[rid] = monitor.sanitize_public_payload(
                    {**inv, "catalog": build_inventory_catalog(inv.get("rows") or [], inv.get("catalog"))}
                )
    else:
        curves, inventories = refresh(live=args.live)
    collected = time.monotonic()
    raw = None
    if args.live:
        raw = write_live_curves_atomic(STATE, curves)
    else:
        with cache_lock(exclusive=True):
            upload_inventories(inventories, access, force=args.existing)
            root = HISTORY if args.history else STATE
            monitor.write_bundle_atomic(root, curves, inventories)
            if not args.history:
                raw = (root / "curves.json").read_bytes()
    ready = time.monotonic()
    if not args.history:
        upload("/api/monitor/curves", curves["run_id"], raw, access)
    print("Cached" if args.history else "Published", curves["run_id"], "R" + str(curves["rows"][-1]["rollout_round"]),
          "collected", curves["training_activity"]["checked_at"], "inventories", len(inventories),
          f"collect_s={collected-start:.2f} prepare_s={ready-collected:.2f} publish_s={time.monotonic()-ready:.2f}",
          flush=True)

if __name__ == "__main__":
    main()
