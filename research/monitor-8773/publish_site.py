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
                "rounds": int(r.get("row_count") or len(r.get("rows") or [])),
                "inventory_available": bool(r.get("inventory_available")),
            }
            for r in [curves, *curves.get("comparisons", [])]
        ],
    }
    mtmp = out_dir / "manifest.json.tmp"
    mtmp.write_text(json.dumps(manifest, ensure_ascii=False, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    os.replace(mtmp, out_dir / "manifest.json")
    return raw


def write_run_curves_atomic(out_dir: Path, run_curves: dict[str, dict]) -> None:
    """Write per-run compacted curve snapshots under out_dir/run-curves/<run_id>.json."""
    rc_dir = out_dir / "run-curves"
    rc_dir.mkdir(parents=True, exist_ok=True)
    for rid, payload in run_curves.items():
        raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
        path = rc_dir / f"{rid}.json"
        if path.is_file() and path.read_bytes() == raw:
            continue
        tmp = path.with_suffix(".json.tmp")
        tmp.write_bytes(raw)
        os.replace(tmp, path)


def write_trajectory_atomic(root: Path, rid: str, inv: dict) -> None:
    """Atomically write a single run's trajectory inventory JSON without touching other runs."""
    traj_dir = root / "trajectories"
    traj_dir.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(inv, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    tmp = traj_dir / f".{rid}.json.{os.getpid()}.tmp"
    tmp.write_bytes(raw)
    os.replace(tmp, traj_dir / f"{rid}.json")


def upload_run_curves(run_curves: dict[str, dict], access: dict, *, force: bool = False) -> int:
    """Upload changed per-run compacted curve objects with SHA-256 receipt deduplication."""
    path = HISTORY / "uploaded_run_curves.json"
    receipts = json.loads(path.read_bytes()) if path.exists() else {}
    uploaded = 0
    for rid, payload in run_curves.items():
        # Hash curve content excluding volatile updated_at so stopped runs upload once.
        stable = {k: v for k, v in payload.items() if k != "updated_at"}
        digest = hashlib.sha256(
            json.dumps(stable, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
        ).hexdigest()
        if not force and receipts.get(rid) == digest:
            continue
        raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
        upload("/api/monitor/run-curves/" + rid, rid, raw, access)
        receipts[rid] = digest
        uploaded += 1
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(receipts))
        tmp.replace(path)
    return uploaded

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

def reconcile_rolling_snapshots(inventories):
    """Run under the writer lock after the slow, unlocked remote collection."""
    for spec in monitor.DEFAULT_BEIJING_RUNS:
        rid = spec["run_id"]
        if not spec.get("rolling_latest") or rid not in inventories:
            continue
        file = HISTORY / "rolling-means" / (rid + ".json")
        pending = json.loads(file.read_bytes()) if file.is_file() else {}
        best = inventories[rid]
        for directory in (STATE, HISTORY):
            p = directory / "trajectories" / (rid + ".json")
            if not p.is_file():
                continue
            other = json.loads(p.read_bytes())
            if other["run_id"] != rid:
                raise ValueError("inventory belongs to a different run")
            if (other["rollout_round"], other.get("captured_at", 0)) > (
                    best["rollout_round"], best.get("captured_at", 0)):
                best = other
        # Retain the all-slot means of a late result even when the public
        # trajectory itself has moved forward. Never average the 128-row sample.
        for snapshot in (inventories[rid], best):
            if snapshot.get("slot_means"):
                pending[str(snapshot["rollout_round"])] = [snapshot["global_step"], snapshot["slot_means"]]
        if pending:
            file.parent.mkdir(parents=True, exist_ok=True)
            tmp = file.with_suffix(".tmp")
            tmp.write_text(json.dumps(pending, allow_nan=False, separators=(",", ":")))
            tmp.replace(file)
        inventories[rid] = best


def attach_rolling_means(run):
    file = HISTORY / "rolling-means" / (run["run_id"] + ".json")
    if not file.is_file():
        return
    means = json.loads(file.read_bytes())
    for row in run["rows"]:
        sample = means.get(str(row["rollout_round"]))
        if sample and sample[0] == row["global_timesteps"]:
            row.update({"v2/inventory_" + key: value for key, value in sample[1].items()})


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

def _strip_stitched_prefixes(runs: list[dict], specs: tuple[dict, ...]) -> list[dict]:
    """Replace entries in the owned list as we un-stitch them, releasing each expanded run."""
    parent_map = {str(s["run_id"]): str(s["parent_run_id"]) for s in specs if s.get("run_id") and s.get("parent_run_id")}
    present_ids = {str(r.get("run_id") or "") for r in runs}
    for i, run in enumerate(runs):
        rid = str(run.get("run_id") or "")
        br = int(run.get("branch_round") or 0)
        rows = run.get("rows") or []
        if parent_map.get(rid) in present_ids and br > 0 and rows and int(rows[0].get("rollout_round") or 0) <= br:
            base_row = next((r for r in rows if int(r.get("rollout_round") or 0) == br), None)
            own = []
            for r in rows:
                if int(r.get("rollout_round") or 0) <= br:
                    continue
                nr = monitor.compact_row_values(r)
                if base_row is not None:
                    for ck in ("v2/completed_total", "v2/heart_wins_total", "v2/truncated_total"):
                        if ck in nr and base_row.get(ck) is not None:
                            nr[ck] = max(0, int(nr[ck]) - int(base_row[ck]))
                own.append(nr)
            if own:
                runs[i] = {**run, "rows": own}
                continue
        runs[i] = {**run, "rows": [monitor.compact_row_values(r) for r in rows]}
    return runs


def refresh(*, live=False, changed_inventories=None, peak_lock=None):
    specs = monitor.DEFAULT_BEIJING_RUNS
    with cache_lock(exclusive=False):
        root = HISTORY if (HISTORY / "curves.json").exists() else STATE
        previous, inventories = read_previous(root)
        if live and specs:
            primary_rid = specs[0]["run_id"]
            if primary_rid not in inventories:
                for cand_root in (root, STATE):
                    cand_path = cand_root / "trajectories" / f"{primary_rid}.json"
                    if cand_path.is_file():
                        inventories[primary_rid] = json.loads(cand_path.read_text())
                        break
    if live and not previous:
        raise RuntimeError("Run --history first to seed the comparison cache")
    # History spends minutes polling remote runs. Only overlap this phase with
    # live refreshes. Never wait for the peak lock while holding cache_lock.
    if peak_lock is not None and not live:
        fcntl.flock(peak_lock, fcntl.LOCK_UN)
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
        # Display metadata belongs to the publisher even between archive refreshes.
        if spec.get("label"):
            run["label"] = spec["label"]
            run["training_short_name"] = spec.get("short_name") or spec["label"]
        inv = inventories.get(rid)
        saved = min((r.get("saved_round", 0) for r in run["ranks"]), default=0)
        if inv and saved > 0 and inv["rollout_round"] > saved:
            inv = None
        inv_terminal_mismatch = bool(
            inv and inv.get("terminal_count", 0) != sum(1 for r in (inv.get("rows") or []) if r.get("terminal"))
        )
        need_primary_live_inv = live and idx == 0 and (
            (not inv)
            or (saved > 0 and (inv["rollout_round"] < saved or inv_terminal_mismatch))
        )
        need_history_inv = (not live) and (
            (saved > 0 and (not inv or inv["rollout_round"] != saved or inv_terminal_mismatch))
            or (idx == 0 and not inv)
        )
        if need_primary_live_inv or need_history_inv:
            try:
                current = monitor.fetch_beijing_inventory(
                    spec,
                    run,
                    host_alias=HOST,
                    ssh_config=monitor.DEFAULT_BJ4_SSH_CONFIG,
                    max_rows=128,
                    allow_latest_rolling=(idx == 0 and saved <= 0),
                )
                if current is not None:
                    inv = current
                    if changed_inventories is not None:
                        changed_inventories[rid] = inv
            except (RuntimeError, ValueError, OSError, subprocess.TimeoutExpired) as error:
                print(f"{rid}: inventory unavailable ({type(error).__name__})", flush=True)
        if inv:
            if not live and (inv.get("catalog") or {}).get("catalog_version") != CATALOG_VERSION:
                inv = monitor.sanitize_public_payload(
                    {**inv, "catalog": build_inventory_catalog(inv.get("rows") or [], inv.get("catalog"))}
                )
            available[rid] = inv
        if spec.get("rolling_latest"):
            attach_rolling_means(run)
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
        if peak_lock is not None:
            fcntl.flock(peak_lock, fcntl.LOCK_EX)
        projected = monitor.reconcile_live_and_archived(projected, monitor.load_archived_runs())
    del previous
    projected = monitor.stitch_branch_lineage(projected, specs)
    catalog = monitor.load_history_catalog(available_runs=projected)
    curves = monitor.build_public_bundle(projected, available, history_catalog=catalog, consume_rows=True)
    return curves, available


def main():
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--existing", action="store_true", help="Force re-upload of the on-disk snapshot")
    modes.add_argument("--history", action="store_true", help="Refresh history and inventories without publishing curves")
    modes.add_argument("--live", action="store_true", help="Refresh current runs against cached history")
    args = parser.parse_args()
    # Serialize large JSON loads and lineage expansion through final writes.
    # Closing this independent lock also releases it on failure.
    HISTORY.parent.mkdir(parents=True, exist_ok=True)
    with (HISTORY.parent / ".publish-peak.lock").open("a+") as peak_lock:
        fcntl.flock(peak_lock, fcntl.LOCK_EX)
        publish(args, peak_lock)


def publish(args, peak_lock):
    start = time.monotonic()
    access = json.loads(ACCESS.read_text())
    if args.existing:
        with cache_lock(exclusive=False):
            _, state_invs = read_previous(STATE)
            _, hist_invs = read_previous(HISTORY) if (HISTORY / "curves.json").exists() else ({}, {})
            inventories = {**state_invs, **hist_invs}
        state_curves = json.loads((STATE / "curves.json").read_text())
        hist_by_id: dict[str, dict] = {}
        if (HISTORY / "curves.json").exists():
            raw_hist = json.loads((HISTORY / "curves.json").read_text())
            hist_runs = [
                {k: v for k, v in raw_hist.items() if k not in ("comparisons", "history_catalog", "default_monitor_run")},
                *raw_hist.get("comparisons", []),
            ]
            for r in monitor.stitch_branch_lineage(hist_runs, monitor.DEFAULT_BEIJING_RUNS):
                hist_by_id[str(r["run_id"])] = r
        rc_dir = STATE / "run-curves"

        def _hydrate_existing(run: dict) -> dict:
            rid = str(run["run_id"])
            if not run.get("rows_deferred"):
                return run
            rc_path = rc_dir / f"{rid}.json"
            if rc_path.is_file():
                rc = json.loads(rc_path.read_text())
                if rc.get("rows"):
                    return {**run, "rows": rc["rows"], "rows_deferred": False, "row_count": rc.get("row_count", run.get("row_count"))}
            if rid in hist_by_id and hist_by_id[rid].get("rows"):
                return {**run, "rows": hist_by_id[rid]["rows"], "rows_deferred": False, "row_count": len(hist_by_id[rid]["rows"])}
            raise RuntimeError(f"Cannot replay deferred run {rid}: full run-curves snapshot missing")

        # Keep STATE primary (newest live round/timestamp) and hydrate any deferred comparison rows.
        slim_curves_src = _hydrate_existing(
            {k: v for k, v in state_curves.items() if k not in ("comparisons", "history_catalog", "default_monitor_run")}
        )
        hydrated_comps = [_hydrate_existing(c) for c in state_curves.get("comparisons", [])]
        curves = {
            **slim_curves_src,
            "default_monitor_run": state_curves.get("default_monitor_run", slim_curves_src["run_id"]),
            "comparisons": hydrated_comps,
            "updated_at": state_curves.get("updated_at"),
        }
        if state_curves.get("history_catalog") is not None:
            curves["history_catalog"] = state_curves["history_catalog"]
        for rid, inv in inventories.items():
            if (inv.get("catalog") or {}).get("catalog_version") != CATALOG_VERSION:
                inventories[rid] = monitor.sanitize_public_payload(
                    {**inv, "catalog": build_inventory_catalog(inv.get("rows") or [], inv.get("catalog"))}
                )
    else:
        live_changed_invs = {} if args.live else None
        curves, inventories = refresh(live=args.live, changed_inventories=live_changed_invs, peak_lock=peak_lock)
    collected = time.monotonic()
    slim_curves, run_curves = monitor.split_public_curves_bundle(curves, retain_run_curves=not args.live)
    raw = None
    uploaded_rc = 0
    if args.live:
        if live_changed_invs:
            with cache_lock(exclusive=True):
                reconcile_rolling_snapshots(live_changed_invs)
                upload_inventories(live_changed_invs, access)
                for rid, inv in live_changed_invs.items():
                    write_trajectory_atomic(STATE, rid, inv)
                    if HISTORY.exists():
                        write_trajectory_atomic(HISTORY, rid, inv)
        raw = write_live_curves_atomic(STATE, slim_curves)
    else:
        with cache_lock(exclusive=True):
            reconcile_rolling_snapshots(inventories)
            upload_inventories(inventories, access, force=args.existing)
            uploaded_rc = upload_run_curves(run_curves, access, force=args.existing)
            if args.history:
                # Persist compact un-stitched rows in history-cache (eliminates 526MB multi-hop bloat on disk).
                cache_runs = [
                    {k: v for k, v in curves.items() if k not in ("comparisons", "history_catalog", "default_monitor_run")},
                    *curves.get("comparisons", []),
                ]
                catalog = curves.get("history_catalog")
                del curves
                _strip_stitched_prefixes(cache_runs, monitor.DEFAULT_BEIJING_RUNS)
                cache_bundle = monitor.build_public_bundle(cache_runs, inventories, history_catalog=catalog, consume_rows=True)
                del cache_runs
                monitor.write_bundle_atomic(HISTORY, cache_bundle, inventories)
                write_run_curves_atomic(STATE, run_curves)
            else:
                monitor.write_bundle_atomic(STATE, slim_curves, inventories)
                write_run_curves_atomic(STATE, run_curves)
                raw = (STATE / "curves.json").read_bytes()
    ready = time.monotonic()
    if not args.history:
        upload("/api/monitor/curves", slim_curves["run_id"], raw, access)
    print("Cached" if args.history else "Published", slim_curves["run_id"], "R" + str(slim_curves["rows"][-1]["rollout_round"]),
          "collected", slim_curves["training_activity"]["checked_at"], "inventories", len(inventories),
          "run_curves_put", uploaded_rc,
          f"bytes={len(raw) if raw else 0} collect_s={collected-start:.2f} prepare_s={ready-collected:.2f} publish_s={time.monotonic()-ready:.2f}",
          flush=True)

if __name__ == "__main__":
    main()
