"""Publish sanitized 8773 metrics from Bigfish to the public training Site."""
import argparse
import gzip
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools import report_monitor_publisher as monitor
from tools.monitor_catalog import CATALOG_VERSION, build_inventory_catalog

SITE = "https://sts-rl-2-training-metrics.bear0131188746.chatgpt.site"
ACCESS = Path.home() / ".config/sts-training-metrics/access.json"
STATE = Path("/var/lib/sts-training-metrics/snapshot")
HOST = "BJ4-5090"

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None

def upload(endpoint, payload, access):
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
    req = urllib.request.Request(SITE + endpoint, data=gzip.compress(raw, compresslevel=3), method="PUT", headers={
        "Authorization": "Bearer " + access["writer"],
        "X-Monitor-Run": payload["run_id"],
        "Content-Type": "application/gzip",
        "User-Agent": "STS-RL-2-monitor/1.0",
    })
    with urllib.request.build_opener(NoRedirect).open(req, timeout=40) as res:
        if res.status != 204:
            raise RuntimeError(f"Unexpected upload response {res.status}")

def read_previous():
    if not (STATE / "curves.json").is_file():
        return {}, {}
    curves = json.loads((STATE / "curves.json").read_text())
    runs = [*curves.pop("comparisons", []), curves]
    inv = {}
    for run in runs:
        path = STATE / "trajectories" / (run["run_id"] + ".json")
        if run.get("inventory_available") and path.is_file():
            inv[run["run_id"]] = json.loads(path.read_text())
    return {run["run_id"]: run for run in runs}, inv

def refresh():
    specs = monitor.DEFAULT_BEIJING_RUNS
    previous, inventories = read_previous()
    projected = []
    available = {}
    starts = {}
    if any(not previous.get(s["run_id"], {}).get("training_start_bjt") for s in specs):
        starts = monitor._detect_start_epoch_remote(HOST, monitor.DEFAULT_BJ4_SSH_CONFIG, specs[0]["python"],
                                                    [s["directory"] for s in specs])
    for idx, spec in enumerate(specs):
        rid = spec["run_id"]
        old = previous.get(rid, {})
        last_check = old.get("training_activity", {}).get("checked_at", 0)
        run = old
        if idx == 0 or not old.get("archived") or time.time() - last_check >= 600:
            try:
                run = monitor.fetch_beijing_run(spec, host_alias=HOST, ssh_config=monitor.DEFAULT_BJ4_SSH_CONFIG,
                    start_bjt=old.get("training_start_bjt") or monitor._format_bjt(starts.get(spec["directory"])))
            except (RuntimeError, ValueError, OSError, subprocess.TimeoutExpired) as error:
                print(f"{rid}: collection failed ({type(error).__name__})", flush=True)
                if not old:
                    continue
                run = dict(old, archived=False, training_activity={"state":"unknown","source":"ranks","checked_at":last_check})
        if not run.get("rows"):
            continue
        inv = inventories.get(rid)
        saved = min((r.get("saved_round", 0) for r in run["ranks"]), default=0)
        if inv and inv["rollout_round"] > saved:
            inv = None
        if saved and (not inv or inv["rollout_round"] != saved):
            try:
                current = monitor.fetch_beijing_inventory(spec, run, host_alias=HOST, ssh_config=monitor.DEFAULT_BJ4_SSH_CONFIG, max_rows=64)
                inv = current or inv
            except (RuntimeError, ValueError, OSError, subprocess.TimeoutExpired) as error:
                print(f"{rid}: inventory unavailable ({type(error).__name__})", flush=True)
        if inv:
            if (inv.get("catalog") or {}).get("catalog_version") != CATALOG_VERSION:
                inv = monitor.sanitize_public_payload(
                    {**inv, "catalog": build_inventory_catalog(inv.get("rows") or [], inv.get("catalog"))}
                )
            available[rid] = inv
        # Retain measured checkpoint inventory means across polls and history refreshes.
        means = {r["rollout_round"]:{k:v for k,v in r.items() if k.startswith("v2/inventory_")}
                 for r in old.get("rows", []) if r["rollout_round"] <= saved}
        for row in run["rows"]:
            for k,v in means.get(row["rollout_round"], {}).items():
                row.setdefault(k,v)
        projected.append(run)
    projected = monitor.reconcile_live_and_archived(projected, monitor.load_archived_runs())
    projected = monitor.stitch_branch_lineage(projected, specs)
    catalog = monitor.load_history_catalog(available_runs=projected)
    curves = monitor.build_public_bundle(projected, available, history_catalog=catalog)
    monitor.write_bundle_atomic(STATE, curves, available)
    return curves, available

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--existing", action="store_true", help="Publish the on-disk snapshot once")
    args = parser.parse_args()
    if args.existing:
        _, inventories = read_previous()
        curves = json.loads((STATE / "curves.json").read_text())
        upgraded = False
        for run_id, inv in list(inventories.items()):
            if (inv.get("catalog") or {}).get("catalog_version") != CATALOG_VERSION:
                inventories[run_id] = monitor.sanitize_public_payload(
                    {**inv, "catalog": build_inventory_catalog(inv.get("rows") or [], inv.get("catalog"))}
                )
                upgraded = True
        if upgraded:
            monitor.write_bundle_atomic(STATE, curves, inventories)
    else:
        curves, inventories = refresh()
    access = json.loads(ACCESS.read_text())
    for run_id, inv in inventories.items():
        upload("/api/monitor/trajectories/" + run_id, inv, access)
    upload("/api/monitor/curves", curves, access)
    print("Published", curves["run_id"], "R" + str(curves["rows"][-1]["rollout_round"]),
          "collected", curves["training_activity"]["checked_at"], "inventories", len(inventories), flush=True)

if __name__ == "__main__":
    main()
