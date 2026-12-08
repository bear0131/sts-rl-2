"""Run 8773 with an atomic recovery checkpoint when the full historical export cannot fit."""

import errno
import json
import logging
import os
from pathlib import Path
import subprocess
import threading
import time
import sys
import tempfile


if __package__:
    from .token_trajectories import rank_ssh
else:
    from token_trajectories import rank_ssh


def write_state(path, state, clean):
    """Publish complete JSON atomically, encoding one comparison at a time."""
    path.parent.mkdir(exist_ok=True, parents=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf8", newline="\n", dir=path.parent, prefix=path.name + ".", suffix=".tmp", delete=False
        ) as output:
            temporary = Path(output.name)

            def value(item):
                encoded = json.dumps(clean(item), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
                for pos in range(0, len(encoded), 256 * 1024):
                    output.write(encoded[pos : pos + 256 * 1024])

            output.write("{")
            for index, (key, item) in enumerate(state.items()):
                if index:
                    output.write(",")
                output.write(json.dumps(key, ensure_ascii=False) + ":")
                if key != "comparisons":
                    value(item)
                    continue
                output.write("[")
                for i, history in enumerate(item):
                    if i:
                        output.write(",")
                    value(history)
                output.write("]")
            output.write("}")
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def recovery_state(state, config):
    # Monitor.__init__ reloads configured histories from their source files.
    # A followed history can share a run_id with a configured historical curve.
    references = {ref["run_id"] for ref in config.get("comparisons", [])}
    return dict(state, comparisons=[
        history for history in state.get("comparisons", [])
        if history.get("followed") or history.get("run_id") not in references
    ])


def monitor_with_recovery(monitor_class, clean):
    class Monitor(monitor_class):
        def curve_snapshot(self, compressed):
            refs = self.live_curve_sources()
            if refs:
                versions = []
                for ref in refs:
                    try:
                        version = Path(ref["state_file"]).stat().st_mtime_ns
                    except FileNotFoundError:
                        version = None
                    versions.append(version)
                with self.lock:
                    if versions != getattr(self, "v2_chart_version", None):
                        self.chart_response = None
                        self.v2_chart_version = versions
            return super().curve_snapshot(compressed)

        def live_curve_sources(self):
            primary = self.config.get("v2_comparison")
            return ([primary] if primary else []) + [
                ref for ref in self.config.get("live_comparisons", ()) if ref.get("format") == "kaifeng_stage2"
            ]

        def watch(self, max_hours):
            if __package__:
                from .v2_monitor import watch_comparison
            else:
                from v2_monitor import watch_comparison
            stop = threading.Event()
            for ref in self.live_curve_sources():
                if ref.get("format") == "kaifeng_stage2":
                    if __package__:
                        from .kaifeng_monitor import watch_portal
                    else:
                        from kaifeng_monitor import watch_portal
                    target, args = watch_portal, (ref, self.interval, stop)
                else:
                    target, args = watch_comparison, (self.config, self.interval, stop)
                threading.Thread(target=target, args=args, daemon=True, name=ref["run_id"]).start()
            try:
                super().watch(max_hours)
            finally:
                stop.set()

        def __init__(self, config, output, interval):
            self.recovery_file = output.with_suffix(".live.json")
            self.full_export_delayed = False
            latest = output
            if self.recovery_file.is_file() and (
                not output.exists() or self.recovery_file.stat().st_mtime_ns >= output.stat().st_mtime_ns
            ):
                try:
                    with self.recovery_file.open(encoding="utf8") as f:
                        saved = json.load(f)
                    active = saved.get("active_target") or {}
                    if saved["run_id"] == config["run_id"] or (
                        config.get("follow_active") and saved["run_id"] == active.get("run_id")
                    ):
                        latest = self.recovery_file
                except (ValueError, KeyError, AttributeError):
                    if not output.exists():
                        raise
                    logging.warning("Invalid monitor recovery file. Loading the full export: %s", output)
            super().__init__(config, latest, interval)
            self.output = output

        def read_endpoint(self, rank):
            c = self.config
            if not (c.get("hosts") and c.get("format") == "token_ppo"):
                return super().read_rank(rank)
            with self.lock:
                previous = next((v for v in self.state["ranks"] if v["rank"] == rank), {})
            script = self.lineage.rank_command(c, rank, previous.get("cursor", {}))
            try:
                result = subprocess.run([*rank_ssh(c, rank), "bash -se"],
                                        input=script.replace("\r\n", "\n").encode(), capture_output=True, timeout=25)
                if result.returncode:
                    raise RuntimeError(f"SSH exit {result.returncode}: {result.stderr.decode('utf8', 'replace')[-250:]}")
                return dict(json.loads(result.stdout), connection_error=None)
            except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
                return dict(previous, rank=rank, connection_error=str(exc), attempted_at=time.time())

        def read_rank(self, rank):
            result = self.read_endpoint(rank)
            error = (result.get("connection_error") or "").lower()
            if error.startswith("ssh exit 255:") and any(
                reason in error for reason in ("connection closed", "connection reset", "connection timed out")
            ):
                if not self.stop.wait(1 + rank * 0.5):
                    return self.read_endpoint(rank)
            return result

        def save_locked(self):
            write_state(self.recovery_file, recovery_state(self.state, self.config), clean)
            try:
                write_state(self.output, self.state, clean)
            except OSError as error:
                if error.errno != errno.ENOSPC and getattr(error, "winerror", None) not in (39, 112):
                    raise
                if not self.full_export_delayed:
                    logging.warning("Full monitor export is waiting for space. Current recovery file: %s", self.recovery_file)
                self.full_export_delayed = True
            else:
                if self.full_export_delayed:
                    logging.info("Full monitor export resumed: %s", self.output)
                self.full_export_delayed = False

    return Monitor


if __name__ == "__main__":
    # The deployment supplies the directory containing the existing 8773 app.
    sys.path.insert(0, str(Path.cwd()))
    from apps import training_monitor
    if __package__:
        from .monitor_inbox import agy_writer
        from .token_trajectories import token_feed
    else:
        from monitor_inbox import agy_writer
        from token_trajectories import token_feed

    training_monitor.WorklogWriter = agy_writer(training_monitor.WorklogWriter)
    training_monitor.Monitor = monitor_with_recovery(training_monitor.Monitor, training_monitor.clean)
    training_monitor.TrajectoryFeed = token_feed(training_monitor.TrajectoryFeed)
    training_monitor.main()
