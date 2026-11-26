"""Install the token simulator and optional training worklog in the existing 8773 monitor."""

import argparse
from pathlib import Path


def wire(source):
    changes = [] if "simulator = monitor.lineage.simulator_page(monitor)" in source else [
        (
            "    class Handler(BaseHTTPRequestHandler):",
            "    simulator = monitor.lineage.simulator_page(monitor) if hasattr(monitor.lineage, 'simulator_page') else None\n\n    class Handler(BaseHTTPRequestHandler):",
        ),
        (
            "            compressed = self.path == '/api/curves'",
            "            if simulator and simulator.handle(self, 'GET'):\n                return\n            compressed = self.path == '/api/curves'",
        ),
        (
            "            if self.path != '/api/messages':",
            "            if simulator and simulator.handle(self, 'POST'):\n                return\n            if self.path != '/api/messages':",
        ),
        (
            "                body, content = html.read_bytes(), 'text/html; charset=utf-8'",
            """                body, content = html.read_bytes(), 'text/html; charset=utf-8'
                if simulator:
                    nav = '<a href="/simulator" style="color:#8bcbf5;font-size:14px;margin-right:18px">实战模拟器 →</a> '.encode()
                    body = body.replace(b'<a href="/trajectories"', nav + b'<a href="/trajectories"', 1)""",
        ),
    ]
    if "getattr(monitor.lineage, 'worklog_feed', None)" not in source:
        changes.append((
            "    worklog = WorklogFeed(config.get('worklog'), args.output.with_suffix('.worklog.json'))",
            "    make_feed = getattr(monitor.lineage, 'worklog_feed', None)\n"
            "    feed_class = make_feed(WorklogFeed) if make_feed else WorklogFeed\n"
            "    worklog = feed_class(config.get('worklog'), args.output.with_suffix('.worklog.json'))",
        ))
    for old, new in changes:
        if source.count(old) != 1:
            raise ValueError("8773 服务入口已变更，未写入文件")
        source = source.replace(old, new)
    compile(source, "training_monitor.py", "exec")
    return source


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("monitor", type=Path)
    path = cli.parse_args().monitor
    old = path.read_text(encoding="utf-8")
    new = wire(old)
    if new != old:
        temporary = path.with_suffix(".simulator.tmp")
        temporary.write_text(new, encoding="utf-8")
        temporary.replace(path)
