"""Deliver a local 8773 message to agy's main-branch inbox and daily worklog together."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
import re
import subprocess
import tempfile
import uuid


def push_to_inbox(git, receipt, scratch):
    path, identifier = receipt["path"], receipt["id"]
    anchor = identifier.lower()
    marker = f'<a id="{anchor}"></a>'
    lines = receipt["text"].replace("\r\n", "\n").replace("\r", "\n").split("\n")
    quoted = "\n".join("> " + line for line in lines)
    entry = f"**{identifier}** · [用户留言]({path}#{anchor})\n\n{quoted}\n\n"
    for _ in range(3):
        git("fetch", "--no-tags", "origin", "refs/heads/main:refs/remotes/origin/main")
        parent = git("rev-parse", "refs/remotes/origin/main").strip()
        exists = git("ls-tree", "--name-only", parent, "--", path).strip()
        log = git("show", f"{parent}:{path}") if exists else f"# {Path(path).stem}\n"
        # The recipient removes answered TODOs. A retry must never reopen one.
        if marker in log.splitlines():
            return parent
        todo = git("show", f"{parent}:TODO.md")
        heading = re.search(r"^## 待 agy 回复[ \t]*\r?\n(?:\r?\n)*", todo, re.MULTILINE)
        if heading is None:
            raise RuntimeError("main 中缺少 agy 待回复区")
        after = todo[heading.end():]
        after = re.sub(r"^（当前无待回复用户留言）(?:\r?\n|$)(?:\r?\n)*", "", after, count=1)
        nl = "\r\n" if "\r\n" in todo else "\n"
        todo = todo[:heading.end()] + entry.replace("\n", nl) + after
        nl = "\r\n" if "\r\n" in log else "\n"
        addition = f"\n\n{marker}\n\n### {identifier} · 用户留言\n\n{quoted}\n"
        log = log.removesuffix(nl) + addition.replace("\n", nl)
        # A private index leaves the monitor owner's branch and staged changes alone.
        with tempfile.TemporaryDirectory(dir=scratch) as folder:
            env = {"GIT_INDEX_FILE": str(Path(folder) / "index")}
            git("read-tree", parent, extra_env=env)
            for name, content in ((path, log), ("TODO.md", todo)):
                blob = git("hash-object", "-w", "--stdin", input=content.encode("utf8")).strip()
                git("update-index", "--add", "--cacheinfo", f"100644,{blob},{name}", extra_env=env)
            tree = git("write-tree", extra_env=env).strip()
        commit = git("commit-tree", tree, "-p", parent, input=f"Relay {identifier} from 8773\n".encode()).strip()
        try:
            git("push", "origin", f"{commit}:refs/heads/main")
        except (RuntimeError, subprocess.TimeoutExpired):
            continue
        return commit
    raise RuntimeError("投送未确认，请使用同一编号重试")


def agy_writer(base):
    class AgyWriter(base):
        def publish(self, message_id, text):
            config = self.feed.config or {}
            if config.get("branch") != "main" or not config.get("allow_messages"):
                return super().publish(message_id, text)
            if not isinstance(text, str) or not text.strip() or len(text) > 20000:
                raise ValueError("请输入 1 至 20000 字的留言")
            if not isinstance(message_id, str) or str(uuid.UUID(message_id)) != message_id:
                raise ValueError("无效的发送编号")
            with self.lock:
                receipt = self.messages.get(message_id)
                if receipt is None:
                    now = datetime.now(timezone(timedelta(hours=8)))
                    receipt = dict(id="USER-" + message_id, text=text, path=f"worklog/{now:%Y-%m-%d}.md",
                                   created_at=now.isoformat(timespec="seconds"), status="pending")
                    self.messages[message_id] = receipt
                if receipt["text"] != text:
                    raise ValueError("同一编号的留言内容已改变")
                if receipt["status"] != "published":
                    self.save()
                    commit = push_to_inbox(self.feed.git, receipt, self.receipts.parent)
                    receipt.update(status="published", commit=commit)
                    self.save()
                return {key: value for key, value in receipt.items() if key != "text"}

    return AgyWriter
