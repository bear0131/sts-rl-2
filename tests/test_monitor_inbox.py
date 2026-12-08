import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from tools.monitor_inbox import push_to_inbox


class InboxTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.repo = self.root / "writer"
        remote = self.root / "main.git"
        subprocess.run(["git", "init", "-q", "--bare", "-b", "main", remote], check=True)
        subprocess.run(["git", "init", "-q", "-b", "main", self.repo], check=True)
        self.git("remote", "add", "origin", str(remote))
        self.git("config", "user.email", "monitor@example.test")
        self.git("config", "user.name", "Monitor Test")
        self.git("config", "core.autocrlf", "false")
        (self.repo / "TODO.md").write_bytes("# 当前工作\r\n\r\n## 待 agy 回复\r\n\r\n（当前无待回复用户留言）\r\n\r\n## 其他\r\n".encode())
        self.git("add", "TODO.md")
        self.git("commit", "-qm", "initial")
        self.git("push", "-q", "origin", "main")
        self.msg = dict(id="USER-1125", path="worklog/2026-12-09.md", text="第一行\n\n# 第二行")

    def git(self, *args, input=None, extra_env=None):
        return subprocess.run(["git", "-C", self.repo, *args], input=input,
                              env={**os.environ, **(extra_env or {})}, check=True,
                              capture_output=True).stdout.decode()

    def test_atomic_delivery_and_retry_after_acknowledgement(self):
        worktree_head = self.git("rev-parse", "HEAD")
        (self.repo / "private").write_text("staged")
        self.git("add", "private")
        commit = push_to_inbox(self.git, self.msg, self.root)
        log = self.git("show", f"{commit}:" + self.msg["path"])
        todo = self.git("show", f"{commit}:TODO.md")
        self.assertIn("> 第一行\n> \n> # 第二行", log)
        self.assertIn("> 第一行\r\n> \r\n> # 第二行", todo)
        self.assertIn('#user-1125)', todo)
        self.assertNotIn("当前无待回复用户留言", todo)
        self.assertNotIn("private", self.git("ls-tree", "--name-only", commit))
        self.assertEqual(self.git("rev-parse", "HEAD"), worktree_head)
        self.assertEqual(self.git("diff", "--cached", "--name-only").strip(), "private")
        # Concurrent agy commit removes the TODO after reading it.
        self.git("read-tree", commit)
        self.git("add", "TODO.md")
        tree = self.git("write-tree").strip()
        ack = self.git("commit-tree", tree, "-p", commit, input=b"read\n").strip()
        self.git("push", "origin", f"{ack}:refs/heads/main")
        self.assertEqual(push_to_inbox(self.git, self.msg, self.root), ack)

    def test_rebuild_on_concurrent_push(self):
        intervening = dict(self.msg, id="USER-1126", text="另一条留言")
        raced = False

        def git(*args, **kwargs):
            nonlocal raced
            if args[0] == "push" and not raced:
                raced = True
                push_to_inbox(self.git, intervening, self.root)
                raise RuntimeError("non-fast-forward")
            return self.git(*args, **kwargs)

        commit = push_to_inbox(git, self.msg, self.root)
        log = self.git("show", f"{commit}:" + self.msg["path"])
        todo = self.git("show", f"{commit}:TODO.md")
        self.assertLess(todo.index("USER-1125"), todo.index("USER-1126"))
        self.assertEqual(log.count("### USER-"), 2)
