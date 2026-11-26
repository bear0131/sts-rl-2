import json
from pathlib import Path
import threading
import unittest

from tools.token_monitor import worklog_feed


class Feed:
    def __init__(self, config, cache):
        self.config, self.cache = config, cache
        self.lock = threading.Lock()
        self.state = {"entries": []}
        self.polls = 0

    def poll(self):
        self.polls += 1

    def snapshot(self):
        return json.dumps(dict(self.state, branch=self.config["branch"], can_send=self.config["allow_messages"],
                               send_token=self.config["branch"])).encode()


class Worklogs(unittest.TestCase):
    def test_two_branches_keep_messages_on_main_and_show_distinct_entries(self):
        config = dict(repository="repo", branch="main", allow_messages=True, training_branch="training")
        feed = worklog_feed(Feed)(config, Path("state.worklog.json"))
        common = dict(path="worklog/2026-11-21.md", text="共同记录")
        today = dict(path="worklog/2026-11-26.md", text="用户留言")
        feed.state["entries"] = [today, common]
        training_today = dict(today, text="训练日志")
        newest = dict(path="worklog/2026-11-27.md", text="交接记录")
        feed.training.state.update(entries=[newest, training_today, common], commit="abc")
        feed.poll()
        data = json.loads(feed.snapshot())
        self.assertEqual((feed.polls, feed.training.polls), (1, 1))
        self.assertNotEqual(feed.cache.with_suffix(".tmp"), feed.training.cache.with_suffix(".tmp"))
        self.assertFalse(feed.training.config["allow_messages"])
        self.assertEqual((data["branch"], data["send_token"], data["can_send"]), ("main", "main", True))
        self.assertEqual(data["training_commit"], "abc")
        self.assertEqual(data["entries"], [
            dict(newest, path="training · " + newest["path"]), today,
            dict(training_today, path="training · " + today["path"]), common])
        feed.training.state["error"] = "同步失败"
        self.assertIn("training", json.loads(feed.snapshot())["error"])

    def test_same_branch_keeps_original_feed(self):
        cfg = dict(repository="repo", branch="main", allow_messages=True, training_branch="main")
        feed = worklog_feed(Feed)(cfg, Path("state.worklog.json"))
        self.assertIsNone(feed.training)
        self.assertEqual(feed.snapshot(), Feed(cfg, feed.cache).snapshot())
