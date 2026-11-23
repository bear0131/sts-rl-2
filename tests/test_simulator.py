"""Monitor contract and optional end-to-end search tape regression on a running 8773."""

from collections import defaultdict
from email.message import Message
from io import BytesIO
import json
import os
from pathlib import Path
import threading
from types import SimpleNamespace
import unittest
from urllib.request import Request, urlopen

from tools.simulator_monitor import Simulator, validate


class Handler:
    def __init__(self, path, data=b"", origin=None):
        self.path = path
        self.headers = Message()
        for k, v in (
            ("Content-Type", "application/json"),
            ("Host", "localhost:8773"),
            ("X-Simulator", "1"),
            ("Content-Length", str(len(data))),
        ):
            self.headers[k] = v
        if origin:
            self.headers["Origin"] = origin
        self.rfile, self.wfile = BytesIO(data), BytesIO()
        self.connection = SimpleNamespace(settimeout=lambda n: None)

    def send_response(self, status):
        self.status = status

    def send_header(self, *args):
        pass

    def end_headers(self):
        pass


class Routes(unittest.TestCase):
    def setUp(self):
        monitor = SimpleNamespace(
            lock=threading.Lock(),
            config={"run_id": "live"},
            output=Path("state.json"),
            state={
                "rows": [
                    {"training_source": "live", "rollout_round": 8},
                    {"training_source": "archived", "rollout_round": 400},
                ]
            },
        )
        self.sim = Simulator(monitor)
        self.calls = []
        self.sim.worker.request = lambda msg: (self.calls.append(msg) or (200, {}))

    def test_latest_excludes_archives_and_new_game_pins_the_round(self):
        self.assertEqual(self.sim.latest()["round"], 8)
        h = Handler("/api/simulator", b'{"op":"new","seed":0}')
        self.sim.handle(h, "POST")
        self.assertEqual(self.calls, [{"op": "new", "seed": 0, "round": 8}])
        self.assertEqual(h.status, 200)

    def test_cross_origin_cannot_step_or_start_worker(self):
        h = Handler("/api/simulator", b'{"op":"new"}', origin="http://another-site.invalid")
        self.sim.handle(h, "POST")
        self.assertEqual(h.status, 403)
        self.assertEqual(self.calls, [])

    def test_only_known_files_and_actions_are_accepted(self):
        for path in ("/simulator", "/simulator/watch.js", "/simulator/watch.css"):
            h = Handler(path)
            self.assertTrue(self.sim.handle(h, "GET"))
            self.assertGreater(len(h.wfile.getvalue()), 300)
        self.assertFalse(self.sim.handle(Handler("/api/curves"), "GET"))
        self.assertFalse(self.sim.handle(Handler("/simulator/../config.json"), "GET"))
        for msg in (
            {"op": "new", "round": 5},
            {"op": "new", "seed": True},
            {"op": "new", "seed": 2**32},
            {"op": "step", "game": "a" * 32},
            {"op": "world", "game": "a" * 32, "index": 0, "world": -1},
        ):
            with self.subTest(msg=msg), self.assertRaises(ValueError):
                validate(msg)


@unittest.skipUnless(
    os.environ.get("STS_SIMULATOR_URL"), "requires a live token checkpoint and search runtime"
)
class LiveSearch(unittest.TestCase):
    def call(self, **msg):
        url = os.environ["STS_SIMULATOR_URL"].rstrip("/") + "/api/simulator"
        request = Request(
            url, json.dumps(msg).encode(), {"Content-Type": "application/json", "X-Simulator": "1"}
        )
        with urlopen(request, timeout=130) as response:
            return json.load(response)

    def test_every_search_leaf_matches_its_action_and_history_is_read_only(self):
        s = self.call(op="new", seed=43)
        game = s["game"]
        while not s["state"]["decision"]["worlds"]:
            self.assertLess(s["tip"], 30)
            s = self.call(op="step", game=game, index=s["tip"], after=s["tip"])
        root = s["tip"]
        d = s["state"]["decision"]
        buckets = defaultdict(list)
        for world in range(d["worlds"]):
            for path in self.call(op="world", game=game, index=root, world=world)["paths"]:
                self.assertGreater(len(path["nodes"]), 0)
                for node in path["nodes"]:
                    b = node["board"]
                    self.assertTrue(all(k in b for k in ("act", "floor", "hp", "max_hp", "gold", "room")))
                buckets[path["action"]].append(path["leaf_value"])
        self.assertEqual(sum(map(len, buckets.values())), d["visits"])
        for a in d["actions"]:
            values = buckets[a["id"]]
            self.assertEqual(len(values), a["visits"])
            if values:
                self.assertAlmostEqual(sum(values) / len(values), a["q"], places=6)
        chosen = next(a["id"] for a in d["actions"] if a["id"] != d["sampled"])
        tail = self.call(op="step", game=game, index=root, action=chosen)
        history = self.call(op="view", game=game, index=root)
        self.assertEqual(history["state"], s["state"])
        self.assertEqual(history["taken"], chosen)
        self.assertEqual(tail["tip"], root + 1)
        self.assertEqual(self.call(op="view", game=game)["state"], tail["state"])
